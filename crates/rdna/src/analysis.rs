//! Scalar provenance analysis (ported from the earlier native port's GCN
//! analysis to gfx10).
//!
//! Tracks where each SGPR dword comes from (user data, a scalar memory load
//! through a pointer derived from user data, or a constant) so that resource
//! descriptors and scalar-loaded data can be resolved on the CPU at draw time.
//! Flow-sensitive: states are propagated along the basic-block graph and
//! merged at joins (values that differ between paths become unknown), so a
//! register clobbered on one branch does not affect the others.

mod choices;

use crate::{Enc, Inst};
use std::collections::{BTreeSet, HashSet, VecDeque};
use crate::HashMap;

/// A part of a provenance, shared by its copies: the analysis copies and compares the values of all
/// registers at every block, and with boxes it spent most of its time on their nested parts (a
/// third of a second for a program of 16,000 instructions). Never changed once made.
pub struct Shared<T>(std::sync::Arc<T>);

impl<T> Shared<T> {
    pub fn new(v: T) -> Shared<T> {
        Shared(std::sync::Arc::new(v))
    }
}

impl<T> Clone for Shared<T> {
    #[inline]
    fn clone(&self) -> Shared<T> {
        Shared(self.0.clone())
    }
}

impl<T> std::ops::Deref for Shared<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: PartialEq> PartialEq for Shared<T> {
    #[inline]
    fn eq(&self, o: &Shared<T>) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &o.0) || *self.0 == *o.0
    }
}

impl<T: Eq> Eq for Shared<T> {}

/// (As the value: what is hashed or printed does not say that it is shared.)
impl<T: std::hash::Hash> std::hash::Hash for Shared<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (**self).hash(h)
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

#[cfg(test)]
#[test]
fn shared_parts_are_their_values() {
    let make = || Prov::Expr(Shared::new(Expr::Bin(BinOp::Add, Shared::new(Expr::Leaf(Prov::User(1))), Shared::new(Expr::Leaf(Prov::Const(4))))));
    let (a, b) = (make(), make());
    // Made apart or copied: equal, with one hash, and printed as before.
    assert_eq!(a, b);
    assert_eq!(a, a.clone());
    assert_ne!(a, Prov::Expr(Shared::new(Expr::Leaf(Prov::User(1)))));
    let hash = |p: &Prov| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        p.hash(&mut h);
        h.finish()
    };
    assert_eq!(hash(&a), hash(&b));
    assert_eq!(format!("{a:?}"), "Expr(Bin(Add, Leaf(User(1)), Leaf(Const(4))))");
}

/// Source of a 64-bit pointer used by scalar loads.
#[derive(Clone, Debug, Eq, Hash)]
pub enum Ptr {
    /// User-data SGPR pair (lo index).
    User(u16),
    /// Pointer whose low and high dwords are two user-data dwords (their numbers), the bits `.2`
    /// of the low one and the high one's upper 16 cleared: halves apart, a flag kept in the low
    /// bits, or other data above the address.
    Pair(u16, u16, u32),
    /// Pointer loaded from memory: dword pair at `offset` from another pointer.
    Mem(Shared<Ptr>, u32),
    /// The buffer address of a V# in memory: the 48 bits in its first two words (the stride and
    /// other fields above them cleared), read at `offset` from another pointer.
    Base(Shared<Ptr>, u32),
    /// Program-relative address (s_getpc_b64): byte offset from the
    /// program's first instruction, resolved with the address of the copy
    /// that runs (the title loads the same program at several addresses).
    Pc(u64),
    /// Pointer whose low and high dwords the program computes, each a value known when the draw is
    /// prepared: the address of a material that lies in the draw's own data or, by a number there,
    /// in a list (NBA 2K27). Only in a plan made with `Plan::words`.
    Words(Shared<[Prov; 2]>),
}

/// Structural equality with a chain's offset compared before the chain it
/// is loaded from: unequal chains (most comparisons when a preparation
/// looks up the pointers it loaded) differ without following the boxes.
impl PartialEq for Ptr {
    #[inline]
    fn eq(&self, other: &Ptr) -> bool {
        match (self, other) {
            (Ptr::User(a), Ptr::User(b)) => a == b,
            (Ptr::Mem(pa, oa), Ptr::Mem(pb, ob)) => oa == ob && pa == pb,
            (Ptr::Base(pa, oa), Ptr::Base(pb, ob)) => oa == ob && pa == pb,
            (Ptr::Pc(a), Ptr::Pc(b)) => a == b,
            (Ptr::Pair(a, b, m), Ptr::Pair(c, d, n)) => a == c && b == d && m == n,
            (Ptr::Words(a), Ptr::Words(b)) => a == b,
            _ => false,
        }
    }
}

/// Provenance of one SGPR dword.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Prov {
    Unknown,
    User(u16),
    Const(u32),
    /// dword at byte `offset` from pointer `ptr` (plus a constant pointer bias).
    Mem(Ptr, u32),
    /// Low/high half of `ptr + bias` (pointer arithmetic).
    PtrLo(Ptr, u32),
    PtrHi(Ptr, u32),
    /// Dword `.1` of what the s_buffer_load (or T#-sized s_load) at pc `.0`
    /// read: an entry of a table read at a run-time offset (e.g. a T# picked
    /// per light probe, or per material layer in a waterfall loop).
    Table(u32, u8),
    /// A dword the shader computes from dwords resolved at draw time (`Expr`):
    /// evaluated on the CPU when the draw is prepared.
    Expr(Shared<Expr>),
    /// A word of one of a buffer's records, which one only the running program knows (the instance
    /// a pixel belongs to, the turn of a loop over a list). Every record's is a value it may have.
    Record(Shared<RecordWord>),
}

/// The dword at byte `at` of a record of a V#'s buffer: its address, and its dwords 1 (stride)
/// and 2 (records). Records lie `step` bytes apart, or (0) as far as the V#'s stride says.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecordWord {
    pub base: Ptr,
    pub word1: Prov,
    pub records: Prov,
    pub at: u32,
    pub step: u32,
    /// Where the records start: a value known when the draw is prepared, added to `at`
    /// (`Prov::Const(0)`: at the start of the buffer). One of a pool's lists, as a rule, whose
    /// end nothing says.
    pub from: Prov,
    /// A record that the program does read: a value known when the draw is prepared, to which the
    /// index adds what only the program knows (`Prov::Const(0)`: no such value). A dispatch's first
    /// job, of a list that holds those of many.
    pub first: Prov,
    /// Of a list that starts at `from`, how many records are looked at (`LIST`, `ITEMS`).
    pub most: u32,
}

/// Records looked at of a list that starts at a known byte of a pool: what follows is others'.
pub const LIST: u32 = 32;
/// And of one whose start is a row number the program adds a multiple to and then scales (an
/// interface's items, all of a draw's in one list: Assassin's Creed Black Flag draws 59 at once).
/// What it names first is bound first, so others' rows after its end take no item's place.
pub const ITEMS: u32 = 128;

impl RecordWord {
    /// The byte the word of record `k` lies at behind `base`, None past the end of the buffer;
    /// `word1`, `records` and `from`: their values.
    pub fn place(&self, k: u32, word1: u32, records: u32, from: u32) -> Option<u64> {
        let stride = (word1 >> 16 & 0x3FFF) as u64;
        let step = if self.step == 0 { stride } else { self.step as u64 };
        let at = step * k as u64 + self.at as u64 + from as u64;
        let within = if self.step == 0 { k < records } else { at + 4 <= records as u64 * stride.max(1) };
        within.then_some(at)
    }

    /// The records a word of this buffer may be in; `word1`, `records` and `from`: their values.
    /// Of a list that starts at `from`, the first `most`: what follows it in the pool is others'.
    pub fn count(&self, word1: u32, records: u32, from: u32) -> u32 {
        if self.step == 0 {
            return records;
        }
        let size = records as u64 * ((word1 >> 16 & 0x3FFF) as u64).max(1);
        let most = if self.from == Prov::Const(0) { u32::MAX } else { self.most };
        size.saturating_sub(self.at as u64 + from as u64).div_ceil(self.step as u64).min(most as u64) as u32
    }

    /// The words that either of two may be: the members of a vector picked by an index (a list
    /// packed four to a constant).
    fn either(&self, o: &RecordWord) -> Option<RecordWord> {
        let one = self.base == o.base && self.word1 == o.word1 && self.records == o.records && self.from == o.from && self.step != 0 && o.step != 0;
        one.then(|| RecordWord { at: self.at.min(o.at), most: self.most.min(o.most), step: gcd(gcd(self.step, o.step), self.at.abs_diff(o.at)), ..self.clone() })
    }
}

/// Whether a value is a load only one side of a branch makes (`Expr::When` without the other).
fn guarded_load(p: &Prov) -> bool {
    let Prov::Expr(e) = p else { return false };
    let mut found = false;
    fn walk(e: &Expr, found: &mut bool) {
        match e {
            Expr::When(_, a, b, t, f) => {
                *found |= f.is_none();
                walk(a, found);
                walk(b, found);
                walk(t, found);
                if let Some(f) = f {
                    walk(f, found);
                }
            }
            Expr::Bin(_, a, b) | Expr::Bfe(a, b) => {
                walk(a, found);
                walk(b, found);
            }
            Expr::Bfe64(a, b, c, _) | Expr::Select(_, a, _, b, c) => {
                walk(a, found);
                walk(b, found);
                walk(c, found);
            }
            Expr::Load(_, _, a) => walk(a, found),
            Expr::Buf(l) => walk(&l.reg, found),
            Expr::Leaf(_) => {}
        }
    }
    walk(e, &mut found);
    found
}

/// The tag (`State::tags`) an SALU instruction's result takes: its source's, where it copies that
/// register or scales it by a constant (`s_mov_b32`, `s_mul_i32`, `s_lshl_b32`, `s_mulk_i32`).
fn scaled_tag(st: &State, ins: &Inst) -> Option<u32> {
    let constant = |r: u16| matches!(r, 128..=208 | 240..=248 | 255);
    let of = |r: u16| st.tags.iter().find(|t| t.0 == r).map(|t| t.1);
    match (ins.enc, ins.name()?) {
        (Enc::Sop1, "s_mov_b32") => of(ins.ssrc0()),
        (Enc::Sop2, "s_mul_i32") => match (ins.ssrc0(), ins.ssrc1()) {
            (a, b) if constant(b) => of(a),
            (a, b) if constant(a) => of(b),
            _ => None,
        },
        (Enc::Sop2, "s_lshl_b32") if constant(ins.ssrc1()) => of(ins.ssrc0()),
        (Enc::Sopk, "s_mulk_i32") => of(ins.sdst()),
        _ => None,
    }
}

/// Whether offset `e` is `x` itself scaled by constants (`x * k`, `x << k`, nested): each value
/// below the bound names one record, no other. Anything else made of `x` (`x + 1`: the index
/// changed after the comparison) may name one past the end.
/// The factor `k` of `e = x * k` (`scaled`), when it fits 32 bits.
fn scale_of(e: &Expr, x: &Expr) -> Option<u32> {
    if e == x {
        return Some(1);
    }
    let c = |k: &Expr| match k {
        Expr::Leaf(Prov::Const(k)) => Some(*k as u64),
        _ => None,
    };
    let (a, f) = match e {
        Expr::Bin(BinOp::Mul, a, k) if c(k).is_some() => (a, c(k)?),
        Expr::Bin(BinOp::Mul, k, a) if c(k).is_some() => (a, c(k)?),
        Expr::Bin(BinOp::Shl, a, k) if c(k).is_some_and(|k| k < 32) => (a, 1u64 << c(k)?),
        _ => return None,
    };
    let k = scale_of(a, x)? as u64 * f;
    u32::try_from(k).ok().filter(|&k| k > 0)
}

fn scaled(e: &Expr, x: &Expr) -> bool {
    if e == x {
        return true;
    }
    match e {
        Expr::Bin(BinOp::Mul | BinOp::Shl, a, k) if matches!(&**k, Expr::Leaf(Prov::Const(_))) => scaled(a, x),
        Expr::Bin(BinOp::Mul, k, a) if matches!(&**k, Expr::Leaf(Prov::Const(_))) => scaled(a, x),
        _ => false,
    }
}

/// Whether a value depends on a record only a lane knows.
fn of_record(p: &Prov) -> bool {
    match p {
        Prov::Record(_) => true,
        Prov::Expr(e) => e.record().is_some(),
        _ => false,
    }
}

/// Most levels an `Expr` nests and most nodes it holds; deeper or larger
/// values stay unknown.
pub const EXPR_MAX_DEPTH: usize = 10;
pub const EXPR_MAX_NODES: usize = 64;

impl CmpOp {
    /// Whether `x op y` holds (unsigned).
    pub fn holds(self, x: u32, y: u32) -> bool {
        match self {
            CmpOp::Eq => x == y,
            CmpOp::Ne => x != y,
            CmpOp::Lt => x < y,
            CmpOp::Le => x <= y,
            CmpOp::Gt => x > y,
            CmpOp::Ge => x >= y,
        }
    }

    /// The comparison that holds exactly when this one does not.
    pub fn not(self) -> CmpOp {
        match self {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Lt => CmpOp::Ge,
            CmpOp::Ge => CmpOp::Lt,
            CmpOp::Le => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Le,
        }
    }

    /// The same comparison with its operands swapped.
    pub fn mirror(self) -> CmpOp {
        match self {
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Ge => CmpOp::Le,
            o => o,
        }
    }
}

/// Binary operations of draw-time scalar expressions (the SALU semantics:
/// shift counts take their low 5 bits, arithmetic wraps).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Shl,
    Shr,
    And,
    Or,
    Xor,
    Add,
    Mul,
    /// The carry out of the 32-bit sum (0 or 1): the high half of a 64-bit
    /// address sum (`s_add_u32` lo; `s_addc_u32` hi).
    Carry,
}

impl BinOp {
    #[inline]
    pub fn of(self, x: u32, y: u32) -> u32 {
        match self {
            BinOp::Shl => x << (y & 31),
            BinOp::Shr => x >> (y & 31),
            BinOp::And => x & y,
            BinOp::Or => x | y,
            BinOp::Xor => x ^ y,
            BinOp::Add => x.wrapping_add(y),
            BinOp::Mul => x.wrapping_mul(y),
            BinOp::Carry => x.checked_add(y).is_none() as u32,
        }
    }
}

/// `Expr::Bfe`'s value.
#[inline]
pub fn bfe(v: u32, spec: u32) -> u32 {
    let (off, w) = (spec & 31, ((spec >> 16) & 0x7F).min(32));
    if w == 0 { 0 } else { ((v as u64 >> off) & ((1u64 << w) - 1)) as u32 }
}

/// `Expr::Bfe64`'s value.
#[inline]
pub fn bfe64(v: u64, spec: u32, high: bool) -> u32 {
    let (off, w) = (spec & 63, ((spec >> 16) & 0x7F).min(64));
    let r = if w == 0 { 0 } else { (v >> off) & (u64::MAX >> (64 - w)) };
    if high { (r >> 32) as u32 } else { r as u32 }
}

/// Unsigned comparisons of `s_cmp_*_u32` (and the signed forms with a
/// non-negative constant, which compare the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// A draw-time scalar expression (closed language): what a shader computes
/// from user data, constants and memory before it uses the result as part
/// of a descriptor or as the offset of a table read (a vertex fetch whose
/// buffer index and format come from a per-draw word, say). Evaluation
/// (`Expr::eval`) is total: shifts and bitfields are clamped as on the
/// hardware and arithmetic wraps; only a read can fail.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Expr {
    /// A dword the analysis resolves directly: `Prov::User`, `Const` or `Mem`.
    Leaf(Prov),
    Bin(BinOp, Shared<Expr>, Shared<Expr>),
    /// s_bfe_u32: bits [off, off + width) of the value, off = spec[4:0], width = spec[22:16]
    /// (at most 32; 0 gives 0).
    Bfe(Shared<Expr>, Shared<Expr>),
    /// s_bfe_u64 of the pair (lo, hi): off = spec[5:0], width = spec[22:16] (at most 64);
    /// the result's high half when `.3`.
    Bfe64(Shared<Expr>, Shared<Expr>, Shared<Expr>, bool),
    /// s_cselect_b32 on the comparison of `.1` with the constant `.2`: `.3` when it holds,
    /// else `.4`.
    Select(CmpOp, Shared<Expr>, u32, Shared<Expr>, Shared<Expr>),
    /// The dword at pointer `.0` plus `.1` plus `.2` bytes (an s_load at a run-time offset).
    Load(Ptr, u32, Shared<Expr>),
    /// A dword an s_buffer_load reads at a run-time offset.
    Buf(Shared<BufLoad>),
    /// `.3` when `.1 op .2` holds, else `.4`; with no `.4`, no value (the program does not get
    /// there): a branch on the comparison of two values known when the draw is prepared, and a
    /// load only its one side makes (`State::facts`). Only the side taken is evaluated.
    When(CmpOp, Shared<Expr>, Shared<Expr>, Shared<Expr>, Option<Shared<Expr>>),
}

/// The dword at `at` plus `reg` bytes in the buffer of a V# the analysis knows: its address, and
/// its dwords 1 (stride) and 2 (records), past whose size the hardware reads 0.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufLoad {
    pub base: Ptr,
    pub word1: Prov,
    pub records: Prov,
    pub at: u32,
    pub reg: Expr,
}

impl BufLoad {
    /// Whether its offset passes a branch on two values known when the draw is prepared
    /// (`Expr::When`): a record's word bounded by a count, plus a base word. Its picks are the
    /// entries the program can reach, and it reaches no other (`translate::learned_table`).
    pub fn by_branch(&self) -> bool {
        let mut found = false;
        fn walk(e: &Expr, found: &mut bool) {
            match e {
                Expr::When(..) => *found = true,
                Expr::Bin(_, a, b) | Expr::Bfe(a, b) => {
                    walk(a, found);
                    walk(b, found);
                }
                Expr::Bfe64(a, b, c, _) | Expr::Select(_, a, _, b, c) => {
                    walk(a, found);
                    walk(b, found);
                    walk(c, found);
                }
                Expr::Load(_, _, a) => walk(a, found),
                Expr::Buf(l) => walk(&l.reg, found),
                Expr::Leaf(_) => {}
            }
        }
        walk(&self.reg, &mut found);
        found
    }

    /// Where `n` bytes from the load's offset lie behind `base`; `Some(None)` when they do not
    /// lie inside the buffer, None when a word of it cannot be read.
    pub fn place<'a>(&'a self, n: u32, env: &mut dyn ExprEnv<'a>) -> Option<Option<u32>> {
        let reg = self.reg.eval(env)?;
        let word1 = env.leaf(&self.word1)?;
        Some(buf_place(self.at, n, reg, word1, env.leaf(&self.records)?))
    }
}

/// `BufLoad::place` from the values of its parts.
#[inline]
pub fn buf_place(at: u32, n: u32, reg: u32, word1: u32, records: u32) -> Option<u32> {
    let at = at as u64 + reg as u64;
    let size = records as u64 * (word1 >> 16 & 0x3FFF).max(1) as u64;
    (at + n as u64 <= size).then_some(at as u32)
}

/// What evaluating an `Expr` reads: its leaves and the dwords behind pointers.
pub trait ExprEnv<'a> {
    fn leaf(&mut self, p: &'a Prov) -> Option<u32>;
    fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32>;
}

impl Expr {
    pub fn depth(&self) -> usize {
        match self {
            Expr::Leaf(_) => 1,
            Expr::Bin(_, a, b) | Expr::Bfe(a, b) => 1 + a.depth().max(b.depth()),
            Expr::Bfe64(a, b, c, _) => 1 + a.depth().max(b.depth()).max(c.depth()),
            Expr::Select(_, a, _, b, c) => 1 + a.depth().max(b.depth()).max(c.depth()),
            Expr::Load(_, _, a) => 1 + a.depth(),
            Expr::Buf(l) => 1 + l.reg.depth(),
            Expr::When(_, a, b, t, f) => 1 + a.depth().max(b.depth()).max(t.depth()).max(f.as_ref().map_or(0, |f| f.depth())),
        }
    }

    pub fn nodes(&self) -> usize {
        match self {
            Expr::Leaf(_) => 1,
            Expr::Bin(_, a, b) | Expr::Bfe(a, b) => 1 + a.nodes() + b.nodes(),
            Expr::Bfe64(a, b, c, _) => 1 + a.nodes() + b.nodes() + c.nodes(),
            Expr::Select(_, a, _, b, c) => 1 + a.nodes() + b.nodes() + c.nodes(),
            Expr::Load(_, _, a) => 1 + a.nodes(),
            Expr::Buf(l) => 1 + l.reg.nodes(),
            Expr::When(_, a, b, t, f) => 1 + a.nodes() + b.nodes() + t.nodes() + f.as_ref().map_or(0, |f| f.nodes()),
        }
    }

    /// Every leaf and loaded pointer (dependency walks: which user data a value uses).
    pub fn visit<'a>(&'a self, f: &mut dyn FnMut(Option<&'a Prov>, Option<&'a Ptr>)) {
        match self {
            Expr::Leaf(p) => f(Some(p), None),
            Expr::Bin(_, a, b) | Expr::Bfe(a, b) => {
                a.visit(f);
                b.visit(f);
            }
            Expr::Bfe64(a, b, c, _) | Expr::Select(_, a, _, b, c) => {
                a.visit(f);
                b.visit(f);
                c.visit(f);
            }
            Expr::Load(p, _, a) => {
                f(None, Some(p));
                a.visit(f);
            }
            Expr::Buf(l) => {
                f(Some(&l.word1), Some(&l.base));
                f(Some(&l.records), None);
                l.reg.visit(f);
            }
            Expr::When(_, a, b, t, e) => {
                a.visit(f);
                b.visit(f);
                t.visit(f);
                if let Some(e) = e {
                    e.visit(f);
                }
            }
        }
    }

    /// The first record word the value is made from.
    pub fn record(&self) -> Option<&RecordWord> {
        let mut r = None;
        self.visit(&mut |leaf, _| {
            if let (None, Some(Prov::Record(w))) = (r, leaf) {
                r = Some(&**w);
            }
        });
        r
    }

    pub fn eval<'a>(&'a self, env: &mut dyn ExprEnv<'a>) -> Option<u32> {
        Some(match self {
            Expr::Leaf(p) => env.leaf(p)?,
            Expr::Bin(op, a, b) => {
                let x = a.eval(env)?;
                op.of(x, b.eval(env)?)
            }
            Expr::Bfe(v, spec) => {
                let v = v.eval(env)?;
                bfe(v, spec.eval(env)?)
            }
            Expr::Bfe64(lo, hi, spec, high) => {
                let v = lo.eval(env)? as u64 | (hi.eval(env)? as u64) << 32;
                bfe64(v, spec.eval(env)?, *high)
            }
            Expr::Select(op, a, c, t, f) => {
                if op.holds(a.eval(env)?, *c) { t.eval(env)? } else { f.eval(env)? }
            }
            Expr::When(op, a, b, t, f) => {
                if op.holds(a.eval(env)?, b.eval(env)?) {
                    t.eval(env)?
                } else {
                    f.as_ref()?.eval(env)?
                }
            }
            Expr::Load(p, bias, off) => {
                let o = off.eval(env)?;
                env.load(p, bias.wrapping_add(o))?
            }
            Expr::Buf(l) => match l.place(4, env)? {
                Some(at) => env.load(&l.base, at)?,
                None => 0,
            },
        })
    }
}

/// The expression a provenance stands for (None: no expression covers it).
fn as_expr(p: &Prov) -> Option<Expr> {
    match p {
        // (A pointer's halves too: a V#'s address word with stride bits set in place.)
        Prov::User(_) | Prov::Const(_) | Prov::Mem(..) | Prov::PtrLo(..) | Prov::PtrHi(..) | Prov::Record(_) => Some(Expr::Leaf(p.clone())),
        Prov::Expr(e) => Some((**e).clone()),
        _ => None,
    }
}

/// An expression as a provenance, unknown past the limits (and when it only
/// uses constants: folded by the caller's constant rules instead).
fn expr_prov(e: Expr) -> Prov {
    expr_within(e, false)
}

/// `expr_prov`; a thorough run (`State::thorough`) lets expressions grow twice as large.
fn expr_within(e: Expr, thorough: bool) -> Prov {
    let k = 1 + thorough as usize;
    if e.depth() > k * EXPR_MAX_DEPTH || e.nodes() > k * EXPR_MAX_NODES {
        return Prov::Unknown;
    }
    // Constants only: the value itself.
    struct Consts;
    impl<'a> ExprEnv<'a> for Consts {
        fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
            if let Prov::Const(c) = p { Some(*c) } else { None }
        }
        fn load(&mut self, _: &'a Ptr, _: u32) -> Option<u32> {
            None
        }
    }
    match e.eval(&mut Consts) {
        Some(c) => Prov::Const(c),
        None => Prov::Expr(Shared::new(e)),
    }
}

/// A two-operand SALU result as an expression, when one operand is not a
/// constant and both are expressions.
fn sop2_expr(name: &str, a: &Prov, b: &Prov) -> Option<Expr> {
    if matches!((a, b), (Prov::Const(_), Prov::Const(_))) {
        return None;
    }
    let (x, y) = (as_expr(a)?, as_expr(b)?);
    let bin = |op, x, y| Expr::Bin(op, Shared::new(x), Shared::new(y));
    let shl_add = |n: u32, x, y| bin(BinOp::Add, bin(BinOp::Shl, x, Expr::Leaf(Prov::Const(n))), y);
    Some(match name {
        "s_lshl_b32" => bin(BinOp::Shl, x, y),
        "s_lshr_b32" => bin(BinOp::Shr, x, y),
        "s_and_b32" => bin(BinOp::And, x, y),
        "s_or_b32" => bin(BinOp::Or, x, y),
        "s_xor_b32" => bin(BinOp::Xor, x, y),
        "s_add_u32" | "s_add_i32" => bin(BinOp::Add, x, y),
        "s_mul_i32" => bin(BinOp::Mul, x, y),
        "s_bfe_u32" => Expr::Bfe(Shared::new(x), Shared::new(y)),
        "s_lshl1_add_u32" => shl_add(1, x, y),
        "s_lshl2_add_u32" => shl_add(2, x, y),
        "s_lshl3_add_u32" => shl_add(3, x, y),
        "s_lshl4_add_u32" => shl_add(4, x, y),
        _ => return None,
    })
}


#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResKind {
    /// V# used by buffer instructions (MUBUF/MTBUF/s_buffer_load).
    Buffer,
    /// T# used by image instructions.
    Image,
    /// S# used by sampling instructions.
    Sampler,
    /// 64-bit base address (SGPR pair `saddr`) of GLOBAL instructions.
    Global,
    /// T#s read from a buffer at a run-time offset (a descriptor table):
    /// `dwords` is the table's V#, `Resource::table` the pc of the
    /// s_buffer_load_dwordx8 that reads the T#.
    ImageTable,
    /// A T# only the running program knows (built from records a draw's data picks, partly
    /// overwritten, or lost to the analysis), read and not written: the translation looks its
    /// image up at run time in the heap of image views (`translate::RUNTIME_SET`) by the T#'s own
    /// words (`set_runtime_images`; `dwords` as the analysis found them, for the log only).
    RuntimeImage,
}

/// Images whose T# the analysis cannot resolve become run-time images (`ResKind::RuntimeImage`)
/// instead of an error that drops the program (`DS_RUNTIME_IMAGES`; off: the error, as before).
static RUNTIME_IMAGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns run-time images on or off (`ResKind::RuntimeImage`) for the analyses that follow.
pub fn set_runtime_images(on: bool) {
    RUNTIME_IMAGES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether run-time images are on (`set_runtime_images`, or this thread's `runtime_images_here`).
pub fn runtime_images() -> bool {
    RUNTIME_IMAGES.load(std::sync::atomic::Ordering::Relaxed) || HERE.with(|h| h.get())
}

thread_local! {
    static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run-time images on for this thread's analyses only (tests beside others that run at once).
pub fn runtime_images_here(on: bool) {
    HERE.with(|h| h.set(on));
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Resource {
    pub kind: ResKind,
    /// Provenance of each descriptor dword (4 for V#/S#, 8 for T#, 2 for a
    /// global base address).
    pub dwords: Vec<Prov>,
    /// Buffer is written by the shader / image is a storage image.
    pub written: bool,
    /// Buffer is read by the shader (loads, atomics, scalar buffer loads).
    pub read: bool,
    /// Buffer is read with format conversion (buffer_load_format/tbuffer).
    pub formatted: bool,
    /// Buffer is accessed with atomics.
    pub atomic: bool,
    /// Image tables: pc of the load that reads the T# from the table.
    pub table: Option<u32>,
    /// Global bases: the bytes from the base its loads read when all of them
    /// are at constant offsets (data loads read by the shader, see
    /// `analyze_opts`), None when one is at a dynamic offset or writes.
    pub extent: Option<u32>,
    /// Image tables: where the entries lie in the table and which one a load picks.
    pub layout: TableLayout,
    /// Image tables: the DIM field of the instructions that read it. A table read as 2D and as
    /// cubes is a resource for each: a binding holds images of one dimension. 0 for the others.
    pub dim: u8,
    /// A buffer whose V# is only known when the program runs (one of an array of
    /// V#s, or of structures holding them, picked by a loop): `dwords` are zeros, and the
    /// shader takes the V# from the instruction's SGPRs and goes through the guest page table.
    pub runtime: bool,
    /// A buffer whose V# is known but for its NUM_RECORDS, which earlier GPU work computed (a
    /// sort's count of keys): the runtime binds a range of its own choosing from the base.
    pub open: bool,
    /// A buffer that is only written, whose V# the program picks from a table by a word of a
    /// record (one of a frame's many buffers, named by each of the jobs a dispatch runs): the V#
    /// the first record names is bound, and only stores through that V# are made
    /// (`translate::picked_info_offset`).
    pub picked: bool,
}

/// The entries of an image table: entry `k`'s T# is `start + k * stride` bytes into the table
/// (from the V#'s base, or the pointer of `Plan::table_loads`); a load whose offset the
/// translation kept as `x` picks entry `(x + add) / stride`. T#s are often members of larger
/// structures (a shadow cascade or light probe with its textures, buffers and constants), whose
/// size the multiplication that makes the offset names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableLayout {
    pub start: u32,
    pub stride: u32,
    pub add: i32,
    /// The only entries loads pick, when constant or proven finite.
    pub count: Option<u32>,
    /// 128-bit T#s (MIMG R128): an entry is its first 16 bytes, words 4-7 read as 0 whatever
    /// follows them (records whose next fields are not a T#'s: a decal list's).
    pub r128: bool,
}

impl Default for TableLayout {
    /// T#s one after the other.
    fn default() -> Self {
        TableLayout { start: 0, stride: 32, add: 0, count: None, r128: false }
    }
}

impl TableLayout {
    /// `at`: the load's immediate offset, part of the kept offset `x` unless the table starts
    /// there (`pointer`); `constant`: its whole offset when that is one; `first`: the dword of
    /// the load the T# begins at; `multiple`: a number its offset register is a multiple of.
    fn of(pointer: bool, at: u32, constant: Option<u32>, first: u32, multiple: u32) -> Self {
        let f = 4 * first;
        match constant {
            Some(c) if !pointer => return TableLayout { start: c.wrapping_add(f), stride: 32, add: (c as i32).wrapping_neg(), count: Some(1), r128: false },
            _ => {}
        }
        let at = if pointer { 0 } else { at };
        if multiple > 32 {
            return TableLayout { start: at.wrapping_add(f), stride: multiple, add: (at as i32).wrapping_neg(), count: None, r128: false };
        }
        TableLayout { start: at.wrapping_add(f) % 32, stride: 32, add: f as i32, count: None, r128: false }
    }

    /// The byte of its load that the T# begins at, for a load at a run-time offset.
    pub fn first(&self) -> u32 {
        let start = if self.stride > 32 { self.start } else { 0 };
        start.wrapping_add(self.add as u32)
    }
}

/// A scalar memory load whose dwords are resolved on the CPU at draw time.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScalarLoad {
    pub ptr: Ptr,
    pub offset: u32,
    pub dwords: u32,
}

/// The user words holding the user-data address a merged stage starts with in s[0:1]
/// (SPI_SHADER_USER_DATA_ADDR_LO/HI of its stage): `Prov::User(USER_ADDR)`, `USER_ADDR + 1`,
/// after the 32 user SGPR words. A fused pair's back half loads its own user SGPRs through it
/// (a table pointer and the driver's ring table); the runtime gives the two
/// words there in the user words it resolves loads with.
pub const USER_ADDR: u16 = 32;

#[derive(Default, Clone, Debug)]
pub struct Plan {
    pub resources: Vec<Resource>,
    /// Buffers `address_windows` turned to reads through the guest page table (a V# over a whole
    /// heap): counted where the program is translated (`translate::HEAP_WINDOWS`).
    pub heap_windows: u32,
    /// Instruction pc -> resource indices (descriptor, sampler) it uses.
    pub inst_res: HashMap<u32, (usize, Option<usize>)>,
    pub loads: Vec<ScalarLoad>,
    /// Instruction pc -> index into `loads` for s_load_dword* instructions.
    pub inst_load: HashMap<u32, usize>,
    /// The program is a front half joined with its back half (`pcflow::joined`).
    pub joined: bool,
    /// Problems found (unresolvable descriptors etc.).
    pub errors: Vec<String>,
    /// Images only read that this run left unresolved, each with its line in `errors`
    /// (`heap_images`, once every run was tried).
    pub unresolved_images: Vec<(usize, String)>,
    /// Fallbacks taken that leave the program translatable (reported as translation warnings).
    pub notes: Vec<String>,
    /// Samplers whose provenance was replaced by a Vulkan translation approximation.
    /// Native descriptor admission must not treat those words as proven constants.
    pub approximate_samplers: HashSet<usize>,
    /// Of those, the samplers whose S# the program reads from memory as it runs (run-time images
    /// on): looked up in the run-time heap by their words, the default S# until learned.
    pub runtime_samplers: HashSet<usize>,
    /// Every loop of the program counts up to a bound (`translate::loops_count`).
    pub loops_count: bool,
    /// s_buffer_load pc -> provenance of the V# it reads through.
    pub table_loads: HashMap<u32, Vec<Prov>>,
    /// Per such load: its immediate offset, its whole offset when constant, and a number its
    /// offset register is known to be a multiple of (`TableLayout::of`).
    pub table_offsets: HashMap<u32, (u32, Option<u32>, u32)>,
    /// Proven inclusive byte-offset bounds of scalar table loads.
    pub table_ranges: HashMap<u32, (u32, u32, u32)>,
    /// Proven finite scalar load offsets, used as an exact checked storage-table list.
    pub finite_tables: HashMap<u32, Vec<u32>>,
    /// Complete CPU-resolvable descriptors selected in subsets of initialized lanes.
    /// Offsets into the V# of table_loads; the sampler matches all eight words.
    pub table_choices: HashMap<u32, Vec<u32>>,
    /// By image instruction: the table load its T# came from, where the table is listed under
    /// another load of the same list of textures (`Resource::table`). Each has its own index.
    pub inst_tables: HashMap<u32, u32>,
    /// By image instruction: the loads its T# may come from, by the path taken. They all note
    /// their index for it, and its own address stands for them in `inst_tables`.
    pub joined_loads: HashMap<u32, Vec<u32>>,
    /// Of those s_buffer_loads, the ones at a known value plus a multiple of a number
    /// (`State::sums`).
    pub table_sums: HashMap<u32, Sum>,
    /// s_buffer_load pc -> where its words lie in memory, when its V# and offset are known as the
    /// draw is prepared (`State::buffer_words`): engines keep their S#s in such a buffer.
    pub buffer_words: HashMap<u32, Vec<Prov>>,
    /// s_buffer_load pc of an image table -> the load, when its offset follows from a word of one
    /// of a buffer's records (`Prov::Record`): the entries are those the records name, found by
    /// their offsets (`translate::pick_info_offset`), instead of the table's first ones.
    pub table_picks: HashMap<u32, BufLoad>,
    /// s_buffer_load pc of an image table -> the part of its offset that is known as the draw is
    /// prepared (`tablebase`): what the entries learned of it are kept from.
    pub table_bases: HashMap<u32, Prov>,
    /// s_buffer_load pc of an image table that is written -> the SGPR its offset is a multiple of,
    /// one the dispatch starts the wave with (a workgroup number, for the runtime to tell:
    /// [`group_tables`]): entry k is workgroup k's.
    pub group_tables: HashMap<u32, u16>,
    /// What the offsets in the program's SGPR data are made of (`translate::DataLayout`), counted
    /// when first asked for: the plan is not to change after that.
    pub layout: std::sync::OnceLock<crate::translate::DataLayout>,
    /// Per resource: its descriptor dwords are consecutive words behind one
    /// pointer (read as one block).
    pub blocks: Vec<bool>,
    /// Per resource: the program can end without running any instruction that uses it
    /// (all of them are behind branches). Its descriptor then may not exist: a vertex
    /// program with two ways to fetch its vertices holds a null pointer for the way a
    /// draw does not take, and the hardware never reads it.
    pub conditional: Vec<bool>,
    /// Per resource: the bytes from a written buffer's base that its stores reach, first and end in
    /// whole dwords, when all of them are at constant offsets (`store_spans`): a counter or a
    /// result put into a record whose other words the program leaves alone. None: anywhere in the
    /// buffer. (For V#s that neither swizzle nor add the thread id.)
    pub store_spans: Vec<Option<(u32, u32)>>,
    /// Per resource that `open_lengths` left open: the NUM_RECORDS its V#s had before, all of them
    /// (the longest counts). Their words say how far the program writes, for who can read them
    /// without waiting. Empty: not known. No entries at all in a plan without such resources.
    pub lengths: Vec<Vec<Prov>>,
    /// Per entry of `loads`: data only (no dword it reads is a descriptor
    /// dword or a pointer; see `data_only_loads`). Such words may reach the
    /// shader by another route than the CPU reading them (the runtime copies
    /// them on the GPU when GPU work is still writing them).
    pub load_data: Vec<bool>,
    /// Per entry of `loads`: data only but for buffers' NUM_RECORDS (`open_lengths`), so that the
    /// program can do without the CPU reading it.
    pub load_lengths: Vec<bool>,
    /// Per entry of `loads`, then per entry of `resources` (the pointer of
    /// its first dword when that is loaded from memory): the number of its
    /// pointer chain among the plan's structurally distinct `Ptr::Mem`
    /// chains (u32::MAX: none), so that a preparation resolves each distinct
    /// chain once; `chain_count` of them. Empty for a plan not numbered.
    pub chain_ids: Vec<u32>,
    pub chain_count: u32,
    /// `s_swappc_b64` calls: pc and the provenance of the target address's low and high
    /// dwords (resolved at draw time to link the callee: `crate::pcflow::link`).
    pub calls: Vec<(u32, Prov, Prov)>,
    /// Made by the last of the analysis's runs (`analyze_opts`): pointers may be `Ptr::Words`, and
    /// user data past the program's own may stand for `flats`.
    pub words: bool,
    /// An s_buffer_load read through a V# the program puts together from computed words, which
    /// only a run with `words` reads (`buffer_base`): what makes that run worth it for a table.
    pub made_vsharp: bool,
    /// An s_load at a record's offset that a comparison bounds (`State::bound_by`): the SGPR that
    /// still holds the bound there, the offset's scale and whether the bound itself is allowed
    /// (`<=`). The translation reads 0 for an offset past it (`translate::mem::smem`).
    pub load_bounds: HashMap<u32, (u16, u32, bool)>,
    /// Parts of the vertex program's outputs that are the same all over a draw (`crate::flat`), as
    /// further user data: `Prov::User(user_sgprs + i)` is `flats[i]`. Whoever resolves the plan
    /// gets their values from the vertex program and its user data, or leaves them out.
    pub flats: Vec<crate::flat::FlatField>,
}

impl Plan {
    /// Numbers the pointer chains of the loads and resources (`chain_ids`).
    fn number_chains(&mut self) {
        let mut ids: HashMap<Ptr, u32> = HashMap::default();
        let mut id_of = |p: &Ptr| -> u32 {
            match p {
                Ptr::Mem(..) => {
                    let n = ids.len() as u32;
                    *ids.entry(p.clone()).or_insert(n)
                }
                _ => u32::MAX,
            }
        };
        let mut v = Vec::with_capacity(self.loads.len() + self.resources.len());
        for l in &self.loads {
            v.push(id_of(&l.ptr));
        }
        for r in &self.resources {
            v.push(match r.dwords.first() {
                Some(Prov::Mem(p, _)) => id_of(p),
                _ => u32::MAX,
            });
        }
        self.chain_count = ids.len() as u32;
        self.chain_ids = v;
    }

    fn resource(&mut self, mut r: Resource) -> usize {
        // (A V# or address that varies by lane: known when the program runs. For a buffer it only
        // writes, the V# of one record stands for all of them.)
        if matches!(r.kind, ResKind::Buffer | ResKind::Global) && r.dwords.iter().any(of_record) {
            r.picked = r.kind == ResKind::Buffer && r.written && !r.read && !r.dwords.iter().any(|p| matches!(p, Prov::Unknown | Prov::Table(..)));
            if !r.picked {
                r.dwords.fill(Prov::Unknown);
            }
        }
        if let Some(i) = self.resources.iter().position(|x| x.kind == r.kind && x.dwords == r.dwords && x.table == r.table && x.layout == r.layout && x.dim == r.dim) {
            let x = &mut self.resources[i];
            x.written |= r.written;
            x.read |= r.read;
            x.formatted |= r.formatted;
            x.atomic |= r.atomic;
            x.extent = match (x.extent, r.extent) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            return i;
        }
        self.resources.push(r);
        self.resources.len() - 1
    }
}

#[derive(Clone, PartialEq)]
struct State {
    s: Vec<Prov>,
    image_choices: choices::Track,
    /// SGPR values spilled into VGPR lanes (v_writelane with constant lanes).
    lanes: Vec<((u16, u32), Prov)>,
    /// SCC as the comparison of an expression with a constant (`s_cmp_*`), for
    /// `s_cselect_b32`; None when unknown.
    scc: Option<(CmpOp, Expr, u32)>,
    /// SCC as the comparison of two values known when the draw is prepared, neither a constant
    /// (an index against a count read from memory); kept and lost as `scc`.
    scc_e: Option<(CmpOp, Expr, Expr, u32)>,
    /// Comparisons that hold on every path here: those of the conditional branches passed, taken
    /// or not (`edge_facts`), as long as all paths agree. A value is an `Expr`, not a register:
    /// a register written again holds another value, which no fact names. With each, the pc of
    /// its comparison: the tag (`tags`) of the registers that hold the very value compared.
    facts: Vec<(CmpOp, Expr, Expr, u32)>,
    /// SGPRs holding the value a comparison (by its pc) read, or that value scaled by a constant
    /// (`s_mov`, `s_mul`, `s_lshl`), until written again. Two records' words can be the same
    /// expression (any record's word is `Prov::Record`): a fact bounds a load only through the
    /// register that holds what was compared, never an equal expression made anew.
    tags: Vec<(u16, u32)>,
    /// SCC as the carry out of an `s_add_u32` of these words, for the `s_addc_u32` taking it
    /// into a 64-bit sum's high half; None when SCC holds anything else.
    carry: Option<(Expr, Expr)>,
    /// Lane masks (compare results) are SGPR pairs: false only for a program that
    /// writes EXEC with 32-bit operations alone (wave32, see `wave32_by_code`).
    mask_pairs: bool,
    /// Numbers (above 1) that SGPRs not otherwise known are multiples of: an index times the
    /// size of what it indexes.
    mult: Vec<(u16, u32)>,
    /// Nonwrapping unsigned bounds; conflicting incoming ranges are forgotten.
    ranges: Vec<(u16, (u32, u32, u32))>,
    /// SGPRs not otherwise known that hold a known value plus a multiple of a number: a list's
    /// start in a pool plus an index times its entries' size.
    sums: Vec<(u16, Sum)>,
    /// By first SGPR and number: the s_buffer_load of as many dwords that last filled them, or
    /// after a join those of its paths, in rising order (`holds_tsharps`).
    loaded: Vec<(u16, u16, Vec<u32>)>,
    /// The thorough run (`analyze_opts`): values that differ where the two sides of a branch
    /// join become a select (`Joins`), masked pointers are followed, and values the lanes share
    /// through VGPRs.
    thorough: bool,
    /// What s_buffer_load reads is followed as a draw-time value where its V# and offset are
    /// known (`analyze_opts`): an index in a material's constants that picks the T# from the
    /// array of all of a title's textures.
    follow: bool,
    /// VGPRs holding a word of the buffer record each lane reads (`Prov::Record`), with the
    /// masks whose lanes all do (`Lanes`): `held` while EXEC lies in one of them.
    records: Vec<(u16, Prov, Vec<u32>)>,
    /// VGPRs holding one known value in every lane the program started with.
    same: Vec<(u16, Prov)>,
    /// VGPRs holding a known value plus something else: the first of a dispatch's jobs, plus which
    /// of them a lane works on. (The masks: as in `records`.)
    starts: Vec<(u16, Prov, Vec<u32>)>,
    /// VGPRs that the program puts inline constants in (the same for all states), and those of
    /// them written so far.
    defaulted: std::sync::Arc<Vec<u16>>,
    written: Vec<u16>,
    /// What those hold: one constant or, over it, one noted word, `tested_default`.
    defaults: Vec<Defaulted>,
    /// T#s half copied to other SGPRs, as `loaded`, with a bit per dword that is there.
    copies: Vec<(u16, u16, Vec<u32>, u16)>,
    /// EXEC, and the SGPR pairs known to hold a part of it or a saved copy, for a run that follows.
    exec: Lanes,
    masks: Vec<(u16, Lanes)>,
    /// EXEC is as the program started (or all ones): a VGPR write reaches all those lanes.
    full: bool,
    /// SGPR pairs holding EXEC saved while `full`.
    saved: Vec<u16>,
    /// For the run that follows pointers made of computed words (`Plan::words`).
    words: Option<std::sync::Arc<WordsRun>>,
}

/// What that run knows of the program from the start.
#[derive(PartialEq)]
struct WordsRun {
    /// The v_readfirstlane_b32s of a pixel input's value at the first vertex, by pc
    /// (`crate::flat::flat_reads`). What they give is a `Prov::Table` of their own pc, a value only
    /// the running program knows, until the program takes a field out of it (`flat_field`).
    reads: HashMap<u32, (u8, u8)>,
    user_sgprs: u16,
}

/// The user data that stands for the bits of a pixel input which `s_lshr_b32` or `s_bfe_u32` by a
/// constant takes out of it (`Plan::flats`).
fn flat_field(run: &WordsRun, plan: &mut Plan, name: &str, a: &Prov, b: &Prov) -> Option<Prov> {
    let (Prov::Table(pc, 0), Prov::Const(k)) = (a, b) else { return None };
    let &(attr, chan) = run.reads.get(pc)?;
    let shift = (k & 31) as u8;
    let width = match name {
        "s_lshr_b32" => 32 - shift,
        "s_bfe_u32" => (k >> 16 & 0x7F).min(32 - shift as u32) as u8,
        _ => return None,
    };
    let f = crate::flat::FlatField { attr, chan, shift, width };
    let i = plan.flats.iter().position(|x| *x == f).unwrap_or_else(|| {
        plan.flats.push(f);
        plan.flats.len() - 1
    });
    let at = run.user_sgprs + i as u16;
    // (As much user data as a stage has.)
    (width > 0 && at < 32).then_some(Prov::User(at))
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A lane mask by the masks it lies within, each named by the instruction that made it (as it last
/// ran), 0 the lanes the program started with or more. What a VGPR was given in some lanes it holds
/// in the first active one as long as EXEC lies within the mask of then: in a loop over the values
/// of the lanes that puts a saved EXEC back, but not after the end of an `if` in which it was set.
#[derive(Clone, PartialEq, Debug)]
struct Lanes {
    within: Vec<u32>,
    /// The one of them that is the mask itself.
    is: Option<u32>,
}

impl Lanes {
    const ALL: u32 = 0;
    /// In a name: the lanes of all quads that the mask of the rest of the name has one of.
    const QUADS: u32 = 1 << 31;
    fn all() -> Lanes {
        Lanes { within: vec![Lanes::ALL], is: Some(Lanes::ALL) }
    }
    fn unknown() -> Lanes {
        Lanes { within: vec![Lanes::ALL], is: None }
    }
    /// Whether every lane of it is in `o`.
    fn inside(&self, o: &Lanes) -> bool {
        o.is.is_some_and(|m| self.within.contains(&m))
    }
    /// The mask `name` made of the lanes in both.
    fn both(&self, o: &Lanes, name: u32) -> Lanes {
        let mut within = self.within.clone();
        within.extend(o.within.iter().filter(|m| !self.within.contains(m)));
        within.push(name);
        Lanes { within, is: Some(name) }
    }
    /// Either of two; whether it changed.
    fn merge(&mut self, o: &Lanes) -> bool {
        let n = self.within.len();
        self.within.retain(|m| o.within.contains(m));
        let other = self.is.is_some() && self.is != o.is;
        if other {
            self.is = None;
        }
        other || self.within.len() != n
    }
    /// The mask `name` made of the lanes in either.
    fn either(&self, o: &Lanes, name: u32) -> Lanes {
        let mut within: Vec<u32> = self.within.iter().copied().filter(|m| o.within.contains(m)).collect();
        within.push(name);
        Lanes { within, is: Some(name) }
    }
    /// The lanes of its quads (s_wqm): the same mask whenever it is made of the same one.
    fn quads(&self) -> Lanes {
        let mut within = vec![Lanes::ALL];
        within.extend(self.within.iter().map(|m| m | Lanes::QUADS));
        within.dedup();
        Lanes { within, is: self.is.map(|m| m | Lanes::QUADS) }
    }
    /// The name `m` goes to a new mask: this one is no longer known to lie in it.
    fn forget(&mut self, m: u32) {
        self.within.retain(|&x| x & !Lanes::QUADS != m);
        self.is = self.is.filter(|&x| x & !Lanes::QUADS != m);
    }
}

/// The name of the mask an instruction makes.
fn mask_name(ins: &Inst) -> u32 {
    ins.pc + 1
}

/// What an instruction makes of lane masks (`State::masks`): EXEC after it, if it writes it, and
/// the mask it puts in an SGPR pair.
fn step_masks(st: &State, ins: &Inst) -> (Option<Lanes>, Option<(u16, Lanes)>) {
    let full = ins.base_name().unwrap_or("");
    let exec = crate::OP_EXEC_LO;
    if full.starts_with("v_cmpx") {
        return (Some(st.exec.both(&st.exec, mask_name(ins))), None);
    }
    if full.starts_with("v_cmp_") {
        // (Lanes that are off get 0.)
        let d = if ins.enc == Enc::Vopc { ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO) } else { ins.vdst() };
        return (None, Some((d, st.exec.both(&st.exec, mask_name(ins)))));
    }
    let scalar = matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk);
    let Some(name) = full.strip_suffix("_b64").or(full.strip_suffix("_b32")).filter(|_| scalar) else {
        // (Others that write EXEC: nothing known.)
        return ((scalar && (exec..exec + 2).contains(&ins.sdst())).then(Lanes::unknown), None);
    };
    let of = |op: u16| match op {
        126 => Some(st.exec.clone()),
        193 => Some(Lanes::all()),
        _ => st.masks.iter().find(|m| m.0 == op).map(|m| m.1.clone()),
    };
    let new = mask_name(ins);
    // The lanes of both, where one at least is known.
    let both = |a: Option<Lanes>, b: Option<Lanes>| match (a, b) {
        (Some(a), Some(b)) => Some(a.both(&b, new)),
        (Some(a), None) | (None, Some(a)) => Some(a.both(&a, new)),
        _ => None,
    };
    let a = || of(ins.ssrc0());
    let some = |l: Option<Lanes>| Some(l.unwrap_or_else(Lanes::unknown));
    if let Some(op) = name.strip_suffix("_saveexec").or(name.strip_suffix("_wrexec")) {
        let after = match op {
            "s_and" => both(Some(st.exec.clone()), a()),
            "s_andn1" => both(Some(st.exec.clone()), None),
            "s_andn2" => both(a(), None),
            _ => None,
        };
        let kept = if name.ends_with("_wrexec") { after.clone() } else { Some(st.exec.clone()) };
        return (some(after), kept.map(|l| (ins.sdst(), l)));
    }
    let made = match name {
        "s_mov" => a(),
        "s_wqm" => a().map(|l| l.quads()),
        "s_and" => both(a(), of(ins.ssrc1())),
        "s_andn2" => both(a(), None),
        // (The other side of an `if`, and its end.)
        "s_or" | "s_xor" => match (a(), of(ins.ssrc1())) {
            (Some(a), Some(b)) => match (a.inside(&b), b.inside(&a)) {
                (true, _) if name == "s_or" => Some(b),
                (_, true) if name == "s_or" => Some(a),
                (true, _) => Some(b.both(&b, new)),
                (_, true) => Some(a.both(&a, new)),
                _ => Some(a.either(&b, new)),
            },
            _ => None,
        },
        _ => None,
    };
    if (exec..exec + 2).contains(&ins.sdst()) {
        // (Half of a pair: nothing known.)
        return (some(made.filter(|_| ins.sdst() == exec && (full.ends_with("_b64") || !st.mask_pairs))), None);
    }
    (None, made.filter(|_| full.ends_with("_b64") || !st.mask_pairs).map(|l| (ins.sdst(), l)))
}

/// What two paths both hold (`State::records`), in the masks that both name.
fn merge_lanes(a: &mut Vec<(u16, Prov, Vec<u32>)>, b: &[(u16, Prov, Vec<u32>)]) -> bool {
    let mut changed = false;
    a.retain_mut(|x| {
        let Some(o) = b.iter().find(|o| o.0 == x.0 && o.1 == x.1) else {
            changed = true;
            return false;
        };
        let n = x.2.len();
        x.2.retain(|m| o.2.contains(m));
        changed |= x.2.len() != n;
        !x.2.is_empty()
    });
    changed
}

/// What VGPR `v` holds in all lanes of EXEC, of `State::records` or `starts`.
fn held<'a>(list: &'a [(u16, Prov, Vec<u32>)], v: u16, exec: &Lanes) -> Option<&'a Prov> {
    list.iter().find(|x| x.0 == v && x.2.iter().any(|m| exec.within.contains(m))).map(|x| &x.1)
}

/// A VGPR that in the lanes of the mask `lanes` holds an inline constant (as an operand), or the
/// word since noted for it in `State::records` or `starts`.
#[derive(Clone, PartialEq, Debug)]
struct Defaulted {
    vgpr: u16,
    /// (`UNWRITTEN`: none, the other lanes were never written.)
    constant: u16,
    lanes: u32,
    word: bool,
}

const UNWRITTEN: u16 = u16::MAX;

/// The constant an instruction puts in its VGPR.
fn constant_move(ins: &Inst) -> Option<u16> {
    let plain = ins.enc == Enc::Vop1 && ins.ext == crate::Ext::None && ins.base_name() == Some("v_mov_b32");
    plain.then(|| ins.src(0)).filter(|k| (128..=208).contains(k))
}

/// Keeps `State::defaults` after `step_records`. `old`: what was noted for the VGPRs the
/// instruction writes.
fn step_defaults(st: &mut State, ins: &Inst, writes: &std::ops::Range<u16>, old: &[(u16, Prov)]) {
    let wrote: Vec<u16> = st.defaulted.iter().copied().filter(|v| writes.contains(v)).collect();
    for v in wrote {
        let first = !st.written.contains(&v);
        if first {
            st.written.push(v);
            st.written.sort_unstable();
        }
        let at = st.defaults.iter().position(|d| d.vgpr == v);
        if let Some(k) = constant_move(ins) {
            // (Again in fewer lanes: still that or the word.)
            let same = |d: &Defaulted| (d.constant == k || d.constant == UNWRITTEN) && st.exec.within.contains(&d.lanes);
            if let Some(i) = at.filter(|&i| same(&st.defaults[i])) {
                st.defaults[i].constant = k;
                st.defaults[i].word &= st.exec.is != Some(st.defaults[i].lanes);
            } else {
                let lanes = st.lanes(ins);
                st.defaults.retain(|d| d.vgpr != v);
                st.defaults.push(Defaulted { vgpr: v, constant: k, lanes, word: false });
                st.defaults.sort_unstable_by_key(|d| d.vgpr);
            }
            continue;
        }
        let now = st.records.iter().chain(&st.starts).find(|x| x.0 == v).map(|x| &x.1);
        let Some(i) = at else {
            if first && now.is_some() {
                st.defaults.push(Defaulted { vgpr: v, constant: UNWRITTEN, lanes: Lanes::ALL, word: true });
                st.defaults.sort_unstable_by_key(|d| d.vgpr);
            }
            continue;
        };
        match now {
            Some(p) if !st.defaults[i].word || old.iter().any(|o| o.0 == v && o.1 == *p) => st.defaults[i].word = true,
            _ => {
                st.defaults.remove(i);
            }
        }
    }
}

/// The VGPR that a compare finds different from the constant it holds in the lanes without the
/// word noted for it: those that pass are lanes with the word. (GTA VI's vertex programs look for
/// their instance so: the index -1, then the one found in its lanes, then only the lanes whose
/// index is not -1.)
fn tested_default(st: &State, ins: &Inst) -> Option<u16> {
    let name = ins.base_name().unwrap_or("");
    let cmp = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_"))?;
    if !matches!(cmp, "lg_u32" | "ne_u32" | "lg_i32" | "ne_i32") || ins.ext != crate::Ext::None {
        return None;
    }
    let (a, b) = (ins.src(0), ins.src(1));
    let (k, v) = if a < crate::OP_VGPR0 { (a, b) } else { (b, a) };
    let v = v.checked_sub(crate::OP_VGPR0)?;
    st.defaults.iter().any(|d| d.vgpr == v && (d.constant == k || d.constant == UNWRITTEN) && st.exec.within.contains(&d.lanes)).then_some(v)
}

impl State {
    /// A number register or inline constant `r` is a multiple of (0: the value is 0).
    fn multiple(&self, p: &Prov, r: u16) -> u32 {
        match p {
            Prov::Const(c) => *c,
            _ => self.mult.iter().find(|m| m.0 == r).map_or(1, |m| m.1),
        }
    }
    /// Merges another path's state into this one; returns whether it changed.
    fn merge(&mut self, o: &State) -> bool {
        let n = self.ranges.len();
        self.ranges.retain(|r| o.ranges.contains(r));
        let mut changed = n != self.ranges.len();
        changed |= self.image_choices.merge(&o.image_choices);
        let mut mult = Vec::new();
        if !self.mult.is_empty() || !o.mult.is_empty() {
            for r in 0..self.s.len() as u16 {
                let (a, b) = (&self.s[r as usize], &o.s[r as usize]);
                let m = gcd(self.multiple(a, r), o.multiple(b, r));
                if m > 1 && !matches!((a, b), (Prov::Const(x), Prov::Const(y)) if x == y) {
                    mult.push((r, m));
                }
            }
        }
        if mult != self.mult {
            self.mult = mult;
            changed = true;
        }
        for (a, b) in self.s.iter_mut().zip(o.s.iter()) {
            if a != b && *a != Prov::Unknown {
                *a = Prov::Unknown;
                changed = true;
            }
        }
        let before = self.lanes.len();
        self.lanes.retain(|(k, v)| o.lanes.iter().any(|(k2, v2)| k2 == k && v2 == v));
        if self.scc.is_some() && self.scc != o.scc {
            self.scc = None;
            changed = true;
        }
        if self.scc_e.is_some() && self.scc_e != o.scc_e {
            self.scc_e = None;
            changed = true;
        }
        let facts = self.facts.len();
        self.facts.retain(|x| o.facts.contains(x));
        changed |= self.facts.len() != facts;
        let tags = self.tags.len();
        self.tags.retain(|x| o.tags.contains(x));
        changed |= self.tags.len() != tags;
        let sums = self.sums.len();
        self.sums.retain(|v| o.sums.contains(v));
        changed |= self.sums.len() != sums;
        let loaded = self.loaded.len();
        self.loaded.retain_mut(|v| match o.loaded.iter().find(|x| (x.0, x.1) == (v.0, v.1)) {
            Some(x) => {
                let n = v.2.len();
                v.2.extend(x.2.iter().filter(|pc| !v.2.contains(pc)).copied().collect::<Vec<_>>());
                v.2.sort_unstable();
                changed |= v.2.len() != n;
                true
            }
            None => false,
        });
        changed |= self.loaded.len() != loaded;
        let same = self.same.len();
        self.same.retain(|v| o.same.contains(v));
        changed |= self.same.len() != same;
        changed |= self.exec.merge(&o.exec);
        let masks = self.masks.len();
        self.masks.retain_mut(|m| match o.masks.iter().find(|x| x.0 == m.0) {
            Some(x) => {
                changed |= m.1.merge(&x.1);
                true
            }
            None => false,
        });
        changed |= self.masks.len() != masks;
        // (A VGPR that one path has not written holds nothing there.)
        let defaults = self.defaults.clone();
        self.defaults.retain_mut(|d| match o.defaults.iter().find(|x| x.vgpr == d.vgpr) {
            Some(x) => {
                let word = d.word | x.word;
                if d.constant == UNWRITTEN {
                    *d = x.clone();
                }
                d.word = word;
                x.constant == UNWRITTEN || d.constant == x.constant && d.lanes == x.lanes
            }
            None => !o.written.contains(&d.vgpr),
        });
        self.defaults.extend(o.defaults.iter().filter(|d| !self.written.contains(&d.vgpr)).cloned());
        self.defaults.sort_unstable_by_key(|d| d.vgpr);
        changed |= self.defaults != defaults;
        let written = self.written.len();
        self.written.extend(o.written.iter().filter(|v| !self.written.contains(v)).copied().collect::<Vec<_>>());
        self.written.sort_unstable();
        changed |= self.written.len() != written;
        let copies = self.copies.len();
        self.copies.retain(|c| o.copies.contains(c));
        changed |= self.copies.len() != copies;
        changed |= merge_lanes(&mut self.records, &o.records);
        changed |= merge_lanes(&mut self.starts, &o.starts);
        let saved = self.saved.len();
        self.saved.retain(|r| o.saved.contains(r));
        changed |= self.saved.len() != saved;
        if self.full && !o.full {
            self.full = false;
            changed = true;
        }
        if self.carry.is_some() && self.carry != o.carry {
            self.carry = None;
            changed = true;
        }
        changed || self.lanes.len() != before
    }
    /// The state where two sides of a branch join, taken when `cond` holds (`t`) or not (`f`):
    /// their merge, with a select for each SGPR whose two values are both known.
    fn join(cond: &(CmpOp, Expr, u32), t: &State, f: &State) -> State {
        let mut j = t.clone();
        j.merge(f);
        for ((a, b), x) in t.s.iter().zip(&f.s).zip(j.s.iter_mut()) {
            if a != b {
                if let (Some(a), Some(b)) = (as_expr(a), as_expr(b)) {
                    *x = expr_within(Expr::Select(cond.0, Shared::new(cond.1.clone()), cond.2, Shared::new(a), Shared::new(b)), true);
                }
            }
        }
        j
    }
    /// What bounds the record's word that offset `e` is made from, here (`facts`): a comparison
    /// `x < n` or `x <= n` (as `(op, x, n)`) with `n` known when the draw is prepared and no
    /// record's, and `e` that same value `x` scaled (`scaled`). None: nothing does.
    fn bound_by(&self, e: &Expr, tag: Option<u32>) -> Option<(CmpOp, Expr, Expr)> {
        let tag = tag?;
        self.facts.iter().filter(|f| f.3 == tag).find_map(|(c, a, b, _)| {
            let (c, x, n) = match c {
                CmpOp::Lt | CmpOp::Le => (*c, a, b),
                CmpOp::Gt | CmpOp::Ge => (c.mirror(), b, a),
                _ => return None,
            };
            (x.record().is_some() && n.record().is_none() && scaled(e, x)).then(|| (c, x.clone(), n.clone()))
        })
    }
    /// `join` for a comparison of two values neither of which is a constant (`scc_e`).
    fn join_e(cond: &(CmpOp, Expr, Expr, u32), t: &State, f: &State) -> State {
        let mut j = t.clone();
        j.merge(f);
        for ((a, b), x) in t.s.iter().zip(&f.s).zip(j.s.iter_mut()) {
            if a != b {
                if let (Some(a), Some(b)) = (as_expr(a), as_expr(b)) {
                    *x = expr_within(Expr::When(cond.0, Shared::new(cond.1.clone()), Shared::new(cond.2.clone()), Shared::new(a), Some(Shared::new(b))), true);
                }
            }
        }
        j
    }
    /// Gives the name of a mask made before to the one `name`d now.
    fn rename(&mut self, name: u32) {
        self.image_choices.forget(name);
        self.exec.forget(name);
        self.masks.iter_mut().for_each(|m| m.1.forget(name));
        self.defaults.retain(|d| d.lanes & !Lanes::QUADS != name);
        for x in [&mut self.records, &mut self.starts] {
            x.retain_mut(|x| {
                x.2.retain(|m| m & !Lanes::QUADS != name);
                !x.2.is_empty()
            });
        }
    }
    /// The name of EXEC as it is.
    fn lanes(&mut self, ins: &Inst) -> u32 {
        if let Some(m) = self.exec.is {
            return m;
        }
        // (Not the name of a mask the instruction makes.)
        let name = mask_name(ins) + 1;
        self.rename(name);
        self.exec.within.push(name);
        self.exec.is = Some(name);
        name
    }
    fn get(&self, r: u16) -> Prov {
        match r {
            0..=127 => self.s[r as usize].clone(),
            128 => Prov::Const(0),
            129..=192 => Prov::Const((r - 128) as u32),
            193..=208 => Prov::Const((-((r - 192) as i32)) as u32),
            _ => Prov::Unknown,
        }
    }
    fn set(&mut self, r: u16, p: Prov) {
        if (r as usize) < self.s.len() && r != crate::OP_NULL {
            self.image_choices.modeled(r);
            self.s[r as usize] = p;
            self.ranges.retain(|x| x.0 != r);
            if !self.saved.is_empty() {
                self.saved.retain(|&x| x != r && x + 1 != r);
            }
            if !self.masks.is_empty() {
                let pairs = self.mask_pairs;
                self.masks.retain(|x| x.0 != r && (!pairs || x.0 + 1 != r));
            }
            if !self.mult.is_empty() {
                self.mult.retain(|m| m.0 != r);
            }
            if !self.tags.is_empty() {
                self.tags.retain(|t| t.0 != r);
            }
            if !self.sums.is_empty() {
                self.sums.retain(|m| m.0 != r);
            }
            if !self.loaded.is_empty() {
                self.loaded.retain(|l| !(l.0..l.0 + l.1).contains(&r));
            }
            if !self.copies.is_empty() {
                self.copies.iter_mut().filter(|c| (c.0..c.0 + c.1).contains(&r)).for_each(|c| c.3 &= !(1 << (r - c.0)));
                self.copies.retain(|c| c.3 != 0);
            }
        }
    }
    /// Whether `hi` is the high word of the pointer whose (biased) low word SGPR `r` holds.
    fn ptr_hi_matches(&self, r: u16, hi: &Prov) -> bool {
        match (self.get(r), hi) {
            (Prov::PtrLo(Ptr::User(a), _), Prov::User(b)) => *b == a + 1,
            (Prov::PtrLo(Ptr::Mem(p, o), _), Prov::Mem(q, o2)) => *p == *q && *o2 == o + 4,
            (Prov::PtrLo(p, _), Prov::PtrHi(q, _)) => p == *q,
            (Prov::PtrLo(Ptr::Pc(_), _), _) => true,
            _ => false,
        }
    }
    /// A pointer from halves the program moved next to each other, the low one perhaps without
    /// the flags in its low bits (`s_and_b32 lo, -2, lo`), the high one perhaps masked to an
    /// address's 16 bits (`s_pack_ll_b32_b16 hi, hi, 0`).
    fn moved_ptr(&self, lo: &Prov, hi: &Prov) -> Option<Ptr> {
        let masked = |p: &Prov| match p {
            Prov::User(a) => Some((*a, u32::MAX)),
            Prov::Expr(e) => match &**e {
                Expr::Bin(BinOp::And, x, m) => match (&**x, &**m) {
                    (Expr::Leaf(Prov::User(a)), Expr::Leaf(Prov::Const(m))) | (Expr::Leaf(Prov::Const(m)), Expr::Leaf(Prov::User(a))) => Some((*a, *m)),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        let ((a, low), (b, high)) = (masked(lo)?, masked(hi)?);
        if !low > 0xFF || !matches!(high, 0xFFFF | u32::MAX) {
            return None;
        }
        Some(if b == a + 1 && low == u32::MAX && high == u32::MAX { Ptr::User(a) } else { Ptr::Pair(a, b, !low) })
    }
    /// Interprets SGPR pair `r` as a pointer.
    fn ptr(&self, r: u16) -> Option<(Ptr, u32)> {
        match (self.get(r), self.get(r + 1)) {
            (Prov::User(a), Prov::User(b)) if b == a + 1 => Some((Ptr::User(a), 0)),
            (Prov::Mem(p, o), Prov::Mem(q, o2)) if p == q && o2 == o + 4 => Some((Ptr::Mem(Shared::new(p), o), 0)),
            (Prov::PtrLo(p, b), Prov::PtrHi(q, b2)) if p == q && b == b2 => Some((p, b)),
            (lo, hi) if self.thorough => {
                let made = || {
                    let known = |p: &Prov| as_expr(p).is_some() && !of_record(p);
                    (self.words.is_some() && known(&lo) && known(&hi)).then(|| Ptr::Words(Shared::new([lo.clone(), hi.clone()])))
                };
                self.moved_ptr(&lo, &hi).or_else(made).map(|p| (p, 0))
            }
            _ => None,
        }
    }
}

/// The address of a V# whose words come from user data or memory, its size known there too.
/// `words`: also of one put together from computed words (`Plan::words`).
fn buffer_base(v: &[Prov], words: bool) -> Option<Ptr> {
    if as_expr(&v[2]).is_none() || v.iter().any(of_record) {
        return None;
    }
    match (&v[0], &v[1]) {
        (Prov::User(a), Prov::User(b)) => Some(Ptr::Pair(*a, *b, 0)),
        (Prov::Mem(p, o), Prov::Mem(q, o2)) if p == q && *o2 == o + 4 => Some(Ptr::Base(Shared::new(p.clone()), *o)),
        // (The stride and other fields above the address cleared.)
        (lo, hi) if words && as_expr(lo).is_some() => {
            let hi = sop2_expr("s_and_b32", hi, &Prov::Const(0xFFFF)).map(|e| expr_within(e, true))?;
            (hi != Prov::Unknown).then(|| Ptr::Words(Shared::new([lo.clone(), hi])))
        }
        _ => None,
    }
}

/// The `n` dwords an s_buffer_load reads at constant offset `off`, or at its immediate offset
/// `imm` plus `reg` (an expression), through the V# `v`; None when the V#'s address is not read
/// from user data or memory.
fn buffer_words(v: &[Prov], off: Option<u32>, imm: u32, reg: Option<Expr>, n: u32, words: bool) -> Option<Vec<Prov>> {
    let base = buffer_base(v, words)?;
    match (off, reg) {
        (Some(o), _) => Some((0..n).map(|k| Prov::Mem(base.clone(), o.wrapping_add(4 * k))).collect()),
        (None, Some(reg)) => {
            let load = |k| BufLoad { base: base.clone(), word1: v[1].clone(), records: v[2].clone(), at: imm.wrapping_add(4 * k), reg: reg.clone() };
            Some((0..n).map(|k| expr_within(Expr::Buf(Shared::new(load(k))), true)).collect())
        }
        _ => None,
    }
}

/// What holds on the edge from a block ending in `last` to the block at `to`: the comparison
/// in SCC (`State::scc_e`) where `last` branches on it, as it is or negated by the way taken.
/// None where the branch's two ways lead to the same block, or SCC is no such comparison.
fn edge_fact(last: &Inst, to: u32, st: &State) -> Option<(CmpOp, Expr, Expr, u32)> {
    let on = match last.name()? {
        "s_cbranch_scc1" => true,
        "s_cbranch_scc0" => false,
        _ => return None,
    };
    let target = last.branch_target()?;
    if target == last.pc + 4 * last.len as u32 {
        return None;
    }
    let (c, a, b, tag) = st.scc_e.clone()?;
    let taken = to == target;
    Some((if taken == on { c } else { c.not() }, a, b, tag))
}

/// Where the two sides of branches join: a block with two predecessors, each reached only
/// through its own side of one two-way branch (an `if`, with or without `else`, nested ones
/// included). Control there says which way the branch went.
struct Joins {
    /// By block: the block ending in the branch, and the predecessors reached by its target
    /// and by falling through.
    of: Vec<Option<(usize, usize, usize)>>,
}

impl Joins {
    fn new(succ: &[Vec<usize>]) -> Joins {
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); succ.len()];
        for (b, v) in succ.iter().enumerate() {
            for &t in v {
                preds[t].push(b);
            }
        }
        let mut of: Vec<Option<(usize, usize, usize)>> = vec![None; succ.len()];
        // Inner joins before the ones around them: again while any is found.
        loop {
            let mut found = false;
            for j in 0..succ.len() {
                if of[j].is_some() || j == 0 || preds[j].len() != 2 || preds[j][0] == preds[j][1] {
                    continue;
                }
                let up = |b: usize| -> Option<usize> {
                    match &of[b] {
                        _ if b == 0 || b == j => None,
                        Some((head, ..)) => Some(*head),
                        None if preds[b].len() == 1 => Some(preds[b][0]),
                        None => None,
                    }
                };
                // Each side's blocks from the join up, with the block below each.
                let chain = |p: usize| {
                    let (mut v, mut b, mut below) = (Vec::new(), Some(p), j);
                    while let Some(x) = b {
                        if v.iter().any(|&(y, _)| y == x) {
                            break;
                        }
                        v.push((x, below));
                        below = x;
                        b = up(x);
                    }
                    v
                };
                let (p, q) = (preds[j][0], preds[j][1]);
                let (a, b) = (chain(p), chain(q));
                let Some((head, via_p, via_q)) = a.iter().find_map(|&(x, u)| b.iter().find(|y| y.0 == x).map(|&(_, v)| (x, u, v))) else { continue };
                of[j] = match succ[head][..] {
                    [t, f] if t != f && via_p == t && via_q == f => Some((head, p, q)),
                    [t, f] if t != f && via_p == f && via_q == t => Some((head, q, p)),
                    _ => None,
                };
                found |= of[j].is_some();
            }
            if !found {
                return Joins { of };
            }
        }
    }
}

fn src_operand(st: &State, ins: &Inst, op: u16) -> Prov {
    if op == crate::OP_LITERAL {
        return ins.lit.map(Prov::Const).unwrap_or(Prov::Unknown);
    }
    st.get(op)
}

/// SALU ops whose destination is a 64-bit register pair.
fn writes_pair(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name == "s_getpc_b64" || name == "s_swappc_b64"
}

/// The S# an unresolvable sampler resource gets: wrap on every axis, MAX_LOD 15.99 (word 1
/// bits 23:12), linear mag, min, z and mip filters (word 2 bits 27:20, one each).
pub const DEFAULT_SAMPLER: [u32; 4] = [0, 0x00FF_F000, 0x0550_0000, 0];

/// Runs the analysis. User-data dword `i` (of `user_sgprs`) is loaded into
/// SGPR `user_base + i` (8 for merged/NGG shaders, 0 otherwise).
pub fn analyze(code: &[Inst], user_sgprs: u16, user_base: u16) -> Plan {
    analyze_opts(code, user_sgprs, user_base, false, false)
}

/// `gpu_data_loads`: scalar loads whose results feed no descriptor and no
/// pointer (data only, e.g. a matrix in a constant block) are read by the
/// shader at run time through a binding of their base, as loads at a
/// dynamic offset are, instead of being resolved on the CPU when the
/// command is recorded. GPU work that writes such data shortly before (the
/// title computes per-view constants on the GPU) then costs the command
/// processor no wait for that work to complete.
///
/// A load that gives the NUM_RECORDS of buffers otherwise known counts as data with `gpu_lengths`:
/// those become `Resource::open`.
///
/// [`GpuLoads::Vsharps`]: loads that give the words of a buffer's V# are read so too, and the V# is
/// taken from the program's registers (`Resource::runtime`). A tree builder's passes each read
/// where to write from a header the pass before wrote: resolved on the CPU, each waited for the one
/// before it (GTA VI: 3,359 batches of one dispatch in 44 s). Loads that feed pointers, images or
/// samplers stay the CPU's.
pub fn analyze_opts(code: &[Inst], user_sgprs: u16, user_base: u16, gpu_loads: impl Into<GpuLoads>, gpu_lengths: bool) -> Plan {
    let gpu_loads = gpu_loads.into();
    let with_data = |mut p: Plan| {
        heap_images(&mut p);
        p.load_data = data_only_loads(&p);
        let mut opened = p.clone();
        p.load_lengths = if open_lengths(&mut opened) { data_only_loads(&opened) } else { p.load_data.clone() };
        group_tables(&mut p, code, user_base + user_sgprs);
        table_extents(&mut p);
        p.table_bases = crate::tablebase::table_bases(&p, code);
        address_windows(&mut p, code);
        p.number_chains();
        p
    };
    let unresolved = |p: &Plan| p.errors.len() + p.resources.iter().filter(|r| r.runtime).count();
    let mut thorough = false;
    let mut plan = run(code, user_sgprs, user_base, &HashSet::new(), false, false, false);
    // Again, following values through joins, for a program with a descriptor not resolved: the
    // plans of the others stay as they are.
    if unresolved(&plan) > 0 {
        let p = run(code, user_sgprs, user_base, &HashSet::new(), true, false, false);
        if unresolved(&p) < unresolved(&plan) {
            (plan, thorough) = (p, true);
        }
    }
    // Again for a program that picks T#s from a table at run time, following the values it reads
    // from buffers: an offset made from the draw's constants names one texture, whichever entry of
    // a table of any length, and the plan has that image in place of the table.
    let tables = |p: &Plan| p.resources.iter().filter(|r| r.kind == ResKind::ImageTable && r.dwords.len() == 4 && r.layout.count.is_none() && !r.table.is_some_and(|pc| p.table_picks.contains_key(&pc) || p.table_choices.contains_key(&pc))).count();
    // (And for one that writes a buffer whose V# it picks from a table: `Resource::picked`.)
    let written = |p: &Plan| p.resources.iter().filter(|r| r.runtime && r.written).count();
    let mut follow = false;
    // (Whether a run that follows values met a V# put together from computed words, kept or not.)
    let mut made_vsharp = plan.made_vsharp;
    // (Or with a descriptor still not resolved: a T# that both sides of a branch load from a list.)
    if tables(&plan) > 0 || written(&plan) > 0 || !plan.errors.is_empty() {
        let p = run(code, user_sgprs, user_base, &HashSet::new(), true, true, false);
        made_vsharp |= p.made_vsharp;
        if (tables(&p) < tables(&plan) || written(&p) < written(&plan) || p.errors.len() < plan.errors.len()) && tables(&p) <= tables(&plan) && unresolved(&p) <= unresolved(&plan) {
            (plan, thorough, follow) = (p, true, true);
        }
    }
    // Again for one whose table's offset is read through a V# the program puts together from
    // computed words (its address from user data, its stride set in place: `s_pack_ll_b32_b16`,
    // `s_or_b32`): read only with `words`. Kept as `follow` is.
    let mut words = false;
    if tables(&plan) > 0 && made_vsharp {
        let p = run(code, user_sgprs, user_base, &HashSet::new(), true, true, true);
        if tables(&p) < tables(&plan) && unresolved(&p) <= unresolved(&plan) && p.errors.len() <= plan.errors.len() {
            (plan, thorough, follow, words) = (p, true, true, true);
        }
    }
    // Last, for a program that would be refused: pointers made of computed words, and what the
    // vertex program hands over for a whole draw.
    if !plan.errors.is_empty() && !words {
        let p = run(code, user_sgprs, user_base, &HashSet::new(), true, true, true);
        if p.errors.is_empty() && unresolved(&p) < unresolved(&plan) {
            (plan, thorough, follow, words) = (p, true, true, true);
        }
    }
    if gpu_loads == GpuLoads::Cpu || plan.loads.is_empty() {
        return with_data(plan);
    }
    let mut opened = plan.clone();
    let lengths = gpu_lengths && open_lengths(&mut opened);
    let vsharps = gpu_loads == GpuLoads::Vsharps && open_vsharps(&mut opened) > 0;
    let data = data_only_loads(if lengths || vsharps { &opened } else { &plan });
    let force: HashSet<u32> = plan.inst_load.iter().filter(|&(_, &k)| data[k]).map(|(&pc, _)| pc).collect();
    if force.is_empty() {
        return with_data(plan);
    }
    // (A length loaded by the program is unknown to the analysis: thorough ones leave it open.)
    let thorough = thorough || lengths;
    let p2 = run(code, user_sgprs, user_base, &force, thorough, follow, words);
    // (With V#s left to the program: as many not known here as were left, no more.)
    let most = if vsharps { unresolved(&opened) } else { unresolved(&plan) };
    if p2.errors.len() > plan.errors.len() || (thorough || vsharps) && unresolved(&p2) > most {
        return if vsharps { analyze_opts(code, user_sgprs, user_base, GpuLoads::Data, gpu_lengths) } else { with_data(plan) };
    }
    let mut p2 = with_data(p2);
    if lengths {
        p2.lengths = lengths_before(&p2, &plan);
    }
    p2
}

/// `Plan::group_tables`: written tables whose T#s lie in an array of structures, the structure's
/// number an SGPR past the user data (from `first`) that still holds what the wave started with.
/// (Gran Turismo 7 writes two small textures of light a workgroup so, `s_mul_i32 s, s4, 0x94`: the
/// dispatch was refused, and its cars were lit by whatever the textures' memory held.)
fn group_tables(plan: &mut Plan, code: &[Inst], first: u16) {
    // (A load's own width: `writes_sgpr` takes each for the widest.)
    let writes_sgpr = |i: &Inst, s: u16| {
        let width = |n: &str| n.rsplit_once("dword").map_or(16, |(_, x)| x.trim_start_matches('x').parse().unwrap_or(1u16));
        crate::translate::writes_sgpr(i, s) && (i.enc != Enc::Smem || s < i.sdst() + i.base_name().map_or(16, width))
    };
    let backward = |i: &Inst| i.branch_target().is_some_and(|t| t <= i.pc);
    let tables: Vec<(u32, u32)> = plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable && r.written && r.dwords.len() == 4 && r.layout.count.is_none() && r.layout.stride > 32).filter_map(|r| Some((r.table?, r.layout.stride))).collect();
    if tables.is_empty() || code.iter().any(|i| backward(i) || crate::pcflow::is_pc_op(i)) {
        return;
    }
    let targets: HashSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    for (pc, stride) in tables {
        let number = || {
            let at = code.iter().position(|i| i.pc == pc)?;
            let offset = code[at].smem_soffset();
            let made = code[..at].iter().rposition(|i| writes_sgpr(i, offset))?;
            let m = &code[made];
            // (Reached from its making alone.)
            if m.base_name() != Some("s_mul_i32") || m.lit != Some(stride) || code[made + 1..=at].iter().any(|i| targets.contains(&i.pc)) {
                return None;
            }
            let s = if m.ssrc0() == 255 { m.ssrc1() } else { m.ssrc0() };
            (s >= first && s < 104 && !code[..made].iter().any(|i| writes_sgpr(i, s))).then_some(s)
        };
        if let (false, Some(s)) = (plan.table_picks.contains_key(&pc), number()) {
            plan.group_tables.insert(pc, s);
        }
    }
}

/// `Plan::lengths` of `open` from `closed`, the plan of the same program with its lengths.
fn lengths_before(open: &Plan, closed: &Plan) -> Vec<Vec<Prov>> {
    let mut v: Vec<Option<Vec<Prov>>> = open.resources.iter().map(|r| (r.open && r.kind == ResKind::Buffer).then(Vec::new)).collect();
    for (pc, &(r, _)) in &open.inst_res {
        let Some(known) = v[r].as_mut() else { continue };
        let was = closed.inst_res.get(pc).map(|&(c, _)| &closed.resources[c]);
        match was.filter(|c| c.kind == ResKind::Buffer && !c.open && !c.runtime && c.dwords.len() == 4 && !matches!(c.dwords[2], Prov::Unknown | Prov::Table(..))) {
            Some(c) if !known.contains(&c.dwords[2]) => known.push(c.dwords[2].clone()),
            Some(_) => {}
            // (One not known: none of them says how far.)
            None => v[r] = None,
        }
    }
    v.into_iter().map(Option::unwrap_or_default).collect()
}

/// `Plan::store_spans`.
fn store_spans(code: &[Inst], plan: &Plan) -> Vec<Option<(u32, u32)>> {
    // First and end byte of the stores met so far; `Some(None)`: one may be anywhere.
    let mut spans: Vec<Option<Option<(u32, u32)>>> = vec![None; plan.resources.len()];
    for ins in code {
        let Some(&(r, _)) = plan.inst_res.get(&ins.pc) else { continue };
        let Some(name) = ins.name() else { continue };
        if !(name.contains("_store") || name.contains("_atomic")) {
            continue;
        }
        let at = constant_store(ins, name);
        spans[r] = Some(match (spans[r], at) {
            (None, at) => at,
            (Some(Some((a, b))), Some((c, d))) => Some((a.min(c), b.max(d))),
            _ => None,
        });
    }
    spans.into_iter().map(Option::flatten).collect()
}

/// The dwords a buffer store or atomic writes, as bytes from its buffer's base, when neither an
/// index nor an offset from a register adds to them.
fn constant_store(ins: &Inst, name: &str) -> Option<(u32, u32)> {
    if ins.enc != Enc::Mubuf || ins.buf_idxen() || ins.buf_offen() || name.contains("_format") {
        return None;
    }
    let soffset = match ins.buf_soffset() {
        crate::OP_NULL => 0,
        k @ 128..=192 => k as u32 - 128,
        _ => return None,
    };
    let bytes = if name.contains("_atomic") {
        if name.ends_with("_x2") { 8 } else { 4 }
    } else {
        match name.rsplit('_').find(|w| ["byte", "short", "dword", "dwordx2", "dwordx3", "dwordx4"].contains(w))? {
            "dwordx2" => 8,
            "dwordx3" => 12,
            "dwordx4" => 16,
            _ => 4,
        }
    };
    let at = soffset + ins.buf_offset();
    Some((at & !3, (at + bytes).next_multiple_of(4)))
}

/// Buffers a program only reads, at offsets it computes, through a V# it made of a plain address:
/// NUM_RECORDS is the constant -1, so the V# says nothing about how far the data goes. NBA 2K27's
/// vertex programs reach all their geometry through one such V# of 4 GiB at the start of its heaps,
/// where nothing is mapped: bound as a range it was no memory at all, and players and stands were
/// drawn from zeros. Such a V# is taken from the program's registers and read through the guest
/// page table, where each page is there or not by itself (`Resource::runtime`). One read at
/// constant offsets only (a draw's arguments) stays a range.
fn address_windows(plan: &mut Plan, code: &[Inst]) {
    let mut computed = vec![false; plan.resources.len()];
    for i in code.iter().filter(|i| matches!(i.enc, crate::Enc::Mubuf | crate::Enc::Mtbuf) && (i.buf_offen() || i.buf_idxen())) {
        if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
            computed[r] = true;
        }
    }
    let mut turned = 0;
    for (r, _) in plan.resources.iter_mut().zip(computed).filter(|x| x.1) {
        let window = r.kind == ResKind::Buffer && !r.written && !r.open && !r.picked && !r.runtime
            && matches!(r.dwords.as_slice(), [base, _, Prov::Const(u32::MAX), _] if !matches!(base, Prov::Const(_)));
        if window {
            (r.dwords, r.runtime) = (vec![Prov::Const(0); 4], true);
            turned += 1;
        }
    }
    plan.heap_windows += turned;
}

/// Image tables read by T#-sized s_loads at run-time offsets (a pointer,
/// `table_loads` of two dwords): their length in bytes (`Resource::extent`)
/// from the loads at constant offsets that read the same entries in order
/// from the first (the title's shaders also unroll such a loop); left
/// unknown without them.
fn table_extents(plan: &mut Plan) {
    for i in 0..plan.resources.len() {
        let r = &plan.resources[i];
        if !matches!(r.kind, ResKind::ImageTable) || r.layout != TableLayout::default() {
            continue;
        }
        let Some(v) = r.table.and_then(|pc| plan.table_loads.get(&pc)) else { continue };
        let [Prov::PtrLo(p, at), Prov::PtrHi(..)] = v.as_slice() else { continue };
        let mut k = 0u32;
        while k < 64 && plan.loads.iter().any(|l| l.ptr == *p && l.offset == at.wrapping_add(32 * k) && l.dwords == 8) {
            k += 1;
        }
        if k > 0 {
            plan.resources[i].extent = Some(32 * k);
        }
    }
}

/// Leaves the NUM_RECORDS of `plan`'s buffers open that the program took from a load of their own
/// (a count of records GPU work made), as it is or after scalar arithmetic (one more record than the
/// count), and put into a V# it built: base and format are no words of the same load. Whether there
/// are any.
fn open_lengths(plan: &mut Plan) -> bool {
    let loaded = |p: &Prov| match p {
        Prov::Mem(..) => true,
        Prov::Expr(e) => {
            let mut from_memory = false;
            e.visit(&mut |leaf, ptr| from_memory |= ptr.is_some() || matches!(leaf, Some(Prov::Mem(..))));
            from_memory
        }
        _ => false,
    };
    let mut any = false;
    // (Tables of T#s: the CPU reads their entries.)
    let of_images: HashSet<u32> = plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).filter_map(|r| r.table).collect();
    for r in &mut plan.resources {
        if r.kind != ResKind::Buffer || r.runtime || r.open || r.dwords.len() != 4 {
            continue;
        }
        if loaded(&r.dwords[2]) && matches!(r.dwords[3], Prov::Const(_)) && !matches!(r.dwords[0], Prov::Unknown | Prov::Table(..)) && !matches!(r.dwords[1], Prov::Unknown | Prov::Table(..)) {
            // (The s_buffer_loads through the same V#.)
            for (_, v) in plan.table_loads.iter_mut().filter(|(pc, v)| !of_images.contains(pc) && **v == r.dwords) {
                v[2] = Prov::Const(0);
            }
            r.dwords[2] = Prov::Const(0);
            r.open = true;
            any = true;
        }
    }
    any
}

/// Which scalar loads the shader reads itself instead of the CPU when the command is recorded
/// ([`analyze_opts`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum GpuLoads {
    #[default]
    Cpu,
    /// Those that feed no descriptor and no pointer.
    Data,
    /// Those, and those that feed only buffers' V#s.
    Vsharps,
}

impl From<bool> for GpuLoads {
    fn from(data: bool) -> Self {
        if data { GpuLoads::Data } else { GpuLoads::Cpu }
    }
}

/// Leaves the V#s made of loaded words to the program ([`GpuLoads::Vsharps`]); returns how many.
fn open_vsharps(plan: &mut Plan) -> usize {
    let loaded = |p: &Prov| match p {
        Prov::Mem(..) => true,
        Prov::Expr(e) => {
            let mut any = false;
            e.visit(&mut |leaf, ptr| any |= matches!(leaf, Some(Prov::Mem(..))) || matches!(ptr, Some(Ptr::Mem(..) | Ptr::Base(..) | Ptr::Words(_))));
            any
        }
        Prov::PtrLo(p, _) | Prov::PtrHi(p, _) => matches!(p, Ptr::Mem(..) | Ptr::Base(..) | Ptr::Words(_)),
        _ => false,
    };
    let mut n = 0;
    for r in plan.resources.iter_mut().filter(|r| r.kind == ResKind::Buffer && !r.runtime && !r.picked) {
        if r.dwords.iter().any(loaded) {
            (r.dwords, r.runtime, r.open) = (vec![Prov::Const(0); 4], true, false);
            n += 1;
        }
    }
    n
}

/// Which scalar loads only produce data: no dword they read is a descriptor
/// dword (of a resource or an s_buffer_load table) or a pointer that a load
/// or descriptor goes through.
fn data_only_loads(plan: &Plan) -> Vec<bool> {
    fn walk_ptr(p: &Ptr, refs: &mut Vec<(Ptr, u32)>) {
        if let Ptr::Mem(inner, off) | Ptr::Base(inner, off) = p {
            refs.push(((**inner).clone(), *off));
            refs.push(((**inner).clone(), off + 4));
            walk_ptr(inner, refs);
        }
        if let Ptr::Words(w) = p {
            walk_prov(&w[0], refs);
            walk_prov(&w[1], refs);
        }
    }
    fn walk_prov(p: &Prov, refs: &mut Vec<(Ptr, u32)>) {
        match p {
            Prov::Mem(ptr, off) => {
                refs.push((ptr.clone(), *off));
                walk_ptr(ptr, refs);
            }
            Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => walk_ptr(ptr, refs),
            // A draw-time value: the loads its leaves and pointers come from feed a descriptor.
            Prov::Expr(e) => e.visit(&mut |leaf, ptr| {
                if let Some(l) = leaf {
                    walk_prov(l, refs);
                }
                if let Some(p) = ptr {
                    walk_ptr(p, refs);
                }
            }),
            _ => {}
        }
    }
    let mut refs = Vec::new();
    for r in &plan.resources {
        for d in &r.dwords {
            walk_prov(d, &mut refs);
        }
    }
    for l in &plan.loads {
        walk_ptr(&l.ptr, &mut refs);
    }
    for v in plan.table_loads.values() {
        for d in v {
            walk_prov(d, &mut refs);
        }
    }
    plan.loads.iter().map(|l| !refs.iter().any(|(p, o)| *p == l.ptr && *o >= l.offset && *o < l.offset + 4 * l.dwords)).collect()
}

/// A merged stage's front half jumping to its back half (sceAgcFuseShaderHalves): the hardware
/// starts the stage with the back half's address in s[6:7], and the front half ends with
/// `s_setpc_b64 s[6:7]`, nothing having written the pair; the back half, linked after it
/// (`pcflow::link_decoded`), starts at the first instruction past the jump on a 256-byte boundary
/// (program addresses are PGM_LO << 8). The indices of the jump and of that instruction.
fn fused_jump(code: &[Inst], user_base: u16) -> Option<(usize, usize)> {
    if user_base != 8 || !crate::pcflow::joined(code) {
        return None;
    }
    let i = code.iter().position(|x| x.enc == Enc::Sop1 && x.name() == Some("s_setpc_b64") && x.ssrc0() == 6)?;
    if code[..i].iter().any(|x| crate::translate::writes_sgpr(x, 6) || crate::translate::writes_sgpr(x, 7)) {
        return None;
    }
    let t = (i + 1..code.len()).find(|&j| code[j].pc > code[i].pc && code[j].pc % 256 == 0 && code[j].name() != Some("s_code_end"))?;
    Some((i, t))
}

/// The analysis proper; s_load instructions at the pcs in `force` are read
/// at run time through a binding of their base (see `analyze_opts`).
fn run(code: &[Inst], user_sgprs: u16, user_base: u16, force: &HashSet<u32>, thorough: bool, follow: bool, words: bool) -> Plan {
    let mut defaulted: Vec<u16> = if follow { code.iter().filter(|i| constant_move(i).is_some()).map(|i| i.vdst()).collect() } else { Vec::new() };
    defaulted.sort_unstable();
    defaulted.dedup();
    // (The first may hold inputs: those that the program reads before it writes them.)
    let writes: Vec<std::ops::Range<u16>> = code.iter().map(written_vgprs).collect();
    let input = |v: u16| code.iter().zip(&writes).find_map(|(i, w)| if crate::wavered::reads_vgpr(i, v) { Some(true) } else { w.contains(&v).then_some(false) }) == Some(true);
    let written = defaulted.iter().copied().filter(|&v| v < 32 && input(v)).collect();
    let mut init = State { image_choices: if thorough { choices::Track::new(code) } else { choices::Track::default() }, s: vec![Prov::Unknown; 128], lanes: Vec::new(), scc: None, scc_e: None, facts: Vec::new(), tags: Vec::new(), carry: None, mask_pairs: !wave32_by_code(code), mult: Vec::new(), ranges: Vec::new(), sums: Vec::new(), loaded: Vec::new(), thorough, follow, records: Vec::new(), starts: Vec::new(), defaulted: std::sync::Arc::new(defaulted), written, defaults: Vec::new(), copies: Vec::new(), same: Vec::new(), full: true, saved: Vec::new(), exec: Lanes::all(), masks: Vec::new(), words: words.then(|| std::sync::Arc::new(WordsRun { reads: crate::flat::flat_reads(code), user_sgprs: user_sgprs.min(32) })) };
    for i in 0..user_sgprs.min(32) {
        if let Some(s) = init.s.get_mut((user_base + i) as usize) {
            *s = Prov::User(i);
        }
    }
    // A merged stage (user SGPRs from s8) starts with SPI_SHADER_USER_DATA_ADDR in s[0:1]: where
    // the user SGPRs are kept in memory, which a fused pair's back half reloads them from
    // (sceAgcFuseShaderHalves; the front half reuses their registers). Other merged stages as
    // before: nothing is assumed of s[0:1].
    let joined = user_base == 8 && crate::pcflow::joined(code);
    if joined {
        init.s[0] = Prov::User(USER_ADDR);
        init.s[1] = Prov::User(USER_ADDR + 1);
    }
    let n = code.len();
    if n == 0 {
        return Plan::default();
    }
    // Basic blocks.
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, ins)| (ins.pc, i)).collect();
    let mut starts = BTreeSet::new();
    starts.insert(0usize);
    for (i, ins) in code.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            if let Some(&j) = index.get(&t) {
                starts.insert(j);
            }
            if i + 1 < n {
                starts.insert(i + 1);
            }
        }
        if ins.is_endpgm() && i + 1 < n {
            starts.insert(i + 1);
        }
    }
    // Calls, returns and computed jumps (`crate::pcflow`).
    let flow = crate::pcflow::PcFlow::of(code);
    if let Some(f) = &flow {
        starts.extend(f.starts.iter().filter_map(|pc| index.get(pc).copied()));
    }
    let fused = fused_jump(code, user_base);
    if let Some((j, t)) = fused {
        starts.insert(t);
        starts.insert(j + 1);
    }
    let starts: Vec<usize> = starts.into_iter().collect();
    let block_at: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &s)| (s, b)).collect();
    let end = |b: usize| starts.get(b + 1).copied().unwrap_or(n);
    let succ: Vec<Vec<usize>> = (0..starts.len())
        .map(|b| {
            let e = end(b);
            let last = &code[e - 1];
            let mut v = Vec::new();
            if last.is_endpgm() {
                return v;
            }
            if let Some((_, t)) = fused.filter(|&(j, _)| j == e - 1) {
                v.push(block_at[&t]);
                return v;
            }
            if let Some(ts) = flow.as_ref().and_then(|f| f.successors(last, code.get(e).map(|i| i.pc))) {
                v.extend(ts.iter().filter_map(|t| index.get(t).and_then(|j| block_at.get(j)).copied()));
                return v;
            }
            match last.branch_target() {
                Some(t) => {
                    if let Some(j) = index.get(&t) {
                        v.push(block_at[j]);
                    }
                    if last.name() != Some("s_branch") && e < n {
                        v.push(block_at[&e]);
                    }
                }
                None if e < n => v.push(b + 1),
                None => {}
            }
            v
        })
        .collect();
    // Fixpoint over block entry states (records are discarded here).
    // An entry is the meet of what its predecessors now leave, not of all they ever left: a value
    // may change its kind while a loop converges (a load indexed by the loop's counter is first a
    // load at the counter's first value), and the old one merged in would make it unknown. Past
    // `REVISITS` visits the states only accumulate, which ends.
    const REVISITS: u32 = 8;
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); starts.len()];
    for (b, next) in succ.iter().enumerate() {
        for &sb in next {
            if !preds[sb].contains(&b) {
                preds[sb].push(b);
            }
        }
    }
    let mut left: Vec<Option<State>> = vec![None; starts.len()];
    let mut visits = vec![0u32; starts.len()];
    let mut entry: Vec<Option<State>> = vec![None; starts.len()];
    entry[0] = Some(init.clone());
    let mut work: VecDeque<usize> = VecDeque::from([0]);
    let mut queued = vec![false; starts.len()];
    queued[0] = true;
    let mut scratch = Plan { joined, ..Plan::default() };
    let joins = thorough.then(|| Joins::new(&succ));
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        let mut st = entry[b].clone().unwrap();
        let noted = |p: &Plan| -> Vec<_> { code[starts[b]..end(b)].iter().filter_map(|i| Some((p.table_loads.get(&i.pc)?.clone(), p.table_offsets.get(&i.pc).cloned(), p.table_sums.get(&i.pc).cloned(), p.table_choices.get(&i.pc).cloned()))).collect() };
        // (Only a run that follows reads the notes, `list_word`.)
        let before = if follow { noted(&scratch) } else { Vec::new() };
        for (ins, w) in code[starts[b]..end(b)].iter().zip(&writes[starts[b]..end(b)]) {
            step(&mut st, ins, w, &mut scratch, force);
        }
        // (Where the s_buffer_loads read stays noted for the blocks after this one, which may
        // calculate with a loaded word, `list_word`. They are done again if it changes.)
        scratch = Plan { joined, table_loads: std::mem::take(&mut scratch.table_loads), table_offsets: std::mem::take(&mut scratch.table_offsets), table_ranges: std::mem::take(&mut scratch.table_ranges), table_sums: std::mem::take(&mut scratch.table_sums), table_choices: std::mem::take(&mut scratch.table_choices), flats: std::mem::take(&mut scratch.flats), ..Plan::default() };
        if follow && visits[b] > 0 && noted(&scratch) != before {
            for x in 0..starts.len() {
                if entry[x].is_some() && x != b && !queued[x] {
                    queued[x] = true;
                    work.push_back(x);
                }
            }
        }
        visits[b] += 1;
        left[b] = Some(st);
        for &sb in &succ[b] {
            // A join waits for both sides, then selects between their values by the branch's
            // condition (as the sides leave them now, see above).
            let joined = match joins.as_ref().and_then(|j| j.of[sb]) {
                Some((head, t, f)) => {
                    let (Some(h), Some(t), Some(f)) = (&left[head], &left[t], &left[f]) else { continue };
                    let on = match code[end(head) - 1].name() {
                        Some("s_cbranch_scc1") => Some(true),
                        Some("s_cbranch_scc0") => Some(false),
                        _ => None,
                    };
                    match (&h.scc, on) {
                        (Some(c), Some(true)) => Some(State::join(c, t, f)),
                        (Some(c), Some(false)) => Some(State::join(c, f, t)),
                        (None, Some(on)) if h.scc_e.is_some() => {
                            let c = h.scc_e.as_ref().unwrap();
                            Some(if on { State::join_e(c, t, f) } else { State::join_e(c, f, t) })
                        }
                        _ => {
                            let mut m = t.clone();
                            m.merge(f);
                            Some(m)
                        }
                    }
                }
                None => None,
            };
            let changed = match (&mut entry[sb], joined) {
                (Some(old), Some(next)) if visits[sb] >= REVISITS => old.merge(&next),
                (old, Some(next)) => {
                    let changed = old.as_ref() != Some(&next);
                    *old = Some(next);
                    changed
                }
                (Some(old), None) if visits[sb] >= REVISITS => old.merge(left[b].as_ref().unwrap()),
                (old, None) => {
                    // (Each with what its edge says, `edge_fact`: cloned only where it says something.)
                    let leave = |p: usize| -> Option<std::borrow::Cow<State>> {
                        let s = left[p].as_ref()?;
                        Some(match edge_fact(&code[end(p) - 1], code[starts[sb]].pc, s) {
                            Some(f) if !s.facts.contains(&f) => {
                                let mut s = s.clone();
                                s.facts.push(f);
                                std::borrow::Cow::Owned(s)
                            }
                            _ => std::borrow::Cow::Borrowed(s),
                        })
                    };
                    let mut states = preds[sb].iter().filter_map(|&p| leave(p)).chain((sb == 0).then_some(std::borrow::Cow::Borrowed(&init)));
                    let mut now = states.next().unwrap().into_owned();
                    for o in states {
                        now.merge(&o);
                    }
                    let changed = old.as_ref() != Some(&now);
                    *old = Some(now);
                    changed
                }
            };
            if changed && !queued[sb] {
                queued[sb] = true;
                work.push_back(sb);
            }
        }
    }
    // Final pass over reachable blocks with their converged entry states.
    let mut plan = Plan { joined, words, loops_count: crate::translate::loops_count(code), flats: std::mem::take(&mut scratch.flats), ..Plan::default() };
    if follow {
        // What the loads read, as it was found: a loop's body may come before the load whose word
        // it calculates with.
        (plan.table_loads, plan.table_offsets, plan.table_sums, plan.table_ranges, plan.table_choices) = (scratch.table_loads, scratch.table_offsets, scratch.table_sums, scratch.table_ranges, scratch.table_choices);
    }
    for b in 0..starts.len() {
        let Some(mut st) = entry[b].clone() else { continue };
        for (ins, w) in code[starts[b]..end(b)].iter().zip(&writes[starts[b]..end(b)]) {
            if follow && plan.table_loads.remove(&ins.pc).is_some() {
                plan.table_offsets.remove(&ins.pc);
                plan.table_ranges.remove(&ins.pc);
                plan.table_sums.remove(&ins.pc);
            }
            step(&mut st, ins, w, &mut plan, force);
        }
    }
    // A partial/corrupt read group may have left notes for its first words.
    // Keep synthetic tables only when a complete image descriptor uses them.
    let unused: Vec<_> = plan.table_choices.keys().copied().filter(|pc| !plan.resources.iter().any(|r| r.kind == ResKind::ImageTable && r.table == Some(*pc))).collect();
    for pc in unused {
        plan.table_choices.remove(&pc);
        plan.table_loads.remove(&pc);
    }
    plan.blocks = plan
        .resources
        .iter()
        .map(|r| match r.dwords.first() {
            Some(Prov::Mem(p0, o0)) => r.dwords.iter().enumerate().all(|(k, d)| matches!(d, Prov::Mem(p, o) if p == p0 && *o == o0 + 4 * k as u32)),
            _ => false,
        })
        .collect();
    plan.store_spans = store_spans(code, &plan);
    plan.conditional = vec![true; plan.resources.len()];
    for b in 0..starts.len() {
        if entry[b].is_none() {
            continue;
        }
        let used: Vec<usize> = code[starts[b]..end(b)].iter().filter_map(|i| plan.inst_res.get(&i.pc)).flat_map(|&(r, s)| [Some(r), s]).flatten().filter(|&r| plan.conditional[r]).collect();
        if !used.is_empty() && !avoidable(&succ, b) {
            for r in used {
                plan.conditional[r] = false;
            }
        }
    }
    for (i, r) in plan.resources.iter_mut().enumerate() {
        let known = |p: &Prov| !matches!(p, Prov::Unknown | Prov::Table(..));
        if thorough && r.kind == ResKind::Buffer && !known(&r.dwords[2]) && [0, 1, 3].iter().all(|&k| known(&r.dwords[k])) {
            r.dwords[2] = Prov::Const(0);
            r.open = true;
            continue;
        }
        if r.dwords.iter().any(|p| matches!(p, Prov::Unknown | Prov::Table(..))) {
            // (An S#'s last word is the border colour: unknown, it leaves the filters and
            // addressing of the other three as they are.)
            if r.kind == ResKind::Sampler && r.dwords[..3].iter().all(known) {
                plan.approximate_samplers.insert(i);
                r.dwords[3] = Prov::Const(0);
                continue;
            }
            if r.kind == ResKind::Sampler {
                // A sampler the CPU cannot resolve (one of two S#s chosen by a branch on a
                // constant-buffer value, merged by the analysis): a default S# (linear filters,
                // wrap, the whole LOD range: the title's usual one) rather than refusing the
                // program, which drops its draws. Filtering and addressing may differ.
                if runtime_images() && r.dwords.iter().all(|p| matches!(p, Prov::Table(..) | Prov::Unknown)) {
                    plan.notes.push(format!("sampler resource {i} ({:?}): an S# only known when the program runs, looked up in the heap (a default linear, wrapping S# until learned)", r.dwords));
                    plan.runtime_samplers.insert(i);
                } else {
                    plan.notes.push(format!("sampler resource {i} unresolvable ({:?}): a default linear, wrapping S# used", r.dwords));
                }
                plan.approximate_samplers.insert(i);
                r.dwords = DEFAULT_SAMPLER.iter().map(|&w| Prov::Const(w)).collect();
                continue;
            }
            if r.kind == ResKind::Buffer {
                r.dwords = vec![Prov::Const(0); 4];
                r.runtime = true;
                continue;
            }
            if r.kind == ResKind::Global {
                // A base the program computes (an instance's data, met while walking a ray
                // tracing tree): the accesses take the guest page table, as those without a
                // base do; the resource stays as a run-time buffer nothing is bound for.
                (r.kind, r.dwords, r.runtime) = (ResKind::Buffer, vec![Prov::Const(0); 4], true);
                plan.inst_res.retain(|_, x| x.0 != i);
                continue;
            }
            let e = format!("resource {i} ({:?}) has unresolvable descriptor dwords {:?}", r.kind, r.dwords);
            if matches!(r.kind, ResKind::Image | ResKind::ImageTable) && !r.written {
                plan.unresolved_images.push((i, e.clone()));
            }
            plan.errors.push(e);
        }
    }
    plan
}

/// With run-time images on, the images of the plan chosen that no run resolved are read through
/// the heap of image views by their own words when the program runs, where their errors would drop
/// the program. (Only now: an error is what makes `analyze_opts` try its next run, and an image a
/// later run resolves, or finds in a table, is bound as it is with the switch off.)
/// An image table whose own V# is unknown goes the same way: each instruction's T# is in its SGPRs
/// all the same, as the table load left it.
fn heap_images(plan: &mut Plan) {
    let images = std::mem::take(&mut plan.unresolved_images);
    if !runtime_images() {
        return;
    }
    for (i, e) in images {
        plan.errors.retain(|x| *x != e);
        let r = &mut plan.resources[i];
        plan.notes.push(format!("resource {i} ({:?}): a T# only known when the program runs, looked up in the image heap ({:?})", r.kind, r.dwords));
        (r.kind, r.table) = (ResKind::RuntimeImage, None);
    }
}

/// Whether some path from the first block to an end of the program leaves out block `b`.
fn avoidable(succ: &[Vec<usize>], b: usize) -> bool {
    let mut seen = vec![false; succ.len()];
    let mut work = vec![0usize];
    while let Some(x) = work.pop() {
        if x == b || std::mem::replace(&mut seen[x], true) {
            continue;
        }
        if succ[x].is_empty() {
            return true;
        }
        work.extend(&succ[x]);
    }
    false
}

/// A program that writes EXEC only with 32-bit scalar operations (`s_mov_b32 exec_lo`,
/// `s_and_saveexec_b32`, ...) and never with 64-bit ones runs in wave32, where a compare's lane
/// mask is one SGPR. Then a compare into s13 leaves s14 (often half of a descriptor table pointer)
/// alone. A program with no EXEC writes, or with both widths, keeps the pair (the safe reading:
/// a value lost, never a stale one kept).
///
/// So does one with a compare whose mask goes to VCC_HI: half a register pair, which a wave64
/// compare never names. GTA VI's program that takes the bounds of a mask image (image_load, then
/// four image_atomic_umin) sets EXEC by v_cmpx alone, and its `v_cmp_le_u32 s3` counted as
/// writing s4 too, the first word of the T# in s[4:11]: the dispatch was refused in every run.
fn wave32_by_code(code: &[Inst]) -> bool {
    let (mut w32, mut w64) = (false, false);
    for ins in code {
        let half = match ins.enc {
            Enc::Vopc => ins.name().is_some_and(|n| !n.starts_with("v_cmpx_")) && ins.sdwa_sdst() == Some(crate::OP_VCC_HI),
            Enc::Vop3 if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc => ins.name().is_some_and(|n| !n.starts_with("v_cmpx_")) && ins.vdst() == crate::OP_VCC_HI,
            _ => false,
        };
        w32 |= half;
        if !matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk) {
            continue;
        }
        let name = ins.base_name().unwrap_or("");
        let wide = name.ends_with("_b64") || name.ends_with("_i64") || name.ends_with("_u64");
        if name.contains("saveexec") || ins.sdst() == crate::OP_EXEC_LO {
            if wide {
                w64 = true;
            } else {
                w32 = true;
            }
        }
    }
    w32 && !w64
}

/// Transfer function of one instruction (records resources/loads in `plan`).
fn step(st: &mut State, ins: &Inst, writes: &std::ops::Range<u16>, plan: &mut Plan, force: &HashSet<u32>) {
    let range = result_range(st, ins);
    // A join may know only which masks EXEC is within. Give that exact active
    // set a name before a complete descriptor assignment initializes it.
    if st.thorough && st.image_choices.active() { st.lanes(ins); }
    let multiple = result_multiple(st, ins);
    let tag = scaled_tag(st, ins);
    let sum = if st.follow { result_sum(st, ins) } else { None };
    let shared = if st.thorough { step_same(st, ins, writes) } else { None };
    let record = if st.follow {
        let old: Vec<(u16, Prov)> = st.records.iter().chain(&st.starts).filter(|x| st.defaults.iter().any(|d| d.vgpr == x.0) && writes.contains(&x.0)).map(|x| (x.0, x.1.clone())).collect();
        let record = step_records(st, ins, writes);
        step_defaults(st, ins, writes, &old);
        record
    } else {
        None
    };
    let choice = if st.thorough {
        let mut tracker = std::mem::take(&mut st.image_choices);
        let value = tracker.before(st, ins, writes, plan, shared.is_none() && record.is_none());
        st.image_choices = tracker;
        value
    } else { None };
    let copied = if st.loaded.is_empty() { None } else { copied_load(st, ins) };
    let (exec, mask) = if st.follow || st.thorough && st.image_choices.active() {
        // (EXEC about to be saved has a name by then: words noted under it later outlast its
        // return.)
        if matches!(ins.enc, Enc::Sop1 | Enc::Sop2) {
            st.lanes(ins);
        }
        step_masks(st, ins)
    } else {
        (None, None)
    };
    st.image_choices.scalar_write(ins);
    st.image_choices.begin();
    step_values(st, ins, plan, force);
    // Unsupported scalar writers must not leave old descriptor words behind.
    // State::set records every word the transfer function actually modeled.
    for r in st.image_choices.missing(ins) { st.set(r, Prov::Unknown); }
    st.image_choices.begin();
    if st.thorough { st.image_choices.load(ins, plan); }
    if exec.is_some() || mask.is_some() {
        let name = mask_name(ins);
        // (What the new masks lie in was said before this instruction ran again.)
        let fresh = |mut l: Lanes| {
            if l.is == Some(name) {
                l.within.retain(|&m| m != name);
                l.within.push(name);
            }
            l
        };
        st.rename(name);
        if let Some(l) = exec {
            st.exec = fresh(l);
        }
        if let Some(v) = tested_default(st, ins) {
            st.records.iter_mut().chain(&mut st.starts).filter(|x| x.0 == v).for_each(|x| x.2.push(name));
        }
        st.masks.extend(mask.map(|(r, l)| (r, fresh(l))));
    }
    if let Some((base, len, loads, bits)) = copied {
        let i = st.copies.iter().position(|c| (c.0, c.1) == (base, len) && c.2 == loads).unwrap_or_else(|| {
            st.copies.push((base, len, loads, 0));
            st.copies.len() - 1
        });
        st.copies[i].3 |= bits;
        if st.copies[i].3 == ((1u32 << len) - 1) as u16 {
            let (base, len, loads, _) = st.copies.remove(i);
            st.loaded.push((base, len, loads));
        }
    }
    if let Some(v) = record {
        st.set(ins.vdst(), v);
    }
    if st.thorough && st.full && ins.enc == Enc::Sop1 && ins.base_name() == Some("s_mov_b64") && ins.ssrc0() == crate::OP_EXEC_LO {
        st.saved.push(ins.sdst());
    }
    if let Some(v) = shared.or(choice) {
        st.set(ins.vdst(), v);
    }
    if let Some(t) = tag {
        st.tags.retain(|x| x.0 != ins.sdst());
        st.tags.push((ins.sdst(), t));
    }
    if multiple > 1 && !matches!(st.get(ins.sdst()), Prov::Const(_)) {
        st.mult.push((ins.sdst(), multiple));
        st.mult.sort_unstable();
    }
    // Every possible scalar writer kills the old fact, even when step_values
    // does not model its result. Only this instruction's proven result survives.
    st.ranges.retain(|x| !crate::translate::may_write_sgpr_word(ins, x.0));
    if let Some(range) = range.filter(|_| ins.sdst() < crate::OP_VCC_LO) { st.ranges.push((ins.sdst(), range)); }
    if let Some(sum) = sum.filter(|_| st.get(ins.sdst()) == Prov::Unknown) {
        st.sums.push((ins.sdst(), sum));
    }
    st.image_choices.begin();
}

thread_local! {
    /// Tests: `record_textures` as given, whatever the environment says.
    static RECORD_TEXTURES_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// T#s that the records of a buffer name are a table's entries whatever the width of the load that
/// reads them: a 128-bit one from a load of four dwords, or one of several from a load of eight or
/// sixteen (a decal's record with a dozen textures, read a few at a time). `DS_RECORD_TEXTURES=0`:
/// only those at the start of a load of eight dwords; the others are bound as one image, that of
/// one record, for the lanes of all (among the translator's switches, `trcache::TRANSLATOR_ENV`).
fn record_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    RECORD_TEXTURES_TEST.with(|c| c.get()).unwrap_or_else(|| *ON.get_or_init(|| std::env::var("DS_RECORD_TEXTURES").ok().as_deref() != Some("0")))
}

/// Whether an s_buffer_load of `n` dwords may hold T#s that records name (`record_textures`).
fn holds_tsharps(n: usize) -> bool {
    n == 8 || matches!(n, 4 | 16) && record_textures()
}

/// The load of the table entry that an image instruction reads in the SGPRs from `base` on, and the
/// dword of the load the T# begins at: `t`, the T#'s words (four with R128), as `Plan::buffer_words`
/// has them. Of several loads of the same words the first, so that they share a table. `loaded`:
/// what filled the SGPRs, where that is known; its loads have the T# at the same dword.
fn record_load(words: &HashMap<u32, Vec<Prov>>, loaded: &[(u16, u16, Vec<u32>)], base: u16, t: &[Prov]) -> Option<(u32, usize)> {
    let n = t.len();
    if !record_textures() {
        return words.iter().filter(|(_, w)| w.len() == 8 && w[..n] == *t).map(|(&pc, _)| (pc, 0)).min();
    }
    let has = |w: &[Prov], first: usize| w.get(first..first + n).is_some_and(|w| w == t);
    if let Some(l) = loaded.iter().find(|l| l.0 <= base && base as usize + n <= (l.0 + l.1) as usize) {
        let first = (base - l.0) as usize;
        let own = words.iter().filter(|(_, w)| w.len() == l.1 as usize && has(w, first)).map(|(&pc, _)| (pc, first)).min();
        if own.is_some() {
            return own;
        }
    }
    let any = |(&pc, w): (&u32, &Vec<Prov>)| (0..w.len()).step_by(4).find(|&first| holds_tsharps(w.len()) && has(w, first)).map(|first| (w.len() != 8, pc, first));
    words.iter().filter_map(any).min().map(|(_, pc, first)| (pc, first))
}

/// The dwords of a loaded T# (`State::loaded`) that a move copies: the first SGPR of the copy and
/// the number of the load's dwords, the loads, and a bit for each dword copied.
fn copied_load(st: &State, ins: &Inst) -> Option<(u16, u16, Vec<u32>, u16)> {
    let n = match ins.base_name() {
        Some("s_mov_b32") if ins.enc == Enc::Sop1 => 1,
        Some("s_mov_b64") if ins.enc == Enc::Sop1 => 2,
        _ => return None,
    };
    let (from, to) = (ins.ssrc0(), ins.sdst());
    let (base, len, loads) = st.loaded.iter().find(|l| l.0 <= from && from + n <= l.0 + l.1)?;
    let at = from - base;
    Some((to.checked_sub(at)?, *len, loads.clone(), (1u16 << n) - 1 << at))
}

/// Whether a scalar ALU instruction leaves SCC as it was: the moves and selects, and (in a
/// thorough run) the others the RDNA2 ISA document gives no SCC result.
fn keeps_scc(name: &str, thorough: bool) -> bool {
    matches!(name, "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64" | "s_movk_i32" | "s_cmovk_i32" | "s_cmov_b32" | "s_cmov_b64")
        || thorough
            && (matches!(name, "s_mul_i32" | "s_mulk_i32" | "s_mul_hi_u32" | "s_mul_hi_i32" | "s_getpc_b64")
                || ["s_bitset", "s_bfm_", "s_brev_", "s_pack_", "s_sext_", "s_ff1_", "s_flbit_"].iter().any(|p| name.starts_with(p)))
}

/// Values all lanes share in VGPRs (`State::same`): a descriptor's words copied there and read
/// back with v_readfirstlane_b32, whose result this returns. Runs before the instruction's SGPR
/// effects.
fn step_same(st: &mut State, ins: &Inst, writes: &std::ops::Range<u16>) -> Option<Prov> {
    let name = ins.base_name().unwrap_or("");
    let known = |st: &State, op: u16| match op.checked_sub(crate::OP_VGPR0) {
        Some(v) => st.same.iter().find(|x| x.0 == v).map(|x| x.1.clone()),
        None => Some(src_operand(st, ins, op)).filter(|p| as_expr(p).is_some()),
    };
    // The operands of a plain VOP1/VOP2, or of an SDWA one taking and giving whole dwords.
    let operands = match (ins.enc, ins.ext) {
        (Enc::Vop1 | Enc::Vop2, crate::Ext::None) => Some((ins.src(0), crate::OP_VGPR0 + ((ins.w0 >> 9) & 0xFF) as u16)),
        (Enc::Vop1 | Enc::Vop2, crate::Ext::Sdwa(d)) if d & 0x3F3F_FF00 == 0x0606_0600 || d & 0x3F3F_FF00 == 0x0006_0600 && ins.enc == Enc::Vop1 => {
            let reg = |r: u32, scalar: bool| r as u16 + if scalar { 0 } else { crate::OP_VGPR0 };
            Some((reg(d & 0xFF, d >> 23 & 1 != 0), reg((ins.w0 >> 9) & 0xFF, d >> 31 != 0)))
        }
        _ => None,
    };
    if name == "v_readfirstlane_b32" {
        let v = if ins.enc == Enc::Vop3 { ins.src(0) } else { operands?.0 };
        return known(st, v);
    }
    let made = match (name, operands) {
        _ if !st.full => None,
        ("v_mov_b32", Some((a, _))) => known(st, a),
        ("v_or_b32" | "v_and_b32", Some((a, b))) => known(st, a).zip(known(st, b)).and_then(|(a, b)| match (&a, &b) {
            (Prov::Const(x), Prov::Const(y)) => Some(Prov::Const(if name == "v_or_b32" { x | y } else { x & y })),
            _ => sop2_expr(if name == "v_or_b32" { "s_or_b32" } else { "s_and_b32" }, &a, &b).map(|e| expr_within(e, true)),
        }),
        _ => None,
    };
    if !st.same.is_empty() {
        st.same.retain(|(v, _)| !writes.contains(v));
    }
    if let Some(p) = made {
        st.same.push((ins.vdst(), p));
    }
    // EXEC written: all ones, or fewer lanes than before until it is put back. (Values kept stay
    // good with more lanes than at the start: a program that reads the first lane then has
    // written it.)
    let scalar = matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk);
    if scalar && (126..128).contains(&ins.sdst()) || name.contains("saveexec") || name.contains("wrexec") || name.starts_with("v_cmpx") {
        st.full = name == "s_mov_b64" && (ins.ssrc0() == 193 || st.saved.contains(&ins.ssrc0()));
    }
    None
}

/// The VGPRs an instruction may write: `vgpr_defs`, which takes four registers for any load, with
/// the count of the plain loads and samples known (a load into v10 leaves the index in v11).
/// (It goes by the instruction's name: `run` asks once an instruction, not at every visit.)
pub(crate) fn written_vgprs(ins: &Inst) -> std::ops::Range<u16> {
    let Some((defs, _)) = crate::translate::vgpr_defs(ins) else { return 0..0 };
    let name = ins.base_name().unwrap_or("");
    let n = match ins.enc {
        // (TFE adds a status; D16 packs two components to a register.)
        Enc::Mubuf | Enc::Mtbuf if ins.w1 >> 23 & 1 == 0 => match name {
            "buffer_load_dword" | "buffer_load_format_x" | "tbuffer_load_format_x" => 1,
            "buffer_load_dwordx2" | "buffer_load_format_xy" | "tbuffer_load_format_xy" => 2,
            "buffer_load_dwordx3" | "buffer_load_format_xyz" | "tbuffer_load_format_xyz" => 3,
            _ => 4,
        },
        Enc::Global => match name {
            "global_load_dword" | "global_load_ubyte" | "global_load_sbyte" | "global_load_ushort" | "global_load_sshort" => 1,
            "global_load_dwordx2" => 2,
            "global_load_dwordx3" => 3,
            _ => 4,
        },
        Enc::Mimg if (name.starts_with("image_sample") || name == "image_load") && ins.mimg_tfe_lwe() == 0 && !ins.mimg_d16() => ins.mimg_dmask().count_ones().max(1) as u16,
        _ => 4,
    };
    defs.start..if n == 4 { defs.end } else { defs.end.min(ins.vdst() + n) }
}

/// Words of buffer records in VGPRs (`State::records`): loaded by index, and read back with
/// v_readfirstlane_b32, whose result this returns. A program that does so has every lane of a
/// wave agree on the value, but not every lane of the draw.
fn step_records(st: &mut State, ins: &Inst, writes: &std::ops::Range<u16>) -> Option<Prov> {
    let name = ins.base_name().unwrap_or("");
    if name == "v_readfirstlane_b32" {
        let v = ins.src(0).checked_sub(crate::OP_VGPR0)?;
        return held(&st.records, v, &st.exec).cloned();
    }
    // (Arithmetic on such a word: an index in the low bits of a word of flags.)
    let made = match (name, ins.enc, ins.ext) {
        ("v_and_b32" | "v_lshrrev_b32" | "v_mov_b32", Enc::Vop1 | Enc::Vop2, crate::Ext::None) => {
            let v = if ins.enc == Enc::Vop1 { ins.src(0).checked_sub(crate::OP_VGPR0) } else { Some((ins.w0 >> 9 & 0xFF) as u16) };
            let word = v.and_then(|v| held(&st.records, v, &st.exec)).cloned();
            match (word, name) {
                (Some(w), "v_mov_b32") => Some(w),
                (Some(w), _) => match src_operand(st, ins, ins.src(0)) {
                    k @ Prov::Const(_) if name == "v_and_b32" => sop2_expr("s_and_b32", &w, &k),
                    k @ Prov::Const(_) => sop2_expr("s_lshr_b32", &w, &k),
                    _ => None,
                }
                .map(|e| expr_within(e, true)),
                _ => None,
            }
        }
        _ => None,
    };
    // (And the first of the records a lane's index counts from.)
    let start = match (name, ins.enc, ins.ext) {
        ("v_add_u32" | "v_add_nc_u32", Enc::Vop2, crate::Ext::None) => Some(src_operand(st, ins, ins.src(0))).filter(|p| !matches!(p, Prov::Const(_)) && as_expr(p).is_some() && !of_record(p)),
        _ => None,
    };
    if !st.records.is_empty() {
        st.records.retain(|(v, ..)| !writes.contains(v));
    }
    let index = (ins.w1 & 0xFF) as u16;
    let first = held(&st.starts, index, &st.exec).cloned().unwrap_or(Prov::Const(0));
    if !st.starts.is_empty() {
        st.starts.retain(|(v, ..)| !writes.contains(v));
    }
    if let Some(w) = made {
        let part = st.lanes(ins);
        st.records.push((ins.vdst(), w, vec![part]));
    }
    if let Some(p) = start {
        let part = st.lanes(ins);
        st.starts.push((ins.vdst(), p, vec![part]));
    }
    let dwords = match name {
        "buffer_load_dword" => 1,
        "buffer_load_dwordx2" => 2,
        "buffer_load_dwordx3" => 3,
        "buffer_load_dwordx4" => 4,
        _ => return None,
    };
    // (By index, or by a byte offset into a list of words: any of them from the immediate on.)
    let (idxen, offen) = (ins.w0 >> 13 & 1 != 0, ins.w0 >> 12 & 1 != 0);
    let Prov::Const(soffset) = st.get((ins.w1 >> 24) as u16) else { return None };
    if ins.enc != Enc::Mubuf || idxen == offen {
        return None;
    }
    let step = if idxen { 0 } else { 4 };
    let first = if idxen { first } else { Prov::Const(0) };
    let v: [Prov; 3] = std::array::from_fn(|k| st.get(ins.mem_srsrc() + k as u16));
    let base = buffer_base(&v, false)?;
    let part = st.lanes(ins);
    for k in 0..dwords {
        let word = RecordWord { base: base.clone(), word1: v[1].clone(), records: v[2].clone(), at: (ins.w0 & 0xFFF) + soffset + 4 * k, step, from: Prov::Const(0), first: first.clone(), most: LIST };
        st.records.push((ins.vdst() + k as u16, Prov::Record(Shared::new(word)), vec![part]));
    }
    None
}

/// A word an s_buffer_load read at an offset only the running program knows, as arithmetic takes
/// it: one of the words from the load's immediate offset on, as far apart as the number its offset
/// register is a multiple of (a loop over a list of texture indices in a constant buffer). Others
/// stay as they are.
fn list_word(plan: &Plan, p: Prov) -> Prov {
    let Prov::Table(pc, k) = p else { return p };
    let (Some(v), Some(&(at, None, multiple))) = (plan.table_loads.get(&pc), plan.table_offsets.get(&pc)) else { return p };
    if v.len() != 4 {
        return p;
    }
    let Some(base) = buffer_base(v, false) else { return p };
    // (The hardware reads whole dwords.)
    let step = if multiple >= 4 && multiple % 4 == 0 { multiple } else { 4 };
    let Sum { from, step, most } = plan.table_sums.get(&pc).cloned().unwrap_or(Sum { from: Prov::Const(0), step, most: LIST });
    Prov::Record(Shared::new(RecordWord { base, word1: v[1].clone(), records: v[2].clone(), at: (at & !3) + 4 * k as u32, step, from, first: Prov::Const(0), most }))
}

/// A known value plus a multiple of `step`, which only the running program knows, and how many
/// of those are looked at (`RecordWord::most`).
#[derive(Clone, Debug, PartialEq)]
pub struct Sum {
    pub from: Prov,
    pub step: u32,
    pub most: u32,
}

/// The known value and the number of which the result of a scalar sum is that plus a multiple
/// (`State::sums`). A sum that is shifted, or that a constant is added to, stays one: rows are
/// often counted first and scaled after (`(first + 5 * item) << 4`).
fn result_sum(st: &State, ins: &Inst) -> Option<Sum> {
    let name = ins.base_name().unwrap_or("");
    let held = |r: u16| st.sums.iter().find(|s| s.0 == r).map(|s| &s.1);
    if ins.enc == Enc::Sop1 && name == "s_mov_b32" {
        return held(ins.ssrc0()).cloned();
    }
    let by = match name {
        "s_add_u32" | "s_add_i32" => 0,
        "s_lshl_b32" => match src_operand(st, ins, ins.ssrc1()) {
            Prov::Const(k) => k & 31,
            _ => return None,
        },
        "s_lshl1_add_u32" => 1,
        "s_lshl2_add_u32" => 2,
        "s_lshl3_add_u32" => 3,
        "s_lshl4_add_u32" => 4,
        _ => return None,
    };
    let (a, b) = (ins.ssrc0(), ins.ssrc1());
    let (x, y) = (src_operand(st, ins, a), src_operand(st, ins, b));
    // (`from << by`, plus the constant `add`.)
    let scaled = |s: &Sum, add: u32| {
        let step = s.step.checked_shl(by).filter(|&m| m <= 1 << 16)?;
        let mut e = as_expr(&s.from)?;
        for (op, k) in [(BinOp::Shl, by), (BinOp::Add, add)] {
            if k != 0 {
                e = Expr::Bin(op, Shared::new(e), Shared::new(Expr::Leaf(Prov::Const(k))));
            }
        }
        let from = expr_within(e, st.thorough);
        (from != Prov::Unknown).then_some(Sum { from, step, most: if by != 0 { ITEMS } else { s.most } })
    };
    if name == "s_lshl_b32" {
        return scaled(held(a)?, 0);
    }
    match (held(a), held(b), &x, &y) {
        (Some(s), _, _, Prov::Const(k)) => return scaled(s, *k),
        (_, Some(s), Prov::Const(k), _) if by == 0 => return scaled(s, *k),
        _ => {}
    }
    // (A start of no record: one value for the whole draw.)
    let known = |p: &Prov| as_expr(p).is_some() && !of_record(p) && !matches!(p, Prov::Const(_));
    let (from, r, p) = if known(&y) { (y, a, x) } else if by == 0 && known(&x) { (x, b, y) } else { return None };
    // (An index that nothing scales says no more than that the sum lies somewhere after `from`.)
    let step = st.multiple(&p, r).checked_shl(by).filter(|&m| m > 1 && m <= 1 << 16)?;
    matches!(p, Prov::Unknown | Prov::Table(..)).then_some(Sum { from, step, most: LIST })
}

/// Bounds are independent of descriptor provenance: even a GPU-produced word has a
/// finite unsigned bitfield. Reject wrapping arithmetic and forget unsupported writes.
fn result_range(st: &State, ins: &Inst) -> Option<(u32, u32, u32)> {
    let get = |r| {
        // EXEC, VCC and other special SGPRs have implicit writers. Their bits
        // may be the unknown input of BFE, but never a bound or its constant spec.
        if (crate::OP_VCC_LO..128).contains(&r) { return None; }
        match src_operand(st, ins, r) {
            Prov::Const(k) => Some((k, k, 0)),
            _ => st.ranges.iter().find(|x| x.0 == r).map(|x| x.1),
        }
    };
    let add = |a: (u32, u32, u32), b: (u32, u32, u32)| Some((a.0.checked_add(b.0)?, a.1.checked_add(b.1)?, gcd(a.2, b.2)));
    match (ins.enc, ins.base_name()?) {
        (Enc::Sop1, "s_mov_b32") => get(ins.ssrc0()),
        (Enc::Sop2, "s_bfe_u32") => {
            let (k, hi, _) = get(ins.ssrc1())?;
            if k != hi { return None; }
            let width = (k >> 16 & 127).min(32 - (k & 31));
            Some((0, if width == 32 { u32::MAX } else { (1u32 << width) - 1 }, 1))
        }
        (Enc::Sop2, "s_lshl_b32") => {
            let (k, hi, _) = get(ins.ssrc1())?;
            if k != hi { return None; }
            let (lo, hi, step) = get(ins.ssrc0())?;
            let factor = 1u32 << (k & 31);
            Some((lo.checked_mul(factor)?, hi.checked_mul(factor)?, step.checked_mul(factor)?))
        }
        (Enc::Sop2, "s_add_u32" | "s_add_i32") => add(get(ins.ssrc0())?, get(ins.ssrc1())?),
        (Enc::Sopk, "s_addk_i32") => {
            let (lo, hi, step) = get(ins.sdst())?;
            let k = ins.simm16() as i16 as i32;
            Some((u32::try_from(lo as i64 + k as i64).ok()?, u32::try_from(hi as i64 + k as i64).ok()?, step))
        }
        _ => None,
    }
}

/// What the result of a scalar instruction that scales or sums offsets is a multiple of (1:
/// not known, or another instruction).
fn result_multiple(st: &State, ins: &Inst) -> u32 {
    let of = |r: u16| st.multiple(&src_operand(st, ins, r), r);
    // (A product past 2^16 is no structure's size, and near 2^32 it would wrap.)
    let times = |a: u32, b: u32| a.checked_mul(b).filter(|&m| m <= 1 << 16).unwrap_or(1);
    let m = match ins.enc {
        Enc::Sop1 if ins.base_name() == Some("s_mov_b32") => of(ins.ssrc0()),
        Enc::Sop2 => {
            let (a, b) = (ins.ssrc0(), ins.ssrc1());
            let shifted = |x: u32, by: u32| if by < 16 { times(x, 1 << by) } else { 1 };
            match ins.base_name().unwrap_or("") {
                "s_mul_i32" => times(of(a), of(b)),
                "s_lshl_b32" => match src_operand(st, ins, b) {
                    Prov::Const(k) => shifted(of(a), k & 31),
                    _ => 1,
                },
                "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_cselect_b32" => gcd(of(a), of(b)),
                "s_lshl1_add_u32" => gcd(shifted(of(a), 1), of(b)),
                "s_lshl2_add_u32" => gcd(shifted(of(a), 2), of(b)),
                "s_lshl3_add_u32" => gcd(shifted(of(a), 3), of(b)),
                "s_lshl4_add_u32" => gcd(shifted(of(a), 4), of(b)),
                _ => 1,
            }
        }
        Enc::Sopk => {
            let d = ins.sdst();
            let k = (ins.simm16() as i16).unsigned_abs() as u32;
            match ins.base_name().unwrap_or("") {
                "s_mulk_i32" => times(of(d), k),
                "s_addk_i32" => gcd(of(d), k),
                _ => 1,
            }
        }
        _ => 1,
    };
    if m > 1 << 16 { 1 } else { m }
}

fn step_values(st: &mut State, ins: &Inst, plan: &mut Plan, force: &HashSet<u32>) {
    let thorough = st.thorough;
    let expr_prov = |e| expr_within(e, thorough);
    // SGPR spills through VGPR lanes.
    if let Some((write, vgpr, lane)) = ins.const_lane_op() {
        if write {
            let v = src_operand(st, ins, ins.src(0));
            st.lanes.retain(|(k, _)| *k != (vgpr, lane));
            st.lanes.push(((vgpr, lane), v));
        } else {
            let v = st.lanes.iter().find(|(k, _)| *k == (vgpr, lane)).map(|(_, p)| p.clone()).unwrap_or(Prov::Unknown);
            st.set(ins.vdst(), v);
        }
        return;
    }
    let name = ins.base_name().unwrap_or("");
    if name == "s_swappc_b64" && !plan.calls.iter().any(|c| c.0 == ins.pc) {
        let s = ins.ssrc0();
        plan.calls.push((ins.pc, st.get(s), st.get(s + 1)));
    }
    // SCC: kept by the moves and selects, set by comparisons with a constant
    // (below), unknown after any other scalar ALU instruction.
    let scc = if matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc) {
        let keep = keeps_scc(name, thorough);
        let prev = st.scc.take();
        let prev_e = st.scc_e.take();
        if keep {
            st.scc = prev.clone();
            st.scc_e = prev_e;
        }
        prev
    } else {
        st.scc.clone()
    };
    // (The carry an s_add_u32 leaves in SCC: kept by the same instructions.)
    let carry = if matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc) {
        let keep = keeps_scc(name, thorough);
        let prev = st.carry.take();
        if keep {
            st.carry = prev.clone();
        }
        prev
    } else {
        st.carry.clone()
    };
    match ins.enc {
        Enc::Sopc => {
            let cmp = match name.trim_end_matches("_u32").trim_end_matches("_i32") {
                "s_cmp_eq" => Some(CmpOp::Eq),
                "s_cmp_lg" => Some(CmpOp::Ne),
                "s_cmp_lt" => Some(CmpOp::Lt),
                "s_cmp_le" => Some(CmpOp::Le),
                "s_cmp_gt" => Some(CmpOp::Gt),
                "s_cmp_ge" => Some(CmpOp::Ge),
                _ => None,
            };
            let signed = name.ends_with("_i32");
            let (a, b) = (src_operand(st, ins, ins.ssrc0()), src_operand(st, ins, ins.ssrc1()));
            // The constant on the right (the operands swapped and the comparison mirrored).
            let mirror = |c: CmpOp| match c {
                CmpOp::Lt => CmpOp::Gt,
                CmpOp::Gt => CmpOp::Lt,
                CmpOp::Le => CmpOp::Ge,
                CmpOp::Ge => CmpOp::Le,
                o => o,
            };
            st.scc = match (cmp, &a, &b) {
                (Some(_), Prov::Const(_), Prov::Const(_)) => None,
                (Some(c), _, Prov::Const(k)) => as_expr(&a).map(|e| (c, e, *k)),
                (Some(c), Prov::Const(k), _) => as_expr(&b).map(|e| (mirror(c), e, *k)),
                _ => None,
            };
            // Two values, neither a constant (only unsigned, or equality: a signed comparison of
            // values not known here may differ).
            st.scc_e = match (cmp, &a, &b) {
                (Some(c), x, y) if st.scc.is_none() && !matches!(x, Prov::Const(_)) && !matches!(y, Prov::Const(_)) && (!signed || matches!(c, CmpOp::Eq | CmpOp::Ne)) => as_expr(x).zip(as_expr(y)).map(|(x, y)| (c, x, y, ins.pc)),
                _ => None,
            };
            // (The registers compared now hold this comparison's values: `tags`.)
            if st.scc_e.is_some() {
                for r in [ins.ssrc0(), ins.ssrc1()].into_iter().filter(|&r| r < 128 && r != crate::OP_NULL) {
                    st.tags.retain(|t| t.0 != r);
                    st.tags.push((r, ins.pc));
                }
            }
            // A signed comparison agrees with the unsigned one only for a non-negative constant
            // (equality always does).
            if signed && st.scc.as_ref().is_some_and(|(c, _, k)| !matches!(c, CmpOp::Eq | CmpOp::Ne) && (*k as i32) < 0) {
                st.scc = None;
            }
        }
        Enc::Sop1 => {
            let d = ins.sdst();
            let s = ins.ssrc0();
            match name {
                // These jumps have no SGPR destination, including in ordinary linked callees.
                "s_setpc_b64" | "s_rfe_b64" => {}
                "s_getpc_b64" => {
                    let pc = ins.pc as u64 + 4;
                    st.set(d, Prov::PtrLo(Ptr::Pc(pc), 0));
                    st.set(d + 1, Prov::PtrHi(Ptr::Pc(pc), 0));
                }
                "s_mov_b32" => st.set(d, src_operand(st, ins, s)),
                "s_not_b32" => {
                    let v = match src_operand(st, ins, s) {
                        Prov::Const(x) => Prov::Const(!x),
                        _ => Prov::Unknown,
                    };
                    st.set(d, v);
                }
                "s_brev_b32" => {
                    let v = match src_operand(st, ins, s) {
                        Prov::Const(x) => Prov::Const(x.reverse_bits()),
                        _ => Prov::Unknown,
                    };
                    st.set(d, v);
                }
                "s_mov_b64" => {
                    st.set(d, src_operand(st, ins, s));
                    let hi = if s < 128 { st.get(s + 1) } else { Prov::Const(0) };
                    st.set(d + 1, hi);
                }
                // D.bit[S0] = 1 / 0, the rest kept: a V#'s stride or swizzle bit set in a
                // loaded address word (`s_bitset1_b32 s29, 20` after s_load_dwordx2 s[28:29]).
                "s_bitset1_b32" | "s_bitset0_b32" => {
                    let old = st.get(d);
                    let v = match src_operand(st, ins, s) {
                        Prov::Const(b) => {
                            let m = 1u32 << (b & 31);
                            let (op, k) = if name == "s_bitset1_b32" { ("s_or_b32", m) } else { ("s_and_b32", !m) };
                            match &old {
                                Prov::Const(x) => Prov::Const(if name == "s_bitset1_b32" { x | m } else { x & !m }),
                                _ => sop2_expr(op, &old, &Prov::Const(k)).map_or(Prov::Unknown, expr_prov),
                            }
                        }
                        _ => Prov::Unknown,
                    };
                    st.set(d, v);
                }
                _ => {
                    st.set(d, Prov::Unknown);
                    if writes_pair(name) {
                        st.set(d + 1, Prov::Unknown);
                    }
                    // saveexec forms also write EXEC (no provenance kept for it).
                }
            }
        }
        Enc::Sop2 => {
            let d = ins.sdst();
            let mut a = src_operand(st, ins, ins.ssrc0());
            let mut b = src_operand(st, ins, ins.ssrc1());
            if st.follow && !writes_pair(name) {
                (a, b) = (list_word(plan, a), list_word(plan, b));
            }
            // (SCC after s_add_u32: the carry out of a + b, for an s_addc_u32 to follow.)
            if name == "s_add_u32" {
                st.carry = as_expr(&a).zip(as_expr(&b));
            }
            let field = st.words.clone().and_then(|w| flat_field(&w, plan, name, &a, &b));
            let result = match (name, &a, &b) {
                _ if field.is_some() => field.unwrap_or(Prov::Unknown),
                // s_add_u32 lo, ptr_lo, const (pointer arithmetic, paired with s_addc_u32)
                ("s_add_u32", _, Prov::Const(c)) => match st.ptr(ins.ssrc0()) {
                    Some((p, bias)) => Prov::PtrLo(p, bias.wrapping_add(*c)),
                    None => match a {
                        Prov::Const(x) => Prov::Const(x.wrapping_add(*c)),
                        _ => sop2_expr(name, &a, &b).map_or(Prov::Unknown, expr_prov),
                    },
                },
                // The same with the constant first: s_getpc_b64 s[4:5];
                // s_add_u32 s4, lit, s4; s_addc_u32 s5, 0, s5 addresses a
                // table in the shader's code (descriptors built in the shader).
                ("s_add_u32", Prov::Const(c), _) => match st.ptr(ins.ssrc1()) {
                    Some((p, bias)) => Prov::PtrLo(p, bias.wrapping_add(*c)),
                    None => Prov::Unknown,
                },
                // (Only with the pointer's own high word: s_add_u32 s12, s3, 0x80; s_addc_u32
                // s13, s0, 0 pairs s3 with s0, not s4.)
                ("s_addc_u32", _, Prov::Const(0)) | ("s_addc_u32", Prov::Const(0), _) if matches!(st.get(d.saturating_sub(1)), Prov::PtrLo(..)) && st.ptr_hi_matches(d.saturating_sub(1), if matches!(b, Prov::Const(0)) { &a } else { &b }) => {
                    // s_addc_u32 hi, ptr_hi, 0 following the s_add_u32 above
                    match st.get(d.saturating_sub(1)) {
                        Prov::PtrLo(p, bias) => Prov::PtrHi(p, bias),
                        _ => Prov::Unknown,
                    }
                }
                // s_addc_u32 hi, x, y after s_add_u32 lo, a, b (a 64-bit sum of words that are
                // not a pointer and a constant: a loaded offset added to a user address): x + y
                // + the carry of a + b.
                ("s_addc_u32", _, _) => match (carry.clone(), as_expr(&a), as_expr(&b)) {
                    (Some((la, lb)), Some(x), Some(y)) => {
                        let bin = |op, x, y| Expr::Bin(op, Shared::new(x), Shared::new(y));
                        expr_prov(bin(BinOp::Add, bin(BinOp::Add, x, y), bin(BinOp::Carry, la, lb)))
                    }
                    _ => Prov::Unknown,
                },
                ("s_add_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x.wrapping_add(*y)),
                ("s_sub_u32" | "s_sub_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x.wrapping_sub(*y)),
                ("s_and_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x & y),
                ("s_or_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x | y),
                ("s_xor_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x ^ y),
                ("s_andn2_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x & !y),
                ("s_orn2_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x | !y),
                ("s_mul_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x.wrapping_mul(*y)),
                ("s_lshl_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x << (y & 31)),
                ("s_lshr_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x >> (y & 31)),
                ("s_ashr_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(((*x as i32) >> (y & 31)) as u32),
                // Bitfield mask: ((1 << size) - 1) << offset.
                ("s_bfm_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const((((1u64 << (x & 31)) - 1) as u32) << (y & 31)),
                ("s_bfe_u32", Prov::Const(x), Prov::Const(y)) => {
                    let (off, w) = (y & 31, (y >> 16) & 0x7F);
                    Prov::Const(if w == 0 { 0 } else { (((*x as u64) >> off) & ((1u64 << w.min(32)) - 1)) as u32 })
                }
                ("s_lshl1_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 1).wrapping_add(*y)),
                ("s_lshl2_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 2).wrapping_add(*y)),
                ("s_lshl3_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 3).wrapping_add(*y)),
                ("s_lshl4_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 4).wrapping_add(*y)),
                ("s_pack_ll_b32_b16", Prov::Const(x), Prov::Const(y)) => Prov::Const((x & 0xFFFF) | (y << 16)),
                ("s_andn2_b32", _, _) if thorough => {
                    let not = as_expr(&b).map(|y| Expr::Bin(BinOp::Xor, Shared::new(y), Shared::new(Expr::Leaf(Prov::Const(u32::MAX)))));
                    as_expr(&a).zip(not).map_or(Prov::Unknown, |(x, y)| expr_prov(Expr::Bin(BinOp::And, Shared::new(x), Shared::new(y))))
                }
                ("s_pack_ll_b32_b16", _, Prov::Const(0)) if st.thorough => sop2_expr("s_and_b32", &a, &Prov::Const(0xFFFF)).map_or(Prov::Unknown, expr_prov),
                // s_and_b32 hi, ptr_hi, 0xffff (address masking keeps the pointer)
                ("s_and_b32", Prov::PtrHi(p, bias), Prov::Const(0xFFFF)) => Prov::PtrHi(p.clone(), *bias),
                // s_cselect_b32 on a comparison with a constant (or the same value either way).
                ("s_cselect_b32", _, _) if a == b && a != Prov::Unknown => a.clone(),
                ("s_cselect_b32", _, _) => match (&scc, as_expr(&a), as_expr(&b)) {
                    (Some((c, x, k)), Some(t), Some(f)) => expr_prov(Expr::Select(*c, Shared::new(x.clone()), *k, Shared::new(t), Shared::new(f))),
                    _ => match (&a, &b) {
                        (Prov::Record(x), Prov::Record(y)) => x.either(y).map_or(Prov::Unknown, |w| Prov::Record(Shared::new(w))),
                        _ => Prov::Unknown,
                    },
                },
                _ => sop2_expr(name, &a, &b).map_or(Prov::Unknown, expr_prov),
            };
            if name == "s_bfm_b64" {
                // A 64-bit field mask, ((1 << size) - 1) << offset: an S#'s first two words
                // (`s_bfm_b64 s[56:57], 12, 44`: wrap, the whole LOD range).
                let mask = match (&a, &b) {
                    (Prov::Const(x), Prov::Const(y)) => Some(((1u64 << (x & 63)) - 1) << (y & 63)),
                    _ => None,
                };
                st.set(d, mask.map_or(Prov::Unknown, |m| Prov::Const(m as u32)));
                st.set(d + 1, mask.map_or(Prov::Unknown, |m| Prov::Const((m >> 32) as u32)));
                return;
            }
            if name == "s_bfe_u64" {
                // A 64-bit field of a register pair at an offset and width computed at draw time.
                let s0 = ins.ssrc0();
                let hi = if s0 < 128 { st.get(s0 + 1) } else if let Prov::Const(c) = a { Prov::Const(if (c as i32) < 0 { u32::MAX } else { 0 }) } else { Prov::Unknown };
                let parts = (as_expr(&a), as_expr(&hi), as_expr(&b));
                match parts {
                    (Some(lo), Some(hi), Some(spec)) => {
                        let half = |h| expr_prov(Expr::Bfe64(Shared::new(lo.clone()), Shared::new(hi.clone()), Shared::new(spec.clone()), h));
                        st.set(d, half(false));
                        st.set(d + 1, half(true));
                    }
                    _ => {
                        st.set(d, Prov::Unknown);
                        st.set(d + 1, Prov::Unknown);
                    }
                }
                return;
            }
            // A register pair shifted by a constant, or picked by a comparison.
            if thorough && matches!(name, "s_lshl_b64" | "s_lshr_b64" | "s_cselect_b64") {
                let high = |r: u16, low: &Prov| match low {
                    _ if r < 127 => st.get(r + 1),
                    Prov::Const(c) if r != crate::OP_LITERAL => Prov::Const(if (*c as i32) < 0 { u32::MAX } else { 0 }),
                    Prov::Const(_) => Prov::Const(0),
                    _ => Prov::Unknown,
                };
                let (ah, bh) = (high(ins.ssrc0(), &a), high(ins.ssrc1(), &b));
                let leaf = |k: u32| Shared::new(Expr::Leaf(Prov::Const(k)));
                let words = match (name, as_expr(&a).zip(as_expr(&ah)), &b) {
                    ("s_cselect_b64", Some((al, ah)), _) => as_expr(&b).zip(as_expr(&bh)).zip(scc.clone()).map(|((bl, bh), (c, x, k))| {
                        let pick = |t, f| Expr::Select(c, Shared::new(x.clone()), k, Shared::new(t), Shared::new(f));
                        (pick(al, bl), pick(ah, bh))
                    }),
                    (_, Some((al, ah)), Prov::Const(k)) if (1..32).contains(&(k & 63)) => {
                        let k = k & 63;
                        let left = name == "s_lshl_b64";
                        let (to, from) = if left { (BinOp::Shl, BinOp::Shr) } else { (BinOp::Shr, BinOp::Shl) };
                        let (near, far) = if left { (al, ah) } else { (ah, al) };
                        let alone = Expr::Bin(to, Shared::new(near.clone()), leaf(k));
                        let both = Expr::Bin(BinOp::Or, Shared::new(Expr::Bin(to, Shared::new(far), leaf(k))), Shared::new(Expr::Bin(from, Shared::new(near), leaf(32 - k))));
                        Some(if left { (alone, both) } else { (both, alone) })
                    }
                    _ => None,
                };
                let (lo, hi) = words.map_or((Prov::Unknown, Prov::Unknown), |(l, h)| (expr_prov(l), expr_prov(h)));
                st.set(d, lo);
                st.set(d + 1, hi);
                return;
            }
            st.set(d, result);
            if writes_pair(name) {
                st.set(d + 1, Prov::Unknown);
            }
        }
        Enc::Sopk => {
            let d = ins.sdst();
            match name {
                "s_movk_i32" => st.set(d, Prov::Const(ins.simm16() as i16 as i32 as u32)),
                // D = D + / * the sign-extended constant (an offset scaled and biased in place).
                "s_addk_i32" | "s_mulk_i32" => {
                    let k = Prov::Const(ins.simm16() as i16 as i32 as u32);
                    let old = st.get(d);
                    let v = match (&old, name) {
                        (Prov::Const(x), "s_addk_i32") => Prov::Const(x.wrapping_add(ins.simm16() as i16 as i32 as u32)),
                        (Prov::Const(x), _) => Prov::Const(x.wrapping_mul(ins.simm16() as i16 as i32 as u32)),
                        _ => sop2_expr(if name == "s_addk_i32" { "s_add_i32" } else { "s_mul_i32" }, &old, &k).map_or(Prov::Unknown, expr_prov),
                    };
                    st.set(d, v);
                }
                n if n.starts_with("s_cmpk_") => {}
                "s_setreg_b32" | "s_setreg_imm32_b32" => {}
                _ => st.set(d, Prov::Unknown),
            }
        }
        Enc::Smem => {
            let d = ins.sdst();
            let n: u32 = if name.ends_with("dwordx16") {
                16
            } else if name.ends_with("dwordx8") {
                8
            } else if name.ends_with("dwordx4") {
                4
            } else if name.ends_with("dwordx2") {
                2
            } else if name.ends_with("dword") {
                1
            } else {
                return; // cache control, memtime, ...
            };
            if name.starts_with("s_store") || name.starts_with("s_buffer_store") {
                return;
            }
            // gfx10: address = base + imm offset + soffset (unless null).
            let soff = ins.smem_soffset();
            let off = if soff == crate::OP_NULL {
                Some(ins.smem_offset() as u32)
            } else {
                match st.get(soff) {
                    Prov::Const(c) => Some((ins.smem_offset() as u32).wrapping_add(c)),
                    _ => None,
                }
            };
            // A run-time offset the analysis computes (draw-time expression): what the load
            // reads is known when the draw is prepared.
            let off_expr = if off.is_none() && soff != crate::OP_NULL { as_expr(&st.get(soff)) } else { None };
            // An s_load at an offset made from a record's word, on the side of a branch where that
            // word is below a value known when the draw is prepared (`bound_by`): what it reads is
            // known for each record that gets here.
            let guarded = off_expr.as_ref().filter(|e| name.starts_with("s_load") && e.record().is_some() && !force.contains(&ins.pc)).and_then(|e| st.bound_by(e, st.tags.iter().find(|t| t.0 == soff).map(|t| t.1)).map(|g| (g, e.clone())));
            let off_expr = off_expr.filter(|e| name.starts_with("s_buffer") || e.record().is_none());
            if name.starts_with("s_load") {
                match (st.ptr(ins.smem_sbase()), off) {
                    (Some((p, bias)), Some(o)) if !force.contains(&ins.pc) => {
                        let o = o.wrapping_add(bias);
                        let idx = plan.loads.iter().position(|l| l.ptr == p && l.offset == o && l.dwords == n).unwrap_or_else(|| {
                            plan.loads.push(ScalarLoad { ptr: p.clone(), offset: o, dwords: n });
                            plan.loads.len() - 1
                        });
                        plan.inst_load.insert(ins.pc, idx);
                        for k in 0..n {
                            st.set(d + k as u16, Prov::Mem(p.clone(), o + 4 * k));
                        }
                    }
                    (Some((p, bias)), _) => {
                        // Known base, dynamic offset (e.g. a loop over a constant
                        // table), or data read on the GPU (`analyze_opts`): the
                        // base is bound as a buffer and read at run time.
                        let dwords = vec![Prov::PtrLo(p.clone(), bias), Prov::PtrHi(p.clone(), bias)];
                        let extent = off.map(|o| o.saturating_add(4 * n));
                        let r = plan.resource(Resource { kind: ResKind::Global, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent, layout: TableLayout::default(), dim: 0, runtime: false, open: false, picked: false });
                        plan.inst_res.insert(ins.pc, (r, None));
                        if let Some(((c, x, limit), e)) = guarded {
                            // (The bound in the translation too: a register that holds the limit
                            // here, and the offset register's scale of the record's word.)
                            let reg = (0..108u16).find(|&r| as_expr(&st.get(r)).is_some_and(|v| v == limit));
                            if let (Some(reg), Some(k)) = (reg, scale_of(&e, &x)) {
                                plan.load_bounds.insert(ins.pc, (reg, k, c == CmpOp::Le));
                            }
                            let at = bias.wrapping_add(ins.smem_offset() as u32);
                            for k in 0..n {
                                let load = Expr::Load(p.clone(), at.wrapping_add(4 * k), Shared::new(e.clone()));
                                st.set(d + k as u16, expr_within(Expr::When(c, Shared::new(x.clone()), Shared::new(limit.clone()), Shared::new(load), None), true));
                            }
                        } else if n == 8 && off.is_none() {
                            // A T#-sized load at a run-time offset (the title's
                            // waterfall loops over a material's textures): an
                            // entry of a table from the base plus the immediate
                            // offset, the offset register selecting it (32
                            // bytes per entry; `table_extents`).
                            let at = bias.wrapping_add(ins.smem_offset() as u32);
                            plan.table_loads.insert(ins.pc, vec![Prov::PtrLo(p.clone(), at), Prov::PtrHi(p, at)]);
                            plan.table_offsets.insert(ins.pc, (0, None, st.multiple(&st.get(soff), soff)));
                            match st.ranges.iter().find(|x| x.0 == soff) {
                                Some((_, range)) => { plan.table_ranges.insert(ins.pc, *range); }
                                None => { plan.table_ranges.remove(&ins.pc); }
                            }
                            for k in 0..n {
                                st.set(d + k as u16, Prov::Table(ins.pc, k as u8));
                            }
                        } else if let Some(e) = off_expr.filter(|_| !force.contains(&ins.pc)) {
                            let at = bias.wrapping_add(ins.smem_offset() as u32);
                            for k in 0..n {
                                st.set(d + k as u16, expr_prov(Expr::Load(p.clone(), at.wrapping_add(4 * k), Shared::new(e.clone()))));
                            }
                        } else {
                            for k in 0..n {
                                st.set(d + k as u16, Prov::Unknown);
                            }
                        }
                    }
                    _ => {
                        // An address only known when the program runs (a pointer read from data:
                        // BVH instance nodes, linked lists): the shader reads it itself through
                        // the guest page table (`translate::guest_access`, `mem::gpu_smem`);
                        // pages the table does not map read 0.
                        for k in 0..n {
                            st.set(d + k as u16, Prov::Unknown);
                        }
                    }
                }
            } else if name.starts_with("s_buffer_load") {
                // V# in s[sbase:sbase+3]. What it reads is known only at run
                // time: a T# loaded this way is a table entry (ImageTable).
                let dwords: Vec<Prov> = (0..4).map(|k| st.get(ins.smem_sbase() + k)).collect();
                plan.table_loads.insert(ins.pc, dwords.clone());
                plan.table_offsets.insert(ins.pc, (ins.smem_offset() as u32, off, if off.is_some() { 1 } else { st.multiple(&st.get(soff), soff) }));
                match st.sums.iter().find(|s| s.0 == soff && off.is_none() && s.1.step >= 4 && s.1.step % 4 == 0) {
                    Some(s) => plan.table_sums.insert(ins.pc, s.1.clone()),
                    None => plan.table_sums.remove(&ins.pc),
                };
                if st.words.is_none() && !plan.made_vsharp && buffer_base(&dwords, false).is_none() && buffer_base(&dwords, true).is_some() {
                    plan.made_vsharp = true;
                }
                match buffer_words(&dwords, off, ins.smem_offset() as u32, off_expr, n, st.words.is_some()) {
                    Some(w) => plan.buffer_words.insert(ins.pc, w),
                    None => plan.buffer_words.remove(&ins.pc),
                };
                // A V# the CPU cannot resolve (built from data when the program runs, e.g. from
                // a BVH node's address): no binding; the shader reads it from the SGPRs and
                // the words through the guest page table (`translate::mem::gpu_sbuf`).
                if !dwords.iter().any(|p| matches!(p, Prov::Unknown | Prov::Table(..)) || of_record(p)) {
                    let r = plan.resource(Resource { kind: ResKind::Buffer, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent: None, layout: TableLayout::default(), dim: 0, runtime: false, open: false, picked: false });
                    plan.inst_res.insert(ins.pc, (r, None));
                }
                let followed = plan.buffer_words.get(&ins.pc).filter(|w| st.follow && !w.contains(&Prov::Unknown)).cloned();
                for k in 0..n {
                    st.set(d + k as u16, followed.as_ref().map_or(Prov::Table(ins.pc, k as u8), |w| w[k as usize].clone()));
                }
                if holds_tsharps(n as usize) && followed.is_some() {
                    st.loaded.push((d, n as u16, vec![ins.pc]));
                }
            } else {
                for k in 0..n {
                    st.set(d + k as u16, Prov::Unknown);
                }
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let base = ins.mem_srsrc();
            let dwords = (0..4).map(|k| st.get(base + k)).collect();
            let store = name.contains("_store") || name.contains("_atomic");
            let atomic = name.contains("_atomic");
            let formatted = name.contains("_format") || ins.enc == Enc::Mtbuf;
            let r = plan.resource(Resource { kind: ResKind::Buffer, dwords, written: store, read: !store || atomic, formatted, atomic, table: None, extent: None, layout: TableLayout::default(), dim: 0, runtime: false, open: false, picked: false });
            plan.inst_res.insert(ins.pc, (r, None));
        }
        // Ray intersection: its descriptor (a BVH's address and size, often built from node
        // data when the program runs) is not a binding: the translation reads what it needs
        // from the SGPRs (`translate::mem::image`).
        Enc::Mimg if name.starts_with("image_bvh") => {}
        Enc::Mimg => {
            let base = ins.mem_srsrc();
            let mut dwords: Vec<Prov> = (0..8).map(|k| st.get(base + k)).collect();
            // A 128-bit T# (R128): dwords 4-7 are 0, whatever the registers after it hold (the
            // run-time-loaded material T#s of a tiled lighting pass, beside a saved EXEC mask).
            if ins.mimg_r128() {
                dwords[4..].fill(Prov::Const(0));
            }
            let store = name.starts_with("image_store") || name.starts_with("image_atomic");
            // A T# the records of a buffer name: the table it was loaded from stays, with those
            // entries. (Known here, not at the load: engines load material data as wide as T#s.)
            if let Prov::Table(pc, _) = dwords[0] {
                plan.table_picks.remove(&pc);
            } else if of_record(&dwords[0]) {
                // (With R128 its first four words.)
                let load = record_load(&plan.buffer_words, &st.loaded, base, &dwords[..if ins.mimg_r128() { 4 } else { 8 }]);
                // (A T# an s_load read where a branch bounds a record's word, `State::bound_by`:
                // no table to bind it from. Refused, and the run that made it with it.)
                if load.is_none() && dwords.iter().any(guarded_load) {
                    plan.errors.push(format!("{:#x}: T# loaded through a pointer at a record's offset", ins.pc));
                }
                // (The pick is of the load's own offset; where in it the T# lies, the layout says.)
                if let Some((pc, first, Prov::Expr(e))) = load.and_then(|(pc, first)| Some((pc, first, plan.buffer_words.get(&pc)?.first()?.clone()))) {
                    if let Expr::Buf(l) = &*e {
                        plan.table_picks.insert(pc, (**l).clone());
                        // (Loads of the same list share a table, not their index into it: a
                        // terrain's layers, one after another.)
                        match st.loaded.iter().find(|x| x.0 + first as u16 == base).map(|x| &x.2[..]) {
                            Some(&[own]) if own != pc => {
                                plan.inst_tables.insert(ins.pc, own);
                            }
                            Some(all) if all.len() > 1 => {
                                plan.inst_tables.insert(ins.pc, ins.pc);
                                plan.joined_loads.insert(ins.pc, all.to_vec());
                            }
                            _ => {}
                        }
                        dwords = (0..8).map(|k| Prov::Table(pc, first as u8 + k)).collect();
                    }
                }
            }
            // A whole T# from one table load: an image table.
            // (Or one of several descriptors a wider load reads; a 128-bit T#, R128: its four
            // words from the load, the rest 0 above.)
            let r128 = ins.mimg_r128();
            let table = match dwords.first() {
                Some(Prov::Table(pc, _)) if store && plan.table_choices.contains_key(pc) => None,
                Some(&Prov::Table(pc, first)) if dwords.iter().enumerate().all(|(k, p)| *p == Prov::Table(pc, first + k as u8) || r128 && k >= 4 && *p == Prov::Const(0)) => plan.table_loads.get(&pc).cloned().map(|v| {
                    let (at, constant, multiple) = plan.table_offsets.get(&pc).copied().unwrap_or((0, None, 1));
                    let mut layout = TableLayout { r128, ..TableLayout::of(v.len() == 2, at, constant, first as u32, multiple) };
                    if let Some(&(lo, hi, step)) = plan.table_ranges.get(&pc).filter(|_| store) {
                        if step >= 32 && lo <= hi && (hi - lo) % step == 0 {
                            let count = (hi - lo) / step + 1;
                            if count <= crate::translate::IMAGE_TABLE_LEN {
                                layout.start = lo + 4 * first as u32;
                                layout.stride = step;
                                layout.add = if step > 32 { (lo as i32).wrapping_neg() } else { 4 * first as i32 };
                                layout.count = Some(count);
                                plan.finite_tables.insert(pc, (0..count).map(|k| lo + k * step).collect());
                            }
                        }
                    }
                    (pc, layout, v)
                }),
                _ => None,
            };
            let img = match table {
                Some((pc, layout, v)) => plan.resource(Resource { kind: ResKind::ImageTable, dwords: v, written: store, read: !store, formatted: false, atomic: false, table: Some(pc), extent: None, layout, dim: ins.mimg_dim() as u8, runtime: false, open: false, picked: false }),
                None => plan.resource(Resource { kind: ResKind::Image, dwords, written: store, read: !store, formatted: false, atomic: false, table: None, extent: None, layout: TableLayout::default(), dim: 0, runtime: false, open: false, picked: false }),
            };
            let samp = if name.starts_with("image_sample") || name.starts_with("image_gather4") || name == "image_get_lod" {
                let sb = ins.mimg_ssamp();
                // (An S# read from a buffer of descriptors: its words in memory, read as the draw
                // is prepared. Its filters, addressing and depth comparison are all in them.)
                let sd = (0..4)
                    .map(|k| match st.get(sb + k) {
                        Prov::Table(pc, i) => plan.buffer_words.get(&pc).and_then(|w| w.get(i as usize)).cloned().unwrap_or(Prov::Table(pc, i)),
                        p => p,
                    })
                    .collect();
                Some(plan.resource(Resource { kind: ResKind::Sampler, dwords: sd, written: false, read: false, formatted: false, atomic: false, table: None, extent: None, layout: TableLayout::default(), dim: 0, runtime: false, open: false, picked: false }))
            } else {
                None
            };
            plan.inst_res.insert(ins.pc, (img, samp));
        }
        Enc::Vop1 if name == "v_readfirstlane_b32" => {
            let input = st.words.as_ref().is_some_and(|w| w.reads.contains_key(&ins.pc));
            st.set(ins.vdst(), if input { Prov::Table(ins.pc, 0) } else { Prov::Unknown });
        }
        Enc::Vop3 => {
            if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc {
                // Compare result: SGPR pair in the VDST field (gfx10 v_cmpx:
                // EXEC only).
                let d = if name.starts_with("v_cmpx_") { crate::OP_EXEC_LO } else { ins.vdst() };
                st.set(d, Prov::Unknown);
                if st.mask_pairs {
                    st.set(d + 1, Prov::Unknown);
                }
            } else if ins.is_vop3b() {
                let d = ins.vop3_sdst();
                st.set(d, Prov::Unknown);
                if st.mask_pairs {
                    st.set(d + 1, Prov::Unknown);
                }
            } else if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
                st.set(ins.vdst(), Prov::Unknown);
            }
        }
        Enc::Vopc => {
            // gfx10 v_cmpx writes EXEC only (VCC keeps e.g. a descriptor
            // table pointer across it).
            let d = if name.starts_with("v_cmpx_") { crate::OP_EXEC_LO } else { ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO) };
            st.set(d, Prov::Unknown);
            if st.mask_pairs {
                st.set(d + 1, Prov::Unknown);
            }
        }
        Enc::Global if ins.flat_saddr() != crate::OP_NULL => {
            let sa = ins.flat_saddr();
            let dwords = vec![st.get(sa), st.get(sa + 1)];
            let store = name.starts_with("global_store") || name.starts_with("global_atomic");
            let atomic = name.starts_with("global_atomic");
            let r = plan.resource(Resource { kind: ResKind::Global, dwords, written: store, read: !store || atomic, formatted: false, atomic, table: None, extent: None, layout: TableLayout::default(), dim: 0, runtime: false, open: false, picked: false });
            plan.inst_res.insert(ins.pc, (r, None));
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A V# built in the shader: s_getpc_b64 plus a constant given as the
    /// first operand of s_add_u32 addresses a table in the code (cs
    /// 0x1008898d00 of PPSA01341 01.007.000).
    #[test]
    fn getpc_descriptor_with_constant_first() {
        let Some(words) = crate::title_words("getpc_table") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 0, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let r = &plan.resources[0];
        assert_eq!(r.kind, ResKind::Buffer);
        // s_getpc_b64 is at pc 0xc: the next instruction's offset.
        let pc = Ptr::Pc(0xc + 4);
        assert_eq!(r.dwords, vec![Prov::PtrLo(pc.clone(), 0x474), Prov::PtrHi(pc, 0x474), Prov::Const(16), Prov::Const(0x1000_5004)]);
    }

    /// A global load whose base is a lane's value: no error, no binding (the translation reads
    /// through the guest page table).
    #[test]
    fn global_load_with_a_computed_base() {
        // v_readfirstlane_b32 s4, v0; v_readfirstlane_b32 s5, v1;
        // global_load_dword v2, s[4:5], v3; s_endpgm
        let code = crate::decode_program(&[0x7e08_0500, 0x7e0a_0501, 0xdc30_8000, 0x0204_0003, 0xbf81_0000]).unwrap();
        assert_eq!((code[2].name(), code[2].flat_saddr()), (Some("global_load_dword"), 4));
        let plan = analyze(&code, 0, 0);
        assert!(plan.errors.is_empty() && plan.inst_res.is_empty(), "{:?}", plan.errors);
        assert!(crate::translate::guest_access(&code, &plan));
    }

    /// A 128-bit T# (MIMG R128, bit 15) is its four SGPRs; dwords 4-7 are 0, not the registers
    /// after it (which may hold a saved EXEC mask and leave the image unresolvable).
    #[test]
    fn a_128_bit_tsharp_has_four_dwords() {
        // image_load v0, v1, s[8:15] dmask:0x1 dim:1D (R128 or not); s_endpgm
        let dwords = |w0: u32| {
            let code = crate::decode_program(&[w0, 0x0002_0001, 0xBF81_0000]).unwrap();
            assert_eq!(code[0].name(), Some("image_load"));
            let plan = analyze(&code, 32, 0);
            plan.resources.iter().find(|r| r.kind == ResKind::Image).expect("an image").dwords.clone()
        };
        let user = |k: u16| Prov::User(k);
        assert_eq!(dwords(0xF000_8100), [user(8), user(9), user(10), user(11), Prov::Const(0), Prov::Const(0), Prov::Const(0), Prov::Const(0)]);
        assert_eq!(dwords(0xF000_0100), (8..16).map(user).collect::<Vec<_>>());
    }

    /// T#s that are members of structures: the multiplication that makes the load's offset
    /// names the structure's size, and a load of 16 dwords holds two T#s, each a table of its
    /// own (a cascade's two shadow textures, structures of 0x1b8 bytes).
    #[test]
    fn image_tables_in_structures() {
        // s_mul_i32 s86, s83, 0x1b8; s_buffer_load_dwordx16 s[0:15], s[36:39], 0x0 + s86;
        // image_sample_lz v7, [v12], s[0:7], s[32:35]; image_sample_lz v11, [v12], s[8:15], ...
        let words = [0x9356ff53, 0x1b8, 0xf4300012, 0xac000000, 0xf09c0108, 0x0100070c, 0xf09c0108, 0x01020b0c, 0xbf810000];
        let tables = |words: &[u32]| -> Vec<TableLayout> {
            let plan = analyze(&crate::decode_program(words).unwrap(), 32, 8);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).map(|r| r.layout).collect()
        };
        let at = |start, stride, add, count| TableLayout { start, stride, add, count, r128: false };
        assert_eq!(tables(&words), [at(0, 0x1b8, 0, None), at(32, 0x1b8, 0, None)]);
        // The same loads 0x28 bytes into the structure.
        let mut inner = words;
        inner[3] += 0x28;
        assert_eq!(tables(&inner), [at(0x28, 0x1b8, -0x28, None), at(0x48, 0x1b8, -0x28, None)]);
        // An offset of unknown origin: T#s one after the other.
        let mut unknown = words.to_vec();
        unknown.drain(..2);
        assert_eq!(tables(&unknown), [at(0, 32, 0, None), at(0, 32, 32, None)]);
        // A constant offset (no offset register): that entry alone.
        unknown[1] = 0xfa000148;
        assert_eq!(tables(&unknown), [at(0x148, 32, -0x148, Some(1)), at(0x168, 32, -0x148, Some(1))]);
        // 128-bit T#s (R128, a decal list's records): the same tables, entries of four words.
        let mut r128 = words;
        r128[4] |= 1 << 15;
        r128[6] |= 1 << 15;
        let wide = |l: TableLayout| TableLayout { r128: true, ..l };
        assert_eq!(tables(&r128), [wide(at(0, 0x1b8, 0, None)), wide(at(32, 0x1b8, 0, None))]);
        // Four-word descriptors in records of 0x3f8 bytes, not packed eight-word T#s.
        // One load of four words at 0x80 in each record; adjacent fields are not image words.
        let record = [0x9356ff53, 0x3f8, 0xf4280012, 0xac000080, 0xf09c8108, 0x0100070c, 0xbf810000];
        assert_eq!(tables(&record), [wide(at(0x80, 0x3f8, -0x80, None))]);
    }

    /// An S# read from a buffer of descriptors (an engine's sampler block): its words lie behind
    /// the V#'s address, stride bits cleared, at the load's constant offset, or at an offset made
    /// from user data. One picked by a lane's value stays a default S#.
    #[test]
    fn samplers_in_a_buffer_of_descriptors() {
        // s_load_dwordx8 s[0:7], s[8:9], 0x0; s_load_dwordx4 s[36:39], s[8:9], 0x40;
        // s_buffer_load_dwordx4 s[32:35], s[36:39], 0x20; image_sample_lz v7, [v12], s[0:7], s[32:35]
        let words = [0xf40c0004, 0xfa000000, 0xf4080904, 0xfa000040, 0xf4280812, 0xfa000020, 0xf09c0108, 0x0100070c, 0xbf810000];
        let sampler = |words: &[u32]| {
            let plan = analyze(&crate::decode_program(words).unwrap(), 8, 8);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            plan.resources.iter().find(|r| r.kind == ResKind::Sampler).unwrap().dwords.clone()
        };
        let base = Ptr::Base(Shared::new(Ptr::User(0)), 0x40);
        assert_eq!(sampler(&words), (0..4).map(|k| Prov::Mem(base.clone(), 0x20 + 4 * k)).collect::<Vec<_>>());
        // The offset in user data 4 (s12): 0 past the end of the buffer.
        let mut user = words;
        user[5] = 0x1800_0020;
        let word = |o| Prov::Mem(Ptr::User(0), o);
        let load = |k: u32| BufLoad { base: base.clone(), word1: word(0x44), records: word(0x48), at: 0x20 + 4 * k, reg: Expr::Leaf(Prov::User(4)) };
        let at = |k: u32| Prov::Expr(Shared::new(Expr::Buf(Shared::new(load(k)))));
        assert_eq!(sampler(&user), (0..4).map(at).collect::<Vec<_>>());
        // v_readfirstlane_b32 s12, v0 before it: known only when the program runs.
        let mut lane = vec![0x7e18_0500];
        lane.extend(user);
        assert_eq!(sampler(&lane), DEFAULT_SAMPLER.map(Prov::Const));
    }

    /// The texture of a material: its index, 16 bits in a buffer of materials at the offset the
    /// draw's constants name, picks a T# from the array of all textures. The plan has that one
    /// image, resolved as the draw is prepared, not the array's first entries; past the array's
    /// end its T# is null. An index a lane picks leaves the table.
    #[test]
    fn a_material_index_names_one_texture() {
        // s_buffer_load_dword s16, s[0:3], s12; s_pack_ll_b32_b16 s16, s16, 0; s_lshl_b32 s16, s16, 5;
        // s_buffer_load_dwordx8 s[20:27], s[4:7], s16; image_load v30, [v38], s[20:27]; s_endpgm
        let words = [0xf4200400, 0x1800_0000, 0x9910_8010, 0x8f10_8510, 0xf42c_0502, 0x2000_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 16, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert!(!plan.resources.iter().any(|r| r.kind == ResKind::ImageTable), "{:?}", plan.resources);
        let image = plan.resources.iter().find(|r| r.kind == ResKind::Image).unwrap();
        // Materials at 0x1000, textures (stride 32, 300 of them) at 0x8000; s12 the offset 0x10.
        let mut user = [0u32; 16];
        user[..8].copy_from_slice(&[0x1000, 16 << 16, 8, 0, 0x8000, 32 << 16, 300, 0]);
        user[12] = 0x10;
        let mut mem: HashMap<u64, u32> = (0..8).map(|k| (0x8000 + 200 * 32 + 4 * k as u64, 0x100 + k)).collect();
        let t = |mem: &HashMap<u64, u32>| -> Vec<Option<u32>> {
            image.dwords.iter().map(|p| if let Prov::Expr(e) = p { e.eval(&mut Mem { user: &user, mem }) } else { panic!("{p:?}") }).collect()
        };
        mem.insert(0x1010, 0x7_0000 | 200);
        assert_eq!(t(&mem), (0..8).map(|k| Some(0x100 + k)).collect::<Vec<_>>());
        mem.insert(0x1010, 300);
        assert_eq!(t(&mem), [Some(0); 8]);
        // v_readfirstlane_b32 s16, v0 in place of the index's load.
        let mut lane = vec![0x7e20_0500];
        lane.extend(&words[2..]);
        let plan = analyze(&crate::decode_program(&lane).unwrap(), 16, 0);
        assert_eq!(plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).count(), 1);
    }

    #[test]
    fn finite_bitfield_offsets_name_written_table_entries() {
        let program = |shift: u32, overwrite: u8| {
            let mut w = vec![sop2("s_bfe_u32", 64, 107, LIT), 0x50010,
                sop2("s_lshl_b32", 27, 64, 128 + shift)];
            // SOPK s_addk_i32 s27, 0x830.
            let op = op_of(crate::tables::SOPK, "s_addk_i32");
            w.push(0xb0000000 | op << 23 | 27 << 16 | 0x830);
            match overwrite {
                1 => w.push(sop1("s_mov_b32", 27, 107)),
                // VOP3 compare explicitly names s27 as its scalar destination.
                2 => w.extend([0xd4c2001b, 0x00020300]),
                // The high word of a wide result overwrites s27 too.
                3 => w.push(sop1("s_mov_b64", 26, 106)),
                4 => w.extend(smem("s_memtime", 26, 0, None, 0)),
                // M0 can name s27 even though SDST itself is not s27.
                5 => w.push(sop1("s_movreld_b32", 20, 107)),
                6 => w.push(sop1("s_bitreplicate_b64_b32", 26, 107)),
                // A write to the next word does not write the offset itself.
                7 => w.push(sop1("s_mov_b32", 28, 107)),
                _ => {}
            }
            w.extend(smem("s_load_dwordx8", 20, 0, Some(27), 0));
            w.extend([0xf020_0708, 0x0005_000c, 0xbf81_0000]);
            analyze(&crate::decode_program(&w).unwrap(), 2, 0)
        };
        for p in [program(5, 0), program(5, 7)] {
            let (r, t) = p.resources.iter().enumerate().find(|(_, r)| r.kind == ResKind::ImageTable).unwrap();
            assert!(t.written);
            assert_eq!(p.finite_tables[&t.table.unwrap()], (0..32).map(|k| 0x830 + 32 * k).collect::<Vec<_>>());
            assert_eq!((t.layout.start, t.layout.stride, t.layout.count), (0x830, 32, Some(32)));
            assert!(crate::translate::pick_info_offset(&p, r).is_some());
        }
        // Overflow and an unsupported replacement must never invent a finite list.
        for p in [program(31, 0), program(5, 1), program(5, 2), program(5, 3), program(5, 4), program(5, 5), program(5, 6)] {
            assert!(p.resources.iter().filter(|r| r.kind == ResKind::ImageTable).all(|r| r.layout.count.is_none()));
        }
    }

    #[test]
    fn finite_offset_ranges_do_not_survive_conflicting_paths() {
        // Each path writes a different finite bitfield range to s64. At their
        // join an unknown value must remain unknown, rather than taking one path.
        let mut w = vec![sopc("s_cmp_eq_u32", 107, 128), 0xbf850003,
            sop2("s_bfe_u32", 64, 107, LIT), 0x50010, 0xbf820002,
            sop2("s_bfe_u32", 64, 107, LIT), 0x60010,
            sop2("s_lshl_b32", 27, 64, 133)];
        w.extend(smem("s_load_dwordx8", 20, 0, Some(27), 0));
        w.extend([0xf020_0708, 0x0005_000c, 0xbf81_0000]);
        let p = analyze(&crate::decode_program(&w).unwrap(), 2, 0);
        assert!(p.finite_tables.is_empty());
    }

    #[test]
    fn masked_descriptor_copies_form_one_readonly_table() {
        let program = |escape: bool, corrupt: bool, damage: &[u32], interior: bool| {
            let vop = |name, d: u32, a: u32| 0x7e00_0000 | d << 17 | op_of(crate::tables::VOP1, name) << 9 | a;
            let mut w = vec![sop1("s_mov_b64", 106, 8), sop1("s_and_saveexec_b64", 12, 106)];
            w.extend(smem("s_buffer_load_dwordx8", 20, 0, None, 0));
            w.extend_from_slice(damage);
            for k in 0..8 { w.push(vop("v_mov_b32", 17 + k, 20 + k)); }
            w.push(sop1("s_and_saveexec_b64", 14, 16));
            w.extend(smem("s_buffer_load_dwordx8", 20, 0, None, 64));
            w.extend_from_slice(damage);
            for k in 0..8 {
                if k == 3 {
                    w.push(sop2("s_xor_b32", 10, 8, 9));
                    // The already-copied first words can be reused by scalar
                    // compares while the remaining descriptor words stay live.
                    w.push(sop1("s_mov_b32", 20, 128));
                    w.push(sop1("s_mov_b32", 21, 128));
                }
                w.push(vop("v_mov_b32", 17 + k, 20 + k));
            }
            w.push(sop1("s_mov_b64", 126, if escape { 12 } else { 14 }));
            if corrupt { w.push(vop("v_mov_b32", 18, crate::OP_VGPR0 as u32)); }
            if interior { w.push(0xbf82_0001); } // branch over the first word
            for k in 0..8 { w.push(vop("v_readfirstlane_b32", 4 + k, crate::OP_VGPR0 as u32 + 17 + k)); }
            w.extend([0xf09c_0108, 0x00e1_0000, 0xbf81_0000]);
            let code = crate::decode_program(&w).unwrap();
            let pc = code.iter().find(|i| i.enc == Enc::Mimg).unwrap().pc;
            let plan = analyze_opts(&code, 32, 0, false, false);
            let r = plan.inst_res[&pc].0;
            (plan.resources[r].kind, plan.resources[r].dwords.clone())
        };
        let (kind, _) = program(false, false, &[], false);
        assert_eq!(kind, ResKind::ImageTable, "eight complete descriptor words, replaced only in subsets of their initialized lanes");
        // Lanes outside the first initialization and a partially replaced word
        // must not be admitted as one of the complete descriptor choices.
        assert_ne!(program(true, false, &[], false).0, ResKind::ImageTable);
        assert_ne!(program(false, true, &[], false).0, ResKind::ImageTable);
        assert_ne!(program(false, false, &[], true).0, ResKind::ImageTable);
        // Relative destinations, and the high word of otherwise unsupported
        // wide writers, must erase their old scalar load provenance.
        for damage in [
            vec![sop1("s_movreld_b32", 20, 0)],
            vec![sop1("s_bitreplicate_b64_b32", 19, 0)],
        ] {
            assert_ne!(program(false, false, &damage, false).0, ResKind::ImageTable);
        }

    }

    #[test]
    fn independently_selected_scalar_descriptor_words_are_not_whole_choices() {
        let vop = |name, d: u32, a: u32| 0x7e00_0000 | d << 17 | op_of(crate::tables::VOP1, name) << 9 | a;
        let mut w = vec![sop1("s_mov_b64", 106, 8), sop1("s_and_saveexec_b64", 12, 106)];
        w.extend(smem("s_buffer_load_dwordx8", 20, 0, None, 0));
        w.extend(smem("s_buffer_load_dwordx8", 32, 0, None, 64));
        // Word0 and words1..7 select independently. Every word has the same
        // possible {A,B} sources, yet a mixed eight-word descriptor is possible.
        for (first, count, condition) in [(0, 1, 8), (1, 7, 9)] {
            w.push(sopc("s_cmp_eq_u32", condition, 128));
            let choose = w.len(); w.push(0xbf85_0000);
            for k in first..first + count { w.push(sop1("s_mov_b32", 48 + k, 20 + k)); }
            let join = w.len(); w.push(0xbf82_0000);
            let other = w.len();
            for k in first..first + count { w.push(sop1("s_mov_b32", 48 + k, 32 + k)); }
            let end = w.len();
            w[choose] |= (other - choose - 1) as u32;
            w[join] |= (end - join - 1) as u32;
        }
        for k in 0..8 { w.push(vop("v_mov_b32", 17 + k, 48 + k)); }
        for k in 0..8 { w.push(vop("v_readfirstlane_b32", 4 + k, crate::OP_VGPR0 as u32 + 17 + k)); }
        w.extend([0xf09c_0108, 0x00e1_0000, 0xbf81_0000]);
        let code = crate::decode_program(&w).unwrap();
        let plan = analyze(&code, 32, 0);
        assert!(plan.table_choices.is_empty(), "independently selected words are not one complete descriptor");
        assert!(!plan.resources.iter().any(|r| r.kind == ResKind::ImageTable));
    }

    #[test]
    fn descriptor_waterfall_cmpx_preserves_its_saved_vcc_mask() {
        let op = op_of(crate::tables::VOPC, "v_cmpx_eq_u32");
        let code = crate::decode_program(&[0x7c00_0000 | op << 17 | 17 << 9 | 4]).unwrap();
        let ins = &code[0];
        assert_eq!(ins.base_name(), Some("v_cmpx_eq_u32"));
        assert!(!crate::translate::may_write_sgpr_word(ins, crate::OP_VCC_LO));
        assert!(!crate::translate::may_write_sgpr_word(ins, crate::OP_VCC_HI));
        assert!(crate::translate::may_write_sgpr_word(ins, crate::OP_EXEC_LO));
        assert!(crate::translate::may_write_sgpr_word(ins, crate::OP_EXEC_HI));
    }

    #[test]
    fn complete_descriptor_assignment_covers_an_initially_unknown_mask() {
        let vop = |name, d: u32, a: u32| 0x7e00_0000 | d << 17 | op_of(crate::tables::VOP1, name) << 9 | a;
        for escape in [false, true] {
            let mut w = vec![sop1("s_mov_b64", 12, 126), sop2("s_cselect_b64", 126, 8, 10)];
            w.extend(smem("s_buffer_load_dwordx8", 20, 0, None, 0));
            for k in 0..8 { w.push(vop("v_mov_b32", 17 + k, 20 + k)); }
            if escape { w.push(sop1("s_mov_b64", 126, 12)); }
            for k in 0..8 { w.push(vop("v_readfirstlane_b32", 4 + k, crate::OP_VGPR0 as u32 + 17 + k)); }
            w.extend([0xf09c_0108, 0x00e1_0000, 0xbf81_0000]);
            let code = crate::decode_program(&w).unwrap();
            let plan = analyze(&code, 32, 0);
            assert_eq!(plan.resources.iter().any(|r| r.kind == ResKind::ImageTable), !escape);
        }
    }

    /// An array of structures with the T#s a workgroup writes, by its number: each is an entry.
    #[test]
    fn a_workgroup_number_picks_the_images_written() {
        // s_mul_i32 s12, s4, 0x94; s_buffer_load_dwordx8 s[20:27], s[0:3], s12 (+ 0x20);
        // image_store v0, [v12], s[20:27] dmask:7 dim:1; s_endpgm
        let program = |before: &[u32]| {
            let mut w = before.to_vec();
            w.extend([sop2("s_mul_i32", 12, 4, LIT), 0x94]);
            w.extend(smem("s_load_dword", 11, 0, None, 0x30)); // (beside the offset, not over it)
            w.extend(smem("s_buffer_load_dwordx8", 20, 0, Some(12), 0x20));
            w.extend([0xf020_0708, 0x0005_000c, 0xbf81_0000]);
            analyze(&crate::decode_program(&w).unwrap(), 4, 0)
        };
        let plan = program(&[]);
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).expect("a table");
        assert!(plan.resources[r].written && plan.table_picks.is_empty(), "{:?}", plan.resources);
        assert_eq!(plan.group_tables.values().collect::<Vec<_>>(), [&4]);
        assert_eq!((plan.resources[r].layout.stride, plan.resources[r].layout.first()), (0x94, 0));
        assert!(crate::translate::pick_info_offset(&plan, r).is_some());
        // The register holds something else by then: not the workgroup's number.
        let plan = program(&[sop1("s_mov_b32", 4, 129)]);
        assert!(plan.group_tables.is_empty());
    }

    /// The texture of an instance's material, the instance known by pixel alone: the table stays,
    /// with the load's offset as a value of each record of the instances' buffer.
    #[test]
    fn instance_records_pick_textures() {
        // buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; v_readfirstlane_b32 s12, v8;
        // s_lshr_b32 s12, s12, 18; s_lshl_b32 s12, s12, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s12;
        // image_load v30, [v38], s[20:27]; s_endpgm
        let words = [0xe030_2008, 0x8000_080e, 0x7e18_0508, 0x900c_920c, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let pick = &plan.table_picks[&plan.resources[r].table.unwrap()];
        assert_eq!(pick.reg.record(), Some(&RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 8, step: 0, from: Prov::Const(0), first: Prov::Const(0), most: LIST }));
        assert_eq!(pick.base, Ptr::Pair(4, 5, 0));
        assert_eq!(crate::translate::pick_info_offset(&plan, r), Some(crate::translate::lod_info_offset(&plan) + crate::translate::IMAGE_TABLE_LEN));
        // The index in material data that a load as wide as a T# reads, s_buffer_load_dwordx8
        // s[40:47], s[4:7], s12 ahead of s_lshl_b32 s12, s41, 5: the load of the T# alone is a table.
        let mut wide = words.to_vec();
        wide.splice(4..5, [0xf42c_0a02, 0x1800_0000, 0x8f0c_8529]);
        let plan = analyze(&crate::decode_program(&wide).unwrap(), 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.table_picks.len(), 1);
        let pick = &plan.table_picks[&plan.resources.iter().find_map(|r| r.table).unwrap()];
        assert!(matches!(&pick.reg, Expr::Bin(BinOp::Shl, a, _) if matches!(&**a, Expr::Buf(l) if l.at == 4 && l.reg.record().is_some())), "{:?}", pick.reg);
        // The register written again in between: nothing known of it.
        let mut other = words.to_vec();
        other.insert(2, 0x7e10_0280); // v_mov_b32 v8, 0
        let plan = analyze(&crate::decode_program(&other).unwrap(), 8, 0);
        assert!(plan.table_picks.is_empty());
    }

    /// Two indices loaded next to each other, each read back in a loop of its own after samples
    /// into the registers before them (GTA VI's terrain layers); by index, and by byte offset.
    #[test]
    fn indices_outlive_loads_into_other_registers() {
        // buffer_load_dword v11, v14, s[0:3], 0 offset:8 idxen; buffer_load_dword v10, (the same) offset:12;
        // L: v_readfirstlane_b32 s12, v11; s_lshl_b32 s12, s12, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s12;
        // image_load v8, [v38], s[20:27] dmask:0x7; s_cbranch_execnz L; s_endpgm
        for (by, step) in [(0x2000, 0), (0x1000, 4)] {
            let words = |dmask: u32| [0xe030_0008 | by, 0x8000_0b0e, 0xe030_000c | by, 0x8000_0a0e, 0x7e18_050b, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0008 | dmask << 8, 0x0005_0826, 0xbf89_fff9, 0xbf81_0000];
            let plan = analyze(&crate::decode_program(&words(7)).unwrap(), 8, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            let pick = &plan.table_picks[&plan.resources.iter().find_map(|r| r.table).unwrap()];
            assert_eq!(pick.reg.record(), Some(&RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 8, step, from: Prov::Const(0), first: Prov::Const(0), most: LIST }));
            // A sample of four components writes v11 too: nothing known of it the second time.
            assert!(analyze(&crate::decode_program(&words(15)).unwrap(), 8, 0).table_picks.is_empty());
        }
    }

    /// A material's list of textures in a pool of all of them: it starts where a word of the draw
    /// says, and the index into it is known to the running program alone (GTA VI).
    #[test]
    fn a_list_starts_where_the_draw_says() {
        // v_readfirstlane_b32 s12, v8; s_lshl4_add_u32 s12, s12, s14; s_buffer_load_dword s12, s[0:3], 0x790 + s12;
        // s_lshl_b32 s12, s12, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s12; image_load v30, [v38], s[20:27]; s_endpgm
        let words = [0x7e18_0508, 0x988c_0e0c, 0xf420_0300, 0x1800_0790, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 16, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let pick = &plan.table_picks[&plan.resources.iter().find_map(|r| r.table).expect("a table")];
        let word = RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 0x790, step: 16, from: Prov::User(14), first: Prov::Const(0), most: LIST };
        assert_eq!(pick.reg.record(), Some(&word));
        // In a pool of 1 MB: from the start on, and no further than such lists go.
        assert_eq!((word.count(0, 1 << 20, 0x4000), word.place(2, 0, 1 << 20, 0x4000)), (32, Some(0x47B0)));
        assert_eq!(word.count(0, 0x4800, 0x4000), 7);
    }

    /// A dispatch's jobs, each with the index of the buffer its results go to: the V# of the first
    /// job is bound, and the output is written as any buffer is.
    #[test]
    fn a_buffer_named_by_a_job_is_written() {
        // v_add_u32 v14, s8, v1; buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; v_and_b32 v9, 0xffffff, v8;
        // v_readfirstlane_b32 s12, v9; s_lshl_b32 s12, s12, 4; s_buffer_load_dwordx4 s[20:23], s[4:7], s12;
        // buffer_store_dword (or buffer_load_dword) v3, v4, s[20:23], 0 idxen; s_endpgm
        let plan = |op: u32| {
            let words = [0x4a1c_0208, 0xe030_2008, 0x8000_080e, 0x3612_10ff, 0x00ff_ffff, 0x7e18_0509, 0x8f0c_840c, 0xf428_0502, 0x1800_0000, op, 0x8005_0304, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
            assert_eq!((names[0], names[2], names[5]), ("v_add_u32", "v_and_b32", "s_buffer_load_dwordx4"), "{names:?}");
            analyze(&code, 9, 0)
        };
        let p = plan(0xe070_2000);
        assert!(p.errors.is_empty(), "{:?}", p.errors);
        let r = p.resources.iter().find(|r| r.written).unwrap();
        assert!(r.picked && !r.runtime, "{r:?}");
        let Prov::Expr(e) = &r.dwords[0] else { panic!("{r:?}") };
        let Expr::Buf(l) = &**e else { panic!("{r:?}") };
        assert_eq!(l.reg.record().map(|w| (w.at, &w.first)), Some((8, &Prov::User(8))));
        // (One that is read is read through each lane's own V#.)
        let p = plan(0xe030_2000);
        assert!(p.resources.iter().any(|r| r.runtime && r.read) && !p.resources.iter().any(|r| r.picked), "{:?}", p.resources);
    }

    /// Loads through an address write as many registers as their names say.
    #[test]
    fn loads_write_the_registers_they_name() {
        // global_load_dword v11, v10 (64 bits), null; global_load_dwordx3 v11, v10, null
        for (word, n) in [(0xdc30_8000u32, 1), (0xdc3c_8000, 3)] {
            let code = crate::decode_program(&[word, 0x0b7d_000a, 0xbf81_0000]).unwrap();
            assert!(code[0].enc == Enc::Global, "{:?}", code[0].name());
            let written: Vec<u16> = (8..20).filter(|v| written_vgprs(&code[0]).contains(v)).collect();
            assert_eq!(written, (11..11 + n).collect::<Vec<_>>(), "{:?}", code[0].name());
        }
    }

    /// Two loads from one list of textures at different indices, both before their image
    /// instructions: one table, each instruction with the index of its own load.
    #[test]
    fn loads_of_one_list_keep_their_indices() {
        // buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; v_readfirstlane_b32 s12, v8; s_lshl_b32 s12, s12, 5;
        // s_buffer_load_dwordx8 s[20:27], s[4:7], s12; (the same with v15 and s[28:35];)
        // image_load v30, [v38], s[20:27]; image_load v30, [v38], s[28:35]; s_endpgm
        let words = [
            0xe030_2008, 0x8000_080e, 0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xe030_2008, 0x8000_080f, 0x7e18_0508, 0x8f0c_850c, 0xf42c_0702, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xf000_0708,
            0x0007_1e26, 0xbf81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).count(), 1);
        let loads: Vec<u32> = code.iter().filter(|i| i.base_name() == Some("s_buffer_load_dwordx8")).map(|i| i.pc).collect();
        let images: Vec<u32> = code.iter().filter(|i| i.enc == Enc::Mimg).map(|i| i.pc).collect();
        assert_eq!(plan.resources.iter().find_map(|r| r.table), Some(loads[0]));
        assert_eq!((plan.inst_tables.get(&images[0]), plan.inst_tables.get(&images[1])), (None, Some(&loads[1])));
    }

    /// The second T# copied to other registers: its copy keeps its index too.
    #[test]
    fn a_copied_texture_keeps_its_index() {
        // `loads_of_one_list_keep_their_indices`, then s_mov_b64 s[40:41], s[28:29] and so on; the
        // second image_load from s[40:47].
        let mut words = vec![0xe030_2008, 0x8000_080e, 0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xe030_2008, 0x8000_080f, 0x7e18_0508, 0x8f0c_850c, 0xf42c_0702, 0x1800_0000];
        words.extend((0..4).map(|k| sop1("s_mov_b64", 40 + 2 * k, 28 + 2 * k)));
        words.extend([0xf000_0708, 0x0005_1e26, 0xf000_0708, 0x000a_1e26, 0xbf81_0000]);
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let loads: Vec<u32> = code.iter().filter(|i| i.base_name() == Some("s_buffer_load_dwordx8")).map(|i| i.pc).collect();
        let images: Vec<u32> = code.iter().filter(|i| i.enc == Enc::Mimg).map(|i| i.pc).collect();
        assert_eq!((plan.inst_tables.get(&images[0]), plan.inst_tables.get(&images[1])), (None, Some(&loads[1])));
    }

    /// A decal's record of 1,016 bytes with several 128-bit T#s: one read by a load of four dwords,
    /// two by one of sixteen. Each is a table of its own with the records' entries, at the T#'s
    /// place in its load; without `record_textures` each is one image.
    #[test]
    fn textures_of_a_record_are_tables_whatever_their_load() {
        // buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; v_readfirstlane_b32 s12, v8; s_mul_i32 s12, s12, 0x3f8;
        // s_buffer_load_dwordx16 s[20:35], s[4:7], 0x40 + s12; s_buffer_load_dwordx4 s[40:43], s[4:7], 0x128 + s12;
        // image_load v30, [v38], s[24:27] r128; image_load v30, [v38], s[28:31] r128; image_load v30, [v38], s[40:43] r128
        let words = [
            0xe030_2008, 0x8000_080e, 0x7e18_0508, sop2("s_mul_i32", 12, 12, 255), 0x3f8, 0xf430_0502, 0x1800_0040, 0xf428_0a02, 0x1800_0128, 0xf000_8708, 0x0006_1e26, 0xf000_8708, 0x0007_1e26,
            0xf000_8708, 0x000a_1e26, 0xbf81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().filter_map(|i| i.name()).collect();
        assert_eq!(names[3..6], ["s_buffer_load_dwordx16", "s_buffer_load_dwordx4", "image_load"]);
        let images = |plan: &Plan, kind| plan.resources.iter().filter(|r| r.kind == kind).count();
        let plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!((images(&plan, ResKind::ImageTable), images(&plan, ResKind::Image)), (3, 0));
        let tables: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).map(|r| (r.table.unwrap(), r.layout.first(), r.layout.stride, r.layout.r128)).collect();
        assert_eq!(tables, [(code[3].pc, 16, 0x3f8, true), (code[3].pc, 32, 0x3f8, true), (code[4].pc, 0, 0x3f8, true)]);
        // The picks are of the loads' own offsets.
        assert_eq!((plan.table_picks[&code[3].pc].at, plan.table_picks[&code[4].pc].at), (0x40, 0x128));
        RECORD_TEXTURES_TEST.with(|c| c.set(Some(false)));
        let plan = analyze(&code, 8, 0);
        RECORD_TEXTURES_TEST.with(|c| c.set(None));
        assert_eq!((images(&plan, ResKind::ImageTable), images(&plan, ResKind::Image)), (0, 3));
    }

    /// `loads_of_one_list_keep_their_indices` for 128-bit T#s in loads of four dwords, the second
    /// also copied to other registers.
    #[test]
    fn short_loads_of_one_list_keep_their_indices() {
        for copied in [false, true] {
            let mut words = vec![0xe030_2008, 0x8000_080e, 0x7e18_0508, 0x8f0c_850c, 0xf428_0502, 0x1800_0000, 0xe030_2008, 0x8000_080f, 0x7e18_0508, 0x8f0c_850c, 0xf428_0702, 0x1800_0000];
            if copied {
                words.extend((0..2).map(|k| sop1("s_mov_b64", 40 + 2 * k, 28 + 2 * k)));
            }
            words.extend([0xf000_8708, 0x0005_1e26, 0xf000_8708, if copied { 0x000a_1e26 } else { 0x0007_1e26 }, 0xbf81_0000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze(&code, 8, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            let loads: Vec<u32> = code.iter().filter(|i| i.base_name() == Some("s_buffer_load_dwordx4")).map(|i| i.pc).collect();
            let images: Vec<u32> = code.iter().filter(|i| i.enc == Enc::Mimg).map(|i| i.pc).collect();
            assert_eq!(plan.resources.iter().filter_map(|r| r.table).collect::<Vec<_>>(), [loads[0]]);
            assert_eq!((plan.inst_tables.get(&images[0]), plan.inst_tables.get(&images[1])), (None, Some(&loads[1])));
        }
    }

    /// The T# of one list loaded on both sides of a branch, each at an index of its own: the image
    /// instruction after the join takes the index of the load that ran.
    #[test]
    fn a_join_of_two_loads_keeps_both_indices() {
        // s_cbranch_scc0 B; A: (as `loads_of_one_list_keep_their_indices`, the record of v14); s_branch J; B: (that of
        // v15, into the same registers); J: image_load v30, [v38], s[20:27]; s_endpgm
        let side = |v: u32| [0xe030_2008, 0x8000_0800 | v, 0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000];
        let words = [&[0xbf84_0007][..], &side(14), &[0xbf82_0006], &side(15), &[0xf000_0708, 0x0005_1e26, 0xbf81_0000]].concat();
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let loads: Vec<u32> = code.iter().filter(|i| i.base_name() == Some("s_buffer_load_dwordx8")).map(|i| i.pc).collect();
        let image = code.iter().find(|i| i.enc == Enc::Mimg).unwrap().pc;
        assert_eq!((plan.table_picks.len(), loads.len()), (1, 2));
        assert_eq!((plan.joined_loads.get(&image), plan.inst_tables.get(&image)), (Some(&loads), Some(&image)));
    }

    /// A record's word that a masked move puts in some lanes is not what the first lane holds once
    /// the others are back on; read while they are off, it is.
    #[test]
    fn words_moved_in_some_lanes_stay_there() {
        // buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; s_and_saveexec_b64 s[30:31], vcc; v_mov_b32 v9, v8;
        // (s_mov_b64 exec, s[30:31];) v_readfirstlane_b32 s12, v9; s_lshl_b32 s12, s12, 5;
        // s_buffer_load_dwordx8 s[20:27], s[4:7], s12; image_load v30, [v38], s[20:27]; s_endpgm
        for back in [false, true] {
            let mut words = vec![0xe030_2008, 0x8000_080e, sop1("s_and_saveexec_b64", 30, 106), 0x7e12_0308];
            if back {
                words.push(sop1("s_mov_b64", 126, 30));
            }
            words.extend([0x7e18_0509, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000]);
            let plan = analyze(&crate::decode_program(&words).unwrap(), 8, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert_eq!(plan.table_picks.is_empty(), back);
        }
    }

    /// A default, a record's word over it in some lanes, then only the lanes without the default:
    /// the word again. Compared with another constant it is not.
    #[test]
    fn lanes_tested_for_a_default_have_the_word() {
        // v_mov_b32 v9, -1; buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; s_and_saveexec_b64 s[30:31], vcc;
        // v_mov_b32 v9, v8; s_mov_b64 exec, s[30:31]; v_cmp_ne_u32 vcc, K, v9; s_and_b64 exec, exec, vcc; then as above.
        for (k, other, known) in [(193, false, true), (128, false, false), (193, true, false)] {
            let cmp = 0x7c00_0000 | (op_of(crate::tables::VOPC, "v_cmp_lg_u32") << 17) | 9 << 9 | k;
            // (With another value in some lanes first, v_mov_b32 v9, v20: the test may pass those.)
            let first = if other { 0x7e12_0314 } else { 0xbf80_0000 };
            let words = [
                0x7e12_02c1, 0xe030_2008, 0x8000_080e, sop1("s_and_saveexec_b64", 30, 106), first, 0x7e12_0308, sop1("s_mov_b64", 126, 30), cmp, 0x87fe_6a7e, 0x7e18_0509, 0x8f0c_850c, 0xf42c_0502,
                0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[7].name(), Some("s_and_b64"));
            let plan = analyze(&code, 8, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert_eq!(!plan.table_picks.is_empty(), known);
        }
    }

    /// The same in a loop over the values of the lanes, which ends with the EXEC of before it: the
    /// word is still the first lane's after it, and after a compare of it has narrowed EXEC.
    #[test]
    fn words_of_records_outlast_a_loop_over_the_lanes() {
        // buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; s_mov_b64 s[28:29], exec;
        // L: v_readfirstlane_b32 vcc_lo, v8; v_cmp_eq_u32 vcc, vcc_lo, v8; s_and_saveexec_b64 s[30:31], vcc;
        // s_andn2_b64 exec, s[30:31], vcc; s_cbranch_execnz L; s_mov_b64 exec, s[28:29];
        // v_cmp_eq_u32 vcc, 0, v8; s_mov_b64 exec, vcc; then as above.
        let words = [
            0xe030_2008, 0x8000_080e, sop1("s_mov_b64", 28, 126), 0x7ed4_0508, 0x7d84_106a, sop1("s_and_saveexec_b64", 30, 106), 0x8afe_6a1e, 0xbf89_fffb, sop1("s_mov_b64", 126, 28),
            0x7d84_1080, sop1("s_mov_b64", 126, 106), 0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().filter_map(|i| i.name()).collect();
        assert_eq!(names[2..9], ["v_readfirstlane_b32", "v_cmp_eq_u32", "s_and_saveexec_b64", "s_andn2_b64", "s_cbranch_execnz", "s_mov_b64", "v_cmp_eq_u32"]);
        assert_eq!(code.iter().find_map(|i| i.branch_target()), Some(code[2].pc));
        let plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.table_picks.len(), 1);
    }

    /// Lights name their projected texture in their record, cubes for point lights and 2D ones for
    /// spots, in one table: each dimension is a resource of its own, with the same entries picked.
    #[test]
    fn a_table_of_two_dimensions_is_two_resources() {
        // `instance_records_pick_textures`, the load and the image_load twice: the second as a
        // cube (DIM 3), the third as 2D again (DIM 1).
        let load = [0xf42c_0502, 0x1800_0000];
        let mut words = vec![0xe030_2008, 0x8000_080e, 0x7e18_0508, 0x900c_920c, 0x8f0c_850c];
        for dim in [1u32, 3, 1] {
            words.extend(load);
            words.extend([0xf000_0700 | dim << 3, 0x0005_1e26]);
        }
        words.push(0xbf81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let tables: Vec<_> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::ImageTable).collect();
        assert_eq!(tables.iter().map(|(_, r)| r.dim).collect::<Vec<_>>(), [1, 3]);
        assert!(tables.iter().all(|(i, _)| crate::translate::pick_info_offset(&plan, *i).is_some()));
        let of: Vec<_> = code.iter().filter(|i| i.enc == Enc::Mimg).map(|i| plan.inst_res[&i.pc].0).collect();
        assert_eq!(of, [tables[0].0, tables[1].0, tables[0].0]);
    }

    /// An S# built in the program, its first two words by a 64-bit field mask (GTA VI's pixel
    /// shaders): its point filter is kept, also where only the border colour's word is unknown.
    #[test]
    fn a_sampler_built_with_a_field_mask_keeps_its_filter() {
        // s_bfm_b64 s[56:57], 12, 44; s_mov_b64 s[58:59], 0x5000000; (v_readfirstlane_b32 s59, v0;)
        // image_sample v5, v[20:21], s[0:7], s[56:59]; s_endpgm
        for border in [None, Some(0x7e76_0500)] {
            let words: Vec<u32> = [0x92b8_ac8c, 0xbeba_04ff, 0x0500_0000].into_iter().chain(border).chain([0xf080_0f08, 0x01c0_0514, 0xbf81_0000]).collect();
            let plan = analyze(&crate::decode_program(&words).unwrap(), 8, 0);
            let sampler = plan.resources.iter().find(|r| r.kind == ResKind::Sampler).expect("a sampler");
            assert_eq!(sampler.dwords, [0, 0x00FF_F000, 0x0500_0000, 0].map(Prov::Const), "{border:x?}");
            assert!(plan.notes.is_empty(), "{:?}", plan.notes);
        }
    }

    /// A loop over a list of texture indices in a constant buffer, packed four to a vector as a
    /// compositor of views keeps them: the table's entries are those the list names.
    #[test]
    fn a_list_of_indices_picks_textures() {
        // s12 the list's index: s_lshr_b32 s13, s12, 2; s_and_b32 s14, s12, 3; s_mul_i32 s13, s13, 16;
        // s_cmp_eq_u32 s14, 1; s_buffer_load_dwordx4 s[16:19], s[0:3], s13 offset:0x10;
        // s_cselect_b32 s13, s17, s16; s_cmp_eq_u32 s14, 2; s_cselect_b32 s13, s18, s13;
        // s_lshl_b32 s13, s13, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s13; image_load; s_endpgm
        let words = [
            0x900d_820c, 0x870e_830c, 0x930d_900d, 0xbf06_810e, 0xf428_0400, 0x1a00_0010, 0x850d_1011, 0xbf06_820e, 0x850d_0d12, 0x8f0d_850d, 0xf42c_0502, 0x1a00_0000, 0xf000_0708, 0x0005_1e26,
            0xbf81_0000,
        ];
        // (The index from a lane: v_readfirstlane_b32 s12, v0.)
        let code: Vec<u32> = [0x7e18_0500].into_iter().chain(words).collect();
        let plan = analyze(&crate::decode_program(&code).unwrap(), 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let pick = &plan.table_picks[&plan.resources.iter().find_map(|r| r.table).expect("a table")];
        let word = RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 0x10, step: 4, from: Prov::Const(0), first: Prov::Const(0), most: LIST };
        assert_eq!(pick.reg.record(), Some(&word));
        // Three vectors: the list is the last two's eight words.
        assert_eq!(word.count(16 << 16, 3, 0), 8);
        assert_eq!((word.place(7, 16 << 16, 3, 0), word.place(8, 16 << 16, 3, 0)), (Some(0x2C), None));
    }

    /// An interface's items, whose rows are counted from a start in the constants and scaled after:
    /// `(first + 5 * item) << 4`, and a second row of each at `+ 16`. The table's entries are those
    /// the rows from there name, not any of the pool's.
    #[test]
    fn rows_counted_before_they_are_scaled_pick_textures() {
        // s_buffer_load_dword s14, s[8:11], 0x84; v_readfirstlane_b32 s12, v0; s_mul_i32 s12, 5, s12;
        // s_add_i32 s15, s14, s12; s_lshl_b32 s13, s15, 4 (or s_lshl4_add_u32 s13, s15, 16);
        // s_buffer_load_dwordx4 s[16:19], s[0:3], s13; s_lshl_b32 s13, s16, 5;
        // s_buffer_load_dwordx8 s[20:27], s[4:7], s13; image_load; s_endpgm
        let program = |scale: u32| {
            let words = [
                0xf420_0384, 0xfa00_0084, 0x7e18_0500, 0x930c_0c85, 0x810f_0c0e, scale, 0xf428_0400, 0x1a00_0000, 0x8f0d_8510, 0xf42c_0502, 0x1a00_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let names: Vec<_> = code.iter().filter_map(|i| i.name()).collect();
            assert_eq!(names[..5], ["s_buffer_load_dword", "v_readfirstlane_b32", "s_mul_i32", "s_add_i32", if scale == 0x8f0d_840f { "s_lshl_b32" } else { "s_lshl4_add_u32" }]);
            let plan = analyze(&code, 12, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            plan.table_picks[&plan.resources.iter().find_map(|r| r.table).expect("a table")].reg.record().cloned().expect("a record")
        };
        let of = |from: &Prov, first: u32| {
            struct First(u32);
            impl<'a> ExprEnv<'a> for First {
                fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
                    if let Prov::Const(c) = p { Some(*c) } else { Some(self.0) }
                }
                fn load(&mut self, _: &'a Ptr, _: u32) -> Option<u32> {
                    Some(self.0)
                }
            }
            as_expr(from).unwrap().eval(&mut First(first))
        };
        let row = program(0x8f0d_840f);
        assert_eq!((row.step, row.at, row.most, of(&row.from, 0x1c_a85a)), (80, 0, ITEMS, Some(0x1ca_85a0)));
        assert_eq!(row.count(16 << 16, 4_063_232, 0x1ca_85a0), ITEMS);
        assert_eq!(row.place(2, 16 << 16, 4_063_232, 0x1ca_85a0), Some(0x1ca_85a0 + 160));
        let next = program(0x988d_900f);
        assert_eq!((next.step, next.most, of(&next.from, 0x1c_a85a)), (80, ITEMS, Some(0x1ca_85b0)));
    }

    /// A loop over a table of T#s, the T# used past a branch inside the loop: the load is at the
    /// counter's first value when the loop is first walked, then at a run-time offset, and the
    /// blocks after the branch keep nothing of the former.
    #[test]
    fn image_table_in_a_loop_with_branches() {
        // s_mov_b32 s16, 0; L: s_lshl_b32 vcc_lo, s16, 5; s_load_dwordx8 s[4:11], s[0:1], vcc_lo;
        // s_cbranch_execz +1; s_nop; image_load v30, [v38], s[4:11]; s_add_i32 s16, s16, 1;
        // s_cmp_lt_i32 s16, 6; s_cbranch_scc1 L; s_endpgm
        let words = [0xbe900380, 0x8f6a8510, 0xf40c0100, 0xd4000000, 0xbf880001, 0xbf800000, 0xf0000708, 0x00011e26, 0x81108110, 0xbf048610, 0xbf85fff6, 0xbf810000];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 2, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).count(), 1, "{:?}", plan.resources);
        assert!(!plan.resources.iter().any(|r| r.kind == ResKind::Image));
    }

    /// A loop over records, each with a texture's index, used where an `if` inside the loop has
    /// joined again (GTA VI's layered materials): the table's entries are those the records name.
    #[test]
    fn an_index_loaded_in_a_loop_outlives_an_if() {
        // s_mov_b32 s16, 0; L: s_lshl_b32 vcc_lo, s16, 7; s_buffer_load_dword s12, s[0:3], 0xc + vcc_lo;
        // s_cmp_eq_u32 s8, 0; s_cbranch_scc1 +1; s_nop; s_lshl_b32 s13, s12, 5;
        // s_buffer_load_dwordx8 s[20:27], s[4:7], s13; image_load v30, [v38], s[20:27];
        // s_add_i32 s16, s16, 1; s_cmp_lt_i32 s16, 6; s_cbranch_scc1 L; s_endpgm
        let words = [
            0xbe90_0380, 0x8f6a_8710, 0xf420_0300, 0xd400_000c, 0xbf06_8008, 0xbf85_0001, 0xbf80_0000, 0x8f0d_850c, 0xf42c_0502, 0x1a00_0000, 0xf000_0708, 0x0005_1e26, 0x8110_8110, 0xbf04_8610,
            0xbf85_fff2, 0xbf81_0000,
        ];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 9, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let table = plan.resources.iter().find_map(|r| r.table).expect("a table");
        let pick = plan.table_picks.get(&table).expect("picked by the records");
        assert_eq!(pick.reg.record(), Some(&RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 0xC, step: 128, from: Prov::Const(0), first: Prov::Const(0), most: LIST }));
    }

    /// The same with the index masked in a later block than the one loading it, then used in a
    /// third (GTA VI's lights, which name the texture they project).
    #[test]
    fn an_index_masked_in_a_later_block_is_followed() {
        // s_mov_b32 s16, 0; L: s_lshl_b32 vcc_lo, s16, 9; s_buffer_load_dword s12, s[0:3], 0x4c + vcc_lo;
        // s_cmp_eq_u32 s8, 0; s_cbranch_scc1 +1; s_nop; s_and_b32 s14, s12, 0xffffff;
        // s_cbranch_execz +1; s_nop; s_lshl_b32 s13, s14, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s13;
        // image_load v30, [v38], s[20:27]; s_add_i32 s16, s16, 1; s_cmp_lt_i32 s16, 6;
        // s_cbranch_scc1 L; s_endpgm
        let words = [
            0xbe90_0380, 0x8f6a_8910, 0xf420_0300, 0xd400_004c, 0xbf06_8008, 0xbf85_0001, 0xbf80_0000, 0x870e_ff0c, 0x00ff_ffff, 0xbf88_0001, 0xbf80_0000, 0x8f0d_850e, 0xf42c_0502, 0x1a00_0000,
            0xf000_0708, 0x0005_1e26, 0x8110_8110, 0xbf04_8610, 0xbf85_ffee, 0xbf81_0000,
        ];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 9, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let table = plan.resources.iter().find_map(|r| r.table).expect("a table");
        let pick = plan.table_picks.get(&table).expect("picked by the records");
        assert_eq!(pick.reg.record(), Some(&RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 0x4C, step: 512, from: Prov::Const(0), first: Prov::Const(0), most: LIST }));
    }

    /// The same with the loop's body before the load in the program: the last pass over it, in
    /// address order, knows what the load reads all the same.
    #[test]
    fn a_list_read_after_the_body_of_its_loop_is_followed() {
        // s_mov_b32 s16, 0; s_branch C; B: (the body of the loop above); s_cbranch_scc0 E;
        // C: s_lshl_b32 vcc_lo, s16, 9; s_buffer_load_dword s12, s[0:3], 0x4c + vcc_lo; s_branch B; E: s_endpgm
        let words = [
            0xbe90_0380, 0xbf82_000a, 0x870e_ff0c, 0x00ff_ffff, 0x8f0d_850e, 0xf42c_0502, 0x1a00_0000, 0xf000_0708, 0x0005_1e26, 0x8110_8110, 0xbf04_8610, 0xbf84_0004, 0x8f6a_8910, 0xf420_0300,
            0xd400_004c, 0xbf82_fff2, 0xbf81_0000,
        ];
        let plan = analyze(&crate::decode_program(&words).unwrap(), 9, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let table = plan.resources.iter().find_map(|r| r.table).expect("a table");
        let pick = plan.table_picks.get(&table).expect("picked by the records");
        assert_eq!(pick.reg.record(), Some(&RecordWord { base: Ptr::Pair(0, 1, 0), word1: Prov::User(1), records: Prov::User(2), at: 0x4C, step: 512, from: Prov::Const(0), first: Prov::Const(0), most: LIST }));
    }

    /// A joined pair's back half reloads its user SGPRs through the user-data address in s[0:1]
    /// after its front half reused their registers: a load through the two user words after the
    /// 32 user SGPRs (`USER_ADDR`), whether the jump became a branch (near) or stayed (far). Nothing of it for programs that are not joined
    /// pairs: a merged stage alone, or both halves listed without the mark, are analyzed as before.
    #[test]
    fn a_joined_back_half_reloads_its_user_sgprs() {
        // front: s_mov_b32 s8, 0; s_setpc_b64 s[6:7]; back: s_load_dwordx4 s[8:11], s[0:1], 0x0;
        // buffer_load_dword v1, v0, s[8:11], 0 offen; s_endpgm
        let reloads = |p: &Plan| p.resources.iter().any(|r| r.dwords[0] == Prov::Mem(Ptr::User(USER_ADDR), 0) && r.dwords[3] == Prov::Mem(Ptr::User(USER_ADDR), 12));
        let front = crate::decode_program(&[0xbe88_0380, 0xbe80_2006]).unwrap();
        assert_eq!(front[1].name(), Some("s_setpc_b64"));
        let back = crate::decode_program(&[0xf408_0200, 0xfa00_0000, 0xe030_1000, 0x8002_0100, 0xbf81_0000]).unwrap();
        for (at, branches, jump) in [(0x100u32, 1, None), (0x10_0000, 0, Some((1, 2)))] {
            let mut code = crate::pcflow::link_decoded(&front, &[(at as i64, &back[..])]).unwrap();
            assert!(!reloads(&analyze(&code, 4, 8)), "not marked");
            assert_eq!(crate::pcflow::branch_to_back_half(&mut code, at), branches);
            assert_eq!(fused_jump(&code, 8), jump);
            let plan = analyze(&code, 4, 8);
            assert!(plan.errors.is_empty(), "{at:#x}: {:?}", plan.errors);
            assert!(reloads(&plan), "{at:#x}: {:?}", plan.resources);
            // Not for a stage whose user SGPRs start at s0.
            assert!(!reloads(&analyze(&code, 4, 0)));
        }
        assert!(!reloads(&analyze(&back, 4, 8)), "a merged stage alone");
    }

    /// A V# used only behind a branch is `conditional` (the program may end without it); one
    /// used on every path is not, nor is one used both ways.
    #[test]
    fn resources_behind_branches_are_conditional() {
        // s_load_dwordx4 s[4:7], s[0:1], 0x0; s_load_dwordx4 s[8:11], s[0:1], 0x10;
        // s_cmp_eq_u32 s2, 0; s_cbranch_scc1 +2; buffer_load_dword v1, v0, s[4:7], 0 offen;
        // buffer_load_dword v1, v0, s[8:11], 0 offen; s_endpgm
        let words = [0xf4080100, 0xfa000000, 0xf4080200, 0xfa000010, 0xbf068002, 0xbf850002, 0xe0301000, 0x80010100, 0xe0301000, 0x80020100, 0xbf810000];
        let conditional = |words: &[u32]| {
            let plan = analyze(&crate::decode_program(words).unwrap(), 3, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            let at = |off: u32| plan.resources.iter().position(|r| r.dwords[0] == Prov::Mem(Ptr::User(0), off)).unwrap();
            (plan.conditional[at(0)], plan.conditional[at(0x10)])
        };
        assert_eq!(conditional(&words), (true, false));
        // The V# at 0 also read after the branches meet.
        let mut both = words[..10].to_vec();
        both.extend([0xe0301000, 0x80010100, 0xbf810000]);
        assert_eq!(conditional(&both), (false, false));
    }

    /// A V# and a data dword loaded through the same user pointer: with
    /// `gpu_data_loads` only the data load moves to the GPU (a binding of the
    /// base), the descriptor stays resolved on the CPU.
    #[test]
    fn data_loads_move_to_the_gpu() {
        // s_load_dwordx4 s[4:7], s[0:1], 0x0; s_load_dword s8, s[0:1], 0x10;
        // s_waitcnt lgkmcnt(0); buffer_load_dword v1, v0, s[4:7], 0 offen;
        // v_mov_b32 v2, s8; s_endpgm
        let words = [0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].name(), Some("s_load_dword"));
        let cpu = analyze_opts(&code, 2, 0, false, false);
        assert!(cpu.errors.is_empty(), "{:?}", cpu.errors);
        assert_eq!(cpu.loads.len(), 2);
        // The V# load feeds a descriptor, the dword load is data only.
        let v = cpu.loads.iter().position(|l| l.dwords == 4).unwrap();
        let d = cpu.loads.iter().position(|l| l.dwords == 1).unwrap();
        assert!(!cpu.load_data[v] && cpu.load_data[d]);
        let gpu = analyze_opts(&code, 2, 0, true, false);
        assert!(gpu.errors.is_empty(), "{:?}", gpu.errors);
        assert_eq!(gpu.loads.len(), 1);
        assert_eq!(gpu.loads[0].dwords, 4);
        let (r, _) = gpu.inst_res[&code[1].pc];
        assert_eq!(gpu.resources[r].kind, ResKind::Global);
        assert_eq!(gpu.resources[r].dwords, vec![Prov::PtrLo(Ptr::User(0), 0), Prov::PtrHi(Ptr::User(0), 0)]);
        // It reads the dword at 0x10: the binding needs 0x14 bytes of the base.
        assert_eq!(gpu.resources[r].extent, Some(0x14));
        assert!(!gpu.inst_load.contains_key(&code[1].pc));
    }

    /// A compare into s1 in a wave32 program writes s1 alone: the table pointer in s[2:3] stays
    /// known and the V# read through it resolves. In wave64 the mask is the pair s[1:2].
    #[test]
    fn wave32_compare_masks_are_one_sgpr() {
        // s_and_saveexec_b32 s10, vcc_lo (or _b64); v_cmp_eq_u32_e64 s1, v0, v1;
        // s_load_dwordx4 s[4:7], s[2:3], 0x0; s_waitcnt lgkmcnt(0);
        // buffer_load_dword v1, v0, s[4:7], 0 offen; s_endpgm
        let program = |saveexec: u32| [saveexec, 0xd4c20001, 0x00020300, 0xf4080101, 0xfa000000, 0xbf8cc07f, 0xe0301000, 0x80010100, 0xbf810000];
        let w32 = crate::decode_program(&program(0xbe8a3c6a)).unwrap();
        assert_eq!(w32[0].name(), Some("s_and_saveexec_b32"));
        assert_eq!(w32[1].name(), Some("v_cmp_eq_u32"));
        let plan = analyze(&w32, 4, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let buf = plan.resources.iter().find(|r| r.kind == ResKind::Buffer).unwrap();
        assert_eq!(buf.dwords[0], Prov::Mem(Ptr::User(2), 0));
        let w64 = crate::decode_program(&program(0xbe8a246a)).unwrap();
        assert_eq!(w64[0].name(), Some("s_and_saveexec_b64"));
        assert!(analyze(&w64, 4, 0).resources.iter().any(|r| r.runtime));
    }

    /// A compare into VCC_HI says wave32 as a 32-bit write of EXEC does: the compare into s3
    /// before it leaves the T# in s[4:11] known. Without it the pair s[3:4] is written.
    #[test]
    fn a_compare_into_vcc_hi_says_wave32() {
        // s_load_dwordx8 s4, s[0:1], 0x0; v_cmp_le_u32 s3, s2, v3 (sdwa);
        // [v_cmp_le_u32 vcc_hi, s2, v3 (sdwa);] image_load v1, [v7], s[4:11] dim:1; s_endpgm
        let program = |half: bool| {
            let mut w = vec![0xf40c0100, 0xfa000000, 0x7d8606f9, 0x06868302];
            if half {
                w.extend([0x7d8606f9, 0x0686eb02]);
            }
            w.extend([0xf0000108, 0x00010107, 0xbf810000]);
            crate::decode_program(&w).unwrap()
        };
        let code = program(true);
        assert_eq!(code[1].sdwa_sdst(), Some(3));
        assert_eq!(code[2].sdwa_sdst(), Some(crate::OP_VCC_HI));
        assert!(wave32_by_code(&code));
        let plan = analyze(&code, 32, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let img = plan.resources.iter().find(|r| r.kind == ResKind::Image).unwrap();
        assert_eq!(img.dwords[0], Prov::Mem(Ptr::User(0), 0));
        let code = program(false);
        assert!(!wave32_by_code(&code));
        assert!(!analyze(&code, 32, 0).errors.is_empty(), "wave64: s4 is half of the mask");
    }

    /// Opcode of `name` in one of the decoder's tables (test encoding).
    fn op_of(t: crate::tables::Table, name: &str) -> u32 {
        t.iter().find(|(_, n)| *n == name).unwrap_or_else(|| panic!("{name}")).0 as u32
    }
    fn sop2(name: &str, d: u32, a: u32, b: u32) -> u32 {
        0x8000_0000 | op_of(crate::tables::SOP2, name) << 23 | d << 16 | b << 8 | a
    }
    fn sop1(name: &str, d: u32, a: u32) -> u32 {
        0xbe80_0000 | d << 16 | op_of(crate::tables::SOP1, name) << 8 | a
    }
    fn sopc(name: &str, a: u32, b: u32) -> u32 {
        0xbf00_0000 | op_of(crate::tables::SOPC, name) << 16 | b << 8 | a
    }
    /// s_load_dword(xN) s[d..], s[base:base+1], offset [+ soffset SGPR].
    fn smem(name: &str, d: u32, base: u32, soffset: Option<u32>, offset: u32) -> [u32; 2] {
        [0xf400_0000 | op_of(crate::tables::SMEM, name) << 18 | d << 6 | base >> 1, soffset.unwrap_or(125) << 25 | offset]
    }
    const LIT: u32 = 255;

    /// A vertex fetch whose buffer and format come from a per-draw word (the pattern of a
    /// final-output pass): format word w = mem[user ptr s[0:1]]; the V# is entry
    /// ((w << 4) & 0x1f0) of the table at s[2:3], read at that run-time offset; its dword 3
    /// is patched with fields of w (a bitfield of a constant pair at an offset computed from
    /// w) unless w's bits [13:7] are zero.
    fn fetch_program() -> Vec<u32> {
        let mut w = Vec::new();
        w.extend(smem("s_load_dword", 16, 0, None, 0));
        w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
        w.push(sop2("s_lshl_b32", 17, 16, 128 + 4));
        w.extend([sop2("s_and_b32", 17, 17, LIT), 0x1f0]);
        w.extend(smem("s_load_dwordx4", 4, 2, Some(17), 0));
        w.extend([sop2("s_bfe_u32", 18, 16, LIT), 0x0007_0007]);
        w.push(sop2("s_lshl_b32", 19, 18, 128 + 12));
        w.extend([sop2("s_bfe_u32", 20, 16, LIT), 0x0002_0005]);
        w.extend([sop2("s_lshl4_add_u32", 20, 20, LIT), 0x000c_0000]);
        w.extend([sop1("s_mov_b32", 8, LIT), 0x022c_0204]);
        w.extend([sop1("s_mov_b32", 9, LIT), 0x0fac_03ac]);
        w.push(sop2("s_bfe_u64", 14, 8, 20));
        w.push(0xbf8c_c07f);
        w.extend([sop2("s_and_b32", 21, 7, LIT), 0xfff8_0000]);
        w.push(sop2("s_or_b32", 21, 21, 19));
        w.push(sop2("s_or_b32", 21, 21, 14));
        w.push(sopc("s_cmp_eq_u32", 18, 128));
        w.push(sop2("s_cselect_b32", 7, 7, 21));
        // buffer_load_format_xyzw v[1:4], v0, s[4:7], 0 idxen
        w.extend([0xe00c_2000, 0x8001_0100]);
        w.push(0xbf81_0000); // s_endpgm
        w
    }

    /// Guest memory for `Expr::eval`: user data and a few dwords.
    struct Mem<'m> {
        user: &'m [u32],
        mem: &'m HashMap<u64, u32>,
    }
    impl Mem<'_> {
        fn ptr(&self, p: &Ptr) -> Option<u64> {
            match p {
                Ptr::Pair(a, b, clear) => Some((*self.user.get(*a as usize)? & !clear) as u64 | (*self.user.get(*b as usize)? as u64 & 0xFFFF) << 32),
                Ptr::User(i) => Some(*self.user.get(*i as usize)? as u64 | (*self.user.get(*i as usize + 1)? as u64) << 32),
                Ptr::Mem(inner, off) => {
                    let b = self.ptr(inner)? + *off as u64;
                    Some(*self.mem.get(&b)? as u64 | (*self.mem.get(&(b + 4))? as u64) << 32)
                }
                Ptr::Base(inner, off) => self.ptr(&Ptr::Mem(inner.clone(), *off)).map(|v| v & 0xFFFF_FFFF_FFFF),
                Ptr::Pc(_) => None,
                Ptr::Words(w) => {
                    let mut m = Mem { user: self.user, mem: self.mem };
                    Some(m.leaf(&w[0])? as u64 | (m.leaf(&w[1])? as u64) << 32)
                }
            }
        }
    }
    impl<'a> ExprEnv<'a> for Mem<'_> {
        fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
            match p {
                Prov::User(i) => self.user.get(*i as usize).copied(),
                Prov::Const(c) => Some(*c),
                Prov::Mem(ptr, off) => self.mem.get(&(self.ptr(ptr)? + *off as u64)).copied(),
                Prov::PtrLo(ptr, bias) => Some((self.ptr(ptr)? + *bias as u64) as u32),
                Prov::Expr(e) => e.eval(self),
                _ => None,
            }
        }
        fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32> {
            self.mem.get(&(self.ptr(ptr)? + offset as u64)).copied()
        }
    }

    /// The draw-time expressions of `fetch_program`: the table entry picked by the format
    /// word (the index) and its dword 3 patched or kept (the format), checked against the
    /// shader's arithmetic done directly, for words that patch and words that keep it.
    /// A V# whose address words come from memory and whose stride bit is set in place
    /// (`s_bitset1_b32 s29, 20`, STAR WARS Galactic Racer's culling kernels): resolvable, its
    /// dword 1 the loaded word with the bit set.
    #[test]
    fn descriptor_with_bitset_stride() {
        let mut w = Vec::new();
        w.extend(smem("s_load_dwordx2", 28, 0, None, 0x48));
        w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
        w.push(sop1("s_bitset1_b32", 29, 128 + 20));
        w.extend([sop1("s_mov_b32", 30, LIT), 0x100]);
        w.extend([sop1("s_mov_b32", 31, LIT), 0x16204]);
        // buffer_load_format_xyzw v[1:4], v0, s[28:31], 0 idxen
        w.extend([0xe00c_2000, 0x8007_0100]);
        w.push(0xbf81_0000);
        let code = crate::decode_program(&w).unwrap();
        assert_eq!(code[2].name(), Some("s_bitset1_b32"));
        let plan = analyze(&code, 4, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let buf = plan.resources.iter().find(|r| r.kind == ResKind::Buffer).unwrap();
        assert!(!buf.dwords.iter().any(|d| *d == Prov::Unknown), "{:?}", buf.dwords);
    }

    /// A V# addressed by a 64-bit sum of a user address and a loaded offset (s_add_u32 lo, s3,
    /// mem; s_addc_u32 hi, s0, 0, Ratchet & Clank: Rift Apart's culling kernels): its high word
    /// takes the carry of that s_add_u32, and is unknown when an instruction between them
    /// changed SCC.
    #[test]
    fn descriptor_from_a_64_bit_sum() {
        let program = |clobber: bool| {
            let mut w = Vec::new();
            w.extend(smem("s_load_dword", 106, 4, None, 0x9c)); // vcc_lo
            w.push(0xbf8c_c07f);
            w.push(sop2("s_add_u32", 8, 3, 106));
            if clobber {
                w.push(sopc("s_cmp_eq_u32", 6, 128));
            }
            w.push(sop2("s_addc_u32", 9, 0, 128));
            w.extend([sop1("s_mov_b32", 10, LIT), 0x100]);
            w.extend([sop1("s_mov_b32", 11, LIT), 0x16204]);
            // buffer_load_format_xyzw v[1:4], v0, s[8:11], 0 idxen
            w.extend([0xe00c_2000, 0x8002_0100]);
            w.push(0xbf81_0000);
            crate::decode_program(&w).unwrap()
        };
        let hi = |code: &[Inst]| analyze(code, 6, 0).resources.iter().find(|r| r.kind == ResKind::Buffer).unwrap().dwords[1].clone();
        let Prov::Expr(e) = hi(&program(false)) else { panic!("{:?}", hi(&program(false))) };
        // s3 = 0xffff_ff00 and an offset of 0x200: the sum carries into s0 = 0x11.
        let user = [0x11, 0, 0, 0xffff_ff00, 0x1000, 0];
        let mut mem = HashMap::default();
        mem.insert(0x1000u64 + 0x9c, 0x200u32);
        assert_eq!(e.eval(&mut Mem { user: &user, mem: &mem }), Some(0x12));
        assert!(analyze(&program(true), 6, 0).resources.iter().any(|r| r.runtime));
    }

    /// A pass that reads from a header where to write: s8 = [s0:1]+0x8c; s[4:5] = s[0:1] + 8 * s8;
    /// a store through the V# s[4:7]. Its load feeds that V# alone.
    fn header_pass() -> Vec<Inst> {
        let sop2 = |op: u32, dst: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | dst << 16 | b << 8 | a;
        let mov = |dst: u32, src: u32| 0xBE80_0300 | dst << 16 | src;
        let words = [
            0xf400_0200, 0xfa00_008c, // s_load_dword s8, s[0:1], 0x8c
            sop2(30, 8, 8, 131), // s_lshl_b32 s8, s8, 3
            sop2(0, 4, 0, 8), // s_add_u32 s4, s0, s8
            sop2(4, 5, 1, 128), // s_addc_u32 s5, s1, 0
            mov(6, 192), mov(7, 255), 0x16204,
            0xe070_2000, 0x8001_0001, // buffer_store_dword v0, v1, s[4:7], 0 idxen
            0xbf81_0000,
        ];
        crate::decode_program(&words).unwrap()
    }

    #[test]
    fn a_vsharp_made_of_a_loaded_word_is_left_to_the_program() {
        let code = header_pass();
        assert_eq!((code[0].name(), code[2].name(), code[6].name()), (Some("s_load_dword"), Some("s_add_u32"), Some("buffer_store_dword")));
        // Its address is the CPU's to make, with the load it takes for that; `Data` leaves it so.
        for how in [GpuLoads::Cpu, GpuLoads::Data] {
            let p = analyze_opts(&code, 2, 0, how, false);
            let r = p.resources.iter().find(|r| r.written).unwrap();
            assert!(p.errors.is_empty() && !r.runtime && p.loads.len() == 1 && !p.load_data[0], "{how:?}: {:?} {:?}", p.resources, p.loads);
        }
        // `Vsharps`: from the registers, and nothing of the header is read when it is recorded.
        let p = analyze_opts(&code, 2, 0, GpuLoads::Vsharps, false);
        let r = p.resources.iter().find(|r| r.written).unwrap();
        assert!(p.errors.is_empty() && r.runtime && p.loads.is_empty(), "{:?} {:?}", p.resources, p.loads);
        // The header is bound for the shader to read.
        assert!(p.resources.iter().any(|r| r.kind == ResKind::Global && r.dwords[0] == Prov::PtrLo(Ptr::User(0), 0)), "{:?}", p.resources);
    }

    #[test]
    fn descriptor_from_a_per_draw_word() {
        let code = crate::decode_program(&fetch_program()).unwrap();
        assert_eq!(code[4].name(), Some("s_load_dwordx4"));
        assert_eq!(code[11].name(), Some("s_bfe_u64"));
        let plan = analyze(&code, 4, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let buf = plan.resources.iter().find(|r| r.kind == ResKind::Buffer).unwrap();
        assert!(buf.dwords.iter().all(|d| matches!(d, Prov::Expr(_))), "{:?}", buf.dwords);
        // The table read at the run-time offset stays bound for the shader's own load.
        assert!(plan.resources.iter().any(|r| r.kind == ResKind::Global && r.dwords[0] == Prov::PtrLo(Ptr::User(2), 0)));
        // The format word feeds a descriptor: not a data-only load.
        let fmt = plan.loads.iter().position(|l| l.ptr == Ptr::User(0) && l.offset == 0).unwrap();
        assert!(!plan.load_data[fmt]);
        for e in buf.dwords.iter().filter_map(|d| if let Prov::Expr(e) = d { Some(e) } else { None }) {
            assert!(e.depth() <= EXPR_MAX_DEPTH && e.nodes() <= EXPR_MAX_NODES);
        }
        let (fmt_at, table) = (0x1_0000_1000u64, 0x1_0000_2000u64);
        let user = [fmt_at as u32, (fmt_at >> 32) as u32, table as u32, (table >> 32) as u32];
        for word in [0u32, 0x13, 0x3f_ff, 0x80 | 0x20 | 0x5, 0x1f_80, 0xffff_ffff] {
            let mut mem = HashMap::default();
            mem.insert(fmt_at, word);
            for e in 0..32u64 {
                for k in 0..4u64 {
                    mem.insert(table + 16 * e + 4 * k, (0x1000 * e + k) as u32 | if k == 3 { 0xabc8_0000 } else { 0 });
                }
            }
            // The shader's arithmetic.
            let entry = ((word << 4) & 0x1f0) as u64;
            let v: Vec<u32> = (0..4).map(|k| mem[&(table + entry + 4 * k)]).collect();
            let s18 = (word >> 7) & 0x7f;
            let spec = (((word >> 5) & 3) << 4).wrapping_add(0xc_0000);
            let pair = 0x0fac_03ac_022c_0204u64;
            let (off, width) = (spec & 63, ((spec >> 16) & 0x7f).min(64));
            let s14 = if width == 0 { 0 } else { ((pair >> off) & (u64::MAX >> (64 - width))) as u32 };
            let patched = (v[3] & 0xfff8_0000) | (s18 << 12) | s14;
            let want = [v[0], v[1], v[2], if s18 == 0 { v[3] } else { patched }];
            let mut env = Mem { user: &user, mem: &mem };
            let got: Vec<u32> = buf.dwords.iter().map(|d| if let Prov::Expr(e) = d { e.eval(&mut env).unwrap() } else { unreachable!() }).collect();
            assert_eq!(got, want, "word {word:#x}");
        }
        // A read that fails fails the value (the draw is skipped), never a panic.
        let mem = HashMap::default();
        let mut env = Mem { user: &user, mem: &mem };
        if let Prov::Expr(e) = &buf.dwords[3] {
            assert_eq!(e.eval(&mut env), None);
        }
    }

    /// A count GPU work made, loaded for the NUM_RECORDS of a V# built in the program: data to a
    /// program that may leave the length open, a descriptor's word to any other.
    #[test]
    fn lengths_left_to_the_gpu() {
        // s_load_dword s10, s[0:1], 0x10; s_mov_b32 s8, s2; s_mov_b32 s9, s3;
        // s_mov_b32 s11, 0x16204; buffer_store_dword v0, v1, s[8:11], 0 idxen; s_endpgm
        let words = [0xf400_0280, 0xfa00_0010, 0xbe88_0302, 0xbe89_0303, 0xbe8b_03ff, 0x16204, 0xe070_2000, 0x8002_0001, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let cpu = analyze_opts(&code, 4, 0, true, false);
        assert_eq!((cpu.load_data.as_slice(), cpu.load_lengths.as_slice()), (&[false][..], &[true][..]));
        assert!(cpu.resources.iter().all(|r| !r.open), "{:?}", cpu.resources);
        let gpu = analyze_opts(&code, 4, 0, true, true);
        assert!(gpu.loads.is_empty() && gpu.errors.is_empty(), "{:?} {:?}", gpu.loads, gpu.errors);
        let r = gpu.resources.iter().find(|r| r.written).unwrap();
        assert!(r.open && !r.runtime && r.dwords[..2] == [Prov::User(2), Prov::User(3)], "{r:?}");
        // (What it was stays known, for who can read it.)
        let at = gpu.resources.iter().position(|r| r.open).unwrap();
        assert!(matches!(gpu.lengths[at].as_slice(), [Prov::Mem(Ptr::User(0), 0x10)]), "{:?}", gpu.lengths);
        assert!(cpu.lengths.is_empty());
        // One more than the count (s_add_i32 s10, s10, 1 after the load): the same.
        let words = [0xf400_0280, 0xfa00_0010, 0x810a_810a, 0xbe88_0302, 0xbe89_0303, 0xbe8b_03ff, 0x16204, 0xe070_2000, 0x8002_0001, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].name(), Some("s_add_i32"));
        let cpu = analyze_opts(&code, 4, 0, true, false);
        assert_eq!((cpu.load_data.as_slice(), cpu.load_lengths.as_slice()), (&[false][..], &[true][..]));
        let gpu = analyze_opts(&code, 4, 0, true, true);
        assert!(gpu.loads.is_empty() && gpu.errors.is_empty(), "{:?} {:?}", gpu.loads, gpu.errors);
        let r = gpu.resources.iter().find(|r| r.written).unwrap();
        assert!(r.open && !r.runtime && r.dwords[..2] == [Prov::User(2), Prov::User(3)], "{r:?}");
        // Read by a scalar load too (s_buffer_load_dword s12, s[8:11], 8): still only a length.
        let words = [0xf400_0280, 0xfa00_0010, 0xbe88_0302, 0xbe89_0303, 0xbe8b_03ff, 0x16204, 0xf420_0304, 0xfa00_0008, 0xe070_2000, 0x8002_0001, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[4].name(), Some("s_buffer_load_dword"));
        let cpu = analyze_opts(&code, 4, 0, true, false);
        assert_eq!((cpu.load_data.as_slice(), cpu.load_lengths.as_slice()), (&[false][..], &[true][..]));
        let gpu = analyze_opts(&code, 4, 0, true, true);
        assert!(gpu.loads.is_empty() && gpu.errors.is_empty(), "{:?} {:?}", gpu.loads, gpu.errors);
        // A V# loaded whole keeps its length.
        let words = [0xf408_0200, 0xfa00_0000, 0xe070_2000, 0x8002_0001, 0xbf81_0000];
        let plan = analyze_opts(&crate::decode_program(&words).unwrap(), 4, 0, true, true);
        assert_eq!(plan.load_lengths, [false]);
        assert!(plan.resources.iter().all(|r| !r.open), "{:?}", plan.resources);
    }

    /// Stores and atomics at constant offsets reach their own dwords of a record (a ray-tracing
    /// library's error flags lie next to the pointers the CPU reads); one with an index may be
    /// anywhere in the buffer.
    #[test]
    fn stores_at_constant_offsets() {
        let spans = |stores: &[[u32; 2]]| {
            let mut words: Vec<u32> = stores.concat();
            words.push(0xbf81_0000);
            let plan = analyze(&crate::decode_program(&words).unwrap(), 4, 0);
            assert_eq!(plan.resources.len(), 1, "{:?}", plan.resources);
            plan.store_spans[0]
        };
        // buffer_store_dwordx2 v11, v0, s[0:3], 0 offset:124; buffer_store_dword ... offset:140;
        // buffer_store_dword v0, v1, s[0:3], 0 idxen; buffer_load_dword ... offset:200
        let (pair, one, indexed, load) = ([0xe074_007c, 0x8000_0b00], [0xe070_008c, 0x8000_0b00], [0xe070_2000, 0x8000_0001], [0xe030_00c8, 0x8000_0b00]);
        assert_eq!(spans(&[pair]), Some((124, 132)));
        assert_eq!(spans(&[pair, one, load]), Some((124, 144)));
        assert_eq!(spans(&[pair, indexed]), None);
        // buffer_atomic_or_x2 v0, v0, s[0:3], 0 offset:24; buffer_atomic_or ... offset:24
        let (wide, flag) = ([0xe168_0018, 0x8000_0000], [0xe0e8_0018, 0x8000_0000]);
        assert_eq!(crate::decode_program(&[wide[0], wide[1], 0xbf81_0000]).unwrap()[0].name(), Some("buffer_atomic_or_x2"));
        assert_eq!(spans(&[wide]), Some((24, 32)));
        assert_eq!(spans(&[flag]), Some((24, 28)));
        assert_eq!(spans(&[load]), None);
        // An SGPR added to the offset: anywhere.
        assert_eq!(spans(&[[pair[0], 0x0400_0b00]]), None);
        // A lane's own offset (offen, a hull program's computed slot addresses): anywhere.
        assert_eq!(spans(&[[one[0] | 1 << 12, one[1]]]), None);
    }

    /// Evaluation is total: shift counts, bitfield offsets and widths out of range are
    /// clamped as on the hardware.
    /// Descriptors a ray-tracing library's tree builders make in scalar code: an address picked
    /// by an `if` on a user SGPR, and words passed through VGPRs to v_readfirstlane with a
    /// length computed from GPU data (known base: `Resource::open`).
    #[test]
    fn descriptors_through_joins_and_lanes() {
        // s_cmp_lg_u32 0, s2; s_cbranch_scc0 else; s_add_u32 s8, s3, 0x80; s_addc_u32 s9, s0, 0;
        // s_branch join; else: s_mov_b32 s8, s4; s_mov_b32 s9, s5; join: s_mov_b32 s10, 4;
        // s_mov_b32 s11, 0x16204; buffer_store_dword v0, v1, s[8:11], 0 idxen; s_endpgm
        let cmp = 0xbf00_0000 | 0x07 << 16;
        let words = [cmp | 0x02 << 8 | 0x80, 0xbf840004, 0x8008ff03, 0x80, 0x82098000, 0xbf820002, 0xbe880304, 0xbe890305, 0xbe8a0384, 0xbe8b03ff, 0x16204, 0xe0702000, 0x80020001, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_cmp_lg_u32", "s_cbranch_scc0", "s_add_u32", "s_addc_u32", "s_branch", "s_mov_b32", "s_mov_b32", "s_mov_b32", "s_mov_b32", "buffer_store_dword", "s_endpgm"]);
        let plan = analyze(&code, 8, 0);
        let r = &plan.resources[0];
        assert!(r.written && !r.runtime && !r.open, "{r:?}");
        let lo = |user: &[u32]| {
            let mem = HashMap::default();
            let Prov::Expr(e) = &r.dwords[0] else { panic!("{r:?}") };
            e.eval(&mut Mem { user, mem: &mem })
        };
        assert_eq!(lo(&[0, 0, 1, 0x1000, 0x2000, 0, 0, 0]), Some(0x1080));
        assert_eq!(lo(&[0, 0, 0, 0x1000, 0x2000, 0, 0, 0]), Some(0x2000));
        // v_mov_b32 v2, s4; v_mov_b32 v3, s5; buffer_load_dword v4, s[0:3], 0;
        // v_readfirstlane_b32 s8, v2; s9, v3; s10, v4; s_mov_b32 s11, 0x16204;
        // buffer_store_dword v0, v1, s[8:11], 0 idxen; s_endpgm
        let words = [0x7e040204, 0x7e060205, 0xe0300000, 0x80000400, 0x7e100502, 0x7e120503, 0x7e140504, 0xbe8b03ff, 0x16204, 0xe0702000, 0x80020001, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 8, 0);
        let r = plan.resources.iter().find(|r| r.written).unwrap();
        assert!(r.open && !r.runtime, "{:?}", plan.resources);
        assert_eq!(r.dwords[..2], [Prov::User(4), Prov::User(5)]);
    }

    #[test]
    fn expressions_clamp_odd_fields() {
        let c = |x: u32| Shared::new(Expr::Leaf(Prov::Const(x)));
        let mem = HashMap::default();
        let mut env = Mem { user: &[], mem: &mem };
        for x in [0u32, 1, 31, 32, 33, 63, 64, 0x7f, 0x80, u32::MAX] {
            for spec in [x, x << 16, x | x << 16, u32::MAX] {
                Expr::Bfe(c(0xdead_beef), c(spec)).eval(&mut env).unwrap();
                Expr::Bfe64(c(0xdead_beef), c(0x1234_5678), c(spec), true).eval(&mut env).unwrap();
                Expr::Bfe64(c(0xdead_beef), c(0x1234_5678), c(spec), false).eval(&mut env).unwrap();
            }
            for op in [BinOp::Shl, BinOp::Shr, BinOp::Mul, BinOp::Add] {
                Expr::Bin(op, c(u32::MAX), c(x)).eval(&mut env).unwrap();
            }
        }
        // Width 32 of a dword is the dword; width 64 of a pair is the pair.
        assert_eq!(Expr::Bfe(c(0xdead_beef), c(32 << 16)).eval(&mut env), Some(0xdead_beef));
        assert_eq!(Expr::Bfe64(c(1), c(2), c(64 << 16), true).eval(&mut env), Some(2));
        assert_eq!(Expr::Bfe(c(0xf0), c(4 | 4 << 16)).eval(&mut env), Some(0xf));
        // Shift counts use their low five bits.
        assert_eq!(Expr::Bin(BinOp::Shl, c(1), c(33)).eval(&mut env), Some(2));
    }

    /// A chain deeper than the limit stays unknown.
    #[test]
    fn expressions_past_the_depth_limit_stay_unknown() {
        let mut e = Expr::Leaf(Prov::User(0));
        for _ in 0..EXPR_MAX_DEPTH {
            e = Expr::Bin(BinOp::Add, Shared::new(e), Shared::new(Expr::Leaf(Prov::User(1))));
        }
        assert_eq!(expr_prov(e), Prov::Unknown);
        // Constants fold.
        let c = Expr::Bin(BinOp::Shl, Shared::new(Expr::Leaf(Prov::Const(3))), Shared::new(Expr::Leaf(Prov::Const(4))));
        assert_eq!(expr_prov(c), Prov::Const(48));
    }

    /// A pixel program whose material lies at an address in its user data (s0, s1) or, when a field
    /// of s4 says so, at one in a list (s2, s3) under a number that the vertex program puts into the
    /// upper bits of a pixel input (NBA 2K27: 92 programs were refused, a quarter of a menu
    /// frame's draws).
    fn material_program() -> Vec<u32> {
        use crate::asm::{Asm, Src::*};
        let mut a = Asm::new();
        a.raw(&[0xc80e_0002]); // v_interp_mov_f32 v3, p0, attr0.x
        a.vop1("v_readfirstlane_b32", 6, V(3));
        a.sop2("s_bfe_u32", 5, S(4), L(0x7_0018));
        a.sopc("s_cmp_ge_u32", S(5), I(12));
        let mut list = Asm::new();
        list.sop2("s_lshr_b32", 7, S(6), I(20));
        list.sop2("s_bfe_u32", 5, S(4), L(0x8_0010));
        list.sop2("s_mul_i32", 7, S(7), S(5));
        list.sop2("s_and_b32", 9, S(3), L(0xFFFF));
        list.sop2("s_or_b32", 9, S(9), L(0x1_0000));
        list.sop1("s_mov_b32", 8, S(2));
        list.sop1("s_mov_b32", 10, I(-1));
        list.sop1("s_mov_b32", 11, L(0x3000_5004));
        list.raw(&[0xf424_0004, 0x0e00_0004]); // s_buffer_load_dwordx2 s[0:1], s[8:11], s7 + 4
        let mut own = Asm::new();
        own.sop2("s_and_b32", 1, S(1), L(0xFFFF));
        list.sopp("s_branch", own.words().len() as u16);
        a.sopp("s_cbranch_scc0", list.words().len() as u16);
        a.raw(&list.words());
        a.raw(&own.words());
        a.sop1("s_bitset1_b32", 1, I(11));
        a.raw(&[0xf40c_0400, 0xfa00_0010]); // s_load_dwordx8 s[16:23], s[0:1], 0x10
        a.raw(&[0xf408_0600, 0xfa00_0050]); // s_load_dwordx4 s[24:27], s[0:1], 0x50
        a.raw(&[0xf09c_0108, 0x00c4_070c]); // image_sample_lz v7, [v12], s[16:23], s[24:27]
        a.end();
        a.words()
    }

    #[test]
    fn a_material_in_the_draw_or_in_a_list() {
        let code = crate::decode_program(&material_program()).unwrap();
        let field = crate::flat::FlatField { attr: 0, chan: 0, shift: 20, width: 12 };
        for data_loads in [false, true] {
            let plan = analyze_opts(&code, 5, 0, data_loads, data_loads);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert!(plan.words);
            assert_eq!(plan.flats, [field]);
            let image = &plan.resources.iter().find(|r| r.kind == ResKind::Image).unwrap().dwords;
            let sampler = &plan.resources.iter().find(|r| r.kind == ResKind::Sampler).unwrap().dwords;
            // The list's entry 3 of 24 bytes, its address at byte 4; the materials' first words.
            let mem: HashMap<u64, u32> = [(0x9_0000_1000 + 3 * 24 + 4, 0x5000), (0x9_0000_1000 + 3 * 24 + 8, 0x7), (0x807_0000_5010, 0x11), (0x807_0000_5050, 0x12), (0x801_0000_4010, 0x21), (0x801_0000_4050, 0x22)].into_iter().collect();
            let words = |user: &[u32]| {
                let mut m = Mem { user, mem: &mem };
                (m.leaf(&image[0]), m.leaf(&sampler[0]))
            };
            // (Words above the addresses: other data of the draw.)
            let own = [0x4000, 0xABCD_0001, 0x1000, 0xABCD_0009, 11 << 24 | 24 << 16];
            let list = [0x4000, 0xABCD_0001, 0x1000, 0xABCD_0009, 12 << 24 | 24 << 16, 3];
            // The draw's own needs no number, and none is made up for the list.
            assert_eq!(words(&own), (Some(0x21), Some(0x22)));
            let mut high = list;
            high[1] = 0;
            assert_eq!((words(&high[..5]), words(&list)), ((None, None), (Some(0x11), Some(0x12))));
        }
        // No room for the number behind the user data: refused, as before.
        assert!(!analyze(&code, 32, 0).errors.is_empty());
    }

    /// Run-time images take only what no run of the analysis resolves: a program whose image the
    /// last run finds keeps its plan, and one refused without them reads its image from the heap.
    #[test]
    fn run_time_images_come_after_every_run() {
        let code = crate::decode_program(&material_program()).unwrap();
        let on = |user: u16, data: bool| {
            runtime_images_here(true);
            let p = analyze_opts(&code, user, 0, data, data);
            runtime_images_here(false);
            p
        };
        for data in [false, true] {
            let (with, without) = (on(5, data), analyze_opts(&code, 5, 0, data, data));
            assert!(with.words && with.errors.is_empty() && with.runtime_samplers.is_empty(), "{:?}", with.errors);
            assert_eq!(with.resources, without.resources);
        }
        let heap = on(32, false);
        assert!(heap.errors.is_empty(), "{:?}", heap.errors);
        assert!(heap.resources.iter().any(|r| r.kind == ResKind::RuntimeImage));
    }

    /// An s_load at a record's offset behind `s_cmp_ge_u32 index, count; s_cbranch_scc1`, with the
    /// count's register and the scale in `Plan::load_bounds`: the offset past the bound is 0
    /// before the load's address is made of it, through a buffer binding and through a raw
    /// address alike; the load's destination is the count's own register.
    #[test]
    fn a_branch_bounded_record_load_reads_zero_past_the_count() {
        let sopp = |name: &str, imm: u32| 0xbf80_0000 | op_of(crate::tables::SOPP, name) << 16 | imm;
        let mut w = vec![0xe030_2000, 0x8000_080e]; // buffer_load_dword v8, v14, s[0:3], 0 idxen
        w.push(0x7e18_0508); // v_readfirstlane_b32 s12, v8
        w.push(sop2("s_lshr_b32", 12, 12, 128 + 22)); // the record's index (the program's rec >> 22)
        w.extend(smem("s_load_dword", 13, 4, None, 0x10)); // the count
        w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
        w.push(sopc("s_cmp_ge_u32", 12, 13));
        w.push(sopp("s_cbranch_scc1", 4));
        w.extend([sop2("s_mul_i32", 16, 12, LIT), 0x60]);
        // s_load_dword s13, s[4:5], s16 + 0x28: the count's own register as destination.
        w.extend(smem("s_load_dword", 13, 4, Some(16), 0x28));
        w.push(0xbf81_0000);
        let code = crate::decode_program(&w).unwrap();
        let mut plan = analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        // (The analysis names the bound where the load's word picks a table:
        // `a_branch_bounded_record_and_a_base_pick_textures`. Here it is given.)
        let load = code.iter().find(|i| i.name() == Some("s_load_dword") && i.smem_soffset() != crate::OP_NULL).unwrap().pc;
        assert!(plan.inst_res.contains_key(&load) && !plan.inst_load.contains_key(&load));
        plan.load_bounds.insert(load, (13, 0x60, false));
        // Whether a select decided by the bound's compare (of an OpUDiv) reaches an address: an
        // access chain, a load or a pointer made of an integer, through values only.
        let bounded_address = |plan: &Plan, addresses: bool| {
            let mut spec = crate::translate::Spec::compute([64, 1, 1]);
            spec.addresses = addresses;
            let out = crate::translate::translate(&code, plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            // (Opcodes with a result type and id: loads, access chains, conversions, arithmetic,
            // compares, selects.)
            const VALUE: [u32; 20] = [61, 65, 66, 67, 113, 114, 120, 124, 128, 130, 132, 134, 169, 170, 176, 178, 194, 196, 197, 199];
            let mut ops: Vec<(u32, u32, Vec<u32>)> = Vec::new();
            let mut i = 5;
            while i < out.spirv.len() {
                let (op, n) = (out.spirv[i] & 0xFFFF, ((out.spirv[i] >> 16) as usize).max(1));
                if VALUE.contains(&op) && n >= 3 {
                    ops.push((op, out.spirv[i + 2], out.spirv[i + 3..i + n].to_vec()));
                }
                i += n;
            }
            let def = |id: u32| ops.iter().find(|o| o.1 == id).map(|o| o.0);
            let cmps: Vec<u32> = ops.iter().filter(|o| matches!(o.0, 176 | 178) && o.2.iter().any(|&a| def(a) == Some(134))).map(|o| o.1).collect();
            let mut reach: Vec<u32> = ops.iter().filter(|o| o.0 == 169 && cmps.contains(&o.2[0])).map(|o| o.1).collect();
            let mut k = 0;
            while k < reach.len() {
                let id = reach[k];
                for o in ops.iter().filter(|o| o.2.contains(&id)) {
                    if matches!(o.0, 61 | 65 | 66 | 67 | 120) {
                        return true;
                    }
                    if !reach.contains(&o.1) {
                        reach.push(o.1);
                    }
                }
                k += 1;
            }
            false
        };
        let mut unbounded = plan.clone();
        unbounded.load_bounds.clear();
        // Through a buffer binding and through a raw address (`Spec::addresses`).
        for addresses in [false, true] {
            assert!(bounded_address(&plan, addresses), "addresses {addresses}");
            assert!(!bounded_address(&unbounded, addresses), "addresses {addresses}");
        }
    }

    /// A ring of descriptors that moves each frame: the T#'s offset is a word of a record that
    /// only the pixel knows (an index into a list of records behind a pointer, used where a
    /// branch has it below their count), plus a base word; both lists behind the draw's pointer.
    /// The table is picked by its records, the default where the branch skips the load included.
    #[test]
    fn a_branch_bounded_record_and_a_base_pick_textures() {
        let sopp = |name: &str, imm: u32| 0xbf80_0000 | op_of(crate::tables::SOPP, name) << 16 | imm;
        let program = |between: &[u32], branch: bool, index: u32| {
            let mut w = vec![0xe030_2000, 0x8000_080e]; // buffer_load_dword v8, v14, s[0:3], 0 idxen
            w.push(0x7e18_0508); // v_readfirstlane_b32 s12, v8
            w.push(sop2("s_lshr_b32", 12, 12, 128 + 22));
            w.extend(smem("s_load_dword", 13, 4, None, 0x10)); // the count
            w.extend(smem("s_load_dword", 14, 4, None, 0x18)); // the base
            w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
            w.push(sopc("s_cmp_ge_u32", 12, 13));
            w.push(sop1("s_mov_b32", 15, 128));
            let skip = 4 + between.len() as u32;
            w.push(if branch { sopp("s_cbranch_scc1", skip) } else { sopp("s_nop", 0) });
            w.extend(between);
            w.extend([sop2("s_mul_i32", 16, index, LIT), 0x60]);
            w.extend(smem("s_load_dword", 15, 4, Some(16), 0x28)); // the record's word
            w.push(sop2("s_add_i32", 15, 15, 14));
            w.push(sop2("s_lshl_b32", 15, 15, 128 + 5));
            w.extend(smem("s_buffer_load_dwordx8", 20, 8, Some(15), 0));
            w.extend([0xf000_0708, 0x0005_1e26]); // image_load v30, [v38], s[20:27]
            w.push(0xbf81_0000);
            analyze(&crate::decode_program(&w).unwrap(), 12, 0)
        };
        let plan = program(&[], true, 12);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.table_picks.len(), 1, "{:?}", plan.resources);
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let pick = &plan.table_picks[&plan.resources[r].table.unwrap()];
        assert!(pick.by_branch(), "{:?}", pick.reg);
        assert!(crate::translate::learned_table(&plan, r, crate::translate::Learn::Tables(0)));
        // The translation reads 0 past the count: s13 holds it at the load, offset = index * 0x60.
        assert_eq!(plan.load_bounds.values().collect::<Vec<_>>(), [&(13, 0x60, false)]);
        // Once the count's register holds something else, no register stands for the bound.
        let moved = program(&[sop1("s_mov_b32", 13, 128)], true, 12);
        assert!(moved.load_bounds.is_empty(), "{:?}", moved.load_bounds);
        // The pointer at 0x10000: 4 records, base 1000, record i's word 10 + i at 0x28 + 0x60 i.
        let user = [0, 0, 0, 0, 0x10000, 0, 0, 0, 0, 0, 0, 0];
        let mut mem: HashMap<u64, u32> = [(0x10010, 4), (0x10018, 1000)].into_iter().collect();
        for i in 0..6u64 {
            mem.insert(0x10028 + 0x60 * i, 10 + i as u32);
        }
        struct Rec<'m> {
            m: Mem<'m>,
            word: u32,
            loads: u32,
        }
        impl<'a> ExprEnv<'a> for Rec<'_> {
            fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
                match p {
                    Prov::Record(_) => Some(self.word),
                    Prov::Expr(e) => e.eval(self),
                    p => self.m.leaf(p),
                }
            }
            fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32> {
                self.loads += 1;
                self.m.load(ptr, offset)
            }
        }
        let at = |idx: u32| {
            let mut env = Rec { m: Mem { user: &user, mem: &mem }, word: idx << 22, loads: 0 };
            (pick.reg.eval(&mut env), env.loads)
        };
        // Below the count: the record's word plus the base; at or past it, the default (0) plus
        // the base, and the record past the end is not read.
        assert_eq!(at(2), (Some((12 + 1000) << 5), 1));
        assert_eq!(at(4), (Some(1000 << 5), 0));
        assert_eq!(at(5), (Some(1000 << 5), 0));
        // Without the branch: no pick (no count bounds the record read).
        assert!(program(&[], false, 12).table_picks.is_empty());
        // The index changed after the comparison (s_add_i32 s12, s12, 1): no pick.
        let changed = program(&[sop2("s_add_i32", 12, 12, 129)], true, 12);
        assert!(changed.table_picks.is_empty(), "{:?}", changed.table_picks);
        // The same word read anew into another register (v_readfirstlane_b32 s17, v8; s_lshr_b32
        // s17, s17, 22): the same expression, but not the value compared (another lane's record,
        // where the lanes differ): no pick.
        let anew = program(&[0x7e22_0508, sop2("s_lshr_b32", 17, 17, 128 + 22)], true, 17);
        assert!(anew.table_picks.is_empty(), "{:?}", anew.table_picks);
        // A copy of the value compared (s_mov_b32 s17, s12): picked.
        assert_eq!(program(&[sop1("s_mov_b32", 17, 12)], true, 17).table_picks.len(), 1);
    }


    /// A table's offset read from a small buffer whose V# the program puts together (its address
    /// from user data, its stride set in place, as the club boxes' light map of NBA 2K27 does):
    /// the offset is known when the draw is prepared, and the plan holds the one T# it names, read
    /// at that entry, in place of a table (learned, before: a ring of descriptors moved on).
    #[test]
    fn a_table_offset_read_through_a_made_vsharp_names_one_texture() {
        let mut w = Vec::new();
        w.push(sop1("s_mov_b32", 24, 12));
        w.push(sop2("s_pack_ll_b32_b16", 16, 13, 128));
        w.extend([sop2("s_or_b32", 25, 16, LIT), 0x10000]);
        w.push(sop1("s_mov_b32", 26, 193)); // -1
        w.extend([sop1("s_mov_b32", 27, LIT), 0x3000_5004]);
        w.extend(smem("s_buffer_load_dword", 21, 24, None, 4));
        w.push(0xbf8c_c07f); // s_waitcnt lgkmcnt(0)
        w.push(sop2("s_lshl_b32", 22, 21, 128 + 5));
        w.extend(smem("s_buffer_load_dwordx8", 28, 0, Some(22), 0));
        w.push(0xbf8c_c07f);
        w.extend([0xf000_0708, 0x0007_1e26]); // image_load v30, [v38], s[28:35]
        w.push(0xbf81_0000);
        let plan = analyze(&crate::decode_program(&w).unwrap(), 14, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert!(plan.resources.iter().all(|r| r.kind != ResKind::ImageTable), "{:?}", plan.resources);
        let r = plan.resources.iter().find(|r| r.kind == ResKind::Image).expect("the image");
        // The heap at 0x20000 (32-byte records, a ring of 2^30); the small buffer at 0x10000 says
        // entry 7; entry 7's words are 0xa0 + k.
        let user = [0x20000, 32 << 16, 1 << 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10000, 0];
        let mut mem: HashMap<u64, u32> = [(0x10004, 7)].into_iter().collect();
        for k in 0..8u64 {
            mem.insert(0x20000 + 7 * 32 + 4 * k, 0xa0 + k as u32);
        }
        let words: Vec<Option<u32>> = r.dwords.iter().map(|d| Mem { user: &user, mem: &mem }.leaf(d)).collect();
        assert_eq!(words, (0..8).map(|k| Some(0xa0 + k)).collect::<Vec<_>>());
    }

}

#[test]
fn r128_record_table_uses_the_record_stride() {
    let words = [0x9356ff53, 0x3f8, 0xf4280012, 0xac000080, 0xf09c8108, 0x0100070c, 0xbf810000];
    let plan = analyze(&crate::decode_program(&words).unwrap(), 32, 8);
    assert!(plan.errors.is_empty(), "four-word record descriptors must resolve: {:?}", plan.errors);
    assert!(plan.resources.iter().any(|r| r.kind == ResKind::ImageTable && r.layout.stride == 0x3f8 && r.layout.start == 0x80));
}
