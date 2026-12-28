//! Pixel stages that interpolate the three vertices' values themselves, given the hardware's
//! interpolation instead.
//!
//! A title packs vertex attributes (two 16-bit texture coordinates in a dword, a tangent frame in
//! 32 bits), reads each vertex's bits in the pixel stage (`v_interp_mov_f32`), decodes them there
//! and adds the three results weighted by the barycentrics. On GPUs without per-vertex inputs that
//! takes a mesh stage (`mesh::vertex_to_mesh`), which costs far more than a vertex stage: NBA 2K27's
//! arena view took 109 ms of GPU time a frame with it and 75 without (M4 Max, 2026-12-28).
//!
//! `to_vertex` finds the sums `w0 f(v0) + w1 f(v1) + w2 f(v2)`, where `f` depends on nothing else,
//! and has the vertex stage give `f` of its own output, interpolated: the same number. Where all the
//! pixel stage's uses of vertices 1 and 2 are such sums the pipeline needs no mesh stage; anything
//! else is an error, and the caller keeps the mesh stage. What is left of vertex 0 is read flat:
//! right for triangle lists only (vertex 0 of a strip's odd triangles isn't its first).

use super::gs::BaryIo;
use rspirv::binary::Assemble;
use rspirv::dr::{self, Builder, Instruction, Module, Operand};
use rspirv::spirv::{BuiltIn, Capability, Decoration, GlslStd450Op, Op, StorageClass, Word};

type R<T> = Result<T, String>;

/// A hash of this file: what is kept of its answers is of this version.
pub const SOURCE: u64 = match u64::from_str_radix(env!("RDNA_CORNERS_HASH"), 16) {
    Ok(h) => h,
    Err(_) => panic!("RDNA_CORNERS_HASH"),
};

/// A quick hash for ids and small keys of them (FxHash's step), the same in every session: what is
/// made here follows the tables' order in places, and the pipeline store finds it by its text. (With
/// std's, seeded anew each time, every session built all of NBA 2K27's second states again,
/// 2026-12-28.)
#[derive(Clone, Copy, Default)]
struct Quick(u64);
impl std::hash::Hasher for Quick {
    fn finish(&self) -> u64 {
        // (The table takes its place from the low bits and its tag from the top ones.)
        self.0 ^ self.0 >> 32
    }
    fn write(&mut self, b: &[u8]) {
        b.iter().for_each(|&b| self.write_u64(b as u64));
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<Quick>>;
type HashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<Quick>>;

/// Most terms a sum is followed with.
const TERMS: usize = 24;
/// Most values given to the interpolator in place of the vertices' own.
const VALUES: usize = 32;

/// A term: `c` × a weight × `f` of a vertex × the values `s`.
#[derive(Clone, Debug)]
struct Term {
    c: f32,
    /// 0 none, 1 and 2 the barycentrics of vertices 1 and 2, 3 and 4 the linear ones.
    w: u8,
    f: Option<F>,
    s: Vec<Word>,
}

/// The product of values computed from vertex `corner`: each one's canon (the same for the same
/// function of another vertex), the value, and what it is times to be the canon's.
#[derive(Clone, Debug)]
struct F {
    corner: u8,
    parts: Vec<(u32, Word, f32)>,
}

impl F {
    fn like(&self, o: &F) -> bool {
        self.parts.len() == o.parts.len() && self.parts.iter().zip(&o.parts).all(|(a, b)| a.0 == b.0)
    }
}

#[derive(Clone, Debug)]
enum Kind {
    /// The same everywhere.
    Const,
    /// Of one vertex's values and constants.
    Pure(u8),
    /// With weights, or of several vertices.
    Sum(Vec<Term>),
    /// Anything else.
    Free,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Lit(u32),
    Of(u32),
}

fn commutes(op: Op) -> bool {
    matches!(op, Op::FAdd | Op::FMul | Op::IAdd | Op::IMul | Op::BitwiseAnd | Op::BitwiseOr | Op::BitwiseXor | Op::LogicalAnd | Op::LogicalOr | Op::LogicalEqual | Op::LogicalNotEqual | Op::IEqual | Op::INotEqual | Op::FOrdEqual | Op::FUnordNotEqual)
}

/// Whether `op` only computes its result from its operands.
fn computes(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        Bitcast | FAdd | FSub | FMul | FDiv | FNegate | FMod | FRem | IAdd | ISub | IMul | SNegate | UDiv | SDiv | UMod | SMod | SRem | Not | BitwiseAnd | BitwiseOr | BitwiseXor | ShiftLeftLogical | ShiftRightLogical | ShiftRightArithmetic | BitFieldUExtract | BitFieldSExtract | BitFieldInsert | BitReverse | BitCount | ConvertFToU | ConvertFToS | ConvertUToF | ConvertSToF | UConvert | SConvert | FConvert | Select | LogicalAnd | LogicalOr | LogicalNot | LogicalEqual | LogicalNotEqual | IEqual | INotEqual | ULessThan | ULessThanEqual | UGreaterThan | UGreaterThanEqual | SLessThan | SLessThanEqual | SGreaterThan | SGreaterThanEqual | FOrdEqual | FOrdNotEqual | FUnordEqual | FUnordNotEqual | FOrdLessThan | FOrdLessThanEqual | FOrdGreaterThan | FOrdGreaterThanEqual | FUnordLessThan | FUnordLessThanEqual | FUnordGreaterThan | FUnordGreaterThanEqual | IsNan | IsInf | CompositeExtract | CompositeConstruct | VectorShuffle | ExtInst | Dot
    )
}

/// Whether an instruction may go when nothing uses its result.
fn removable(op: Op) -> bool {
    computes(op) || matches!(op, Op::Load | Op::AccessChain | Op::InBoundsAccessChain | Op::Phi | Op::Undef | Op::CopyObject | Op::Variable)
}

fn ids(i: &Instruction) -> impl Iterator<Item = Word> + '_ {
    i.operands.iter().filter_map(|o| match o {
        Operand::IdRef(x) | Operand::IdScope(x) | Operand::IdMemorySemantics(x) => Some(*x),
        _ => None,
    })
}

fn ids_mut(i: &mut Instruction) -> impl Iterator<Item = &mut Word> + '_ {
    i.operands.iter_mut().filter_map(|o| match o {
        Operand::IdRef(x) | Operand::IdScope(x) | Operand::IdMemorySemantics(x) => Some(x),
        _ => None,
    })
}

fn decoration(m: &Module, id: Word, d: Decoration) -> Option<&[Operand]> {
    m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(d)).map(|a| &a.operands[2..])
}

/// The variables of a storage class at a location: (location, variable, pointee type).
fn located(m: &Module, sc: StorageClass) -> Vec<(u32, Word, Word)> {
    let vars = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(sc));
    vars.filter_map(|v| {
        let id = v.result_id?;
        let l = decoration(m, id, Decoration::Location)?[0].unwrap_literal_bit32();
        let p = m.types_global_values.iter().find(|i| i.result_id == v.result_type)?;
        Some((l, id, p.operands[1].unwrap_id_ref()))
    })
    .collect()
}

fn new_id(m: &mut Module) -> Word {
    let h = m.header.as_mut().unwrap();
    h.bound += 1;
    h.bound - 1
}

/// Function `f`'s whole-value variables as values with phis.
fn registers_to_values(m: &mut Module, f: usize) -> R<()> {
    let blocks = &m.functions[f].blocks;
    // The variables only loaded and stored whole.
    let mut vars: HashMap<Word, (usize, Word, Option<Word>)> = HashMap::default();
    let pointee: HashMap<Word, Word> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::TypePointer).map(|i| (i.result_id.unwrap(), i.operands[1].unwrap_id_ref())).collect();
    for i in blocks[0].instructions.iter().filter(|i| i.class.opcode == Op::Variable) {
        vars.insert(i.result_id.unwrap(), (0, pointee[&i.result_type.unwrap()], i.operands.get(1).map(|o| o.unwrap_id_ref())));
    }
    for i in blocks.iter().flat_map(|b| &b.instructions) {
        let whole = matches!(i.class.opcode, Op::Load | Op::Store);
        for (n, x) in ids(i).enumerate() {
            if !(whole && n == 0) {
                vars.remove(&x);
            }
        }
    }
    for (n, v) in vars.values_mut().enumerate() {
        v.0 = n;
    }
    if vars.is_empty() {
        return Ok(());
    }
    let nv = vars.len();
    let mut types = vec![(0, None); nv];
    for v in vars.values() {
        types[v.0] = (v.1, v.2);
    }
    let at: HashMap<Word, usize> = blocks.iter().enumerate().map(|(n, b)| (b.label.as_ref().unwrap().result_id.unwrap(), n)).collect();
    let next: Vec<Vec<usize>> = blocks
        .iter()
        .map(|b| {
            let t = b.instructions.last().unwrap();
            let mut n: Vec<usize> = match t.class.opcode {
                Op::Branch | Op::BranchConditional | Op::Switch => ids(t).filter_map(|x| at.get(&x).copied()).collect(),
                _ => Vec::new(),
            };
            n.sort_unstable();
            n.dedup();
            n
        })
        .collect();
    // Reverse postorder.
    let mut order = Vec::new();
    let mut seen = vec![false; blocks.len()];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((b, k)) = stack.pop() {
        if let Some(&s) = next[b].get(k) {
            stack.push((b, k + 1));
            if !std::mem::replace(&mut seen[s], true) {
                stack.push((s, 0));
            }
        } else {
            order.push(b);
        }
    }
    order.reverse();
    let mut prev = vec![Vec::new(); blocks.len()];
    for &b in &order {
        for &s in &next[b] {
            prev[s].push(b);
        }
    }
    // What is read before it is written, by block, then with what follows.
    let words = nv.div_ceil(64);
    let (mut live, mut kills) = (vec![vec![0u64; words]; blocks.len()], vec![vec![0u64; words]; blocks.len()]);
    for (n, b) in blocks.iter().enumerate() {
        for i in &b.instructions {
            let Some(v) = matches!(i.class.opcode, Op::Load | Op::Store).then(|| vars.get(&i.operands[0].unwrap_id_ref())).flatten() else { continue };
            let (w, bit) = (v.0 / 64, 1u64 << (v.0 % 64));
            if i.class.opcode == Op::Store {
                kills[n][w] |= bit;
            } else if kills[n][w] & bit == 0 {
                live[n][w] |= bit;
            }
        }
    }
    loop {
        let mut more = false;
        for &b in order.iter().rev() {
            for w in 0..words {
                let out = next[b].iter().fold(0, |a, &s| a | live[s][w]);
                let v = live[b][w] | out & !kills[b][w];
                more |= v != live[b][w];
                live[b][w] = v;
            }
        }
        if !more {
            break;
        }
    }
    let mut undefs: HashMap<Word, Word> = HashMap::default();
    let mut start = vec![0; nv];
    for (n, &(ty, init)) in types.iter().enumerate() {
        start[n] = match init {
            Some(x) => x,
            None => match undefs.get(&ty) {
                Some(&u) => u,
                None => {
                    let id = new_id(m);
                    m.types_global_values.push(Instruction::new(Op::Undef, Some(ty), Some(id), vec![]));
                    undefs.insert(ty, id);
                    id
                }
            },
        };
    }
    // Each block's values, with a phi for every live variable where paths meet.
    let mut phis: Vec<Vec<(usize, Word)>> = vec![Vec::new(); blocks_len(m, f)];
    let mut outs: Vec<Option<Vec<Word>>> = vec![None; blocks_len(m, f)];
    let mut same: HashMap<Word, Word> = HashMap::default();
    for &b in &order {
        let mut now = match prev[b].as_slice() {
            [] => start.clone(),
            [p] if outs[*p].is_some() => outs[*p].clone().unwrap(),
            _ => {
                let mut now = start.clone();
                for (n, at) in now.iter_mut().enumerate() {
                    if live[b][n / 64] >> (n % 64) & 1 != 0 {
                        *at = new_id(m);
                        phis[b].push((n, *at));
                    }
                }
                now
            }
        };
        for i in &mut m.functions[f].blocks[b].instructions {
            for x in ids_mut(i) {
                if let Some(&y) = same.get(x) {
                    *x = y;
                }
            }
            match i.class.opcode {
                Op::Load => {
                    if let Some(v) = vars.get(&i.operands[0].unwrap_id_ref()) {
                        same.insert(i.result_id.unwrap(), now[v.0]);
                    }
                }
                Op::Store => {
                    if let Some(v) = vars.get(&i.operands[0].unwrap_id_ref()) {
                        now[v.0] = i.operands[1].unwrap_id_ref();
                    }
                }
                _ => {}
            }
        }
        outs[b] = Some(now);
    }
    let labels: Vec<Word> = m.functions[f].blocks.iter().map(|b| b.label.as_ref().unwrap().result_id.unwrap()).collect();
    for (b, block) in m.functions[f].blocks.iter_mut().enumerate() {
        block.instructions.retain(|i| match i.class.opcode {
            Op::Load | Op::Store => !vars.contains_key(&i.operands[0].unwrap_id_ref()),
            Op::Variable => !vars.contains_key(&i.result_id.unwrap()),
            _ => true,
        });
        // (Uses of loads in blocks before them in `order`: phis the title's stage had.)
        for i in &mut block.instructions {
            for x in ids_mut(i) {
                *x = *same.get(x).unwrap_or(x);
            }
        }
        let new = phis[b].iter().map(|&(n, id)| {
            let from = prev[b].iter().flat_map(|&p| [Operand::IdRef(outs[p].as_ref().unwrap()[n]), Operand::IdRef(labels[p])]);
            Instruction::new(Op::Phi, Some(types[n].0), Some(id), from.collect())
        });
        block.instructions.splice(0..0, new.collect::<Vec<_>>());
    }
    // (Debug names and decorations of what is gone.)
    m.debug_names.retain(|i| !ids(i).any(|x| vars.contains_key(&x) || same.contains_key(&x)));
    m.annotations.retain(|i| !ids(i).any(|x| vars.contains_key(&x) || same.contains_key(&x)));
    Ok(())
}

fn blocks_len(m: &Module, f: usize) -> usize {
    m.functions[f].blocks.len()
}

/// Selects by a constant or of something undefined, copies and phis of one value, gone.
fn fold(m: &mut Module, f: usize) {
    let truth: HashMap<Word, bool> = m.types_global_values.iter().filter(|i| matches!(i.class.opcode, Op::ConstantTrue | Op::ConstantFalse)).map(|i| (i.result_id.unwrap(), i.class.opcode == Op::ConstantTrue)).collect();
    let undefs: HashSet<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Undef).filter_map(|i| i.result_id).collect();
    let bits: HashMap<Word, u32> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Constant && i.operands.len() == 1).filter_map(|i| Some((i.result_id?, if let Operand::LiteralBit32(b) = i.operands[0] { b } else { return None }))).collect();
    loop {
        // (A condition kept as a mask's bit: `cond ? 1 : 0`, and `& 1`.)
        let mut masks: HashMap<Word, (Word, u32, u32)> = HashMap::default();
        let mut same: HashMap<Word, Word> = HashMap::default();
        let find = |same: &HashMap<Word, Word>, mut x: Word| {
            while let Some(&y) = same.get(&x) {
                x = y;
            }
            x
        };
        for i in m.functions[f].blocks.iter().flat_map(|b| &b.instructions) {
            let Some(id) = i.result_id else { continue };
            match i.class.opcode {
                Op::Select => {
                    let [c, a, b] = [0, 1, 2].map(|n| find(&same, i.operands[n].unwrap_id_ref()));
                    if let (Some(&a), Some(&b)) = (bits.get(&a), bits.get(&b)) {
                        masks.insert(id, (c, a, b));
                    }
                }
                Op::BitwiseAnd => {
                    let [a, b] = [0, 1].map(|n| find(&same, i.operands[n].unwrap_id_ref()));
                    for (a, b) in [(a, b), (b, a)] {
                        if let (Some(&(c, x, y)), Some(&k)) = (masks.get(&a), bits.get(&b)) {
                            masks.insert(id, (c, x & k, y & k));
                        }
                    }
                }
                _ => {}
            }
            let is = match i.class.opcode {
                Op::INotEqual if bits.get(&find(&same, i.operands[1].unwrap_id_ref())) == Some(&0) => masks.get(&find(&same, i.operands[0].unwrap_id_ref())).filter(|m| m.1 != 0 && m.2 == 0).map(|m| m.0),
                Op::CopyObject => Some(find(&same, i.operands[0].unwrap_id_ref())),
                Op::Select => {
                    let [c, a, b] = [0, 1, 2].map(|n| find(&same, i.operands[n].unwrap_id_ref()));
                    match truth.get(&c) {
                        Some(&t) => Some(if t { a } else { b }),
                        None if undefs.contains(&b) || a == b => Some(a),
                        None if undefs.contains(&a) => Some(b),
                        None => None,
                    }
                }
                Op::Phi => {
                    let mut one = None;
                    let alike = i.operands.iter().step_by(2).map(|o| find(&same, o.unwrap_id_ref())).filter(|&x| x != id).all(|x| *one.get_or_insert(x) == x);
                    one.filter(|_| alike)
                }
                _ => None,
            };
            if let Some(x) = is.filter(|&x| x != id) {
                same.insert(id, x);
            }
        }
        if same.is_empty() {
            return;
        }
        for b in &mut m.functions[f].blocks {
            b.instructions.retain(|i| !i.result_id.is_some_and(|x| same.contains_key(&x)));
            for x in b.instructions.iter_mut().flat_map(ids_mut) {
                *x = find(&same, *x);
            }
        }
        m.annotations.retain(|i| !ids(i).any(|x| same.contains_key(&x)));
        m.debug_names.retain(|i| !ids(i).any(|x| same.contains_key(&x)));
    }
}

/// Words computed from constants alone, and operations that change nothing. Whether any went.
fn constants(m: &mut Module, f: usize) -> bool {
    let g = &m.types_global_values;
    let Some(u) = g.iter().find(|i| i.class.opcode == Op::TypeInt && i.operands[0] == Operand::LiteralBit32(32) && i.operands[1] == Operand::LiteralBit32(0)).and_then(|i| i.result_id) else { return false };
    let glsl = m.ext_inst_imports.iter().find(|i| i.operands[0] == Operand::LiteralString("GLSL.std.450".into())).and_then(|i| i.result_id);
    let mut bits: HashMap<Word, u32> = HashMap::default();
    let mut words: HashMap<u32, Word> = HashMap::default();
    let mut truth: HashMap<bool, Word> = HashMap::default();
    let mut boolt = None;
    for i in g {
        match (i.class.opcode, i.operands.first()) {
            (Op::Constant, Some(&Operand::LiteralBit32(b))) if i.operands.len() == 1 && i.result_type == Some(u) => {
                bits.insert(i.result_id.unwrap(), b);
                words.entry(b).or_insert(i.result_id.unwrap());
            }
            (op @ (Op::ConstantTrue | Op::ConstantFalse), _) => drop(truth.insert(op == Op::ConstantTrue, i.result_id.unwrap())),
            (Op::TypeBool, _) => boolt = i.result_id,
            _ => {}
        }
    }
    let mut bound = m.header.as_ref().unwrap().bound;
    let mut made = Vec::new();
    let mut went = false;
    for i in m.functions[f].blocks.iter_mut().flat_map(|b| &mut b.instructions) {
        let op = i.class.opcode;
        if !computes(op) || i.result_type != Some(u) && i.result_type != boolt {
            continue;
        }
        let a: Vec<Word> = ids(i).filter(|&x| Some(x) != glsl).collect();
        let k: Vec<Option<u32>> = a.iter().map(|x| bits.get(x).copied()).collect();
        enum To {
            Word(u32),
            Truth(bool),
            Same(Word),
        }
        let to = match (op, k.as_slice()) {
            (Op::BitwiseAnd, [Some(x), Some(y)]) => To::Word(x & y),
            (Op::BitwiseOr, [Some(x), Some(y)]) => To::Word(x | y),
            (Op::BitwiseXor, [Some(x), Some(y)]) => To::Word(x ^ y),
            (Op::Not, [Some(x)]) => To::Word(!x),
            (Op::IAdd, [Some(x), Some(y)]) => To::Word(x.wrapping_add(*y)),
            (Op::ISub, [Some(x), Some(y)]) => To::Word(x.wrapping_sub(*y)),
            (Op::ShiftLeftLogical, [Some(x), Some(y)]) if *y < 32 => To::Word(x << y),
            (Op::ShiftRightLogical, [Some(x), Some(y)]) if *y < 32 => To::Word(x >> y),
            (Op::IEqual, [Some(x), Some(y)]) => To::Truth(x == y),
            (Op::INotEqual, [Some(x), Some(y)]) => To::Truth(x != y),
            (Op::ULessThan, [Some(x), Some(y)]) => To::Truth(x < y),
            (Op::ExtInst, [Some(x), Some(y)]) if i.operands[1] == Operand::LiteralExtInstInteger(GlslStd450Op::UMin as u32) => To::Word(*x.min(y)),
            (Op::BitwiseAnd, [_, Some(0)] | [Some(0), _]) => To::Word(0),
            (Op::BitwiseAnd, [_, Some(u32::MAX)]) | (Op::BitwiseOr | Op::BitwiseXor | Op::IAdd | Op::ISub | Op::ShiftLeftLogical | Op::ShiftRightLogical, [_, Some(0)]) => To::Same(a[0]),
            (Op::BitwiseAnd, [Some(u32::MAX), _]) | (Op::BitwiseOr | Op::BitwiseXor | Op::IAdd, [Some(0), _]) => To::Same(a[1]),
            _ => continue,
        };
        let id = match to {
            To::Same(x) => x,
            To::Word(w) => *words.entry(w).or_insert_with(|| {
                made.push(Instruction::new(Op::Constant, Some(u), Some(bound), vec![Operand::LiteralBit32(w)]));
                bits.insert(bound, w);
                bound += 1;
                bound - 1
            }),
            To::Truth(t) => *truth.entry(t).or_insert_with(|| {
                made.push(Instruction::new(if t { Op::ConstantTrue } else { Op::ConstantFalse }, boolt, Some(bound), vec![]));
                bound += 1;
                bound - 1
            }),
        };
        // (Its uses here see through it at once; `fold` takes it away.)
        if let Some(&b) = bits.get(&id) {
            bits.insert(i.result_id.unwrap(), b);
        }
        *i = Instruction::new(Op::CopyObject, i.result_type, i.result_id, vec![Operand::IdRef(id)]);
        went = true;
    }
    m.header.as_mut().unwrap().bound = bound;
    m.types_global_values.extend(made);
    went
}

/// Function `f` without the bits nothing reads: 16-bit results are written to half a register,
/// whose other half keeps what was there. Whether any went.
fn shed(m: &mut Module, f: usize) -> bool {
    let bits: HashMap<Word, u32> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Constant && i.operands.len() == 1).filter_map(|i| Some((i.result_id?, if let Operand::LiteralBit32(b) = i.operands[0] { b } else { return None }))).collect();
    let glsl = m.ext_inst_imports.iter().find(|i| i.operands[0] == Operand::LiteralString("GLSL.std.450".into())).and_then(|i| i.result_id);
    let mut code: HashMap<Word, (Op, Vec<Operand>)> = HashMap::default();
    for i in m.functions[f].blocks.iter().flat_map(|b| &b.instructions) {
        if let Some(id) = i.result_id {
            code.insert(id, (i.class.opcode, i.operands.clone()));
        }
    }
    let word = m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeInt && i.operands[0] == Operand::LiteralBit32(32) && i.operands[1] == Operand::LiteralBit32(0)).and_then(|i| i.result_id);
    // The bits of each operand an instruction reads for the bits `n` of its result.
    let reads = |op: Op, o: &[Operand], n: u32| -> Vec<(usize, u32)> {
        let k = |x: usize| bits.get(&o[x].unwrap_id_ref()).copied();
        let all = || o.iter().enumerate().filter(|(_, o)| matches!(o, Operand::IdRef(_) | Operand::IdScope(_) | Operand::IdMemorySemantics(_))).map(|(x, _)| (x, u32::MAX)).collect();
        match op {
            Op::BitwiseAnd => match (k(0), k(1)) {
                (_, Some(m)) => vec![(0, n & m), (1, u32::MAX)],
                (Some(m), _) => vec![(0, u32::MAX), (1, n & m)],
                _ => vec![(0, n), (1, n)],
            },
            Op::BitwiseOr | Op::BitwiseXor => vec![(0, n), (1, n)],
            Op::Not | Op::CopyObject => vec![(0, n)],
            Op::Select => vec![(0, u32::MAX), (1, n), (2, n)],
            Op::Phi => (0..o.len()).map(|x| (x, if x % 2 == 0 { n } else { u32::MAX })).collect(),
            Op::ShiftLeftLogical => match k(1) {
                Some(s) if s < 32 => vec![(0, n >> s), (1, u32::MAX)],
                _ => all(),
            },
            Op::ShiftRightLogical => match k(1) {
                Some(s) if s < 32 => vec![(0, n << s), (1, u32::MAX)],
                _ => all(),
            },
            Op::BitFieldUExtract | Op::BitFieldSExtract => match (k(1), k(2)) {
                (Some(at), Some(w)) if at < 32 && w >= 1 && at + w <= 32 => vec![(0, (u32::MAX >> (32 - w)) << at), (1, u32::MAX), (2, u32::MAX)],
                _ => all(),
            },
            // (Two halves, each a component: which are read is a mask of components here.)
            Op::ExtInst if Some(o[0].unwrap_id_ref()) == glsl && o[1] == Operand::LiteralExtInstInteger(GlslStd450Op::UnpackHalf2x16 as u32) => vec![(2, if n & 1 != 0 { 0xFFFF } else { 0 } | if n & 2 != 0 { 0xFFFF_0000 } else { 0 })],
            Op::ExtInst if Some(o[0].unwrap_id_ref()) == glsl && o[1] == Operand::LiteralExtInstInteger(GlslStd450Op::PackHalf2x16 as u32) => vec![(2, (n & 0xFFFF != 0) as u32 | ((n >> 16 != 0) as u32) << 1)],
            Op::CompositeExtract if o.len() == 2 => vec![(0, if halves(&code, glsl, &o[0]) { 1 << o[1].unwrap_literal_bit32() } else { u32::MAX })],
            _ => all(),
        }
    };
    // What of each value is read.
    let mut need: HashMap<Word, u32> = HashMap::default();
    let mut work: Vec<Word> = Vec::new();
    let ask = |need: &mut HashMap<Word, u32>, work: &mut Vec<Word>, x: Word, n: u32| {
        if n != 0 && code.contains_key(&x) {
            let v = need.entry(x).or_insert(0);
            if *v | n != *v {
                *v |= n;
                work.push(x);
            }
        }
    };
    for i in m.functions[f].blocks.iter().flat_map(|b| &b.instructions).filter(|i| !removable(i.class.opcode)) {
        ids(i).for_each(|x| ask(&mut need, &mut work, x, u32::MAX));
    }
    while let Some(x) = work.pop() {
        let (op, o) = &code[&x];
        for (at, n) in reads(*op, o, need[&x]) {
            if let Some(y) = id_of(&o[at]) {
                ask(&mut need, &mut work, y, n);
            }
        }
    }
    // A value the bits `n` of `x` can be read from: without parts that have none of them.
    fn none(code: &HashMap<Word, (Op, Vec<Operand>)>, bits: &HashMap<Word, u32>, x: Word, n: u32, deep: u32) -> bool {
        if let Some(b) = bits.get(&x) {
            return b & n == 0;
        }
        let (Some((op, o)), true) = (code.get(&x), deep > 0) else { return false };
        let k = |x: usize| bits.get(&o[x].unwrap_id_ref()).copied();
        let sub = |x: usize, n: u32| none(code, bits, o[x].unwrap_id_ref(), n, deep - 1);
        match op {
            Op::BitwiseAnd => k(1).is_some_and(|m| m & n == 0 || sub(0, n & m)) || k(0).is_some_and(|m| m & n == 0 || sub(1, n & m)),
            Op::BitwiseOr => sub(0, n) && sub(1, n),
            Op::ShiftLeftLogical => k(1).is_some_and(|s| s < 32 && (n >> s == 0 || sub(0, n >> s))),
            Op::ShiftRightLogical => k(1).is_some_and(|s| s < 32 && (n << s == 0 || sub(0, n << s))),
            Op::Select => sub(1, n) && sub(2, n),
            Op::BitFieldUExtract => k(2).is_some_and(|w| w < 32 && n & ((1 << w) - 1) == 0),
            _ => false,
        }
    }
    let peel = |mut x: Word, n: u32| {
        while let Some((op, o)) = code.get(&x) {
            let k = |x: usize| bits.get(&o[x].unwrap_id_ref()).copied();
            x = match op {
                Op::BitwiseAnd if k(1).is_some_and(|m| m & n == n) => o[0].unwrap_id_ref(),
                Op::BitwiseAnd if k(0).is_some_and(|m| m & n == n) => o[1].unwrap_id_ref(),
                Op::BitwiseOr if none(&code, &bits, o[0].unwrap_id_ref(), n, 6) => o[1].unwrap_id_ref(),
                Op::BitwiseOr if none(&code, &bits, o[1].unwrap_id_ref(), n, 6) => o[0].unwrap_id_ref(),
                Op::CopyObject => o[0].unwrap_id_ref(),
                _ => break,
            };
        }
        x
    };
    let zero = bits.iter().filter(|x| *x.1 == 0 && m.types_global_values.iter().any(|i| i.result_id == Some(*x.0) && Some(i.result_type) == word.map(Some))).map(|x| *x.0).min();
    let mut went = false;
    let mut none_of: Vec<(usize, usize, usize, Word)> = Vec::new();
    for (b, block) in m.functions[f].blocks.iter_mut().enumerate() {
        for (at, i) in block.instructions.iter_mut().enumerate() {
            let op = i.class.opcode;
            let n = match i.result_id {
                Some(x) if removable(op) => match need.get(&x) {
                    Some(&n) => n,
                    None => continue,
                },
                _ => continue,
            };
            // (A mask over bits that are none, or the only ones.)
            if op == Op::BitwiseAnd {
                let [a, b] = [0, 1].map(|n| i.operands[n].unwrap_id_ref());
                if let Some((x, k)) = bits.get(&b).map(|&k| (a, k)).or_else(|| bits.get(&a).map(|&k| (b, k))) {
                    let to = if none(&code, &bits, x, k, 6) { zero } else if none(&code, &bits, x, !k, 6) { Some(x) } else { None };
                    if let Some(to) = to {
                        *i = Instruction::new(Op::CopyObject, i.result_type, i.result_id, vec![Operand::IdRef(to)]);
                        went = true;
                        continue;
                    }
                }
            }
            for (o, n) in reads(op, &i.operands.clone(), n) {
                let Some(x) = id_of(&i.operands[o]) else { continue };
                if n == 0 {
                    none_of.push((b, at, o, x));
                } else if n != u32::MAX && op != Op::Phi && op != Op::CompositeExtract {
                    let y = peel(x, n);
                    if y != x {
                        i.operands[o] = Operand::IdRef(y);
                        went = true;
                    }
                }
            }
        }
    }
    // (What nothing of is read: anything.)
    let types: HashMap<Word, Word> = m.functions[f].blocks.iter().flat_map(|b| &b.instructions).filter_map(|i| Some((i.result_id?, i.result_type?))).collect();
    let mut undefs: HashMap<Word, Word> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Undef).map(|i| (i.result_type.unwrap(), i.result_id.unwrap())).collect();
    for (b, at, o, x) in none_of {
        let Some(&ty) = types.get(&x) else { continue };
        let u = match undefs.get(&ty) {
            Some(&u) => u,
            None => {
                let u = new_id(m);
                m.types_global_values.push(Instruction::new(Op::Undef, Some(ty), Some(u), vec![]));
                undefs.insert(ty, u);
                u
            }
        };
        m.functions[f].blocks[b].instructions[at].operands[o] = Operand::IdRef(u);
        went = true;
    }
    went
}

fn id_of(o: &Operand) -> Option<Word> {
    if let Operand::IdRef(x) = o {
        Some(*x)
    } else {
        None
    }
}

/// Whether `x` is `unpackHalf2x16` of something.
fn halves(code: &HashMap<Word, (Op, Vec<Operand>)>, glsl: Option<Word>, x: &Operand) -> bool {
    id_of(x).and_then(|x| code.get(&x)).is_some_and(|(op, o)| *op == Op::ExtInst && id_of(&o[0]) == glsl && o[1] == Operand::LiteralExtInstInteger(GlslStd450Op::UnpackHalf2x16 as u32))
}

/// What is known where a value matters.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
enum Fact {
    True(Word),
    False(Word),
    /// The word's lowest bit is set (a lane's bit of an EXEC mask).
    Bit(Word),
    /// It is this number; it isn't (the block to run next, `pc == 1672`).
    Is(Word, u32),
    Isnt(Word, u32),
}

/// A set of facts, by its number in `Sets`; None: everything (nothing reaches there).
type Facts = Option<u32>;
/// No facts.
const NOTHING: Facts = Some(0);

/// The sets of facts met, each once, and what was worked out of them: a large pixel stage asks the
/// same few questions of the same few sets hundreds of thousands of times.
struct Sets {
    /// Sorted.
    all: Vec<std::rc::Rc<[Fact]>>,
    number: HashMap<std::rc::Rc<[Fact]>, u32>,
    both: HashMap<(u32, u32), u32>,
    with: HashMap<(u32, u32), u32>,
    with_one: HashMap<(u32, Fact), u32>,
    holds: HashMap<(u32, Word), Option<bool>>,
    /// By the facts on the way, those after it, and the way.
    before: HashMap<(u32, u32, usize, usize), Option<Facts>>,
}

impl Sets {
    fn new() -> Sets {
        let none: std::rc::Rc<[Fact]> = std::rc::Rc::new([]);
        let mut number = HashMap::default();
        number.insert(none.clone(), 0);
        Sets { all: vec![none], number, both: Default::default(), with: Default::default(), with_one: Default::default(), holds: Default::default(), before: Default::default() }
    }
    fn number(&mut self, v: Vec<Fact>) -> u32 {
        if let Some(&n) = self.number.get(v.as_slice()) {
            return n;
        }
        let (v, n): (std::rc::Rc<[Fact]>, u32) = (v.into(), self.all.len() as u32);
        self.all.push(v.clone());
        self.number.insert(v, n);
        n
    }
}

struct Logic {
    code: HashMap<Word, (Op, Vec<Word>)>,
    bits: HashMap<Word, u32>,
    truth: HashMap<Word, bool>,
    sets: std::cell::RefCell<Sets>,
}

impl Logic {
    fn facts(&self, a: u32) -> std::rc::Rc<[Fact]> {
        self.sets.borrow().all[a as usize].clone()
    }
    fn bit(&self, x: Word) -> Option<Word> {
        // (x & 1) != 0
        let (Op::INotEqual, a) = self.code.get(&x)? else { return None };
        let (a, z) = (a[0], a[1]);
        let a = if self.bits.get(&z) == Some(&0) { a } else { return None };
        let (Op::BitwiseAnd, b) = self.code.get(&a)? else { return None };
        match (self.bits.get(&b[0]), self.bits.get(&b[1])) {
            (_, Some(1)) => Some(b[0]),
            (Some(1), _) => Some(b[1]),
            _ => None,
        }
    }
    /// `f` and what follows from it.
    fn follow(&self, f: Fact, out: &mut Vec<Fact>) {
        if out.contains(&f) || out.len() > 64 {
            return;
        }
        out.push(f);
        // (A comparison with a number, both ways.)
        if let Fact::True(x) | Fact::False(x) = f {
            if let Some((op @ (Op::IEqual | Op::INotEqual), a)) = self.code.get(&x) {
                if let Some((x, k)) = self.with_number(a) {
                    let same = (*op == Op::IEqual) == matches!(f, Fact::True(_));
                    self.follow(if same { Fact::Is(x, k) } else { Fact::Isnt(x, k) }, out);
                }
            }
        }
        match f {
            Fact::Is(x, k) | Fact::Isnt(x, k) => {
                if let Some((Op::Select, a)) = self.code.get(&x) {
                    if let (Some(&p), Some(&q)) = (self.bits.get(&a[1]), self.bits.get(&a[2])) {
                        let same = matches!(f, Fact::Is(..));
                        if p != q && (k == p || k == q) {
                            self.follow(if (k == p) == same { Fact::True(a[0]) } else { Fact::False(a[0]) }, out);
                        }
                    }
                }
            }
            Fact::True(x) => {
                if let Some(w) = self.bit(x) {
                    self.follow(Fact::Bit(w), out);
                }
                match self.code.get(&x) {
                    Some((op @ (Op::IEqual | Op::INotEqual), a)) => {
                        if let Some((c, first)) = self.chosen(a) {
                            self.follow(if first == (*op == Op::IEqual) { Fact::True(c) } else { Fact::False(c) }, out);
                        }
                    }
                    Some((Op::LogicalAnd, a)) => a.iter().for_each(|&a| self.follow(Fact::True(a), out)),
                    Some((Op::LogicalNot, a)) => self.follow(Fact::False(a[0]), out),
                    _ => {}
                }
            }
            Fact::False(x) => match self.code.get(&x) {
                Some((op @ (Op::IEqual | Op::INotEqual), a)) => {
                    if let Some((c, first)) = self.chosen(a) {
                        self.follow(if first == (*op == Op::INotEqual) { Fact::True(c) } else { Fact::False(c) }, out);
                    }
                }
                Some((Op::LogicalOr, a)) => a.iter().for_each(|&a| self.follow(Fact::False(a), out)),
                Some((Op::LogicalNot, a)) => self.follow(Fact::True(a[0]), out),
                _ => {}
            },
            Fact::Bit(x) => match self.code.get(&x) {
                Some((Op::BitwiseAnd, a)) => a.iter().filter(|a| !self.bits.contains_key(a)).for_each(|&a| self.follow(Fact::Bit(a), out)),
                Some((Op::Select, a)) => {
                    let bit = |x: Word| self.bits.get(&x).map(|b| b & 1);
                    if bit(a[2]) == Some(0) {
                        self.follow(Fact::True(a[0]), out);
                        self.follow(Fact::Bit(a[1]), out);
                    } else if bit(a[1]) == Some(0) {
                        self.follow(Fact::False(a[0]), out);
                        self.follow(Fact::Bit(a[2]), out);
                    }
                }
                _ => {}
            },
        }
    }
    /// What holds on a way out of a block where `a` does. None: it isn't taken.
    fn along(&self, a: &Facts, way: Option<Fact>) -> Facts {
        let known = match way {
            Some(Fact::True(x)) => self.known(x, (*a)?) == Some(false),
            Some(Fact::False(x)) => self.known(x, (*a)?) == Some(true),
            _ => false,
        };
        match way {
            _ if known => None,
            Some(f) => self.with_one(a, f),
            None => *a,
        }
    }
    /// Facts `a` and one more.
    fn with_one(&self, a: &Facts, f: Fact) -> Facts {
        let a = (*a)?;
        if let Some(&n) = self.sets.borrow().with_one.get(&(a, f)) {
            return Some(n);
        }
        let n = self.with(&Some(a), &[f])?;
        self.sets.borrow_mut().with_one.insert((a, f), n);
        Some(n)
    }
    /// Facts `a` and those of `b`.
    fn and(&self, a: &Facts, b: &Facts) -> Facts {
        let (a, b) = ((*a)?, (*b)?);
        if a == b || b == 0 {
            return Some(a);
        }
        if let Some(&n) = self.sets.borrow().with.get(&(a, b)) {
            return Some(n);
        }
        let n = self.with(&Some(a), &self.facts(b))?;
        self.sets.borrow_mut().with.insert((a, b), n);
        Some(n)
    }
    /// The facts `a` and `b` share.
    fn both(&self, a: &Facts, b: &Facts) -> Facts {
        let (a, b) = match (*a, *b) {
            (None, x) | (x, None) => return x,
            (Some(a), Some(b)) => (a.min(b), a.max(b)),
        };
        if a == b || a == 0 {
            return Some(a);
        }
        let mut s = self.sets.borrow_mut();
        if let Some(&n) = s.both.get(&(a, b)) {
            return Some(n);
        }
        let y = &s.all[b as usize];
        let v = s.all[a as usize].iter().filter(|f| y.binary_search(f).is_ok()).copied().collect();
        let n = s.number(v);
        s.both.insert((a, b), n);
        Some(n)
    }
    fn with(&self, a: &Facts, more: &[Fact]) -> Facts {
        let n = (*a)?;
        let a = self.facts(n);
        if more.iter().all(|f| a.binary_search(f).is_ok()) {
            return Some(n);
        }
        let mut v = a.to_vec();
        for &f in more {
            self.follow(f, &mut v);
        }
        v.sort_unstable();
        v.dedup();
        Some(self.sets.borrow_mut().number(v))
    }
    fn holds(&self, x: Word, a: &Facts) -> Option<bool> {
        let Some(a) = *a else { return Some(true) };
        self.known(x, a)
    }
    /// Condition `x` where the set of facts `a` holds.
    fn known(&self, x: Word, a: u32) -> Option<bool> {
        if let Some(&t) = self.sets.borrow().holds.get(&(a, x)) {
            return t;
        }
        let t = self.tell(x, &self.facts(a), 12);
        self.sets.borrow_mut().holds.insert((a, x), t);
        t
    }
    /// Condition `x` where the facts `a` hold.
    fn tell(&self, x: Word, a: &[Fact], deep: u32) -> Option<bool> {
        if let Some(&t) = self.truth.get(&x) {
            return Some(t);
        }
        if a.binary_search(&Fact::True(x)).is_ok() {
            return Some(true);
        }
        if a.binary_search(&Fact::False(x)).is_ok() {
            return Some(false);
        }
        let deep = deep.checked_sub(1)?;
        let (op, o) = self.code.get(&x)?;
        match op {
            Op::LogicalNot => self.tell(o[0], a, deep).map(|t| !t),
            Op::LogicalAnd | Op::LogicalOr => {
                // (The one that settles it.)
                let k = *op == Op::LogicalOr;
                match (self.tell(o[0], a, deep), self.tell(o[1], a, deep)) {
                    (Some(p), _) | (_, Some(p)) if p == k => Some(k),
                    (Some(_), Some(_)) => Some(!k),
                    _ => None,
                }
            }
            Op::INotEqual if self.bits.get(&o[1]) == Some(&0) => {
                // (Any of some bits, the lowest among them: a mask's whole quad.)
                let w = match self.code.get(&o[0]) {
                    Some((Op::BitwiseAnd, b)) => match (self.bits.get(&b[0]), self.bits.get(&b[1])) {
                        (_, Some(k)) if k & 1 != 0 => b[0],
                        (Some(k), _) if k & 1 != 0 => b[1],
                        _ => o[0],
                    },
                    _ => o[0],
                };
                self.lowest(w, a, deep).then_some(true)
            }
            Op::IEqual | Op::INotEqual => {
                let (x, k) = self.with_number(o)?;
                self.equal(x, k, a, deep).map(|t| t == (*op == Op::IEqual))
            }
            _ => None,
        }
    }
    /// A comparison's other operand and the number it is compared with.
    fn with_number(&self, o: &[Word]) -> Option<(Word, u32)> {
        self.bits.get(&o[1]).map(|&k| (o[0], k)).or_else(|| self.bits.get(&o[0]).map(|&k| (o[1], k)))
    }
    /// Whether word `x` is `k`.
    fn equal(&self, x: Word, k: u32, a: &[Fact], deep: u32) -> Option<bool> {
        if let Some(&b) = self.bits.get(&x) {
            return Some(b == k);
        }
        for f in a {
            match *f {
                Fact::Is(y, n) if y == x => return Some(n == k),
                Fact::Isnt(y, n) if y == x && n == k => return Some(false),
                _ => {}
            }
        }
        let (Op::Select, o) = self.code.get(&x)? else { return None };
        let deep = deep.checked_sub(1)?;
        match self.tell(o[0], a, deep) {
            Some(t) => self.equal(o[2 - t as usize], k, a, deep),
            None => match (self.equal(o[1], k, a, deep), self.equal(o[2], k, a, deep)) {
                (Some(p), Some(q)) if p == q => Some(p),
                _ => None,
            },
        }
    }
    /// What holds on a way into a block (`edge`), where after it `by` does and the block's phis take
    /// `taken` (phi, its value on this way). None: `by` can't be, this way.
    fn before(&self, edge: &Facts, by: &Facts, way: (usize, usize), taken: &HashMap<(usize, usize), HashMap<Word, Word>>) -> Option<Facts> {
        let (Some(e), Some(b)) = (*edge, *by) else { return None };
        let key = (e, b, way.0, way.1);
        if let Some(&x) = self.sets.borrow().before.get(&key) {
            return x;
        }
        let x = self.work_out_before(edge, e, b, &taken[&way]);
        self.sets.borrow_mut().before.insert(key, x);
        x
    }
    fn work_out_before(&self, edge: &Facts, e: u32, b: u32, taken: &HashMap<Word, Word>) -> Option<Facts> {
        let (e, b) = (&*self.facts(e), self.facts(b));
        let mut more = b.to_vec();
        for f in b.iter() {
            let of = |x: &Word| taken.get(x).copied();
            more.extend(match f {
                Fact::True(x) => of(x).map(Fact::True),
                Fact::False(x) => of(x).map(Fact::False),
                Fact::Bit(x) => of(x).map(Fact::Bit),
                Fact::Is(x, k) => of(x).map(|x| Fact::Is(x, *k)),
                Fact::Isnt(x, k) => of(x).map(|x| Fact::Isnt(x, *k)),
            });
        }
        let not = |f: &Fact| match *f {
            Fact::True(x) => self.tell(x, e, 12) == Some(false),
            Fact::False(x) => self.tell(x, e, 12) == Some(true),
            Fact::Is(x, k) => self.equal(x, k, e, 12) == Some(false),
            Fact::Isnt(x, k) => self.equal(x, k, e, 12) == Some(true),
            Fact::Bit(x) => self.bits.get(&x).is_some_and(|b| b & 1 == 0),
        };
        (!more.iter().any(not)).then(|| self.with(edge, &more))
    }
    /// A comparison of `cond ? k1 : k2` with one of the two (different constants): the condition, and
    /// whether equal means it is true.
    fn chosen(&self, o: &[Word]) -> Option<(Word, bool)> {
        let k = *self.bits.get(&o[1])?;
        let (Op::Select, s) = self.code.get(&o[0])? else { return None };
        let (x, y) = (*self.bits.get(&s[1])?, *self.bits.get(&s[2])?);
        (x != y && (k == x || k == y)).then_some((s[0], k == x))
    }
    /// Whether word `x`'s lowest bit is known to be set.
    fn lowest(&self, x: Word, a: &[Fact], deep: u32) -> bool {
        if a.binary_search(&Fact::Bit(x)).is_ok() || self.bits.get(&x).is_some_and(|b| b & 1 != 0) {
            return true;
        }
        let (Some(deep), Some((op, o))) = (deep.checked_sub(1), self.code.get(&x)) else { return false };
        match op {
            Op::BitwiseAnd => self.lowest(o[0], a, deep) && self.lowest(o[1], a, deep),
            Op::BitwiseOr => self.lowest(o[0], a, deep) || self.lowest(o[1], a, deep),
            Op::Select => match self.tell(o[0], a, deep) {
                Some(t) => self.lowest(o[2 - t as usize], a, deep),
                None => self.lowest(o[1], a, deep) && self.lowest(o[2], a, deep),
            },
            _ => false,
        }
    }
}

/// Whether other lanes see an instruction's operands.
fn crosses(op: Op) -> bool {
    let n = format!("{op:?}");
    n.contains("Implicit") || n.starts_with("DPd") || n.starts_with("Fwidth") || n.starts_with("Group") || n.starts_with("Subgroup") || matches!(op, Op::FunctionCall | Op::ImageQueryLod)
}

/// Function `f` without the values that can't matter: a register keeps its old value in a lane that
/// is off (`active ? new : old`), and what follows runs only in lanes that are on. Backwards from
/// what the function does, under which conditions each value matters: a select's arm that needs the
/// opposite goes, a phi's becomes undefined. Whether anything went.
fn settle(m: &mut Module, f: usize) -> bool {
    let mut l = Logic { code: Default::default(), bits: Default::default(), truth: Default::default(), sets: Sets::new().into() };
    for i in &m.types_global_values {
        if let (Op::Constant, Some(id), Some(Operand::LiteralBit32(b))) = (i.class.opcode, i.result_id, i.operands.first()) {
            l.bits.insert(id, *b);
        }
        if matches!(i.class.opcode, Op::ConstantTrue | Op::ConstantFalse) {
            l.truth.insert(i.result_id.unwrap(), i.class.opcode == Op::ConstantTrue);
        }
    }
    let blocks = &m.functions[f].blocks;
    for i in blocks.iter().flat_map(|b| &b.instructions) {
        if let Some(id) = i.result_id {
            l.code.insert(id, (i.class.opcode, ids(i).collect()));
        }
    }
    let at: HashMap<Word, usize> = blocks.iter().enumerate().map(|(n, b)| (b.label.as_ref().unwrap().result_id.unwrap(), n)).collect();
    // Each way into a block, with what it says.
    let mut ways: Vec<Vec<(usize, Option<Fact>)>> = vec![Vec::new(); blocks.len()];
    for (n, b) in blocks.iter().enumerate() {
        let t = b.instructions.last().unwrap();
        let a: Vec<Word> = ids(t).collect();
        match t.class.opcode {
            Op::Branch => ways[at[&a[0]]].push((n, None)),
            Op::BranchConditional if a[1] != a[2] => {
                ways[at[&a[1]]].push((n, Some(Fact::True(a[0]))));
                ways[at[&a[2]]].push((n, Some(Fact::False(a[0]))));
            }
            Op::BranchConditional | Op::Switch => {
                let mut to: Vec<usize> = a[1..].iter().map(|x| at[x]).collect();
                to.sort_unstable();
                to.dedup();
                to.into_iter().for_each(|x| ways[x].push((n, None)));
            }
            _ => {}
        }
    }
    let mut here: Vec<Facts> = vec![None; blocks.len()];
    here[0] = NOTHING;
    for _ in 0..blocks.len() + 1 {
        let mut more = false;
        for n in 1..blocks.len() {
            let v = ways[n].iter().fold(None, |a, (p, w)| l.both(&a, &l.along(&here[*p], *w)));
            if v != here[n] {
                here[n] = v;
                more = true;
            }
        }
        if !more {
            break;
        }
    }
    let mut taken: HashMap<(usize, usize), HashMap<Word, Word>> = HashMap::default();
    for (n, b) in blocks.iter().enumerate() {
        for i in b.instructions.iter().take_while(|i| i.class.opcode == Op::Phi) {
            for o in i.operands.chunks(2) {
                taken.entry((n, at[&o[1].unwrap_id_ref()])).or_default().insert(i.result_id.unwrap(), o[0].unwrap_id_ref());
            }
        }
    }
        // (Backwards again and again, for loops: a value's conditions only get fewer.)
    let mut need: HashMap<Word, Facts> = Default::default();
    let mut steady = false;
    for _ in 0..64 {
        let mut more = false;
        let mut ask = |need: &mut HashMap<Word, Facts>, x: Word, by: Facts| {
            if by.is_none() || !l.code.contains_key(&x) {
                return;
            }
            let old = need.get(&x).copied().flatten();
            let new = l.both(&old, &by);
            if new != old {
                need.insert(x, new);
                more = true;
            }
        };
        for (n, b) in blocks.iter().enumerate().rev() {
            for i in b.instructions.iter().rev() {
                let op = i.class.opcode;
                if !removable(op) {
                    let by = if crosses(op) { NOTHING } else { here[n] };
                    ids(i).for_each(|x| ask(&mut need, x, by));
                    continue;
                }
                let have = need.get(&i.result_id.unwrap()).copied().flatten();
                if have.is_none() {
                    continue;
                }
                let by = l.and(&here[n], &have);
                match op {
                    Op::Select => {
                        let a: Vec<Word> = ids(i).collect();
                        match l.holds(a[0], &by) {
                            Some(true) => ask(&mut need, a[1], by),
                            Some(false) => ask(&mut need, a[2], by),
                            None => {
                                ask(&mut need, a[0], by);
                                ask(&mut need, a[1], l.with_one(&by, Fact::True(a[0])));
                                ask(&mut need, a[2], l.with_one(&by, Fact::False(a[0])));
                            }
                        }
                    }
                    Op::Phi => {
                        let around = ways[n].iter().any(|w| w.0 >= n);
                        for o in i.operands.chunks(2) {
                            let (x, from) = (o[0].unwrap_id_ref(), at[&o[1].unwrap_id_ref()]);
                            let way = ways[n].iter().find(|w| w.0 == from).and_then(|w| w.1);
                            let edge = l.along(&here[from], way);
                            // (Round a loop a condition is of another time.)
                            if around {
                                ask(&mut need, x, edge);
                            } else if let Some(by) = l.before(&edge, &by, (n, from), &taken) {
                                ask(&mut need, x, by);
                            }
                        }
                    }
                    Op::LogicalAnd | Op::LogicalOr => match other(&l, i, &by) {
                        Some(x) => ask(&mut need, x, by),
                        None => ids(i).for_each(|x| ask(&mut need, x, by)),
                    },
                    _ => ids(i).for_each(|x| ask(&mut need, x, by)),
                }
            }
        }
        if !more {
            steady = true;
            break;
        }
    }
    if !steady {
        return false;
    }
    let mut undefs: HashMap<Word, Word> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Undef).map(|i| (i.result_type.unwrap(), i.result_id.unwrap())).collect();
    let mut bound = m.header.as_ref().unwrap().bound;
    let mut made = Vec::new();
    let mut went = false;
    for (n, b) in m.functions[f].blocks.iter_mut().enumerate() {
        for i in &mut b.instructions {
            let have = i.result_id.and_then(|x| need.get(&x)).copied().flatten();
            if have.is_none() {
                continue;
            }
            let by = l.and(&here[n], &have);
            match i.class.opcode {
                Op::Select => {
                    if let Some(t) = l.holds(i.operands[0].unwrap_id_ref(), &by) {
                        let keep = i.operands[2 - t as usize].clone();
                        *i = Instruction::new(Op::CopyObject, i.result_type, i.result_id, vec![keep]);
                        went = true;
                    }
                }
                Op::LogicalAnd | Op::LogicalOr => {
                    if let Some(x) = other(&l, i, &by) {
                        *i = Instruction::new(Op::CopyObject, i.result_type, i.result_id, vec![Operand::IdRef(x)]);
                        went = true;
                    }
                }
                Op::Phi if !ways[n].iter().any(|w| w.0 >= n) => {
                    let ty = i.result_type.unwrap();
                    for o in i.operands.chunks_mut(2) {
                        let from = at[&o[1].unwrap_id_ref()];
                        let way = ways[n].iter().find(|w| w.0 == from).and_then(|w| w.1);
                        if l.before(&l.along(&here[from], way), &by, (n, from), &taken).is_none() {
                            let u = *undefs.entry(ty).or_insert_with(|| {
                                made.push(Instruction::new(Op::Undef, Some(ty), Some(bound), vec![]));
                                bound += 1;
                                bound - 1
                            });
                            went |= o[0] != Operand::IdRef(u);
                            o[0] = Operand::IdRef(u);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    m.header.as_mut().unwrap().bound = bound;
    m.types_global_values.extend(made);
    went
}

/// The operand a logical and (or) comes to where the other is known to be true (false).
fn other(l: &Logic, i: &Instruction, by: &Facts) -> Option<Word> {
    let k = i.class.opcode == Op::LogicalAnd;
    let [a, b] = [0, 1].map(|n| i.operands[n].unwrap_id_ref());
    if l.holds(b, by) == Some(k) {
        Some(a)
    } else if l.holds(a, by) == Some(k) {
        Some(b)
    } else {
        None
    }
}

/// Drops what function `f` computes for nothing.
fn sweep(m: &mut Module, f: usize) {
    let mut by: HashMap<Word, &Instruction> = HashMap::default();
    let mut work: Vec<Word> = Vec::new();
    for i in m.functions[f].blocks.iter().flat_map(|b| &b.instructions) {
        if removable(i.class.opcode) {
            by.insert(i.result_id.unwrap(), i);
        } else {
            work.extend(ids(i));
        }
    }
    let mut live: HashSet<Word> = HashSet::default();
    while let Some(x) = work.pop() {
        if let Some(i) = by.get(&x) {
            if live.insert(x) {
                work.extend(ids(i));
            }
        }
    }
    let dead: HashSet<Word> = by.keys().filter(|x| !live.contains(x)).copied().collect();
    for b in &mut m.functions[f].blocks {
        b.instructions.retain(|i| !i.result_id.is_some_and(|x| dead.contains(&x)));
    }
    m.annotations.retain(|i| !ids(i).any(|x| dead.contains(&x)));
    m.debug_names.retain(|i| !ids(i).any(|x| dead.contains(&x)));
}

/// What a pixel stage's values are.
struct Values<'a> {
    kinds: HashMap<Word, (Kind, u32)>,
    canons: HashMap<(Op, Word, Vec<Key>), u32>,
    /// A canon that is another's negative.
    negs: HashMap<u32, u32>,
    /// A canon that is another's bits: that one and its type.
    casts: HashMap<u32, (u32, Word)>,
    types: HashMap<Word, Word>,
    /// Constants: bits.
    bits: HashMap<Word, u32>,
    f32t: Word,
    boolt: Word,
    /// (location, vertex) by input variable.
    inputs: &'a HashMap<Word, (u32, u8)>,
    /// Barycentrics: 0 perspective-correct, 2 linear.
    bary: HashMap<Word, u8>,
    /// What computes each value; those made up here too.
    defs: HashMap<Word, Instruction>,
    made: Vec<Word>,
    next: Word,
    /// Values for the interpolator: the function and whether linear; their canons.
    wanted: Vec<(F, bool)>,
    /// Ids from here on stand for `wanted`.
    base: Word,
}

impl Values<'_> {
    fn canon(&mut self, op: Op, ty: Word, k: Vec<Key>) -> u32 {
        let n = self.canons.len() as u32 + 1;
        *self.canons.entry((op, ty, k)).or_insert(n)
    }
    fn kind(&self, x: Word) -> Kind {
        self.kinds.get(&x).map_or(Kind::Free, |k| k.0.clone())
    }
    fn canon_of(&self, x: Word) -> u32 {
        self.kinds.get(&x).map_or(0, |k| k.1)
    }
    fn terms(&self, x: Word) -> Vec<Term> {
        match self.kind(x) {
            Kind::Sum(t) => t,
            Kind::Const => vec![Term { c: self.bits.get(&x).map_or(f32::NAN, |b| f32::from_bits(*b)), w: 0, f: None, s: vec![] }],
            Kind::Free => vec![Term { c: 1.0, w: 0, f: None, s: vec![x] }],
            Kind::Pure(corner) => {
                let c = self.canon_of(x);
                let (canon, sign) = self.negs.get(&c).map_or((c, 1.0), |&b| (b, -1.0));
                vec![Term { c: sign, w: 0, f: Some(F { corner, parts: vec![(canon, x, sign)] }), s: vec![] }]
            }
        }
    }
    fn def(&self, mut x: Word, op: Op) -> Option<&Instruction> {
        // (Through phis of one value.)
        for _ in 0..8 {
            let i = self.defs.get(&x)?;
            if i.class.opcode != Op::Phi || op == Op::Phi {
                return (i.class.opcode == op).then_some(i);
            }
            x = i.operands.iter().step_by(2).map(|o| o.unwrap_id_ref()).find(|x| self.defs.contains_key(x))?;
        }
        None
    }
    /// A word computed from constants.
    fn known(&self, x: Word) -> Option<u32> {
        if let Some(&b) = self.bits.get(&x) {
            return Some(b);
        }
        let i = self.defs.get(&x)?;
        let a = |n: usize| self.known(i.operands[n].unwrap_id_ref());
        match i.class.opcode {
            Op::BitwiseAnd => Some(a(0)? & a(1)?),
            Op::ISub => Some(a(0)?.wrapping_sub(a(1)?)),
            Op::ExtInst if i.operands[1] == Operand::LiteralExtInstInteger(GlslStd450Op::UMin as u32) => Some(a(2)?.min(a(3)?)),
            _ => None,
        }
    }
    /// Whether word `x` is all ones or zero: a field of one bit, sign-extended.
    fn mask(&self, x: Word) -> bool {
        if let Some(i) = self.def(x, Op::Select) {
            // (`width == 0 ? 0 : field`.)
            return self.known(i.operands[1].unwrap_id_ref()) == Some(0) && self.mask(i.operands[2].unwrap_id_ref());
        }
        if let Some(i) = self.def(x, Op::Bitcast) {
            return self.mask(i.operands[0].unwrap_id_ref());
        }
        self.def(x, Op::BitFieldSExtract).is_some_and(|i| self.known(i.operands[2].unwrap_id_ref()) == Some(1))
    }
    /// `a | b` as `x` times a vertex's sign: a = m & x, b = !m & -x.
    fn signed(&mut self, a: Word, b: Word) -> Option<Vec<Term>> {
        let two = |v: &Self, x: Word| v.def(x, Op::BitwiseAnd).map(|i| [0, 1].map(|n| i.operands[n].unwrap_id_ref()));
        let (a, b) = (two(self, a)?, two(self, b)?);
        for (m, x) in [(a[0], a[1]), (a[1], a[0])] {
            let (Kind::Pure(corner), Kind::Sum(t)) = (self.kind(m), self.kind(x)) else { continue };
            for (n, y) in [(b[0], b[1]), (b[1], b[0])] {
                if self.def(n, Op::Not).map(|i| i.operands[0].unwrap_id_ref()) != Some(m) || !self.mask(m) {
                    continue;
                }
                let Kind::Sum(u) = self.kind(y) else { continue };
                if Self::add(t.clone(), u).is_none_or(|z| !z.is_empty()) {
                    continue;
                }
                // The sign as a number: m != 0 ? 1.0 : -1.0.
                let c = self.canon_of(m);
                let canon = self.canon(Op::Select, self.f32t, vec![Key::Of(c)]);
                let word = self.types.get(&m).copied()?;
                let new = |v: &mut Self, op: Op, ty: Word, o: Vec<Operand>| {
                    v.next += 1;
                    v.defs.insert(v.next, Instruction::new(op, Some(ty), Some(v.next), o));
                    v.made.push(v.next);
                    v.next
                };
                let f32t = self.f32t;
                let one = new(self, Op::Constant, f32t, vec![Operand::LiteralBit32(1.0f32.to_bits())]);
                let minus = new(self, Op::Constant, f32t, vec![Operand::LiteralBit32((-1.0f32).to_bits())]);
                let zero = new(self, Op::Constant, word, vec![Operand::LiteralBit32(0)]);
                let is = new(self, Op::INotEqual, self.boolt, vec![Operand::IdRef(m), Operand::IdRef(zero)]);
                let sign = new(self, Op::Select, f32t, vec![Operand::IdRef(is), Operand::IdRef(one), Operand::IdRef(minus)]);
                return Self::mul(&t, &[Term { c: 1.0, w: 0, f: Some(F { corner, parts: vec![(canon, sign, 1.0)] }), s: vec![] }]);
            }
        }
        None
    }
    /// Whether it is a sum, or parts of one.
    fn sums(&self, x: Word) -> bool {
        matches!(self.kind(x), Kind::Sum(_) | Kind::Pure(_))
    }
    fn add(a: Vec<Term>, b: Vec<Term>) -> Option<Vec<Term>> {
        let mut out = a;
        out.retain(|t| t.c != 0.0);
        for t in b {
            if t.c == 0.0 {
                continue;
            }
            let like = out.iter().position(|o| o.w == t.w && o.s == t.s && match (&o.f, &t.f) {
                (Some(a), Some(b)) => a.corner == b.corner && a.like(b),
                (a, b) => a.is_none() && b.is_none(),
            });
            match like {
                Some(n) => {
                    out[n].c += t.c;
                    if out[n].c == 0.0 {
                        out.remove(n);
                    }
                }
                None => out.push(t),
            }
        }
        (out.len() <= TERMS && out.iter().all(|t| t.c.is_finite())).then_some(out)
    }
    fn mul(a: &[Term], b: &[Term]) -> Option<Vec<Term>> {
        let mut out = Vec::new();
        for x in a {
            for y in b {
                if x.w != 0 && y.w != 0 {
                    return None;
                }
                let f = match (&x.f, &y.f) {
                    (Some(a), Some(b)) if a.corner != b.corner || a.parts.len() + b.parts.len() > 4 => return None,
                    (Some(a), Some(b)) => {
                        let mut parts = [a.parts.as_slice(), &b.parts].concat();
                        parts.sort_by_key(|p| p.0);
                        Some(F { corner: a.corner, parts })
                    }
                    (a, b) => a.as_ref().or(b.as_ref()).cloned(),
                };
                let mut s = [x.s.as_slice(), &y.s].concat();
                s.sort_unstable();
                out = Self::add(out, vec![Term { c: x.c * y.c, w: x.w.max(y.w), f, s }])?;
            }
        }
        Some(out)
    }
    /// `terms` with every whole interpolation of a function as one value.
    fn gather(&mut self, mut t: Vec<Term>) -> Vec<Term> {
        let mut n = 0;
        while n < t.len() {
            // (By its term of vertex 1.)
            let (c, w, s) = (t[n].c, t[n].w, t[n].s.clone());
            let Some(f) = t[n].f.clone().filter(|f| f.corner == 1 && (w == 1 || w == 3)) else {
                n += 1;
                continue;
            };
            let find = |corner: u8, w: u8, c: f32| t.iter().position(|o| o.w == w && o.c == c && o.s == s && o.f.as_ref().is_some_and(|g| g.corner == corner && g.like(&f)));
            let all = [Some(n), find(2, w + 1, c), find(0, 0, c), find(0, w, -c), find(0, w + 1, -c)];
            let Some(mut all) = all.into_iter().collect::<Option<Vec<usize>>>() else {
                n += 1;
                continue;
            };
            let linear = w == 3;
            let v = self.wanted.iter().position(|(g, l)| g.like(&f) && *l == linear).unwrap_or_else(|| {
                self.wanted.push((f.clone(), linear));
                self.wanted.len() - 1
            });
            all.sort_unstable();
            for k in all.into_iter().rev() {
                t.remove(k);
            }
            let mut s = s;
            s.push(self.base + v as Word);
            t.push(Term { c, w: 0, f: None, s });
            n = 0;
        }
        t
    }
}

/// Vertex stage `vs` and pixel stage `fs` (translated for `mesh::vertex_to_mesh` with `io`) as
/// stages of a vertex pipeline drawing triangle lists.
pub fn to_vertex(vs: &[u32], fs: &[u32], io: &BaryIo) -> R<(Vec<u32>, Vec<u32>)> {
    let mut m = dr::load_words(fs).map_err(|e| format!("corners: pixel stage: {e}"))?;
    let main = m.entry_points[0].operands[1].unwrap_id_ref();
    let f = m.functions.iter().position(|f| f.def.as_ref().unwrap().result_id == Some(main)).ok_or("corners: no entry function")?;
    let fins = located(&m, StorageClass::Input);
    let mut inputs: HashMap<Word, (u32, u8)> = HashMap::default();
    let mut bary: HashMap<Word, u8> = HashMap::default();
    for &(l, id, _) in &fins {
        for (at, more) in &io.per_vertex {
            if let Some(k) = [*at, more[0], more[1]].iter().position(|&x| x == l) {
                inputs.insert(id, (*at, k as u8));
            }
        }
        if let Some(k) = io.bary.iter().position(|&b| b == l) {
            bary.insert(id, k as u8 * 2);
        }
    }
    if m.functions.iter().enumerate().any(|(n, g)| n != f && g.blocks.iter().flat_map(|b| &b.instructions).flat_map(ids).any(|x| inputs.contains_key(&x) || bary.contains_key(&x))) {
        return Err("corners: vertices' values read outside the entry function".into());
    }
    registers_to_values(&mut m, f)?;
    let tidy = |m: &mut Module| {
        fold(m, f);
        while constants(m, f) {
            fold(m, f);
        }
        while shed(m, f) {
            fold(m, f);
            sweep(m, f);
        }
        sweep(m, f);
    };
    tidy(&mut m);
    for _ in 0..4 {
        if !settle(&mut m, f) {
            break;
        }
        tidy(&mut m);
    }
    let undefs: HashSet<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Undef).filter_map(|i| i.result_id).collect();

    // ---- what each value is ------------------------------------------------------------------
    if !m.types_global_values.iter().any(|i| i.class.opcode == Op::TypeBool) {
        let id = new_id(&mut m);
        m.types_global_values.insert(0, Instruction::new(Op::TypeBool, None, Some(id), vec![]));
    }
    let g = &m.types_global_values;
    let float = |i: &&Instruction| i.class.opcode == Op::TypeFloat && i.operands[0] == Operand::LiteralBit32(32);
    let f32t = g.iter().find(float).and_then(|i| i.result_id).ok_or("corners: no f32")?;
    let boolt = g.iter().find(|i| i.class.opcode == Op::TypeBool).and_then(|i| i.result_id).ok_or("corners: no bool")?;
    let glsl = m.ext_inst_imports.iter().find(|i| i.operands[0] == Operand::LiteralString("GLSL.std.450".into())).and_then(|i| i.result_id);
    let base = m.header.as_ref().unwrap().bound + (1 << 20);
    let mut v = Values { kinds: HashMap::default(), canons: HashMap::default(), negs: HashMap::default(), casts: HashMap::default(), types: HashMap::default(), bits: HashMap::default(), f32t, boolt, inputs: &inputs, bary, defs: HashMap::default(), made: Vec::new(), next: base + (1 << 20), wanted: Vec::new(), base };
    for i in g {
        let Some(id) = i.result_id else { continue };
        match i.class.opcode {
            Op::Constant if i.operands.len() == 1 => {
                if let Operand::LiteralBit32(b) = i.operands[0] {
                    v.bits.insert(id, b);
                    let c = v.canon(Op::Constant, i.result_type.unwrap(), vec![Key::Lit(b)]);
                    v.kinds.insert(id, (Kind::Const, c));
                }
            }
            Op::ConstantTrue | Op::ConstantFalse | Op::ConstantComposite | Op::ConstantNull | Op::Undef => {
                let c = v.canon(i.class.opcode, i.result_type.unwrap(), ids(i).map(Key::Lit).collect());
                v.kinds.insert(id, (Kind::Const, c));
            }
            _ => {}
        }
    }
    // (Access chains into the inputs: the variable and the component.)
    let mut chains: HashMap<Word, (Word, u32)> = HashMap::default();
    let mut sums: Vec<(Word, Vec<Term>)> = Vec::new();
    for i in m.functions[f].blocks.iter().flat_map(|b| &b.instructions) {
        let (Some(id), Some(ty), op) = (i.result_id, i.result_type, i.class.opcode) else { continue };
        let a: Vec<Word> = ids(i).collect();
        v.types.insert(id, ty);
        v.defs.insert(id, i.clone());
        if op == Op::Phi {
            // (One value or anything: that value, if it can be told where it isn't computed.)
            let mut of: Vec<Word> = a.iter().step_by(2).filter(|x| !undefs.contains(x)).copied().collect();
            of.dedup();
            if let [x] = of[..] {
                let whole = |t: &Term| t.s.iter().all(|&s| s >= base);
                match v.kind(x) {
                    Kind::Pure(_) => drop(v.kinds.insert(id, v.kinds[&x].clone())),
                    Kind::Sum(t) if t.iter().all(whole) => drop(v.kinds.insert(id, (Kind::Sum(t), 0))),
                    _ => {}
                }
            }
            continue;
        }
        if matches!(op, Op::AccessChain | Op::InBoundsAccessChain) {
            if let ([var, k], true) = (a.as_slice(), v.inputs.contains_key(&a[0]) || v.bary.contains_key(&a[0])) {
                if let Some(&k) = v.bits.get(k) {
                    chains.insert(id, (*var, k));
                }
            }
            continue;
        }
        // The inputs: whole, or a component.
        if op == Op::Load {
            let (var, k) = chains.get(&a[0]).map_or((a[0], None), |&(x, k)| (x, Some(k)));
            if let Some(&(l, corner)) = v.inputs.get(&var) {
                let c = v.canon(Op::Load, ty, vec![Key::Lit(l), Key::Lit(k.unwrap_or(9))]);
                v.kinds.insert(id, (Kind::Pure(corner), c));
            } else if let (Some(&b), Some(k)) = (v.bary.get(&var), k) {
                v.kinds.insert(id, (Kind::Sum(weight(b, k)), 0));
            } else if let Some(&b) = v.bary.get(&var) {
                v.bary.insert(id, b);
            }
            continue;
        }
        if op == Op::VectorShuffle && v.bary.contains_key(&a[0]) {
            // (The first components in order.)
            if i.operands[2..].iter().enumerate().all(|(n, o)| *o == Operand::LiteralBit32(n as u32)) {
                let b = v.bary[&a[0]];
                v.bary.insert(id, b);
            }
            continue;
        }
        if op == Op::CompositeExtract && i.operands.len() == 2 {
            if let Some(&b) = v.bary.get(&a[0]) {
                v.kinds.insert(id, (Kind::Sum(weight(b, i.operands[1].unwrap_literal_bit32())), 0));
                continue;
            }
        }
        if !computes(op) {
            continue;
        }
        let ext = if op == Op::ExtInst {
            if Some(a[0]) != glsl {
                continue;
            }
            i.operands[1].unwrap_literal_ext_inst_integer()
        } else {
            0
        };
        let args = if op == Op::ExtInst { &a[1..] } else { &a[..] };
        let fma = op == Op::ExtInst && ext == GlslStd450Op::Fma as u32;
        // Of one vertex (or none) alone.
        let mut corner = None;
        let alone = args.iter().all(|&x| match v.kind(x) {
            Kind::Const => true,
            Kind::Pure(k) => *corner.get_or_insert(k) == k,
            _ => false,
        });
        if alone {
            if let (Op::Bitcast, Some(&b)) = (op, args.first().and_then(|x| v.bits.get(x))) {
                v.bits.insert(id, b);
                let c = v.canon(Op::Constant, ty, vec![Key::Lit(b)]);
                v.kinds.insert(id, (Kind::Const, c));
                continue;
            }
            if let (Op::FNegate, Some(&b)) = (op, args.first().and_then(|x| v.bits.get(x))) {
                v.bits.insert(id, b ^ 0x8000_0000);
                let c = v.canon(Op::Constant, ty, vec![Key::Lit(b ^ 0x8000_0000)]);
                v.kinds.insert(id, (Kind::Const, c));
                continue;
            }
            let mut c: Vec<u32> = args.iter().map(|&x| v.canon_of(x)).collect();
            let mut minus = false;
            if op == Op::FMul || fma {
                let whole = if op == Op::FMul { 2 } else { 0 };
                for c in c.iter_mut().take(whole) {
                    if let Some(&b) = v.negs.get(c) {
                        (*c, minus) = (b, !minus);
                    }
                }
            }
            if commutes(op) {
                c.sort_unstable();
            } else if fma {
                c[..2].sort_unstable();
            }
            let lits = i.operands.iter().filter_map(|o| match o {
                Operand::LiteralBit32(x) | Operand::LiteralExtInstInteger(x) => Some(Key::Lit(*x)),
                _ => None,
            });
            let k: Vec<Key> = lits.chain(c.iter().map(|&x| Key::Of(x))).collect();
            let c0 = c[0];
            // (There and back is the same.)
            if op == Op::Bitcast {
                let c = match v.casts.get(&c0) {
                    Some(&(c, t)) if t == ty => c,
                    _ => {
                        let c = v.canon(op, ty, k);
                        if let Some(&t) = v.types.get(&args[0]) {
                            v.casts.insert(c, (c0, t));
                        }
                        c
                    }
                };
                v.kinds.insert(id, (corner.map_or(Kind::Const, Kind::Pure), c));
                continue;
            }
            let mut c = v.canon(op, ty, k);
            if op == Op::FNegate {
                match v.negs.get(&c0) {
                    Some(&b) => c = b,
                    None => drop(v.negs.insert(c, c0)),
                }
            } else if minus {
                let n = v.canon(Op::FNegate, ty, vec![Key::Of(c)]);
                v.negs.insert(n, c);
                c = n;
            }
            v.kinds.insert(id, (corner.map_or(Kind::Const, Kind::Pure), c));
            continue;
        }
        // A sum's sign bit turned, and by a vertex's: `(m & x) | (!m & -x)` with m all ones or none.
        if op == Op::BitwiseXor {
            for (x, k) in [(args[0], args[1]), (args[1], args[0])] {
                if let (Kind::Sum(t), Some(0x8000_0000)) = (v.kind(x), v.known(k)) {
                    if let Some(t) = Values::mul(&t, &[Term { c: -1.0, w: 0, f: None, s: vec![] }]) {
                        v.kinds.insert(id, (Kind::Sum(t), 0));
                    }
                }
            }
            continue;
        }
        if op == Op::BitwiseOr {
            if let Some(t) = v.signed(args[0], args[1]).or_else(|| v.signed(args[1], args[0])) {
                v.kinds.insert(id, (Kind::Sum(t), 0));
            }
            continue;
        }
        // (Bits of a sum, and back.)
        if op == Op::Bitcast {
            if let Kind::Sum(t) = v.kind(args[0]) {
                v.kinds.insert(id, (Kind::Sum(t), 0));
            }
            continue;
        }
        if ty != v.f32t || !args.iter().any(|&x| v.sums(x)) {
            continue;
        }
        let minus = [Term { c: -1.0, w: 0, f: None, s: vec![] }];
        let t: Vec<Vec<Term>> = args.iter().map(|&x| v.terms(x)).collect();
        let sum = match op {
            Op::FAdd => Values::add(t[0].clone(), t[1].clone()),
            Op::FSub => Values::mul(&t[1], &minus).and_then(|b| Values::add(t[0].clone(), b)),
            Op::FMul => Values::mul(&t[0], &t[1]),
            Op::FNegate => Values::mul(&t[0], &minus),
            _ if fma => Values::mul(&t[0], &t[1]).and_then(|p| Values::add(p, t[2].clone())),
            _ => None,
        };
        let Some(sum) = sum else { continue };
        let had = sum.iter().any(|t| t.f.is_some());
        let sum = v.gather(sum);
        if had && sum.iter().all(|t| t.f.is_none()) {
            // Whole: from here on a value like any other.
            sums.push((id, sum));
        } else {
            v.kinds.insert(id, (Kind::Sum(sum), 0));
        }
    }
    if v.wanted.len() > VALUES {
        return Err(format!("corners: {} values to interpolate", v.wanted.len()));
    }
    let made: Vec<Instruction> = v.made.iter().map(|x| v.defs[x].clone()).collect();
    let (wanted, bary) = (v.wanted, v.bary);

    // ---- the vertex stage gives the functions --------------------------------------------------
    let mut vb = Builder::new_from_module(dr::load_words(vs).map_err(|e| format!("corners: vertex stage: {e}"))?);
    let vouts = located(vb.module_ref(), StorageClass::Output);
    let taken = fins.iter().filter(|x| !inputs.contains_key(&x.1) && !bary.contains_key(&x.1)).chain(&vouts).fold(0u32, |a, x| a | 1 << x.0) | io.per_vertex.iter().fold(0, |a, x| a | 1 << x.0) | 1 << super::BATCH_VARYING;
    let mut free = (0..32u32).filter(|l| taken >> l & 1 == 0);
    // Places: (location, component) of each value, perspective-correct and linear ones apart.
    let mut rooms: [Option<(u32, u32)>; 2] = [None; 2];
    let mut places = Vec::new();
    let mut vectors: Vec<(u32, bool)> = Vec::new();
    for (_, linear) in &wanted {
        let r = &mut rooms[*linear as usize];
        let at = match *r {
            Some((l, k)) if k < 4 => (l, k),
            _ => {
                let l = free.next().ok_or("corners: no location left")?;
                vectors.push((l, *linear));
                (l, 0)
            }
        };
        *r = Some((at.0, at.1 + 1));
        places.push(at);
    }

    // The pixel stage's sums, as sums of the interpolated values.
    let mut b = Builder::new_from_module(m);
    let v4 = b.type_vector(f32t, 4);
    let pin = b.type_pointer(None, StorageClass::Input, v4);
    let mut head: Vec<Instruction> = Vec::new();
    let mut loaded: HashMap<u32, Word> = HashMap::default();
    let mut news: Vec<Word> = Vec::new();
    for &(l, linear) in &vectors {
        let var = b.variable(pin, None, StorageClass::Input, None);
        b.decorate(var, Decoration::Location, [Operand::LiteralBit32(l)]);
        if linear {
            b.decorate(var, Decoration::NoPerspective, []);
        }
        news.push(var);
        let id = b.id();
        head.push(Instruction::new(Op::Load, Some(v4), Some(id), vec![Operand::IdRef(var)]));
        loaded.insert(l, id);
    }
    let mut values = Vec::new();
    for &(l, k) in &places {
        let id = b.id();
        head.push(Instruction::new(Op::CompositeExtract, Some(f32t), Some(id), vec![Operand::IdRef(loaded[&l]), Operand::LiteralBit32(k)]));
        values.push(id);
    }
    // (The barycentrics, for what the sums or other code take of them.)
    let v3 = b.type_vector(f32t, 3);
    let pin3 = b.type_pointer(None, StorageClass::Input, v3);
    let f0 = b.constant_bit32(f32t, 0);
    let mut weights: HashMap<u8, Word> = HashMap::default();
    let mut coords: HashMap<Word, (Word, Word)> = HashMap::default();
    for (&id, &k) in bary.iter().filter(|x| fins.iter().any(|f| f.1 == *x.0)) {
        let var = b.variable(pin3, None, StorageClass::Input, None);
        b.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(if k == 0 { BuiltIn::BaryCoordKHR } else { BuiltIn::BaryCoordNoPerspKHR })]);
        let (three, four) = (b.id(), b.id());
        head.push(Instruction::new(Op::Load, Some(v3), Some(three), vec![Operand::IdRef(var)]));
        head.push(Instruction::new(Op::CompositeConstruct, Some(v4), Some(four), vec![Operand::IdRef(three), Operand::IdRef(f0)]));
        for n in 1..3u8 {
            let w = b.id();
            head.push(Instruction::new(Op::CompositeExtract, Some(f32t), Some(w), vec![Operand::IdRef(three), Operand::LiteralBit32(n as u32)]));
            weights.insert(k + n, w);
        }
        coords.insert(id, (var, four));
        news.push(var);
    }
    let mut new: HashMap<Word, Vec<Instruction>> = HashMap::default();
    for (id, terms) in sums {
        let mut out = Vec::new();
        let mut total = None;
        let mut emit = |b: &mut Builder, op: Op, x: Word, y: Word| {
            let r = b.id();
            out.push(Instruction::new(op, Some(f32t), Some(r), vec![Operand::IdRef(x), Operand::IdRef(y)]));
            r
        };
        for t in terms {
            let factors = t.s.iter().map(|&x| if x >= base { values[(x - base) as usize] } else { x }).chain((t.w != 0).then(|| weights[&t.w]));
            let mut p = None;
            for x in factors {
                p = Some(p.map_or(x, |p| emit(&mut b, Op::FMul, p, x)));
            }
            if t.c != 1.0 || p.is_none() {
                let c = b.constant_bit32(f32t, t.c.to_bits());
                p = Some(p.map_or(c, |p| emit(&mut b, Op::FMul, p, c)));
            }
            total = Some(total.map_or(p.unwrap(), |s| emit(&mut b, Op::FAdd, s, p.unwrap())));
        }
        out.push(Instruction::new(Op::CopyObject, Some(f32t), Some(id), vec![Operand::IdRef(total.unwrap_or(f0))]));
        new.insert(id, out);
    }
    // (The functions' code as it was, for the vertex stage.)
    let code: HashMap<Word, Instruction> = b.module_ref().functions[f].blocks.iter().flat_map(|b| &b.instructions).chain(&b.module_ref().types_global_values).chain(&made).filter_map(|i| Some((i.result_id?, i.clone()))).collect();
    let mut m = b.module();
    for block in &mut m.functions[f].blocks {
        block.instructions = std::mem::take(&mut block.instructions).into_iter().flat_map(|i| i.result_id.and_then(|x| new.remove(&x)).unwrap_or_else(|| vec![i])).collect();
        for i in &mut block.instructions {
            // (One of the barycentrics: the built-in's.)
            if matches!(i.class.opcode, Op::AccessChain | Op::InBoundsAccessChain) {
                let first = |i: &Instruction| i.operands[0].unwrap_id_ref();
                if let (Some(&(var, _)), true) = (coords.get(&first(i)), i.result_id.and_then(|x| chains.get(&x)).is_some_and(|c| c.1 < 3)) {
                    i.operands[0] = Operand::IdRef(var);
                }
            }
            // (Barycentrics loaded whole.)
            if i.class.opcode == Op::Load {
                if let Some(&(_, four)) = coords.get(&i.operands[0].unwrap_id_ref()) {
                    *i = Instruction::new(Op::CopyObject, i.result_type, i.result_id, vec![Operand::IdRef(four)]);
                }
            }
        }
    }
    let first = &mut m.functions[f].blocks[0].instructions;
    let at = first.iter().position(|i| i.class.opcode != Op::Variable).unwrap();
    first.splice(at..at, head);
    sweep(&mut m, f);

    // ---- what is left --------------------------------------------------------------------------
    let used: HashSet<Word> = m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).flat_map(ids).collect();
    let mut left: Vec<String> = inputs.iter().filter(|(id, x)| x.1 != 0 && used.contains(id)).map(|(_, x)| format!("{} of vertex {}", x.0, x.1)).collect();
    if !left.is_empty() {
        left.sort();
        return Err(format!("corners: still read: location {}", left.join(", ")));
    }
    if coords.keys().any(|x| used.contains(x)) {
        return Err("corners: barycentrics read by component".into());
    }
    let gone: HashSet<Word> = inputs.keys().chain(bary.keys()).chain(&news).filter(|x| !used.contains(x)).copied().collect();
    m.types_global_values.retain(|i| !i.result_id.is_some_and(|x| gone.contains(&x)));
    m.debug_names.retain(|i| !ids(i).any(|x| gone.contains(&x)));
    m.annotations.retain(|i| !ids(i).any(|x| gone.contains(&x)));
    m.annotations.retain(|i| i.operands.get(1) != Some(&Operand::Decoration(Decoration::PerPrimitiveEXT)));
    for id in inputs.keys().filter(|x| used.contains(x)) {
        if decoration(&m, *id, Decoration::Flat).is_none() {
            m.annotations.push(Instruction::new(Op::Decorate, None, None, vec![Operand::IdRef(*id), Operand::Decoration(Decoration::Flat)]));
        }
    }
    m.entry_points[0].operands.retain(|o| !matches!(o, Operand::IdRef(x) if gone.contains(x)));
    let listed: HashSet<Word> = m.entry_points[0].operands[3..].iter().map(|o| o.unwrap_id_ref()).collect();
    m.entry_points[0].operands.extend(news.iter().filter(|x| used.contains(x) && !listed.contains(x)).map(|&x| Operand::IdRef(x)));
    m.capabilities.retain(|c| c.operands[0] != Operand::Capability(Capability::MeshShadingEXT));
    m.extensions.retain(|x| x.operands[0] != Operand::LiteralString("SPV_EXT_mesh_shader".into()));
    if coords.values().any(|c| used.contains(&c.0)) {
        m.capabilities.push(Instruction::new(Op::Capability, None, None, vec![Operand::Capability(Capability::FragmentBarycentricKHR)]));
        m.extensions.push(Instruction::new(Op::Extension, None, None, vec![Operand::LiteralString("SPV_KHR_fragment_shader_barycentric".into())]));
    }

    // The vertex stage's own outputs and what the pixel stage reads that it doesn't write.
    let flat: HashSet<u32> = inputs.iter().filter(|(id, _)| used.contains(id)).map(|(_, x)| x.0).collect();
    let mut im = Import { code: &code, exts: &m.ext_inst_imports, ids: HashMap::default() };
    let vmain = vb.module_ref().entry_points[0].operands[1].unwrap_id_ref();
    let vf = vb.module_ref().functions.iter().position(|f| f.def.as_ref().unwrap().result_id == Some(vmain)).ok_or("corners: no vertex entry function")?;
    let vf32 = vb.type_float(32, None);
    let vv4 = vb.type_vector(vf32, 4);
    let pout = vb.type_pointer(None, StorageClass::Output, vv4);
    let mut outs: Vec<Word> = Vec::new();
    let mut tail: Vec<Instruction> = Vec::new();
    let zero = vb.constant_null(vv4);
    for &(l, id, ty) in &vouts {
        if flat.contains(&l) || io.per_vertex.iter().any(|p| p.0 == l) {
            if ty != vv4 {
                return Err(format!("corners: vertex output {l} isn't four floats"));
            }
            vb.module_mut().annotations.retain(|a| !(a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(Decoration::NoPerspective)));
        }
    }
    for &(l, id, ty) in &fins {
        let here = inputs.get(&id).map_or(!bary.contains_key(&id), |x| x.1 == 0) && used.contains(&id);
        if here && !vouts.iter().any(|o| o.0 == l) {
            let ty = im.ty(&mut vb, ty)?;
            let p = vb.type_pointer(None, StorageClass::Output, ty);
            let var = vb.variable(p, None, StorageClass::Output, None);
            vb.decorate(var, Decoration::Location, [Operand::LiteralBit32(l)]);
            let z = vb.constant_null(ty);
            tail.push(Instruction::new(Op::Store, None, None, vec![Operand::IdRef(var), Operand::IdRef(z)]));
            outs.push(var);
        }
    }
    let mut whole: HashMap<u32, Word> = HashMap::default();
    for (l, _) in &io.per_vertex {
        whole.insert(*l, match vouts.iter().find(|o| o.0 == *l) {
            Some(&(_, var, _)) => {
                let id = vb.id();
                tail.push(Instruction::new(Op::Load, Some(vv4), Some(id), vec![Operand::IdRef(var)]));
                id
            }
            None => zero,
        });
    }
    let mut given: HashMap<u32, [Word; 4]> = HashMap::default();
    let zf = vb.constant_bit32(vf32, 0);
    for ((f, _), &(l, k)) in wanted.iter().zip(&places) {
        let mut product = None;
        let mut sign = 1.0;
        for &(_, at, s) in &f.parts {
            let mut x = im.value(&mut vb, at, &inputs, &chains, &whole, &mut tail)?;
            sign *= s;
            // (A value whose bits were read as a number.)
            if im.type_of(at) != Some(f32t) {
                let id = vb.id();
                tail.push(Instruction::new(Op::Bitcast, Some(vf32), Some(id), vec![Operand::IdRef(x)]));
                x = id;
            }
            product = Some(match product {
                None => x,
                Some(p) => {
                    let id = vb.id();
                    tail.push(Instruction::new(Op::FMul, Some(vf32), Some(id), vec![Operand::IdRef(p), Operand::IdRef(x)]));
                    id
                }
            });
        }
        let mut x = product.unwrap();
        if sign < 0.0 {
            let id = vb.id();
            tail.push(Instruction::new(Op::FNegate, Some(vf32), Some(id), vec![Operand::IdRef(x)]));
            x = id;
        }
        given.entry(l).or_insert([zf; 4])[k as usize] = x;
    }
    for &(l, linear) in &vectors {
        let var = vb.variable(pout, None, StorageClass::Output, None);
        vb.decorate(var, Decoration::Location, [Operand::LiteralBit32(l)]);
        if linear {
            vb.decorate(var, Decoration::NoPerspective, []);
        }
        let id = vb.id();
        tail.push(Instruction::new(Op::CompositeConstruct, Some(vv4), Some(id), given[&l].iter().map(|&x| Operand::IdRef(x)).collect()));
        tail.push(Instruction::new(Op::Store, None, None, vec![Operand::IdRef(var), Operand::IdRef(id)]));
        outs.push(var);
    }
    let mut vm = vb.module();
    vm.entry_points[0].operands.extend(outs.into_iter().map(Operand::IdRef));
    let ends: Vec<usize> = vm.functions[vf].blocks.iter().enumerate().filter(|(_, b)| b.instructions.last().is_some_and(|i| i.class.opcode == Op::Return)).map(|(n, _)| n).collect();
    let [end] = ends[..] else { return Err(format!("corners: the vertex stage returns in {} places", ends.len())) };
    let block = &mut vm.functions[vf].blocks[end].instructions;
    let at = block.len() - 1;
    block.splice(at..at, tail);
    Ok((vm.assemble(), m.assemble()))
}

/// Component `k` of the barycentrics `b` (0 perspective-correct, 2 linear).
fn weight(b: u8, k: u32) -> Vec<Term> {
    let t = |c: f32, w: u8| Term { c, w, f: None, s: vec![] };
    match k {
        0 => vec![t(1.0, 0), t(-1.0, b + 1), t(-1.0, b + 2)],
        1 | 2 => vec![t(1.0, b + k as u8)],
        _ => vec![],
    }
}

/// A pixel stage's code brought to a vertex stage.
struct Import<'a> {
    code: &'a HashMap<Word, Instruction>,
    exts: &'a [Instruction],
    ids: HashMap<Word, Word>,
}

impl Import<'_> {
    fn type_of(&self, x: Word) -> Option<Word> {
        self.code.get(&x)?.result_type
    }
    fn ty(&mut self, b: &mut Builder, t: Word) -> R<Word> {
        let i = self.code.get(&t).ok_or("corners: a type out of reach")?;
        let lit = |n: usize| i.operands[n].unwrap_literal_bit32();
        Ok(match i.class.opcode {
            Op::TypeBool => b.type_bool(),
            Op::TypeInt => b.type_int(lit(0), lit(1)),
            Op::TypeFloat => {
                if lit(0) == 16 {
                    b.capability(Capability::Float16);
                }
                b.type_float(lit(0), None)
            }
            Op::TypeVector => {
                let e = self.ty(b, i.operands[0].unwrap_id_ref())?;
                b.type_vector(e, lit(1))
            }
            Op::TypeStruct => {
                let e = i.operands.iter().map(|o| self.ty(b, o.unwrap_id_ref())).collect::<R<Vec<_>>>()?;
                b.type_struct(e)
            }
            op => return Err(format!("corners: a value of type {op:?}")),
        })
    }

    /// Value `x`, computed at the end of `out` from this vertex's outputs `whole` (by location).
    fn value(&mut self, b: &mut Builder, x: Word, inputs: &HashMap<Word, (u32, u8)>, chains: &HashMap<Word, (Word, u32)>, whole: &HashMap<u32, Word>, out: &mut Vec<Instruction>) -> R<Word> {
        if let Some(&y) = self.ids.get(&x) {
            return Ok(y);
        }
        if let Some(e) = self.exts.iter().find(|i| i.result_id == Some(x)) {
            return Ok(b.ext_inst_import(e.operands[0].unwrap_literal_string().to_string()));
        }
        let i = self.code.get(&x).cloned().ok_or("corners: a value out of reach")?;
        let ty = self.ty(b, i.result_type.ok_or("corners: a value without a type")?)?;
        let y = match i.class.opcode {
            Op::Load => {
                let p = i.operands[0].unwrap_id_ref();
                let (var, k) = chains.get(&p).map_or((p, None), |&(v, k)| (v, Some(k)));
                let all = whole[&inputs.get(&var).ok_or("corners: a load of something else")?.0];
                match k {
                    None => all,
                    Some(k) => {
                        let id = b.id();
                        out.push(Instruction::new(Op::CompositeExtract, Some(ty), Some(id), vec![Operand::IdRef(all), Operand::LiteralBit32(k)]));
                        id
                    }
                }
            }
            Op::Phi => {
                let of = i.operands.iter().step_by(2).map(|o| o.unwrap_id_ref()).find(|x| self.code.get(x).is_some_and(|c| c.class.opcode != Op::Undef));
                self.value(b, of.ok_or("corners: a phi of nothing")?, inputs, chains, whole, out)?
            }
            Op::Constant => b.constant_bit32(ty, i.operands[0].unwrap_literal_bit32()),
            Op::Undef => b.constant_null(ty),
            Op::ConstantTrue => b.constant_true(ty),
            Op::ConstantFalse => b.constant_false(ty),
            Op::ConstantNull => b.constant_null(ty),
            op if computes(op) || op == Op::ConstantComposite => {
                let mut n = i.clone();
                for o in &mut n.operands {
                    if let Operand::IdRef(a) = o {
                        *a = self.value(b, *a, inputs, chains, whole, out)?;
                    }
                }
                if op == Op::ConstantComposite {
                    b.constant_composite(ty, n.operands.iter().map(|o| o.unwrap_id_ref()).collect::<Vec<_>>())
                } else {
                    let id = b.id();
                    out.push(Instruction::new(op, Some(ty), Some(id), n.operands));
                    id
                }
            }
            op => return Err(format!("corners: a value by {op:?}")),
        };
        self.ids.insert(x, y);
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sources: tools/metal-checks/mesh-vertex (vs.vert, plain.frag, corners.frag). The runtime's
    /// Metal tests draw the last with both routes and compare the pictures (`per_vertex_mesh_route`).
    const VS: &[u8] = include_bytes!("../../tests/data/corners_vs.spv");
    const PLAIN: &[u8] = include_bytes!("../../tests/data/corners_plain_fs.spv");
    const DECODE: &[u8] = include_bytes!("../../tests/data/corners_decode_fs.spv");

    fn words(b: &[u8]) -> Vec<u32> {
        b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn io() -> BaryIo {
        BaryIo { per_vertex: vec![(1, [20, 21])], bary: [24, 25] }
    }

    fn decorated(m: &Module, d: Decoration) -> usize {
        m.annotations.iter().filter(|i| i.operands.get(1) == Some(&Operand::Decoration(d))).count()
    }

    /// Sums over the three vertices are taken over, and nothing is left that only a mesh stage gives.
    #[test]
    fn sums_over_the_vertices_need_no_mesh_stage() {
        for (name, fs) in [("plain", PLAIN), ("decode", DECODE)] {
            let (v, f) = to_vertex(&words(VS), &words(fs), &io()).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (v, f) = (dr::load_words(&v).unwrap(), dr::load_words(&f).unwrap());
            assert_eq!(decorated(&f, Decoration::PerPrimitiveEXT), 0, "{name}");
            let given: HashSet<u32> = located(&v, StorageClass::Output).iter().map(|x| x.0).collect();
            for (l, _, _) in located(&f, StorageClass::Input) {
                assert!(given.contains(&l), "{name}: location {l} is read and not given");
            }
        }
    }

    /// The same stages come out as the same words every time (the pipeline store finds them by it).
    #[test]
    fn the_answer_is_the_same_every_time() {
        let once = || to_vertex(&words(VS), &words(DECODE), &io()).unwrap();
        let first = once();
        for _ in 0..8 {
            assert!(once() == first);
        }
    }

    /// What isn't such a sum is refused, whichever of its operations makes it so.
    #[test]
    fn other_uses_of_the_vertices_are_refused() {
        let adds = dr::load_words(words(PLAIN)).unwrap().functions[0].blocks[0].instructions.iter().filter(|i| i.class.opcode == Op::FAdd).count();
        assert_eq!(adds, 2);
        for n in 0..adds {
            let mut m = dr::load_words(words(PLAIN)).unwrap();
            let i = m.functions[0].blocks[0].instructions.iter_mut().filter(|i| i.class.opcode == Op::FAdd).nth(n).unwrap();
            i.class = Instruction::new(Op::FMul, None, None, vec![]).class;
            let e = to_vertex(&words(VS), &m.assemble(), &io()).expect_err("a product of two vertices' values");
            assert!(e.contains("still read"), "{e}");
        }
    }

    /// A vertex's value weighted by another vertex's barycentric is no interpolation.
    #[test]
    fn a_weight_of_another_vertex_is_refused() {
        let mut m = dr::load_words(words(PLAIN)).unwrap();
        let loads: Vec<usize> = m.functions[0].blocks[0].instructions.iter().enumerate().filter(|(_, i)| i.class.opcode == Op::FMul).map(|(k, _)| k).collect();
        assert_eq!(loads.len(), 3);
        let code = &mut m.functions[0].blocks[0].instructions;
        // (Vertex 2's value takes vertex 1's weight.)
        let w = code[loads[1]].operands[0].clone();
        code[loads[2]].operands[0] = w;
        let e = to_vertex(&words(VS), &m.assemble(), &io()).expect_err("vertex 2's value with vertex 1's weight");
        assert!(e.contains("still read"), "{e}");
    }
}
