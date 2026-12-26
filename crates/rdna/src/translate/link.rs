//! Stages made to fit a backend's limits, SPIR-V to SPIR-V. Metal's vertex functions have no
//! subgroups ([`one_lane`]), and a mesh's outputs are at most 32 KiB as declared ([`narrow`]).
//! Vulkan's stages are built as translated.

use rspirv::binary::Assemble;
use rspirv::dr::{self, Builder, Operand};
use rspirv::spirv::{BuiltIn, Decoration, ExecutionMode, Op, StorageClass};
use std::collections::{HashMap, HashSet};

/// Vertex stage `words` with each vertex a subgroup of its own: lane 0 of 1, and the operations
/// whose result over one lane is that lane's value so made. None where it reads no subgroup.
/// (A vertex stage's subgroups are the driver's packing, never the console's waves: a program
/// that only counts its lanes against its wave's is right with one.) Ballots stay as they are.
pub fn one_lane(words: &[u32]) -> Result<Option<Vec<u32>>, String> {
    let m = dr::load_words(words).map_err(|e| format!("one lane: {e}"))?;
    let lanes: Vec<(u32, u32)> = m
        .annotations
        .iter()
        .filter(|a| a.class.opcode == Op::Decorate)
        .filter_map(|a| match a.operands.get(2) {
            Some(Operand::BuiltIn(BuiltIn::SubgroupLocalInvocationId)) => Some((a.operands[0].unwrap_id_ref(), 0)),
            Some(Operand::BuiltIn(BuiltIn::SubgroupSize)) => Some((a.operands[0].unwrap_id_ref(), 1)),
            _ => None,
        })
        .collect();
    let alone = |op: Op| matches!(op as u32, 333..=338 | 345 | 349..=364);
    if lanes.is_empty() && !m.all_inst_iter().any(|i| alone(i.class.opcode)) {
        return Ok(None);
    }
    let all_listed = m.header.as_ref().is_some_and(|h| h.version() >= (1, 4));
    let mut b = Builder::new_from_module(m);
    let u32t = b.type_int(32, 0);
    let boolt = b.type_bool();
    let yes = b.constant_true(boolt);
    let p_own = b.type_pointer(None, StorageClass::Private, u32t);
    for &(var, value) in &lanes {
        let k = b.constant_bit32(u32t, value);
        let m = b.module_mut();
        m.annotations.retain(|a| a.operands[0] != Operand::IdRef(var));
        // (After its new type and value.)
        m.types_global_values.retain(|i| i.result_id != Some(var));
        m.types_global_values.push(dr::Instruction::new(Op::Variable, Some(p_own), Some(var), vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(k)]));
        if !all_listed {
            for ep in m.entry_points.iter_mut() {
                let mut n = 0;
                ep.operands.retain(|o| {
                    n += 1;
                    n <= 3 || *o != Operand::IdRef(var)
                });
            }
        }
    }
    for i in b.module_mut().functions.iter_mut().flat_map(|f| f.blocks.iter_mut()).flat_map(|b| b.instructions.iter_mut()) {
        // (Operands: the scope, then the value; the arithmetic ones have their operation between.)
        let value = match i.class.opcode {
            Op::GroupNonUniformElect | Op::GroupNonUniformAllEqual => Operand::IdRef(yes),
            Op::GroupNonUniformAny | Op::GroupNonUniformAll | Op::GroupNonUniformBroadcast | Op::GroupNonUniformBroadcastFirst | Op::GroupNonUniformShuffle => i.operands[1].clone(),
            op if (349..=364).contains(&(op as u32)) && i.operands[1] != Operand::GroupOperation(rspirv::spirv::GroupOperation::ExclusiveScan) => i.operands[2].clone(),
            _ => continue,
        };
        *i = dr::Instruction::new(Op::CopyObject, i.result_type, i.result_id, vec![value]);
    }
    Ok(Some(b.module().assemble()))
}

/// Bytes of the outputs mesh stage `m` declares, as Metal counts them: 16 for each vertex's
/// position and for each location, a vertex's or a primitive's.
fn output_bytes(m: &dr::Module) -> u32 {
    let most = |mode: ExecutionMode| m.execution_modes.iter().find(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(mode))).map_or(0, |i| i.operands[2].unwrap_literal_bit32());
    let per_prim: HashSet<u32> = m.annotations.iter().filter(|a| a.class.opcode == Op::Decorate && a.operands[1] == Operand::Decoration(Decoration::PerPrimitiveEXT)).map(|a| a.operands[0].unwrap_id_ref()).collect();
    let (of_prims, of_vertices): (Vec<u32>, Vec<u32>) = locations(m, StorageClass::Output).into_values().partition(|v| per_prim.contains(v));
    16 * (most(ExecutionMode::OutputVertices) * (1 + of_vertices.len() as u32) + most(ExecutionMode::OutputPrimitivesEXT) * of_prims.len() as u32)
}

/// The variables of `class` by location.
fn locations(m: &dr::Module, class: StorageClass) -> HashMap<u32, u32> {
    let of_class: HashSet<u32> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(class)).filter_map(|i| i.result_id).collect();
    m.annotations
        .iter()
        .filter(|a| a.class.opcode == Op::Decorate && a.operands[1] == Operand::Decoration(Decoration::Location))
        .map(|a| (a.operands[2].unwrap_literal_bit32(), a.operands[0].unwrap_id_ref()))
        .filter(|(_, v)| of_class.contains(v))
        .collect()
}

/// The type `id` points at.
fn pointee(m: &dr::Module, id: u32) -> Option<&dr::Instruction> {
    let def = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id));
    def(def(def(id)?.result_type?)?.operands[1].unwrap_id_ref())
}

/// Whether type `i` is four 32-bit floats.
fn is_v4float(m: &dr::Module, i: &dr::Instruction) -> bool {
    i.class.opcode == Op::TypeVector
        && i.operands[1] == Operand::LiteralBit32(4)
        && m.types_global_values.iter().any(|t| t.result_id == Some(i.operands[0].unwrap_id_ref()) && t.class.opcode == Op::TypeFloat && t.operands[0] == Operand::LiteralBit32(32))
}

fn decorated(m: &dr::Module, id: u32, d: Decoration) -> bool {
    m.annotations.iter().any(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(d))
}

/// Every instruction of the functions that has `id` among its operands.
fn uses(m: &dr::Module, id: u32) -> Vec<&dr::Instruction> {
    m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.operands.contains(&Operand::IdRef(id))).collect()
}

/// The value of 32-bit constant `id`.
fn constant(m: &dr::Module, id: u32) -> Option<u32> {
    m.types_global_values.iter().find(|i| i.result_id == Some(id) && i.class.opcode == Op::Constant).and_then(|i| match i.operands[0] {
        Operand::LiteralBit32(v) => Some(v),
        _ => None,
    })
}

/// How many of the leading components of its input `var` pixel stage `m` reads (4 where that is
/// not plain to see).
fn components_read(m: &dr::Module, var: u32) -> u32 {
    if !pointee(m, var).is_some_and(|t| is_v4float(m, t)) || [Decoration::PerVertexKHR, Decoration::Component].iter().any(|&d| decorated(m, var, d)) {
        return 4;
    }
    let mut n = 1;
    for load in uses(m, var) {
        // (One component's pointer.)
        if load.class.opcode == Op::AccessChain {
            match (&load.operands[1..], load.operands.get(1).and_then(|i| constant(m, i.unwrap_id_ref()))) {
                ([_], Some(c)) if c < 4 && uses(m, load.result_id.unwrap()).iter().all(|u| u.class.opcode == Op::Load) => n = n.max(c + 1),
                _ => return 4,
            }
            continue;
        }
        let (Op::Load, Some(v)) = (load.class.opcode, load.result_id) else { return 4 };
        for u in uses(m, v) {
            match (u.class.opcode, &u.operands[..]) {
                (Op::CompositeExtract, [_, Operand::LiteralBit32(c)]) => n = n.max(c + 1),
                _ => return 4,
            }
        }
    }
    n
}

/// Whether mesh stage `m` only stores whole elements of its output array `var` of four floats.
fn stored_whole(m: &dr::Module, var: u32) -> bool {
    let array = pointee(m, var).filter(|t| t.class.opcode == Op::TypeArray);
    let elem = array.and_then(|a| m.types_global_values.iter().find(|i| i.result_id == Some(a.operands[0].unwrap_id_ref())));
    elem.is_some_and(|t| is_v4float(m, t))
        && !decorated(m, var, Decoration::Component)
        && uses(m, var).iter().all(|c| {
            c.class.opcode == Op::AccessChain
                && c.operands.len() == 2
                && uses(m, c.result_id.unwrap()).iter().all(|s| s.class.opcode == Op::Store && s.operands[0].unwrap_id_ref() == c.result_id.unwrap() && s.operands[1] != s.operands[0])
        })
}

/// Mesh stage `mesh` and its pixel stage `ps` without the trailing components of their locations
/// the pixel stage never reads, where the mesh's outputs would take more than `most` bytes (one component
/// stays of a location it never reads).
/// None where they fit, or nothing can go. The pixel stage reads the same values.
pub fn narrow(mesh: &[u32], ps: &[u32], most: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>, String> {
    let load = |w: &[u32]| dr::load_words(w).map_err(|e| format!("narrow: {e}"));
    let mm = load(mesh)?;
    if output_bytes(&mm) <= most {
        return Ok(None);
    }
    let pm = load(ps)?;
    let inputs = locations(&pm, StorageClass::Input);
    // (mesh variable, pixel variable, components)
    let mut cut: Vec<(u32, u32, u32)> = locations(&mm, StorageClass::Output)
        .into_iter()
        .filter_map(|(l, out)| {
            let input = *inputs.get(&l)?;
            let n = components_read(&pm, input);
            (n < 4 && stored_whole(&mm, out)).then_some((out, input, n))
        })
        .collect();
    if cut.is_empty() {
        return Ok(None);
    }
    cut.sort_unstable();

    let mut b = Builder::new_from_module(mm);
    let f32t = b.type_float(32, None);
    for &(var, _, n) in &cut {
        let ty = if n == 1 { f32t } else { b.type_vector(f32t, n) };
        let len = pointee(b.module_ref(), var).unwrap().operands[1].unwrap_id_ref();
        let array = b.id();
        b.type_array_id(Some(array), ty, len);
        let p_array = b.type_pointer(None, StorageClass::Output, array);
        let p_elem = b.type_pointer(None, StorageClass::Output, ty);
        retype(&mut b, var, p_array);
        let chains: HashSet<u32> = uses(b.module_ref(), var).iter().filter_map(|i| i.result_id).collect();
        edit(&mut b, |i, id| {
            if i.result_id.is_some_and(|r| chains.contains(&r)) {
                i.result_type = Some(p_elem);
            } else if i.class.opcode == Op::Store && chains.contains(&i.operands[0].unwrap_id_ref()) {
                let v = std::mem::replace(&mut i.operands[1], Operand::IdRef(id));
                let part = if n == 1 {
                    dr::Instruction::new(Op::CompositeExtract, Some(ty), Some(id), vec![v, Operand::LiteralBit32(0)])
                } else {
                    dr::Instruction::new(Op::VectorShuffle, Some(ty), Some(id), [v.clone(), v].into_iter().chain((0..n).map(Operand::LiteralBit32)).collect())
                };
                return Edit::Before(part);
            }
            Edit::None
        });
    }
    let mesh = b.module().assemble();

    let mut b = Builder::new_from_module(pm);
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let zero = b.constant_bit32(f32t, 0);
    for &(_, var, n) in &cut {
        let ty = if n == 1 { f32t } else { b.type_vector(f32t, n) };
        let p = b.type_pointer(None, StorageClass::Input, ty);
        retype(&mut b, var, p);
        if n == 1 {
            // (No components to point at: the variable itself.)
            let chains: HashSet<u32> = uses(b.module_ref(), var).iter().filter(|i| i.class.opcode == Op::AccessChain).filter_map(|i| i.result_id).collect();
            for bl in b.module_mut().functions.iter_mut().flat_map(|f| f.blocks.iter_mut()) {
                bl.instructions.retain(|i| !i.result_id.is_some_and(|r| chains.contains(&r)));
                for i in bl.instructions.iter_mut().filter(|i| i.class.opcode == Op::Load && chains.contains(&i.operands[0].unwrap_id_ref())) {
                    i.operands[0] = Operand::IdRef(var);
                }
            }
        }
        edit(&mut b, |i, id| {
            if i.result_type != Some(v4) {
                return Edit::None;
            }
            if i.class.opcode != Op::Load || i.operands[0] != Operand::IdRef(var) {
                return Edit::None;
            }
            let whole = i.result_id.replace(id);
            i.result_type = Some(ty);
            let parts = std::iter::once(id).chain((n..4).map(|_| zero)).map(Operand::IdRef).collect();
            Edit::After(dr::Instruction::new(Op::CompositeConstruct, Some(v4), whole, parts))
        });
    }
    Ok(Some((mesh, b.module().assemble())))
}

/// Gives variable `var` the pointer type `ty`, after which it is declared.
fn retype(b: &mut Builder, var: u32, ty: u32) {
    let g = &mut b.module_mut().types_global_values;
    let at = g.iter().position(|i| i.result_id == Some(var)).unwrap();
    let mut v = g.remove(at);
    v.result_type = Some(ty);
    g.push(v);
}

enum Edit {
    None,
    Before(dr::Instruction),
    After(dr::Instruction),
}

/// Runs `f` over the functions' instructions with a fresh id each: it may change the instruction
/// and add one next to it.
fn edit(b: &mut Builder, mut f: impl FnMut(&mut dr::Instruction, u32) -> Edit) {
    let mut fns = std::mem::take(&mut b.module_mut().functions);
    let mut id = b.id();
    for bl in fns.iter_mut().flat_map(|f| f.blocks.iter_mut()) {
        let mut out = Vec::with_capacity(bl.instructions.len());
        for mut i in bl.instructions.drain(..) {
            match f(&mut i, id) {
                Edit::None => {
                    out.push(i);
                    continue;
                }
                Edit::Before(x) => out.extend([x, i]),
                Edit::After(x) => out.extend([i, x]),
            }
            id = b.id();
        }
        bl.instructions = out;
    }
    b.module_mut().functions = fns;
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::spirv::{AddressingModel, Capability, ExecutionModel, FunctionControl, GroupOperation, MemoryModel};

    fn start(b: &mut Builder) {
        b.set_version(1, 4);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    }

    fn count(m: &dr::Module, op: Op) -> usize {
        m.all_inst_iter().filter(|i| i.class.opcode == op).count()
    }

    /// A vertex stage reading its lane, a sum over the lanes and an election: lane 0 of 1, its
    /// own value, elected. One without subgroups stays as it is.
    #[test]
    fn a_vertex_is_a_subgroup_of_its_own() {
        let make = |subgroups: bool| {
            let mut b = Builder::new();
            start(&mut b);
            let (void, u, t) = (b.type_void(), b.type_int(32, 0), b.type_bool());
            let p = b.type_pointer(None, StorageClass::Input, u);
            let lane = b.variable(p, None, StorageClass::Input, None);
            b.decorate(lane, Decoration::BuiltIn, [Operand::BuiltIn(if subgroups { BuiltIn::SubgroupLocalInvocationId } else { BuiltIn::VertexIndex })]);
            let scope = b.constant_bit32(u, 3);
            let ft = b.type_function(void, []);
            let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
            b.begin_block(None).unwrap();
            let l = b.load(u, None, lane, None, []).unwrap();
            if subgroups {
                b.group_non_uniform_i_add(u, None, scope, GroupOperation::Reduce, l, None).unwrap();
                b.group_non_uniform_elect(t, None, scope).unwrap();
            }
            b.ret().unwrap();
            b.end_function().unwrap();
            b.entry_point(ExecutionModel::Vertex, main, "main", [lane]);
            (b.module().assemble(), lane)
        };
        assert!(one_lane(&make(false).0).unwrap().is_none());
        let (w, lane) = make(true);
        let m = dr::load_words(one_lane(&w).unwrap().expect("changed")).unwrap();
        let v = m.types_global_values.iter().find(|i| i.result_id == Some(lane)).unwrap();
        assert_eq!(v.operands[0], Operand::StorageClass(StorageClass::Private));
        let k = m.types_global_values.iter().find(|i| i.result_id == Some(v.operands[1].unwrap_id_ref())).unwrap();
        assert_eq!(k.operands[0], Operand::LiteralBit32(0));
        assert!(!decorated(&m, lane, Decoration::BuiltIn));
        assert_eq!((count(&m, Op::GroupNonUniformIAdd), count(&m, Op::GroupNonUniformElect), count(&m, Op::CopyObject)), (0, 0, 2));
    }

    /// A mesh stage of `locs` whole locations, and a pixel stage reading component `c` of
    /// location `l` for each (l, c), by its own pointer or from the whole value.
    fn pair(locs: u32, reads: &[(u32, u32)], by_pointer: bool) -> (Vec<u32>, Vec<u32>) {
        let mut b = Builder::new();
        start(&mut b);
        let (void, u, f) = (b.type_void(), b.type_int(32, 0), b.type_float(32, None));
        let v4 = b.type_vector(f, 4);
        let (n, z, one) = (b.constant_bit32(u, 256), b.constant_bit32(u, 0), b.constant_bit32(f, 1f32.to_bits()));
        let arr = b.type_array(v4, n);
        let (pa, pe) = (b.type_pointer(None, StorageClass::Output, arr), b.type_pointer(None, StorageClass::Output, v4));
        let vars: Vec<u32> = (0..locs)
            .map(|l| {
                let v = b.variable(pa, None, StorageClass::Output, None);
                b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
                v
            })
            .collect();
        let ft = b.type_function(void, []);
        let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
        b.begin_block(None).unwrap();
        let x = b.composite_construct(v4, None, [one; 4]).unwrap();
        for &v in &vars {
            let p = b.access_chain(pe, None, v, [z]).unwrap();
            b.store(p, x, None, []).unwrap();
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::MeshEXT, main, "main", vars);
        b.execution_mode(main, ExecutionMode::OutputVertices, [256]);
        let mesh = b.module().assemble();

        let mut b = Builder::new();
        start(&mut b);
        let (void, f) = (b.type_void(), b.type_float(32, None));
        let v4 = b.type_vector(f, 4);
        let p = b.type_pointer(None, StorageClass::Input, v4);
        let pf = b.type_pointer(None, StorageClass::Input, f);
        let u = b.type_int(32, 0);
        let k = [0, 1, 2, 3].map(|c| b.constant_bit32(u, c));
        let mut at: HashMap<u32, u32> = HashMap::new();
        for &(l, _) in reads {
            if !at.contains_key(&l) {
                let v = b.variable(p, None, StorageClass::Input, None);
                b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
                at.insert(l, v);
            }
        }
        let ft = b.type_function(void, []);
        let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
        b.begin_block(None).unwrap();
        for (l, c) in reads {
            if by_pointer {
                let p = b.access_chain(pf, None, at[l], [k[*c as usize]]).unwrap();
                b.load(f, None, p, None, []).unwrap();
                continue;
            }
            let v = b.load(v4, None, at[l], None, []).unwrap();
            b.composite_extract(f, None, v, [*c]).unwrap();
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::Fragment, main, "main", at.into_values().collect::<Vec<_>>());
        (mesh, b.module().assemble())
    }

    /// The components `m` declares at location `l`, through the mesh's array.
    fn width(m: &dr::Module, class: StorageClass, l: u32) -> u32 {
        let def = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id)).unwrap();
        let mut t = pointee(m, locations(m, class)[&l]).unwrap();
        if t.class.opcode == Op::TypeArray {
            t = def(t.operands[0].unwrap_id_ref());
        }
        if t.class.opcode == Op::TypeVector { t.operands[1].unwrap_literal_bit32() } else { 1 }
    }

    /// Both stages declare what the pixel stage reads, the middle components kept; a mesh within
    /// the limit is not touched.
    #[test]
    fn locations_keep_the_components_read() {
        for by_pointer in [false, true] {
            let (mesh, ps) = pair(8, &[(0, 0), (1, 1), (2, 2), (3, 3), (4, 0), (4, 2)], by_pointer);
            assert!(narrow(&mesh, &ps, 256 * 16 * 9).unwrap().is_none());
            let (mesh, ps) = narrow(&mesh, &ps, 32768).unwrap().expect("narrowed");
            let (mesh, ps) = (dr::load_words(mesh).unwrap(), dr::load_words(ps).unwrap());
            for (l, n) in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 3)] {
                assert_eq!((width(&mesh, StorageClass::Output, l), width(&ps, StorageClass::Input, l)), (n, n), "location {l}");
            }
            // (Not an input of the pixel stage: as it was.)
            assert_eq!(width(&mesh, StorageClass::Output, 7), 4);
            assert_eq!(count(&ps, Op::CompositeConstruct), if by_pointer { 0 } else { 5 });
            // (The one component of location 0 has no pointer to a part of it.)
            assert_eq!(count(&ps, Op::AccessChain), if by_pointer { 5 } else { 0 });
        }
    }
}
