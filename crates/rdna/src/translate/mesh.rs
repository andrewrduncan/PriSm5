//! Vertex stages as mesh shaders, for pixel stages that read per-vertex values on GPUs without
//! per-vertex fragment inputs or geometry shaders (Metal on Apple7-Apple9 GPUs: M1-M4).
//!
//! `vertex_to_mesh` turns a translated vertex stage into a mesh stage that runs it once per
//! corner of each triangle and writes what `gs::bary_gs` would have written after it: the
//! parameters the pixel stage interpolates, each per-vertex location's three values (here as
//! per-primitive outputs: the corner k thread writes the value at the location for vertex k), and
//! the barycentrics (1,0,0), (0,1,0), (0,0,1), perspective-correct and linear. A pixel stage
//! translated for `bary_gs` with its per-vertex locations marked `PerPrimitiveEXT`
//! (`Spec::bary_mesh`) reads it unchanged.
//!
//! The vertex stage's code is not changed: its interface variables become private variables,
//! its entry function is called by a new entry function that fills the inputs first and writes the
//! outputs after.
//!
//! Each workgroup draws `TRIS_PER_GROUP` triangles of one instance (workgroup Y), one thread per
//! corner. The draw is described by two storage buffers in set 0:
//! - `draw_binding`: `[primitive count, first index or vertex, vertex offset (i32), flags,
//!   first instance]`, flags bits 0-1 the index size (0 none, 1 16-bit, 2 32-bit) and bits 2-3
//!   the topology (0 triangle list, 1 strip, 2 fan). Primitive restart is resolved by the caller
//!   (the strip or fan is drawn as a list).
//! - `draw_binding + 1`: the index buffer as 32-bit words from the draw's index buffer offset
//!   (16-bit indices two per word, little end first).
//! Triangles past the count are culled. Vertex numbering follows Vulkan's (strip triangle i:
//! (i, i+1, i+2), odd i (i+1, i, i+2); fan triangle i: (i+1, i+2, 0)), so winding and the
//! per-vertex order match the Vulkan draw.

use super::gs::BaryIo;
use rspirv::binary::Assemble;
use rspirv::dr::{self, Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};

/// Triangles per workgroup (three threads each: 96 threads, 96 vertices, 32 primitives).
pub const TRIS_PER_GROUP: u32 = 32;

/// What the pixel stage reads and how the draw is described (module documentation).
#[derive(Clone, Debug)]
pub struct MeshSpec<'a> {
    pub io: &'a BaryIo,
    /// The pixel stage's input locations.
    pub ps_in_mask: u32,
    /// Location `BATCH_VARYING` carries a batched draw's SGPR data offset (flat).
    pub batch: bool,
    /// Binding of the draw description; the index buffer is the next binding.
    pub draw_binding: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    VertexIndex,
    InstanceIndex,
    BaseInstance,
    BaseVertex,
    Position,
    /// A `gl_PerVertex`-style block: member n is the position.
    PositionMember(u32),
    /// Clip or cull distances (`translate::clip_bits`).
    Distances(BuiltIn),
    /// The layer (`translate::POS_LAYER`).
    Layer,
    Location(u32),
}

struct Var {
    id: u32,
    pointee: u32,
    kind: Kind,
    flat: bool,
    noperspective: bool,
}

/// The mesh stage for vertex stage `words` (SPIR-V of `translate` for a vertex stage).
pub fn vertex_to_mesh(words: &[u32], spec: &MeshSpec) -> Result<Vec<u32>, String> {
    let mut m = dr::load_words(words).map_err(|e| format!("mesh: parse: {e}"))?;
    if m.entry_points.len() != 1 {
        return Err(format!("mesh: {} entry points", m.entry_points.len()));
    }
    let ep = m.entry_points.remove(0);
    if ep.operands.first() != Some(&Operand::ExecutionModel(ExecutionModel::Vertex)) {
        return Err("mesh: not a vertex stage".into());
    }
    let body_fn = ep.operands[1].unwrap_id_ref();
    let iface: Vec<u32> = ep.operands[3..].iter().map(|o| o.unwrap_id_ref()).collect();
    // Execution modes of the vertex stage that still apply (float controls, reconvergence).
    let keep_modes: Vec<dr::Instruction> = m.execution_modes.drain(..).filter(|i| i.operands[0].unwrap_id_ref() == body_fn).collect();

    // ---- the interface variables, then private -------------------------------------------
    let mut vars: Vec<Var> = Vec::new();
    // The lane and the subgroup's size: a mesh stage has them too (its threads' subgroups; a
    // vertex stage's are as much the driver's packing).
    let mut lanes: Vec<(u32, u32)> = Vec::new();
    let deco = |m: &dr::Module, id: u32, d: Decoration| -> Option<Vec<Operand>> {
        m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0].unwrap_id_ref() == id && a.operands[1] == Operand::Decoration(d)).map(|a| a.operands[2..].to_vec())
    };
    for &id in &iface {
        let Some(v) = m.types_global_values.iter().find(|i| i.class.opcode == Op::Variable && i.result_id == Some(id)) else { continue };
        let sc = v.operands[0].unwrap_storage_class();
        if sc != StorageClass::Input && sc != StorageClass::Output {
            continue;
        }
        let ptr = v.result_type.unwrap();
        let pointee = m.types_global_values.iter().find(|i| i.result_id == Some(ptr)).map(|p| p.operands[1].unwrap_id_ref()).ok_or("mesh: variable without pointer type")?;
        let kind = if let Some(b) = deco(&m, id, Decoration::BuiltIn) {
            match b[0] {
                Operand::BuiltIn(BuiltIn::SubgroupLocalInvocationId | BuiltIn::SubgroupSize) => {
                    lanes.push((id, pointee));
                    continue;
                }
                Operand::BuiltIn(BuiltIn::VertexIndex) => Kind::VertexIndex,
                Operand::BuiltIn(BuiltIn::InstanceIndex) => Kind::InstanceIndex,
                Operand::BuiltIn(BuiltIn::BaseInstance) => Kind::BaseInstance,
                Operand::BuiltIn(BuiltIn::BaseVertex) => Kind::BaseVertex,
                Operand::BuiltIn(BuiltIn::Position) => Kind::Position,
                Operand::BuiltIn(d @ (BuiltIn::ClipDistance | BuiltIn::CullDistance)) => Kind::Distances(d),
                ref o => return Err(format!("mesh: vertex stage built-in {o:?} not supported")),
            }
        } else if let Some(l) = deco(&m, id, Decoration::Location) {
            Kind::Location(l[0].unwrap_literal_bit32())
        } else if let Some(n) = m.annotations.iter().find(|a| a.class.opcode == Op::MemberDecorate && a.operands[0].unwrap_id_ref() == pointee && a.operands[2] == Operand::Decoration(Decoration::BuiltIn) && a.operands[3] == Operand::BuiltIn(BuiltIn::Position)).map(|a| a.operands[1].unwrap_literal_bit32()) {
            Kind::PositionMember(n)
        } else {
            return Err(format!("mesh: interface variable %{id} has neither a built-in nor a location"));
        };
        let flat = deco(&m, id, Decoration::Flat).is_some();
        let noperspective = deco(&m, id, Decoration::NoPerspective).is_some();
        vars.push(Var { id, pointee, kind, flat, noperspective });
    }
    // Every Input/Output pointer type becomes Private (the vertex stage's code keeps its types:
    // access chains into an output keep their pointer type ids), the variables too, and their
    // interface decorations go.
    for i in m.types_global_values.iter_mut() {
        match i.class.opcode {
            Op::TypePointer => {
                if matches!(i.operands[0], Operand::StorageClass(StorageClass::Input | StorageClass::Output)) {
                    i.operands[0] = Operand::StorageClass(StorageClass::Private);
                }
            }
            Op::Variable => {
                if matches!(i.operands[0], Operand::StorageClass(StorageClass::Input | StorageClass::Output)) {
                    i.operands[0] = Operand::StorageClass(StorageClass::Private);
                }
            }
            _ => {}
        }
    }
    let ids: Vec<u32> = vars.iter().map(|v| v.id).collect();
    // A built-in block's member built-ins and Block go with it (it is a private struct now).
    let blocks: Vec<u32> = vars.iter().filter(|v| matches!(v.kind, Kind::PositionMember(_))).map(|v| v.pointee).collect();
    m.annotations.retain(|a| {
        let target = a.operands.first().map(|o| o.unwrap_id_ref());
        !(target.is_some_and(|t| blocks.contains(&t)) && (a.class.opcode == Op::MemberDecorate || a.operands.get(1) == Some(&Operand::Decoration(Decoration::Block))))
    });
    m.annotations.retain(|a| {
        let target = a.operands.first().map(|o| o.unwrap_id_ref());
        !(a.class.opcode == Op::Decorate && target.is_some_and(|t| ids.contains(&t)) && matches!(a.operands[1], Operand::Decoration(Decoration::BuiltIn | Decoration::Location | Decoration::Invariant | Decoration::Flat | Decoration::NoPerspective | Decoration::Component)))
    });
    m.capabilities.retain(|c| c.operands[0] != Operand::Capability(Capability::DrawParameters));
    // The vertex stage's entry function is a plain function now (named apart from the new entry).
    for n in m.debug_names.iter_mut() {
        if n.class.opcode == Op::Name && n.operands[0] == Operand::IdRef(body_fn) {
            n.operands[1] = Operand::LiteralString("vs_main".into());
        }
    }
    if let Some(h) = m.header.as_mut() {
        h.set_version(1, 4);
    }

    // ---- the mesh stage ---------------------------------------------------------------------
    let mut b = Builder::new_from_module(m);
    b.capability(Capability::MeshShadingEXT);
    b.extension("SPV_EXT_mesh_shader");
    let nv = TRIS_PER_GROUP * 3;
    let np = TRIS_PER_GROUP;
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let uv3 = b.type_vector(u32t, 3);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (k0, k1, k2, k3) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 2), c(&mut b, 3));
    let n_v = c(&mut b, nv);
    let n_p = c(&mut b, np);
    let fresh_array = |b: &mut Builder, elem: u32, len: u32| {
        let id = b.id();
        b.type_array_id(Some(id), elem, len)
    };
    let global = |b: &mut Builder, ty: u32, sc: StorageClass| -> u32 {
        let p = b.type_pointer(None, sc, ty);
        let id = b.id();
        b.module_mut().types_global_values.push(dr::Instruction::new(Op::Variable, Some(p), Some(id), vec![Operand::StorageClass(sc)]));
        id
    };
    for &(id, ty) in &lanes {
        let p = b.type_pointer(None, StorageClass::Input, ty);
        let g = &mut b.module_mut().types_global_values;
        g.retain(|i| i.result_id != Some(id));
        g.push(dr::Instruction::new(Op::Variable, Some(p), Some(id), vec![Operand::StorageClass(StorageClass::Input)]));
    }
    let mut new_iface: Vec<u32> = Vec::new();

    // Built-in inputs.
    let local_index = global(&mut b, u32t, StorageClass::Input);
    b.decorate(local_index, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationIndex)]);
    let group_id = global(&mut b, uv3, StorageClass::Input);
    b.decorate(group_id, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    new_iface.extend([local_index, group_id]);

    // The draw description and the index words.
    let rt = {
        let id = b.id();
        b.module_mut().types_global_values.push(dr::Instruction::new(Op::TypeRuntimeArray, None, Some(id), vec![Operand::IdRef(u32t)]));
        b.decorate(id, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
        id
    };
    let words_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), [rt]);
        b.decorate(s, Decoration::Block, []);
        b.member_decorate(s, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        s
    };
    let draw = global(&mut b, words_block, StorageClass::StorageBuffer);
    let index = global(&mut b, words_block, StorageClass::StorageBuffer);
    for (v, binding) in [(draw, spec.draw_binding), (index, spec.draw_binding + 1)] {
        b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
        b.decorate(v, Decoration::NonWritable, []);
    }

    // Mesh outputs: positions and the distances that clip or cull, triangle indices, culling.
    let distances: Vec<(u32, u32, BuiltIn)> = vars.iter().filter_map(|v| if let Kind::Distances(d) = v.kind { Some((v.id, v.pointee, d)) } else { None }).collect();
    let per_vertex_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), std::iter::once(v4).chain(distances.iter().map(|d| d.1)));
        b.decorate(s, Decoration::Block, []);
        b.member_decorate(s, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        b.member_decorate(s, 0, Decoration::Invariant, []);
        for (k, d) in distances.iter().enumerate() {
            b.member_decorate(s, k as u32 + 1, Decoration::BuiltIn, [Operand::BuiltIn(d.2)]);
        }
        s
    };
    let verts_ty = fresh_array(&mut b, per_vertex_block, n_v);
    let mesh_verts = global(&mut b, verts_ty, StorageClass::Output);
    let tri_ty = fresh_array(&mut b, uv3, n_p);
    let tri_idx = global(&mut b, tri_ty, StorageClass::Output);
    b.decorate(tri_idx, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PrimitiveTriangleIndicesEXT)]);
    let per_prim_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), [boolt]);
        b.decorate(s, Decoration::Block, []);
        b.member_decorate(s, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::CullPrimitiveEXT)]);
        b.member_decorate(s, 0, Decoration::PerPrimitiveEXT, []);
        s
    };
    let prims_ty = fresh_array(&mut b, per_prim_block, n_p);
    let mesh_prims = global(&mut b, prims_ty, StorageClass::Output);
    new_iface.extend([mesh_verts, tri_idx, mesh_prims]);

    // User outputs, mirroring `gs::bary_gs`: (mesh variable, source private variable or None
    // for zeros, element type).
    let added = spec.io.added();
    let bases: u32 = spec.io.per_vertex.iter().fold(0, |m, (l, _)| m | 1u32.checked_shl(*l).unwrap_or(0));
    let b31 = if spec.batch { 1u32 << super::BATCH_VARYING } else { 0 };
    let loc_var = |l: u32| vars.iter().find(|v| v.kind == Kind::Location(l));
    let mut per_vertex_out: Vec<(u32, Option<u32>, u32)> = Vec::new();
    for l in 0..32u32 {
        if spec.ps_in_mask & !added & !bases & !b31 & (1 << l) == 0 {
            continue;
        }
        let src = loc_var(l);
        let elem = src.map_or(v4, |v| v.pointee);
        let ty = fresh_array(&mut b, elem, n_v);
        let ov = global(&mut b, ty, StorageClass::Output);
        b.decorate(ov, Decoration::Location, [Operand::LiteralBit32(l)]);
        if let Some(v) = src {
            if v.flat {
                b.decorate(ov, Decoration::Flat, []);
            }
            if v.noperspective {
                b.decorate(ov, Decoration::NoPerspective, []);
            }
        }
        new_iface.push(ov);
        per_vertex_out.push((ov, src.map(|v| v.id), elem));
    }
    let batch_out = if spec.batch {
        match loc_var(super::BATCH_VARYING) {
            Some(v) => {
                let ty = fresh_array(&mut b, v.pointee, n_v);
                let ov = global(&mut b, ty, StorageClass::Output);
                b.decorate(ov, Decoration::Location, [Operand::LiteralBit32(super::BATCH_VARYING)]);
                b.decorate(ov, Decoration::Flat, []);
                new_iface.push(ov);
                Some((ov, v.id, v.pointee))
            }
            None => return Err("mesh: a batched draw's vertex stage without its batch varying".into()),
        }
    } else {
        None
    };
    // Per-vertex locations: per primitive, [corner 0, 1, 2] variables.
    let mut per_prim_out: Vec<([u32; 3], Option<u32>, u32)> = Vec::new();
    for (l, more) in &spec.io.per_vertex {
        let src = loc_var(*l);
        let elem = src.map_or(v4, |v| v.pointee);
        let mut outs = [0u32; 3];
        for (k, at) in [*l, more[0], more[1]].into_iter().enumerate() {
            let ty = fresh_array(&mut b, elem, n_p);
            let ov = global(&mut b, ty, StorageClass::Output);
            b.decorate(ov, Decoration::Location, [Operand::LiteralBit32(at)]);
            b.decorate(ov, Decoration::PerPrimitiveEXT, []);
            new_iface.push(ov);
            outs[k] = ov;
        }
        per_prim_out.push((outs, src.map(|v| v.id), elem));
    }
    let bary_ty_p = fresh_array(&mut b, v4, n_v);
    let bary_p = global(&mut b, bary_ty_p, StorageClass::Output);
    b.decorate(bary_p, Decoration::Location, [Operand::LiteralBit32(spec.io.bary[0])]);
    let bary_ty_l = fresh_array(&mut b, v4, n_v);
    let bary_l = global(&mut b, bary_ty_l, StorageClass::Output);
    b.decorate(bary_l, Decoration::Location, [Operand::LiteralBit32(spec.io.bary[1])]);
    b.decorate(bary_l, Decoration::NoPerspective, []);
    new_iface.extend([bary_p, bary_l]);

    // ---- the entry function ----------------------------------------------------------------
    let fn_ty = b.type_function(void, []);
    let main = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).map_err(|e| format!("mesh: {e}"))?;
    let entry_label = b.id();
    b.begin_block(Some(entry_label)).map_err(|e| format!("mesh: {e}"))?;
    let e = |r: Result<u32, rspirv::dr::Error>| r.map_err(|e| format!("mesh: {e}"));
    b.set_mesh_outputs_ext(n_v, n_p).map_err(|e| format!("mesh: {e}"))?;
    let li = e(b.load(u32t, None, local_index, None, []))?;
    let gid = e(b.load(uv3, None, group_id, None, []))?;
    let gx = e(b.composite_extract(u32t, None, gid, [0]))?;
    let inst = e(b.composite_extract(u32t, None, gid, [1]))?;
    let t = e(b.u_div(u32t, None, li, k3))?;
    let k = e(b.u_mod(u32t, None, li, k3))?;
    let tpg = c(&mut b, TRIS_PER_GROUP);
    let base_tri = e(b.i_mul(u32t, None, gx, tpg))?;
    let tri = e(b.i_add(u32t, None, base_tri, t))?;
    let p_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let word = |b: &mut Builder, buf: u32, at: u32| -> Result<u32, String> {
        let p = b.access_chain(p_sb_u, None, buf, [k0, at]).map_err(|e| format!("mesh: {e}"))?;
        b.load(u32t, None, p, None, []).map_err(|e| format!("mesh: {e}"))
    };
    let count = word(&mut b, draw, k0)?;
    let first = word(&mut b, draw, k1)?;
    let voff = word(&mut b, draw, k2)?;
    let flags = word(&mut b, draw, k3)?;
    let k4 = c(&mut b, 4);
    let finst = word(&mut b, draw, k4)?;
    let valid = e(b.u_less_than(boolt, None, tri, count))?;
    // Vertex number in the draw for each topology.
    let tri3 = e(b.i_mul(u32t, None, tri, k3))?;
    let n_list = e(b.i_add(u32t, None, tri3, k))?;
    let odd_bit = e(b.bitwise_and(u32t, None, tri, k1))?;
    let odd = e(b.i_equal(boolt, None, odd_bit, k1))?;
    let is_k0 = e(b.i_equal(boolt, None, k, k0))?;
    let is_k1 = e(b.i_equal(boolt, None, k, k1))?;
    let is_k2 = e(b.i_equal(boolt, None, k, k2))?;
    let swapped = e(b.select(u32t, None, is_k0, k1, k0))?;
    let swapped = e(b.select(u32t, None, is_k2, k2, swapped))?;
    let ks = e(b.select(u32t, None, odd, swapped, k))?;
    let n_strip = e(b.i_add(u32t, None, tri, ks))?;
    let tri_k = e(b.i_add(u32t, None, tri, k))?;
    let fan_other = e(b.i_add(u32t, None, tri_k, k1))?;
    let n_fan = e(b.select(u32t, None, is_k2, k0, fan_other))?;
    let topo_sh = e(b.shift_right_logical(u32t, None, flags, k2))?;
    let topo = e(b.bitwise_and(u32t, None, topo_sh, k3))?;
    let is_strip = e(b.i_equal(boolt, None, topo, k1))?;
    let is_fan = e(b.i_equal(boolt, None, topo, k2))?;
    let n = e(b.select(u32t, None, is_strip, n_strip, n_list))?;
    let n = e(b.select(u32t, None, is_fan, n_fan, n))?;
    let n = e(b.select(u32t, None, valid, n, k0))?;
    let pos = e(b.i_add(u32t, None, first, n))?;
    let ikind = e(b.bitwise_and(u32t, None, flags, k3))?;
    let indexed = e(b.i_not_equal(boolt, None, ikind, k0))?;
    // Indexed and valid: read the index (structured: the index words are not read otherwise).
    let read = e(b.logical_and(boolt, None, indexed, valid))?;
    let l_read = b.id();
    let l_after = b.id();
    b.selection_merge(l_after, spirv::SelectionControl::NONE).map_err(|e| format!("mesh: {e}"))?;
    b.branch_conditional(read, l_read, l_after, []).map_err(|e| format!("mesh: {e}"))?;
    b.begin_block(Some(l_read)).map_err(|e| format!("mesh: {e}"))?;
    let is16 = e(b.i_equal(boolt, None, ikind, k1))?;
    let half = e(b.shift_right_logical(u32t, None, pos, k1))?;
    let at = e(b.select(u32t, None, is16, half, pos))?;
    let w = word(&mut b, index, at)?;
    let lo_bit = e(b.bitwise_and(u32t, None, pos, k1))?;
    let k16 = c(&mut b, 16);
    let sh = e(b.i_mul(u32t, None, lo_bit, k16))?;
    let shifted = e(b.shift_right_logical(u32t, None, w, sh))?;
    let kffff = c(&mut b, 0xffff);
    let w16 = e(b.bitwise_and(u32t, None, shifted, kffff))?;
    let idx = e(b.select(u32t, None, is16, w16, w))?;
    let idx_off = e(b.i_add(u32t, None, idx, voff))?;
    b.branch(l_after).map_err(|e| format!("mesh: {e}"))?;
    b.begin_block(Some(l_after)).map_err(|e| format!("mesh: {e}"))?;
    let vertex = e(b.phi(u32t, None, [(idx_off, l_read), (pos, entry_label)]))?;
    let instance = e(b.i_add(u32t, None, inst, finst))?;
    let base_vertex = e(b.select(u32t, None, indexed, voff, first))?;
    for v in &vars {
        let val = match v.kind {
            Kind::VertexIndex => vertex,
            Kind::InstanceIndex => instance,
            Kind::BaseInstance => finst,
            Kind::BaseVertex => base_vertex,
            _ => continue,
        };
        // (Declared as the vertex stage's own type: GLSL's int built-ins are signed.)
        let val = if v.pointee == u32t { val } else { e(b.bitcast(v.pointee, None, val))? };
        b.store(v.id, val, None, []).map_err(|e| format!("mesh: {e}"))?;
    }
    // The vertex stage, for corners of triangles in the draw.
    let l_run = b.id();
    let l_ran = b.id();
    b.selection_merge(l_ran, spirv::SelectionControl::NONE).map_err(|e| format!("mesh: {e}"))?;
    b.branch_conditional(valid, l_run, l_ran, []).map_err(|e| format!("mesh: {e}"))?;
    b.begin_block(Some(l_run)).map_err(|e| format!("mesh: {e}"))?;
    e(b.function_call(void, None, body_fn, []))?;
    b.branch(l_ran).map_err(|e| format!("mesh: {e}"))?;
    b.begin_block(Some(l_ran)).map_err(|e| format!("mesh: {e}"))?;
    // Per-vertex outputs at this thread's vertex.
    let p_out_v4 = b.type_pointer(None, StorageClass::Output, v4);
    let position = vars.iter().find_map(|v| match v.kind {
        Kind::Position => Some((v.id, None)),
        Kind::PositionMember(n) => Some((v.id, Some(n))),
        _ => None,
    });
    if let Some((pv, member)) = position {
        let src = match member {
            Some(n) => {
                let p_priv_v4 = b.type_pointer(None, StorageClass::Private, v4);
                let kn = c(&mut b, n);
                e(b.access_chain(p_priv_v4, None, pv, [kn]))?
            }
            None => pv,
        };
        let val = e(b.load(v4, None, src, None, []))?;
        let p = e(b.access_chain(p_out_v4, None, mesh_verts, [li, k0]))?;
        b.store(p, val, None, []).map_err(|e| format!("mesh: {e}"))?;
    }
    for (k, &(src, ty, _)) in distances.iter().enumerate() {
        copy_distances(&mut b, src, StorageClass::Private, ty, mesh_verts, li, k as u32 + 1)?;
    }
    let f0 = b.constant_bit32(f32t, 0);
    let f1 = b.constant_bit32(f32t, 1.0f32.to_bits());
    let zero4 = b.constant_composite(v4, [f0, f0, f0, f0]);
    for (ov, src, elem) in &per_vertex_out {
        let val = match src {
            Some(s) => e(b.load(*elem, None, *s, None, []))?,
            None => zero4,
        };
        let p_out = b.type_pointer(None, StorageClass::Output, *elem);
        let p = e(b.access_chain(p_out, None, *ov, [li]))?;
        b.store(p, val, None, []).map_err(|e| format!("mesh: {e}"))?;
    }
    if let Some((ov, src, elem)) = batch_out {
        let val = e(b.load(elem, None, src, None, []))?;
        let p_out = b.type_pointer(None, StorageClass::Output, elem);
        let p = e(b.access_chain(p_out, None, ov, [li]))?;
        b.store(p, val, None, []).map_err(|e| format!("mesh: {e}"))?;
    }
    let corners = [b.constant_composite(v4, [f1, f0, f0, f0]), b.constant_composite(v4, [f0, f1, f0, f0]), b.constant_composite(v4, [f0, f0, f1, f0])];
    let corner = e(b.select(v4, None, is_k1, corners[1], corners[2]))?;
    let corner = e(b.select(v4, None, is_k0, corners[0], corner))?;
    for bv in [bary_p, bary_l] {
        let p = e(b.access_chain(p_out_v4, None, bv, [li]))?;
        b.store(p, corner, None, []).map_err(|e| format!("mesh: {e}"))?;
    }
    // Per-primitive values: corner k writes the location for vertex k.
    let loaded: Vec<Option<u32>> = per_prim_out
        .iter()
        .map(|(_, src, elem)| src.map(|s| b.load(*elem, None, s, None, []).map_err(|e| format!("mesh: {e}"))).transpose())
        .collect::<Result<_, _>>()?;
    for (kk, is_kk) in [is_k0, is_k1, is_k2].into_iter().enumerate() {
        let l_w = b.id();
        let l_wd = b.id();
        b.selection_merge(l_wd, spirv::SelectionControl::NONE).map_err(|e| format!("mesh: {e}"))?;
        b.branch_conditional(is_kk, l_w, l_wd, []).map_err(|e| format!("mesh: {e}"))?;
        b.begin_block(Some(l_w)).map_err(|e| format!("mesh: {e}"))?;
        for ((outs, _, elem), val) in per_prim_out.iter().zip(&loaded) {
            let val = val.unwrap_or(zero4);
            let p_out = b.type_pointer(None, StorageClass::Output, *elem);
            let p = e(b.access_chain(p_out, None, outs[kk], [t]))?;
            b.store(p, val, None, []).map_err(|e| format!("mesh: {e}"))?;
        }
        if kk == 0 {
            // The triangle's vertices and whether it is drawn.
            let v0 = e(b.i_mul(u32t, None, t, k3))?;
            let v1 = e(b.i_add(u32t, None, v0, k1))?;
            let v2 = e(b.i_add(u32t, None, v0, k2))?;
            let tri_v = e(b.composite_construct(uv3, None, [v0, v1, v2]))?;
            let p_out_uv3 = b.type_pointer(None, StorageClass::Output, uv3);
            let p = e(b.access_chain(p_out_uv3, None, tri_idx, [t]))?;
            b.store(p, tri_v, None, []).map_err(|e| format!("mesh: {e}"))?;
            let cull = e(b.logical_not(boolt, None, valid))?;
            let p_out_b = b.type_pointer(None, StorageClass::Output, boolt);
            let p = e(b.access_chain(p_out_b, None, mesh_prims, [t, k0]))?;
            b.store(p, cull, None, []).map_err(|e| format!("mesh: {e}"))?;
        }
        b.branch(l_wd).map_err(|e| format!("mesh: {e}"))?;
        b.begin_block(Some(l_wd)).map_err(|e| format!("mesh: {e}"))?;
    }
    b.ret().map_err(|e| format!("mesh: {e}"))?;
    b.end_function().map_err(|e| format!("mesh: {e}"))?;

    // ---- entry point: SPIR-V 1.4 lists every global variable the stage uses ------------------
    let mut all: Vec<u32> = b.module_ref().types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] != Operand::StorageClass(StorageClass::Function)).filter_map(|i| i.result_id).collect();
    all.sort_unstable();
    all.dedup();
    let _ = new_iface;
    b.entry_point(ExecutionModel::MeshEXT, main, "main", all);
    for mut mode in keep_modes {
        mode.operands[0] = Operand::IdRef(main);
        b.module_mut().execution_modes.push(mode);
    }
    b.execution_mode(main, ExecutionMode::LocalSize, [nv, 1, 1]);
    b.execution_mode(main, ExecutionMode::OutputVertices, [nv]);
    b.execution_mode(main, ExecutionMode::OutputPrimitivesEXT, [np]);
    b.execution_mode(main, ExecutionMode::OutputTrianglesEXT, []);
    Ok(b.module().assemble())
}

/// Copies the distances array `src` (storage class `sc`, array type `ty`) into member `member` of
/// mesh vertex `li`, one element at a time: MSL keeps a mesh stage's outputs in threadgroup
/// memory, where an array is not assignable whole.
fn copy_distances(b: &mut Builder, src: u32, sc: StorageClass, ty: u32, mesh_verts: u32, li: u32, member: u32) -> Result<(), String> {
    let e = |r: Result<u32, rspirv::dr::Error>| r.map_err(|e| format!("mesh: {e}"));
    let m = b.module_ref();
    let arr = m.types_global_values.iter().find(|i| i.result_id == Some(ty) && i.class.opcode == Op::TypeArray).ok_or("mesh: distances are not an array")?;
    let (elem, len_id) = (arr.operands[0].unwrap_id_ref(), arr.operands[1].unwrap_id_ref());
    let len = m.types_global_values.iter().find(|i| i.result_id == Some(len_id) && i.class.opcode == Op::Constant).map(|i| i.operands[0].unwrap_literal_bit32()).ok_or("mesh: distances of no constant length")?;
    let u32t = b.type_int(32, 0);
    let p_src = b.type_pointer(None, sc, elem);
    let p_out = b.type_pointer(None, StorageClass::Output, elem);
    let km = b.constant_bit32(u32t, member);
    for i in 0..len {
        let ki = b.constant_bit32(u32t, i);
        let p = e(b.access_chain(p_src, None, src, [ki]))?;
        let v = e(b.load(elem, None, p, None, []))?;
        let p = e(b.access_chain(p_out, None, mesh_verts, [li, km, ki]))?;
        b.store(p, v, None, []).map_err(|e| format!("mesh: {e}"))?;
    }
    Ok(())
}

/// Threads of an NGG subgroup run as a mesh workgroup (`Spec::ngg_mesh`): the console's largest
/// subgroup, and as many vertices and primitives as a subgroup can export.
pub const NGG_THREADS: u32 = 256;
/// Words of the private inputs (`ngg_in`): the subgroup's first vertex index, its input
/// primitives, the instance, the vertices per input primitive, whether they form a strip
/// ([`NGG_STRIP`]), the draw's primitives before the subgroup's, whether the draw has an index
/// buffer ([`NGG_INDEXED`]), the thread's index from it.
pub const NGG_IN: u32 = 8;
/// Threads of a subgroup of triangles: a program that takes the vertices of a triangle draw and
/// culls its primitives through LDS ([`culls_primitives`]), three vertices a primitive, one wave
/// of 64. (The console's subgroups may be larger; none of its programs may rely on one that is.)
/// `Spec::cs_local_size` says which subgroups an `ngg_mesh` translation is for.
pub const NGG_TRI_THREADS: u32 = 64;
pub const NGG_TRI_PRIMS: u32 = NGG_TRI_THREADS / 3;
/// Its private inputs: the thread's vertex index, the subgroup's vertices, the instance, the
/// subgroup's primitives, the thread's primitive's vertex offsets (v0, v1) and id, the draw's
/// first instance.
pub const NGG_TRI_IN: u32 = 8;
/// The draw of such subgroups, dwords at the device address in the first two push words:
/// [index buffer's address (low, high), flags, primitives a subgroup | vertex offsets' unit << 16,
/// vertices or indices, first of them, vertex offset, first instance]. Flags: bits 0-1 the index
/// size (0 none, 1 16-bit, 2 32-bit), 2-3 the topology (0 list, 1 strip, 2 fan), 4 v0 holds the
/// primitive as its export has it (VGT_SHADER_STAGES_EN.PRIMGEN_PASSTHRU_EN).
pub const NGG_TRI_RECORD: usize = 8;
pub const NGG_IN_NAME: &str = "ngg_in";
pub const NGG_PRIM_NAME: &str = "ngg_prim";
pub const NGG_ALLOC_NAME: &str = "ngg_alloc";
/// Byte offset of the draw's push constants for an NGG mesh stage, [`NGG_PUSH_BYTES`] of them: the
/// device address (low, high) of the draw's indices where it has any ([`NGG_INDEXED`]), then the four
/// draw words [first vertex, input points, first instance, input points per subgroup and form bits].
/// They lie after the SGPR data offsets (`sgpr_pc_offset`) and end where the pushed bases begin
/// (`translate::BASE_PUSH_OFFSET`), which they must not reach.
pub const NGG_PUSH_OFFSET: u32 = 8;
/// Members of the push block before the draw words.
pub const NGG_INDEX_WORDS: u32 = 2;
/// Diagnosis bits of the fourth push word: the program left out, its outputs left out.
pub const NGG_SKIP_BODY: u32 = 1 << 31;
pub const NGG_NO_OUTPUTS: u32 = 1 << 30;
pub const NGG_CULL_ALL: u32 = 1 << 29;
pub const NGG_SHRINK: u32 = 1 << 28;
/// Fourth push word: the first two are the device address (low, high) of the draw's [input points,
/// first vertex, first instance], which the GPU wrote (`kernels::draw_args`).
pub const NGG_WORDS_AT: u32 = 1 << 27;
/// Fourth push word, bits [17:16]: the vertices per input primitive less one (0 point lists, 1
/// line lists, as a text program: a fused geometry stage making a quad of each line). The count the
/// draw gives is of vertices; the subgroups are of GE_CNTL.PRIM_GRP_SIZE primitives.
pub const NGG_VPP_SHIFT: u32 = 16;
/// Fourth push word: the vertices form a triangle strip (three vertices per primitive, each
/// primitive one vertex on; the vertices they share run once for each).
pub const NGG_STRIP: u32 = 1 << 18;

/// Input primitives of `count` vertices, `vpp` to a primitive.
pub fn ngg_prims(count: u32, vpp: u32, strip: bool) -> u32 {
    if strip { count.saturating_sub(vpp - 1) } else { count / vpp }
}
/// Fourth draw word: the draw's indices lie at the device address in the block's first two words (low,
/// high), 16 bits each, 32 with [`NGG_INDEX32`]. Lists alone, never with [`NGG_WORDS_AT`].
pub const NGG_INDEXED: u32 = 1 << 19;
pub const NGG_INDEX32: u32 = 1 << 20;
pub const NGG_PUSH_BYTES: u32 = 24;
const _: () = assert!(NGG_PUSH_OFFSET + NGG_PUSH_BYTES <= super::BASE_PUSH_OFFSET);

/// Whether an NGG program makes its own primitives: it asks for its subgroup's output
/// (GS_ALLOC_REQ, s_sendmsg 9) and exports primitives ([`ngg_to_mesh`]).
pub fn makes_primitives(code: &[crate::Inst]) -> bool {
    code.iter().any(|i| i.name() == Some("s_sendmsg") && i.simm16() & 0xF == 9) && code.iter().any(|i| i.enc == crate::Enc::Exp && i.exp_target() == 20)
}

/// Whether an NGG program culls the primitives of its draw: it makes its output's count and
/// primitives itself and passes its vertices through LDS. As a vertex stage, one vertex at a
/// time, it has no primitive to look at.
pub fn culls_primitives(code: &[crate::Inst]) -> bool {
    makes_primitives(code) && code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("ds_write"))) && code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("ds_read")))
}

/// Whether an NGG program reads a lane mask as a value: it counts or ranks its wave's lanes (its
/// visible triangles) by a compare's bits to size its output. Each lane by itself sees only its
/// own bit there and counts one at most, so such a program needs its waves whole
/// (`Spec::wave_sg64`, `Spec::pair_waves`). Assassin's Creed Black Flag's cluster programs declared
/// a handful of triangles for up to 256: hulls, decks and masts were missing.
pub fn counts_lanes(code: &[crate::Inst], wave64: bool) -> bool {
    makes_primitives(code) && crate::wavemask::reads_mask_values_except(code, wave64, &crate::HashSet::default())
}

/// The compute RSRC2 LDS field (`Spec::cs_rsrc2`) of an NGG program's SPI_SHADER_PGM_RSRC2_GS
/// (LDS_SIZE in [26:19], 128-dword units as compute's [23:15]).
pub fn ngg_rsrc2(gs_rsrc2: u32) -> u32 {
    ((gs_rsrc2 >> 19) & 0xFF) << 15
}

/// LDS for an NGG program that uses it while its RSRC2 asks for none (512-byte units):
/// [`NGG_LDS_DEFAULT_BYTES`]. A fused text program (LDS_SIZE 0) keeps its export half's
/// per-vertex outputs (44 bytes each) and its output counters (up to 0x3F78) there: the console
/// gives it LDS that RSRC2 does not show, and without any every access was dropped.
pub fn ngg_lds_rsrc2(gs_rsrc2: u32, code: &[crate::Inst]) -> u32 {
    let asked = ngg_rsrc2(gs_rsrc2);
    if asked == 0 && code.iter().any(|i| i.enc == crate::Enc::Ds) {
        (NGG_LDS_DEFAULT_BYTES / 512) << 15
    } else {
        asked
    }
}

/// [`ngg_lds_rsrc2`]'s default: 24 KiB, inside the 28 KiB a mesh workgroup may have on RADV
/// (maxMeshSharedMemorySize) with room for the translation's own workgroup variables.
pub const NGG_LDS_DEFAULT_BYTES: u32 = 24 << 10;

/// The mesh stage for an NGG primitive shader translated as a compute stage of [`NGG_THREADS`]
/// threads with `Spec::ngg_mesh`. Workgroup (x, y) is subgroup x of instance y; the draw pushes
/// its first vertex, point count, first instance and points per subgroup (GE_CNTL.PRIM_GRP_SIZE,
/// [`NGG_PUSH_OFFSET`]).
///
/// The program's own code runs unchanged as a function: before it, the new entry fills its
/// inputs (`ngg_in`), clears the primitive export to a null primitive and GS_ALLOC_REQ's word;
/// after it (all threads, past a barrier) the subgroup's counts from GS_ALLOC_REQ declare the
/// mesh output and thread t writes vertex t (its position and parameter exports, kept in private
/// variables) and primitive t (its primitive export: indices in [8:0], [18:10], [28:20], bit 31
/// null), as the console's exports do.
///
/// `tris`: a workgroup of [`NGG_TRI_THREADS`], whose vertices and primitives are assembled from
/// the draw's triangles ([`NGG_TRI_RECORD`]) as the console's geometry engine does, but for the
/// vertices primitives share, which are computed for each.
pub fn ngg_to_mesh(words: &[u32], tris: bool) -> Result<Vec<u32>, String> {
    let mut m = dr::load_words(words).map_err(|e| format!("ngg mesh: parse: {e}"))?;
    if m.entry_points.len() != 1 {
        return Err(format!("ngg mesh: {} entry points", m.entry_points.len()));
    }
    let ep = m.entry_points.remove(0);
    if ep.operands.first() != Some(&Operand::ExecutionModel(ExecutionModel::GLCompute)) {
        return Err("ngg mesh: not a compute translation".into());
    }
    let body_fn = ep.operands[1].unwrap_id_ref();
    let keep_modes: Vec<dr::Instruction> = m
        .execution_modes
        .drain(..)
        .filter(|i| i.operands[0].unwrap_id_ref() == body_fn && !matches!(i.operands[1], Operand::ExecutionMode(ExecutionMode::LocalSize | ExecutionMode::LocalSizeId)))
        .collect();
    let named = |m: &dr::Module, n: &str| m.debug_names.iter().find(|i| i.class.opcode == Op::Name && i.operands[1] == Operand::LiteralString(n.into())).map(|i| i.operands[0].unwrap_id_ref());
    let (Some(ngg_in), Some(ngg_prim), Some(ngg_alloc)) = (named(&m, NGG_IN_NAME), named(&m, NGG_PRIM_NAME), named(&m, NGG_ALLOC_NAME)) else {
        return Err("ngg mesh: the translation has no NGG inputs".into());
    };
    let deco = |m: &dr::Module, id: u32, d: Decoration| -> Option<Vec<Operand>> {
        m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0].unwrap_id_ref() == id && a.operands[1] == Operand::Decoration(d)).map(|a| a.operands[2..].to_vec())
    };
    // The outputs (position, parameters) and the built-in inputs already declared.
    let mut vars: Vec<Var> = Vec::new();
    let mut local_index = None;
    let mut group_id = None;
    // (A translation's own push constants: only the block laid out for a mesh stage, its draw
    // words first and the pushed bases after, `translate::push_block`; it becomes the draw's.)
    let mut own_push = None;
    for v in m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable) {
        let id = v.result_id.unwrap();
        let sc = v.operands[0].unwrap_storage_class();
        if sc == StorageClass::PushConstant {
            let ptr = v.result_type.unwrap();
            let st = m.types_global_values.iter().find(|i| i.result_id == Some(ptr)).map(|p| p.operands[1].unwrap_id_ref());
            let first = st.and_then(|st| {
                m.annotations.iter().find(|a| {
                    a.class.opcode == Op::MemberDecorate && a.operands[0].unwrap_id_ref() == st && a.operands[1] == Operand::LiteralBit32(0) && a.operands[2] == Operand::Decoration(Decoration::Offset)
                })
            });
            if own_push.is_some() || first.map(|a| a.operands[3].clone()) != Some(Operand::LiteralBit32(NGG_PUSH_OFFSET)) {
                return Err("ngg mesh: the translation has push constants".into());
            }
            own_push = Some(id);
            continue;
        }
        let builtin = deco(&m, id, Decoration::BuiltIn).map(|b| b[0].clone());
        if sc == StorageClass::Input {
            match builtin {
                Some(Operand::BuiltIn(BuiltIn::LocalInvocationIndex)) => local_index = Some(id),
                Some(Operand::BuiltIn(BuiltIn::WorkgroupId)) => group_id = Some(id),
                _ => {}
            }
            continue;
        }
        if sc != StorageClass::Output {
            continue;
        }
        let ptr = v.result_type.unwrap();
        let pointee = m.types_global_values.iter().find(|i| i.result_id == Some(ptr)).map(|p| p.operands[1].unwrap_id_ref()).ok_or("ngg mesh: variable without pointer type")?;
        let kind = match builtin {
            Some(Operand::BuiltIn(BuiltIn::Position)) => Kind::Position,
            Some(Operand::BuiltIn(d @ (BuiltIn::ClipDistance | BuiltIn::CullDistance))) => Kind::Distances(d),
            Some(Operand::BuiltIn(BuiltIn::Layer)) => Kind::Layer,
            Some(o) => return Err(format!("ngg mesh: output built-in {o:?} not supported")),
            None => match deco(&m, id, Decoration::Location) {
                Some(l) => Kind::Location(l[0].unwrap_literal_bit32()),
                None => return Err(format!("ngg mesh: output %{id} has neither a built-in nor a location")),
            },
        };
        let flat = deco(&m, id, Decoration::Flat).is_some();
        let noperspective = deco(&m, id, Decoration::NoPerspective).is_some();
        vars.push(Var { id, pointee, kind, flat, noperspective });
    }
    for i in m.types_global_values.iter_mut() {
        if matches!(i.class.opcode, Op::TypePointer | Op::Variable) && i.operands[0] == Operand::StorageClass(StorageClass::Output) {
            i.operands[0] = Operand::StorageClass(StorageClass::Private);
        }
    }
    let ids: Vec<u32> = vars.iter().map(|v| v.id).collect();
    m.annotations.retain(|a| {
        let target = a.operands.first().map(|o| o.unwrap_id_ref());
        !(a.class.opcode == Op::Decorate && target.is_some_and(|t| ids.contains(&t)) && matches!(a.operands[1], Operand::Decoration(Decoration::BuiltIn | Decoration::Location | Decoration::Invariant | Decoration::Flat | Decoration::NoPerspective | Decoration::Component)))
    });
    for n in m.debug_names.iter_mut() {
        if n.class.opcode == Op::Name && n.operands[0] == Operand::IdRef(body_fn) {
            n.operands[1] = Operand::LiteralString("ngg_main".into());
        }
    }
    if let Some(h) = m.header.as_mut() {
        let (maj, min) = h.version();
        if (maj, min) < (1, 4) {
            h.set_version(1, 4);
        }
    }

    let mut b = Builder::new_from_module(m);
    b.capability(Capability::MeshShadingEXT);
    b.extension("SPV_EXT_mesh_shader");
    let n = if tris { NGG_TRI_THREADS } else { NGG_THREADS };
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let uv3 = b.type_vector(u32t, 3);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (k0, k1, k2) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 2));
    let kn = c(&mut b, n);
    let fresh_array = |b: &mut Builder, elem: u32, len: u32| {
        let id = b.id();
        b.type_array_id(Some(id), elem, len)
    };
    let global = |b: &mut Builder, ty: u32, sc: StorageClass| -> u32 {
        let p = b.type_pointer(None, sc, ty);
        let id = b.id();
        b.module_mut().types_global_values.push(dr::Instruction::new(Op::Variable, Some(p), Some(id), vec![Operand::StorageClass(sc)]));
        id
    };
    let local_index = match local_index {
        Some(v) => v,
        None => {
            let v = global(&mut b, u32t, StorageClass::Input);
            b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationIndex)]);
            v
        }
    };
    let group_id = match group_id {
        Some(v) => v,
        None => {
            let v = global(&mut b, uv3, StorageClass::Input);
            b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
            v
        }
    };
    // The draw's push constants (the translation's block where it has one).
    let push_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), [u32t; 6]);
        b.decorate(s, Decoration::Block, []);
        for k in 0..6 {
            b.member_decorate(s, k, Decoration::Offset, [Operand::LiteralBit32(NGG_PUSH_OFFSET + 4 * k)]);
        }
        s
    };
    let push = match own_push {
        Some(v) => v,
        None => global(&mut b, push_block, StorageClass::PushConstant),
    };
    // (Or where the GPU wrote them, `NGG_WORDS_AT`.)
    if !b.module_ref().capabilities.iter().any(|i| i.operands[0] == Operand::Capability(Capability::PhysicalStorageBufferAddresses)) {
        b.capability(Capability::PhysicalStorageBufferAddresses);
        b.extension("SPV_KHR_physical_storage_buffer");
        if let Some(m) = b.module_mut().memory_model.as_mut() {
            m.operands[0] = Operand::AddressingModel(spirv::AddressingModel::PhysicalStorageBuffer64);
        }
    }
    let draw_words: [u32; 3] = std::array::from_fn(|_| global(&mut b, u32t, StorageClass::Private));
    // Mesh outputs.
    let distances: Vec<(u32, u32, BuiltIn)> = vars.iter().filter_map(|v| if let Kind::Distances(d) = v.kind { Some((v.id, v.pointee, d)) } else { None }).collect();
    let per_vertex_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), std::iter::once(v4).chain(distances.iter().map(|d| d.1)));
        b.decorate(s, Decoration::Block, []);
        b.member_decorate(s, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        b.member_decorate(s, 0, Decoration::Invariant, []);
        for (k, d) in distances.iter().enumerate() {
            b.member_decorate(s, k as u32 + 1, Decoration::BuiltIn, [Operand::BuiltIn(d.2)]);
        }
        s
    };
    let verts_ty = fresh_array(&mut b, per_vertex_block, kn);
    let mesh_verts = global(&mut b, verts_ty, StorageClass::Output);
    let tri_ty = fresh_array(&mut b, uv3, kn);
    let tri_idx = global(&mut b, tri_ty, StorageClass::Output);
    b.decorate(tri_idx, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PrimitiveTriangleIndicesEXT)]);
    // The layer is the primitive's here and the vertex's on the console: each thread leaves its
    // vertex's for the thread that writes the primitive (which takes its first vertex's).
    let layer = vars.iter().find(|v| v.kind == Kind::Layer).map(|v| {
        let ty = fresh_array(&mut b, u32t, kn);
        (v.id, global(&mut b, ty, StorageClass::Workgroup))
    });
    let per_prim_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), std::iter::once(boolt).chain(layer.map(|_| u32t)));
        b.decorate(s, Decoration::Block, []);
        b.member_decorate(s, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::CullPrimitiveEXT)]);
        b.member_decorate(s, 0, Decoration::PerPrimitiveEXT, []);
        if layer.is_some() {
            b.member_decorate(s, 1, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
            b.member_decorate(s, 1, Decoration::PerPrimitiveEXT, []);
        }
        s
    };
    let prims_ty = fresh_array(&mut b, per_prim_block, kn);
    let mesh_prims = global(&mut b, prims_ty, StorageClass::Output);
    let mut params: Vec<(u32, u32, u32)> = Vec::new();
    for v in &vars {
        let Kind::Location(l) = v.kind else { continue };
        let ty = fresh_array(&mut b, v.pointee, kn);
        let ov = global(&mut b, ty, StorageClass::Output);
        b.decorate(ov, Decoration::Location, [Operand::LiteralBit32(l)]);
        if v.flat {
            b.decorate(ov, Decoration::Flat, []);
        }
        if v.noperspective {
            b.decorate(ov, Decoration::NoPerspective, []);
        }
        params.push((ov, v.id, v.pointee));
    }
    let position = vars.iter().find(|v| v.kind == Kind::Position).map(|v| v.id);

    // ---- the entry function ----------------------------------------------------------------
    let er = |e: rspirv::dr::Error| format!("ngg mesh: {e}");
    let fn_ty = b.type_function(void, []);
    let main = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).map_err(er)?;
    b.begin_block(None).map_err(er)?;
    let li = b.load(u32t, None, local_index, None, []).map_err(er)?;
    let gid = b.load(uv3, None, group_id, None, []).map_err(er)?;
    let gx = b.composite_extract(u32t, None, gid, [0]).map_err(er)?;
    let gy = b.composite_extract(u32t, None, gid, [1]).map_err(er)?;
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let k3 = c(&mut b, 3);
    let (k4, k5) = (c(&mut b, 4), c(&mut b, 5));
    // The four draw words, then the index address (`NGG_INDEX_WORDS` before them in the block).
    let mut pcw = [0u32; 6];
    for (k, kk) in [k2, k3, k4, k5, k0, k1].into_iter().enumerate() {
        let p = b.access_chain(p_pc, None, push, [kk]).map_err(er)?;
        pcw[k] = b.load(u32t, None, p, None, []).map_err(er)?;
    }
    // (The fourth word: the group size in its low 16 bits; bit 31 leaves the program out, bit
    // 30 its outputs, bit 29 culls its primitives: diagnosis, `NGG_SKIP_BODY`, `NGG_NO_OUTPUTS`,
    // `NGG_CULL_ALL`.)
    let kffff = c(&mut b, 0xFFFF);
    let kg = b.bitwise_and(u32t, None, pcw[3], kffff).map_err(er)?;
    let k31s = c(&mut b, 31);
    let skip_body = b.shift_right_logical(u32t, None, pcw[3], k31s).map_err(er)?;
    let skip_body = b.i_not_equal(boolt, None, skip_body, k0).map_err(er)?;
    let k30s = c(&mut b, 30);
    let no_out = b.shift_right_logical(u32t, None, pcw[3], k30s).map_err(er)?;
    let no_out = b.bitwise_and(u32t, None, no_out, k1).map_err(er)?;
    let no_out = b.i_not_equal(boolt, None, no_out, k0).map_err(er)?;
    let k29s = c(&mut b, 29);
    let cull_all = b.shift_right_logical(u32t, None, pcw[3], k29s).map_err(er)?;
    let cull_all = b.bitwise_and(u32t, None, cull_all, k1).map_err(er)?;
    let cull_all = b.i_not_equal(boolt, None, cull_all, k0).map_err(er)?;
    let k28s = c(&mut b, 28);
    let shrink = b.shift_right_logical(u32t, None, pcw[3], k28s).map_err(er)?;
    let shrink = b.bitwise_and(u32t, None, shrink, k1).map_err(er)?;
    let shrink = b.i_not_equal(boolt, None, shrink, k0).map_err(er)?;
    let glsl = b.ext_inst_import("GLSL.std.450");
    let umin = |b: &mut Builder, x: u32, y: u32| b.ext_inst(u32t, None, glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(x), Operand::IdRef(y)]).map_err(er);
    if tris {
        let inputs = assemble_triangles(&mut b, umin, [pcw[4], pcw[5]], [li, gx, gy])?;
        let p_priv = b.type_pointer(None, StorageClass::Private, u32t);
        for (k, val) in inputs.into_iter().enumerate() {
            let kk = c(&mut b, k as u32);
            let p = b.access_chain(p_priv, None, ngg_in, [kk]).map_err(er)?;
            b.store(p, val, None, []).map_err(er)?;
        }
    } else {
    // First vertex, points, first instance: pushed, or where the GPU wrote them.
    for k in 0..3 {
        b.store(draw_words[k], pcw[k], None, []).map_err(er)?;
    }
    let k_at = c(&mut b, NGG_WORDS_AT);
    let written = b.bitwise_and(u32t, None, pcw[3], k_at).map_err(er)?;
    let written = b.i_not_equal(boolt, None, written, k0).map_err(er)?;
    {
        let (l_then, l_merge) = (b.id(), b.id());
        b.selection_merge(l_merge, spirv::SelectionControl::NONE).map_err(er)?;
        b.branch_conditional(written, l_then, l_merge, []).map_err(er)?;
        b.begin_block(Some(l_then)).map_err(er)?;
        let u64t = b.type_int(64, 0);
        let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
        let k32 = b.constant_bit64(u64t, 32);
        let lo = b.u_convert(u64t, None, pcw[0]).map_err(er)?;
        let hi = b.u_convert(u64t, None, pcw[1]).map_err(er)?;
        let hi = b.shift_left_logical(u64t, None, hi, k32).map_err(er)?;
        let at = b.bitwise_or(u64t, None, lo, hi).map_err(er)?;
        for (k, to) in [1usize, 0, 2].into_iter().enumerate() {
            let o = b.constant_bit64(u64t, 4 * k as u64);
            let a = b.i_add(u64t, None, at, o).map_err(er)?;
            let p = b.convert_u_to_ptr(p_dev, None, a).map_err(er)?;
            let v = b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]).map_err(er)?;
            b.store(draw_words[to], v, None, []).map_err(er)?;
        }
        b.branch(l_merge).map_err(er)?;
        b.begin_block(Some(l_merge)).map_err(er)?;
    }
    for k in 0..3 {
        pcw[k] = b.load(u32t, None, draw_words[k], None, []).map_err(er)?;
    }
    // (Vertices per input primitive: `NGG_VPP_SHIFT`.)
    let kvs = c(&mut b, NGG_VPP_SHIFT);
    let vpp = b.shift_right_logical(u32t, None, pcw[3], kvs).map_err(er)?;
    let vpp = b.bitwise_and(u32t, None, vpp, k3).map_err(er)?;
    let vpp = b.i_add(u32t, None, vpp, k1).map_err(er)?;
    let base = b.i_mul(u32t, None, gx, kg).map_err(er)?;
    // (A strip, `NGG_STRIP`: a primitive from each vertex but the last two.)
    let k_strip = c(&mut b, NGG_STRIP);
    let strip = b.bitwise_and(u32t, None, pcw[3], k_strip).map_err(er)?;
    let is_strip = b.i_not_equal(boolt, None, strip, k0).map_err(er)?;
    let vbase = b.i_mul(u32t, None, base, vpp).map_err(er)?;
    let vbase = b.select(u32t, None, is_strip, base, vbase).map_err(er)?;
    let k_indexed = c(&mut b, NGG_INDEXED);
    let indexed = b.bitwise_and(u32t, None, pcw[3], k_indexed).map_err(er)?;
    let is_indexed = b.i_not_equal(boolt, None, indexed, k0).map_err(er)?;
    let first = b.i_add(u32t, None, pcw[0], vbase).map_err(er)?;
    let prims = b.u_div(u32t, None, pcw[1], vpp).map_err(er)?;
    let in_strip = b.i_sub(u32t, None, pcw[1], k2).map_err(er)?;
    let short = b.u_less_than(boolt, None, pcw[1], k3).map_err(er)?;
    let in_strip = b.select(u32t, None, short, k0, in_strip).map_err(er)?;
    let prims = b.select(u32t, None, is_strip, in_strip, prims).map_err(er)?;
    let left = b.i_sub(u32t, None, prims, base).map_err(er)?;
    let points = umin(&mut b, left, kg)?;
    // (None past the draw's primitives: GPU-written counts give workgroups for its vertices.)
    let past = b.u_greater_than_equal(boolt, None, base, prims).map_err(er)?;
    let points = b.select(u32t, None, past, k0, points).map_err(er)?;
    let inst = b.i_add(u32t, None, pcw[2], gy).map_err(er)?;
    let p_priv = b.type_pointer(None, StorageClass::Private, u32t);
    // The thread's index: number vbase + li of the draw's, for the threads that have a vertex.
    // (`first` is then the draw's vertex offset alone.)
    let first = b.select(u32t, None, is_indexed, pcw[0], first).map_err(er)?;
    let p_priv_u = b.type_pointer(None, StorageClass::Private, u32t);
    let index_at = {
        let k7 = c(&mut b, 7);
        b.access_chain(p_priv_u, None, ngg_in, [k7]).map_err(er)?
    };
    b.store(index_at, k0, None, []).map_err(er)?;
    let verts = b.i_mul(u32t, None, points, vpp).map_err(er)?;
    let has_vertex = b.u_less_than(boolt, None, li, verts).map_err(er)?;
    let fetch = b.logical_and(boolt, None, is_indexed, has_vertex).map_err(er)?;
    {
        let (l_then, l_merge) = (b.id(), b.id());
        b.selection_merge(l_merge, spirv::SelectionControl::NONE).map_err(er)?;
        b.branch_conditional(fetch, l_then, l_merge, []).map_err(er)?;
        b.begin_block(Some(l_then)).map_err(er)?;
        let u64t = b.type_int(64, 0);
        let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
        let (k16, k32) = (c(&mut b, 16), b.constant_bit64(u64t, 32));
        let k_wide = c(&mut b, NGG_INDEX32);
        let wide = b.bitwise_and(u32t, None, pcw[3], k_wide).map_err(er)?;
        let wide = b.i_not_equal(boolt, None, wide, k0).map_err(er)?;
        let size = b.select(u32t, None, wide, k4, k2).map_err(er)?;
        let n = b.i_add(u32t, None, vbase, li).map_err(er)?;
        let off = b.i_mul(u32t, None, n, size).map_err(er)?;
        // (The dword that holds it: the address is a multiple of the index size.)
        let lo = b.u_convert(u64t, None, pcw[4]).map_err(er)?;
        let hi = b.u_convert(u64t, None, pcw[5]).map_err(er)?;
        let hi = b.shift_left_logical(u64t, None, hi, k32).map_err(er)?;
        let at = b.bitwise_or(u64t, None, lo, hi).map_err(er)?;
        let off = b.u_convert(u64t, None, off).map_err(er)?;
        let at = b.i_add(u64t, None, at, off).map_err(er)?;
        let not3 = b.constant_bit64(u64t, !3u64);
        let dword = b.bitwise_and(u64t, None, at, not3).map_err(er)?;
        let p = b.convert_u_to_ptr(p_dev, None, dword).map_err(er)?;
        let v = b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]).map_err(er)?;
        let low = b.u_convert(u32t, None, at).map_err(er)?;
        let half = b.bitwise_and(u32t, None, low, k2).map_err(er)?;
        let half = b.i_not_equal(boolt, None, half, k0).map_err(er)?;
        let by = b.select(u32t, None, half, k16, k0).map_err(er)?;
        let kffff = c(&mut b, 0xFFFF);
        let short = b.shift_right_logical(u32t, None, v, by).map_err(er)?;
        let short = b.bitwise_and(u32t, None, short, kffff).map_err(er)?;
        let v = b.select(u32t, None, wide, v, short).map_err(er)?;
        b.store(index_at, v, None, []).map_err(er)?;
        b.branch(l_merge).map_err(er)?;
        b.begin_block(Some(l_merge)).map_err(er)?;
    }
    for (k, val) in [first, points, inst, vpp, strip, base, indexed].into_iter().enumerate() {
        let kk = c(&mut b, k as u32);
        let p = b.access_chain(p_priv, None, ngg_in, [kk]).map_err(er)?;
        b.store(p, val, None, []).map_err(er)?;
    }
    }
    let null = c(&mut b, 1 << 31);
    b.store(ngg_prim, null, None, []).map_err(er)?;
    let first_thread = b.i_equal(boolt, None, li, k0).map_err(er)?;
    let when = |b: &mut Builder, cond: u32, f: &mut dyn FnMut(&mut Builder) -> Result<(), String>| -> Result<(), String> {
        let l_then = b.id();
        let l_merge = b.id();
        b.selection_merge(l_merge, spirv::SelectionControl::NONE).map_err(er)?;
        b.branch_conditional(cond, l_then, l_merge, []).map_err(er)?;
        b.begin_block(Some(l_then)).map_err(er)?;
        f(b)?;
        b.branch(l_merge).map_err(er)?;
        b.begin_block(Some(l_merge)).map_err(er)?;
        Ok(())
    };
    when(&mut b, first_thread, &mut |b| b.store(ngg_alloc, k0, None, []).map_err(er))?;
    let wg = c(&mut b, spirv::Scope::Workgroup as u32);
    let sem = c(&mut b, (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
    b.control_barrier(wg, wg, sem).map_err(er)?;
    let run_body = b.logical_not(boolt, None, skip_body).map_err(er)?;
    when(&mut b, run_body, &mut |b| b.function_call(void, None, body_fn, []).map(|_| ()).map_err(er))?;
    b.control_barrier(wg, wg, sem).map_err(er)?;
    let m0 = b.load(u32t, None, ngg_alloc, None, []).map_err(er)?;
    let m0 = b.select(u32t, None, no_out, k0, m0).map_err(er)?;
    let kfff = c(&mut b, 0xFFF);
    let k12 = c(&mut b, 12);
    let nv = b.bitwise_and(u32t, None, m0, kfff).map_err(er)?;
    let nv = umin(&mut b, nv, kn)?;
    let np = b.shift_right_logical(u32t, None, m0, k12).map_err(er)?;
    let np = b.bitwise_and(u32t, None, np, kfff).map_err(er)?;
    let np = umin(&mut b, np, kn)?;
    // (No primitives without vertices: their indices would have no vertex to name.)
    let none = b.i_equal(boolt, None, nv, k0).map_err(er)?;
    let np = b.select(u32t, None, none, k0, np).map_err(er)?;
    b.set_mesh_outputs_ext(nv, np).map_err(er)?;
    // Vertex li.
    let has_v = b.u_less_than(boolt, None, li, nv).map_err(er)?;
    let p_out_v4 = b.type_pointer(None, StorageClass::Output, v4);
    let f0 = b.constant_bit32(f32t, 0);
    let f1 = b.constant_bit32(f32t, 1.0f32.to_bits());
    let zero_pos = b.constant_composite(v4, [f0, f0, f0, f1]);
    when(&mut b, has_v, &mut |b| {
        let val = match position {
            Some(pv) => b.load(v4, None, pv, None, []).map_err(er)?,
            None => zero_pos,
        };
        let small = b.constant_bit32(f32t, (1.0f32 / 64.0).to_bits());
        let one = b.constant_bit32(f32t, 1.0f32.to_bits());
        let sxy = b.select(f32t, None, shrink, small, one).map_err(er)?;
        let scale = b.composite_construct(v4, None, [sxy, sxy, one, one]).map_err(er)?;
        let val = b.f_mul(v4, None, val, scale).map_err(er)?;
        let p = b.access_chain(p_out_v4, None, mesh_verts, [li, k0]).map_err(er)?;
        b.store(p, val, None, []).map_err(er)?;
        for (k, &(src, ty, _)) in distances.iter().enumerate() {
            copy_distances(b, src, StorageClass::Private, ty, mesh_verts, li, k as u32 + 1).map_err(|e| format!("ngg {e}"))?;
        }
        if let Some((src, shared)) = layer {
            let val = b.load(u32t, None, src, None, []).map_err(er)?;
            let p_wg = b.type_pointer(None, StorageClass::Workgroup, u32t);
            let p = b.access_chain(p_wg, None, shared, [li]).map_err(er)?;
            b.store(p, val, None, []).map_err(er)?;
        }
        for &(ov, src, elem) in &params {
            let val = b.load(elem, None, src, None, []).map_err(er)?;
            let p_out = b.type_pointer(None, StorageClass::Output, elem);
            let p = b.access_chain(p_out, None, ov, [li]).map_err(er)?;
            b.store(p, val, None, []).map_err(er)?;
        }
        Ok(())
    })?;
    if layer.is_some() {
        b.control_barrier(wg, wg, sem).map_err(er)?;
    }
    // Primitive li.
    let has_p = b.u_less_than(boolt, None, li, np).map_err(er)?;
    when(&mut b, has_p, &mut |b| {
        let pr = b.load(u32t, None, ngg_prim, None, []).map_err(er)?;
        let k1ff = c(b, 0x1FF);
        let last = b.i_sub(u32t, None, nv, k1).map_err(er)?;
        let mut idx = [0u32; 3];
        for (k, sh) in [0u32, 10, 20].into_iter().enumerate() {
            let ks = c(b, sh);
            let x = b.shift_right_logical(u32t, None, pr, ks).map_err(er)?;
            let x = b.bitwise_and(u32t, None, x, k1ff).map_err(er)?;
            idx[k] = umin(b, x, last)?;
        }
        let tri = b.composite_construct(uv3, None, idx).map_err(er)?;
        let p_out_uv3 = b.type_pointer(None, StorageClass::Output, uv3);
        let p = b.access_chain(p_out_uv3, None, tri_idx, [li]).map_err(er)?;
        b.store(p, tri, None, []).map_err(er)?;
        let k31 = c(b, 31);
        let nb = b.shift_right_logical(u32t, None, pr, k31).map_err(er)?;
        let is_null = b.i_not_equal(boolt, None, nb, k0).map_err(er)?;
        let no_v = b.i_equal(boolt, None, nv, k0).map_err(er)?;
        let cull = b.logical_or(boolt, None, is_null, no_v).map_err(er)?;
        let cull = b.logical_or(boolt, None, cull, cull_all).map_err(er)?;
        // A triangle naming a vertex twice has no area: no rasterizer draws it. (The console's
        // programs emit such placeholders, the vertex left unwritten: a cluster without
        // triangles exports primitive 0, 0, 0 with a position never computed. Its w of 0 has
        // the host's clipper send the triangle across the whole target.)
        let e01 = b.i_equal(boolt, None, idx[0], idx[1]).map_err(er)?;
        let e12 = b.i_equal(boolt, None, idx[1], idx[2]).map_err(er)?;
        let e02 = b.i_equal(boolt, None, idx[0], idx[2]).map_err(er)?;
        let degenerate = b.logical_or(boolt, None, e01, e12).map_err(er)?;
        let degenerate = b.logical_or(boolt, None, degenerate, e02).map_err(er)?;
        let cull = b.logical_or(boolt, None, cull, degenerate).map_err(er)?;
        let p_out_b = b.type_pointer(None, StorageClass::Output, boolt);
        let p = b.access_chain(p_out_b, None, mesh_prims, [li, k0]).map_err(er)?;
        b.store(p, cull, None, []).map_err(er)?;
        if let Some((_, shared)) = layer {
            let p_wg = b.type_pointer(None, StorageClass::Workgroup, u32t);
            let p = b.access_chain(p_wg, None, shared, [idx[0]]).map_err(er)?;
            let val = b.load(u32t, None, p, None, []).map_err(er)?;
            let p_out_u = b.type_pointer(None, StorageClass::Output, u32t);
            let p = b.access_chain(p_out_u, None, mesh_prims, [li, k1]).map_err(er)?;
            b.store(p, val, None, []).map_err(er)?;
        }
        Ok(())
    })?;
    b.ret().map_err(er)?;
    b.end_function().map_err(er)?;

    let mut all: Vec<u32> = b.module_ref().types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] != Operand::StorageClass(StorageClass::Function)).filter_map(|i| i.result_id).collect();
    all.sort_unstable();
    all.dedup();
    b.entry_point(ExecutionModel::MeshEXT, main, "main", all);
    for mut mode in keep_modes {
        mode.operands[0] = Operand::IdRef(main);
        b.module_mut().execution_modes.push(mode);
    }
    b.execution_mode(main, ExecutionMode::LocalSize, [n, 1, 1]);
    b.execution_mode(main, ExecutionMode::OutputVertices, [n]);
    b.execution_mode(main, ExecutionMode::OutputPrimitivesEXT, [n]);
    b.execution_mode(main, ExecutionMode::OutputTrianglesEXT, []);
    Ok(b.module().assemble())
}

/// What a thread of a subgroup of triangles starts with (the words of [`NGG_TRI_IN`]), from the
/// draw's record at `at` (address low, high) for thread `li` of workgroup (`gx`, `gy`).
fn assemble_triangles(b: &mut Builder, umin: impl Fn(&mut Builder, u32, u32) -> Result<u32, String>, at: [u32; 2], [li, gx, gy]: [u32; 3]) -> Result<[u32; NGG_TRI_IN as usize], String> {
    let er = |e: rspirv::dr::Error| format!("ngg mesh: {e}");
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    if !b.module_ref().capabilities.iter().any(|i| i.operands[0] == Operand::Capability(Capability::Int64)) {
        b.capability(Capability::Int64);
    }
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let k: Vec<u32> = (0..32).map(|v| b.constant_bit32(u32t, v)).collect();
    let join = |b: &mut Builder, lo: u32, hi: u32| -> Result<u32, rspirv::dr::Error> {
        let k32 = b.constant_bit64(u64t, 32);
        let (lo, hi) = (b.u_convert(u64t, None, lo)?, b.u_convert(u64t, None, hi)?);
        let hi = b.shift_left_logical(u64t, None, hi, k32)?;
        b.bitwise_or(u64t, None, lo, hi)
    };
    let load = |b: &mut Builder, a: u32| -> Result<u32, rspirv::dr::Error> {
        let p = b.convert_u_to_ptr(p_dev, None, a)?;
        b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)])
    };
    let rec = join(b, at[0], at[1]).map_err(er)?;
    let mut r = [0u32; NGG_TRI_RECORD];
    for (i, d) in r.iter_mut().enumerate() {
        let o = b.constant_bit64(u64t, 4 * i as u64);
        let a = b.i_add(u64t, None, rec, o).map_err(er)?;
        *d = load(b, a).map_err(er)?;
    }
    let [ix_lo, ix_hi, flags, sizes, count, first, offset, first_instance] = r;
    let bits = |b: &mut Builder, x: u32, sh: u32, mask: u32| -> Result<u32, rspirv::dr::Error> {
        let (ks, km) = (b.constant_bit32(u32t, sh), b.constant_bit32(u32t, mask));
        let x = b.shift_right_logical(u32t, None, x, ks)?;
        b.bitwise_and(u32t, None, x, km)
    };
    let size = bits(b, flags, 0, 3).map_err(er)?;
    let topo = bits(b, flags, 2, 3).map_err(er)?;
    let whole = bits(b, flags, 4, 1).map_err(er)?;
    let whole = b.i_not_equal(boolt, None, whole, k[0]).map_err(er)?;
    let group = bits(b, sizes, 0, 0xFFFF).map_err(er)?;
    let unit = bits(b, sizes, 16, 0xFFFF).map_err(er)?;
    let list = b.i_equal(boolt, None, topo, k[0]).map_err(er)?;
    let strip = b.i_equal(boolt, None, topo, k[1]).map_err(er)?;
    // The subgroup's primitives.
    let of_list = b.u_div(u32t, None, count, k[3]).map_err(er)?;
    let two = umin(b, count, k[2])?;
    let of_strip = b.i_sub(u32t, None, count, two).map_err(er)?;
    let all = b.select(u32t, None, list, of_list, of_strip).map_err(er)?;
    let base = b.i_mul(u32t, None, gx, group).map_err(er)?;
    let start = umin(b, base, all)?;
    let left = b.i_sub(u32t, None, all, start).map_err(er)?;
    let prims = umin(b, left, group)?;
    let verts = b.i_mul(u32t, None, prims, k[3]).map_err(er)?;
    // The thread's vertex: corner `corner` of triangle `tri`, by the topology (module
    // documentation: a strip's odd triangles have their first two exchanged).
    let t = b.u_div(u32t, None, li, k[3]).map_err(er)?;
    let corner = b.u_mod(u32t, None, li, k[3]).map_err(er)?;
    let tri = b.i_add(u32t, None, base, t).map_err(er)?;
    let in_list = b.i_mul(u32t, None, tri, k[3]).map_err(er)?;
    let in_list = b.i_add(u32t, None, in_list, corner).map_err(er)?;
    let odd = b.bitwise_and(u32t, None, tri, k[1]).map_err(er)?;
    let low = b.u_less_than(boolt, None, corner, k[2]).map_err(er)?;
    let odd = b.select(u32t, None, low, odd, k[0]).map_err(er)?;
    let turned = b.bitwise_xor(u32t, None, corner, odd).map_err(er)?;
    let in_strip = b.i_add(u32t, None, tri, turned).map_err(er)?;
    let in_fan = b.i_add(u32t, None, tri, corner).map_err(er)?;
    let in_fan = b.i_add(u32t, None, in_fan, k[1]).map_err(er)?;
    let in_fan = b.select(u32t, None, low, in_fan, k[0]).map_err(er)?;
    let pos = b.select(u32t, None, strip, in_strip, in_fan).map_err(er)?;
    let pos = b.select(u32t, None, list, in_list, pos).map_err(er)?;
    let pos = b.i_add(u32t, None, pos, first).map_err(er)?;
    // Its index, read where the thread has a vertex and the draw indices.
    let has = b.u_less_than(boolt, None, li, verts).map_err(er)?;
    let indexed = b.i_not_equal(boolt, None, size, k[0]).map_err(er)?;
    let fetch = b.logical_and(boolt, None, has, indexed).map_err(er)?;
    let (l_from, l_then, l_merge) = (b.id(), b.id(), b.id());
    b.branch(l_from).map_err(er)?;
    b.begin_block(Some(l_from)).map_err(er)?;
    b.selection_merge(l_merge, spirv::SelectionControl::NONE).map_err(er)?;
    b.branch_conditional(fetch, l_then, l_merge, []).map_err(er)?;
    b.begin_block(Some(l_then)).map_err(er)?;
    // (The word holding it: 16-bit indices two a word, their buffer at an even address.)
    let ix = join(b, ix_lo, ix_hi).map_err(er)?;
    let p64 = b.u_convert(u64t, None, pos).map_err(er)?;
    let shift = b.u_convert(u64t, None, size).map_err(er)?;
    let byte = b.shift_left_logical(u64t, None, p64, shift).map_err(er)?;
    let a = b.i_add(u64t, None, ix, byte).map_err(er)?;
    let k3l = b.constant_bit64(u64t, 3);
    let down = b.constant_bit64(u64t, !3u64);
    let aligned = b.bitwise_and(u64t, None, a, down).map_err(er)?;
    let word = load(b, aligned).map_err(er)?;
    let rest = b.bitwise_and(u64t, None, a, k3l).map_err(er)?;
    let rest = b.u_convert(u32t, None, rest).map_err(er)?;
    let rest = b.shift_left_logical(u32t, None, rest, k[3]).map_err(er)?;
    let half = b.shift_right_logical(u32t, None, word, rest).map_err(er)?;
    let kffff = b.constant_bit32(u32t, 0xFFFF);
    let half = b.bitwise_and(u32t, None, half, kffff).map_err(er)?;
    let short = b.i_equal(boolt, None, size, k[1]).map_err(er)?;
    let read = b.select(u32t, None, short, half, word).map_err(er)?;
    b.branch(l_merge).map_err(er)?;
    b.begin_block(Some(l_merge)).map_err(er)?;
    let vertex = b.phi(u32t, None, [(pos, l_from), (read, l_then)]).map_err(er)?;
    let vertex = b.i_add(u32t, None, vertex, offset).map_err(er)?;
    let instance = b.i_add(u32t, None, first_instance, gy).map_err(er)?;
    // The thread's primitive: the offsets of vertices 3t, 3t + 1, 3t + 2, or the primitive itself.
    let v0 = b.i_mul(u32t, None, li, k[3]).map_err(er)?;
    let v1 = b.i_add(u32t, None, v0, k[1]).map_err(er)?;
    let v2 = b.i_add(u32t, None, v0, k[2]).map_err(er)?;
    let v1s = b.shift_left_logical(u32t, None, v1, k[10]).map_err(er)?;
    let v2s = b.shift_left_logical(u32t, None, v2, k[20]).map_err(er)?;
    let export = b.bitwise_or(u32t, None, v0, v1s).map_err(er)?;
    let export = b.bitwise_or(u32t, None, export, v2s).map_err(er)?;
    let o0 = b.i_mul(u32t, None, v0, unit).map_err(er)?;
    let o1 = b.i_mul(u32t, None, v1, unit).map_err(er)?;
    let o1 = b.shift_left_logical(u32t, None, o1, k[16]).map_err(er)?;
    let o01 = b.bitwise_or(u32t, None, o0, o1).map_err(er)?;
    let o2 = b.i_mul(u32t, None, v2, unit).map_err(er)?;
    let g0 = b.select(u32t, None, whole, export, o01).map_err(er)?;
    let g1 = b.select(u32t, None, whole, k[0], o2).map_err(er)?;
    let id = b.i_add(u32t, None, base, li).map_err(er)?;
    Ok([vertex, verts, instance, prims, g0, g1, id, first_instance])
}

/// Mesh stage `words` of [`ngg_to_mesh`] with the outputs its pixel stage reads (locations
/// `ps_in_mask`): zeros at those the program doesn't export, none it doesn't read (their
/// locations may be the per-vertex values', and Metal bounds a mesh's bytes), and with `io` (a pixel stage
/// translated for `gs::bary_gs`, its per-vertex locations per primitive, `bary_mesh`) each
/// per-vertex location's three values, which the primitive's thread reads from the vertices'
/// threads through workgroup memory. The barycentrics are the pixel stage's own
/// ([`own_barycentrics`]).
///
/// `most`: the vertices and primitives a subgroup of the program makes at most, as its registers
/// have them, declared instead of the workgroup's threads (Metal: 32 KiB a mesh as declared).
pub fn ngg_link(words: &[u32], io: Option<&BaryIo>, ps_in_mask: u32, most: Option<[u32; 2]>) -> Result<Vec<u32>, String> {
    let er = |e: rspirv::dr::Error| format!("ngg link: {e}");
    let mut m = dr::load_words(words).map_err(|e| format!("ngg link: parse: {e}"))?;
    let main = m.entry_points.first().ok_or("ngg link: no entry point")?.operands[1].unwrap_id_ref();
    let n = m.execution_modes.iter().find(|i| i.operands[1] == Operand::ExecutionMode(ExecutionMode::OutputVertices)).map(|i| i.operands[2].unwrap_literal_bit32()).ok_or("ngg link: not a mesh stage")?;
    let most = most.map(|x| x.map(|x| x.clamp(1, n))).filter(|&x| x != [n; 2]);
    if let Some(most) = most {
        for i in m.execution_modes.iter_mut() {
            match i.operands[1] {
                Operand::ExecutionMode(ExecutionMode::OutputVertices) => i.operands[2] = Operand::LiteralBit32(most[0]),
                Operand::ExecutionMode(ExecutionMode::OutputPrimitivesEXT) => i.operands[2] = Operand::LiteralBit32(most[1]),
                _ => {}
            }
        }
    }
    let m = m;
    let var = |id: u32| m.types_global_values.iter().find(|i| i.class.opcode == Op::Variable && i.result_id == Some(id));
    let decorated = |d: Decoration, val: Option<Operand>| -> Option<u32> {
        m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[1] == Operand::Decoration(d) && val.as_ref().is_none_or(|v| a.operands.get(2) == Some(v))).map(|a| a.operands[0].unwrap_id_ref())
    };
    let output_at = |l: u32| -> Option<u32> {
        m.annotations
            .iter()
            .filter(|a| a.class.opcode == Op::Decorate && a.operands[1] == Operand::Decoration(Decoration::Location) && a.operands[2] == Operand::LiteralBit32(l))
            .map(|a| a.operands[0].unwrap_id_ref())
            .find(|&id| var(id).is_some_and(|v| v.operands[0] == Operand::StorageClass(StorageClass::Output)))
    };
    let elem_of = |id: u32| -> Option<u32> {
        let find = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id));
        let arr = find(var(id)?.result_type?)?.operands[1].unwrap_id_ref();
        Some(find(arr)?.operands[0].unwrap_id_ref())
    };
    let per_vertex: Vec<(u32, [u32; 2])> = io.map_or_else(Vec::new, |io| io.per_vertex.clone());
    let bases = per_vertex.iter().fold(0u32, |a, (l, _)| a | 1 << l);
    let wanted = ps_in_mask & !io.map_or(0, |io| io.added()) & !bases;
    let missing: Vec<u32> = (0..32).filter(|&l| wanted & 1 << l != 0 && output_at(l).is_none()).collect();
    let unread: Vec<(u32, u32)> = (0..32).filter(|&l| (wanted | bases) & 1 << l == 0).filter_map(|l| output_at(l).and_then(|v| Some((v, elem_of(v)?)))).collect();
    if missing.is_empty() && unread.is_empty() && io.is_none() && most.is_none() {
        return Ok(words.to_vec());
    }
    // (location's variable and its element type; None: the program doesn't export it.)
    let shared: Vec<Option<(u32, u32)>> = per_vertex.iter().map(|&(l, _)| output_at(l).and_then(|v| Some((v, elem_of(v)?)))).collect();
    let local_index = decorated(Decoration::BuiltIn, Some(Operand::BuiltIn(BuiltIn::LocalInvocationIndex))).ok_or("ngg link: no thread index")?;
    let prim = m.debug_names.iter().find(|i| i.class.opcode == Op::Name && i.operands[1] == Operand::LiteralString(NGG_PRIM_NAME.into())).map(|i| i.operands[0].unwrap_id_ref()).ok_or("ngg link: no primitive export")?;
    let mut counts = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).find(|i| i.class.opcode == Op::SetMeshOutputsEXT).map(|i| [i.operands[0].unwrap_id_ref(), i.operands[1].unwrap_id_ref()]).ok_or("ngg link: no output counts")?;
    // Workgroup memory left for the vertices' values (32 KiB in all, the LDS and the like taken).
    let konst = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id) && i.class.opcode == Op::Constant).map(|i| i.operands[0].unwrap_literal_bit32());
    let used: u32 = m
        .types_global_values
        .iter()
        .filter(|i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(StorageClass::Workgroup))
        .map(|v| {
            let t = m.types_global_values.iter().find(|i| i.result_id == v.result_type).map(|p| p.operands[1].unwrap_id_ref());
            let arr = m.types_global_values.iter().find(|i| i.result_id == t && i.class.opcode == Op::TypeArray);
            arr.and_then(|a| konst(a.operands[1].unwrap_id_ref())).unwrap_or(4) * 4
        })
        .sum();
    let held = shared.iter().flatten().count() as u32;
    // (One element more takes the writes of vertices past those there is room for.)
    let n_v = most.map_or(n, |x| x[0]);
    let room = if held == 0 { n_v } else { (32768u32.saturating_sub(used + 64) / (16 * held)).saturating_sub(1).min(n_v) };
    if room < n_v.min(64) {
        return Err(format!("ngg link: workgroup memory for {room} of {n} vertices ({held} per-vertex locations, {used} bytes in use)"));
    }

    let mut b = Builder::new_from_module(m);
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let kn = b.constant_bit32(u32t, n);
    let kroom = b.constant_bit32(u32t, room);
    let klen = b.constant_bit32(u32t, room + 1);
    let glsl = b.ext_inst_import("GLSL.std.450");
    let mut iface: Vec<u32> = Vec::new();
    if let Some(most) = most {
        // (The counts kept within them.)
        let clamped = counts.map(|_| b.id());
        let limits = most.map(|x| b.constant_bit32(u32t, x));
        let min = |k: usize| dr::Instruction::new(Op::ExtInst, Some(u32t), Some(clamped[k]), vec![Operand::IdRef(glsl), Operand::LiteralExtInstInteger(rspirv::spirv::GlslStd450Op::UMin as u32), Operand::IdRef(counts[k]), Operand::IdRef(limits[k])]);
        for bl in b.module_mut().functions.iter_mut().flat_map(|f| f.blocks.iter_mut()) {
            if let Some(at) = bl.instructions.iter().position(|i| i.class.opcode == Op::SetMeshOutputsEXT) {
                bl.instructions[at].operands = clamped.map(Operand::IdRef).to_vec();
                bl.instructions.splice(at..at, [min(0), min(1)]);
            }
        }
        counts = clamped;
    }
    // The per-vertex locations' outputs become workgroup memory, those not read one element of
    // the thread's own.
    let k_first = b.constant_bit32(u32t, 0);
    let k_one = b.constant_bit32(u32t, 1);
    let moved: Vec<(u32, u32, bool)> = shared.iter().flatten().map(|&(v, e)| (v, e, true)).chain(unread.iter().map(|&(v, e)| (v, e, false))).collect();
    for (v, elem, held) in moved {
        let class = if held { StorageClass::Workgroup } else { StorageClass::Private };
        let arr = b.id();
        b.type_array_id(Some(arr), elem, if held { klen } else { k_one });
        let p_arr = b.type_pointer(None, class, arr);
        let p_elem = b.type_pointer(None, class, elem);
        let m = b.module_mut();
        m.annotations.retain(|a| !(a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(v)));
        // (After its new types.)
        let at = m.types_global_values.iter().position(|i| i.result_id == Some(v)).unwrap();
        let mut d = m.types_global_values.remove(at);
        d.result_type = Some(p_arr);
        d.operands[0] = Operand::StorageClass(class);
        m.types_global_values.push(d);
        let mut clamps: Vec<(u32, u32)> = Vec::new();
        for f in b.module_ref().functions.iter() {
            for i in f.blocks.iter().flat_map(|b| b.instructions.iter()) {
                if i.class.opcode == Op::AccessChain && i.operands[0] == Operand::IdRef(v) {
                    clamps.push((i.result_id.unwrap(), i.operands[1].unwrap_id_ref()));
                }
            }
        }
        for (chain, index) in clamps {
            let id = b.id();
            let min = dr::Instruction::new(Op::ExtInst, Some(u32t), Some(id), vec![Operand::IdRef(glsl), Operand::LiteralExtInstInteger(rspirv::spirv::GlslStd450Op::UMin as u32), Operand::IdRef(index), Operand::IdRef(if held { kroom } else { k_first })]);
            for f in b.module_mut().functions.iter_mut() {
                for bl in f.blocks.iter_mut() {
                    if let Some(at) = bl.instructions.iter().position(|i| i.result_id == Some(chain)) {
                        bl.instructions[at].result_type = Some(p_elem);
                        bl.instructions[at].operands[1] = Operand::IdRef(id);
                        bl.instructions.insert(at, min.clone());
                    }
                }
            }
        }
    }
    let output = |b: &mut Builder, elem: u32, l: u32, primitive: bool| -> u32 {
        let arr = b.id();
        b.type_array_id(Some(arr), elem, kn);
        let p = b.type_pointer(None, StorageClass::Output, arr);
        let id = b.id();
        b.module_mut().types_global_values.push(dr::Instruction::new(Op::Variable, Some(p), Some(id), vec![Operand::StorageClass(StorageClass::Output)]));
        b.decorate(id, Decoration::Location, [Operand::LiteralBit32(l)]);
        if primitive {
            b.decorate(id, Decoration::PerPrimitiveEXT, []);
        }
        id
    };
    let zeros: Vec<u32> = missing.iter().map(|&l| output(&mut b, v4, l, false)).collect();
    iface.extend(&zeros);
    let mut corners: Vec<([u32; 3], Option<(u32, u32)>)> = Vec::new();
    for ((l, more), src) in per_vertex.iter().zip(&shared) {
        let elem = src.map_or(v4, |s| s.1);
        let outs = [*l, more[0], more[1]].map(|at| output(&mut b, elem, at, true));
        iface.extend(outs);
        corners.push((outs, *src));
    }
    // After the entry function's code (its last block returns).
    let f = b.module_ref().functions.iter().position(|f| f.def.as_ref().and_then(|d| d.result_id) == Some(main)).ok_or("ngg link: no entry function")?;
    let last = b.module_ref().functions[f].blocks.len() - 1;
    b.select_function(Some(f)).map_err(er)?;
    b.select_block(Some(last)).map_err(er)?;
    if b.module_mut().functions[f].blocks[last].instructions.pop().map(|i| i.class.opcode) != Some(Op::Return) {
        return Err("ngg link: the entry function doesn't end in a return".into());
    }
    let k: Vec<u32> = (0..3).map(|v| b.constant_bit32(u32t, v)).collect();
    let li = b.load(u32t, None, local_index, None, []).map_err(er)?;
    if held != 0 {
        let wg = b.constant_bit32(u32t, spirv::Scope::Workgroup as u32);
        let sem = b.constant_bit32(u32t, (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        b.control_barrier(wg, wg, sem).map_err(er)?;
    }
    let when = |b: &mut Builder, count: u32, f: &mut dyn FnMut(&mut Builder) -> Result<(), String>| -> Result<(), String> {
        let cond = b.u_less_than(boolt, None, li, count).map_err(er)?;
        let (l_then, l_merge) = (b.id(), b.id());
        b.selection_merge(l_merge, spirv::SelectionControl::NONE).map_err(er)?;
        b.branch_conditional(cond, l_then, l_merge, []).map_err(er)?;
        b.begin_block(Some(l_then)).map_err(er)?;
        f(b)?;
        b.branch(l_merge).map_err(er)?;
        b.begin_block(Some(l_merge)).map(|_| ()).map_err(er)
    };
    if !zeros.is_empty() {
        when(&mut b, counts[0], &mut |b| {
            let zero = b.constant_null(v4);
            let p_out = b.type_pointer(None, StorageClass::Output, v4);
            for &v in &zeros {
                let p = b.access_chain(p_out, None, v, [li]).map_err(er)?;
                b.store(p, zero, None, []).map_err(er)?;
            }
            Ok(())
        })?;
    }
    if !corners.is_empty() {
        when(&mut b, counts[1], &mut |b| {
            let pr = b.load(u32t, None, prim, None, []).map_err(er)?;
            let k1ff = b.constant_bit32(u32t, 0x1FF);
            let mut idx = [0u32; 3];
            for (d, sh) in idx.iter_mut().zip([0u32, 10, 20]) {
                let ks = b.constant_bit32(u32t, sh);
                let x = b.shift_right_logical(u32t, None, pr, ks).map_err(er)?;
                let x = b.bitwise_and(u32t, None, x, k1ff).map_err(er)?;
                *d = b.ext_inst(u32t, None, glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(x), Operand::IdRef(kroom)]).map_err(er)?;
            }
            for (outs, src) in &corners {
                let elem = src.map_or(v4, |s| s.1);
                let p_out = b.type_pointer(None, StorageClass::Output, elem);
                for (&o, &i) in outs.iter().zip(&idx) {
                    let val = match src {
                        Some((v, _)) => {
                            let p_wg = b.type_pointer(None, StorageClass::Workgroup, elem);
                            let p = b.access_chain(p_wg, None, *v, [i]).map_err(er)?;
                            b.load(elem, None, p, None, []).map_err(er)?
                        }
                        None => b.constant_null(elem),
                    };
                    let p = b.access_chain(p_out, None, o, [li]).map_err(er)?;
                    b.store(p, val, None, []).map_err(er)?;
                }
            }
            Ok(())
        })?;
    }
    let _ = k;
    b.ret().map_err(er)?;
    b.select_function(None).map_err(er)?;
    b.module_mut().entry_points[0].operands.extend(iface.into_iter().map(Operand::IdRef));
    Ok(b.module().assemble())
}

/// Pixel stage `words` translated for `gs::bary_gs` with the barycentrics of the fragment itself
/// (BaryCoordKHR) in place of the two inputs a geometry stage would write: with them primitives
/// can share vertices. (Metal takes one barycentric input a stage: a stage that reads both kinds
/// has the perspective-correct ones for both.)
pub fn own_barycentrics(words: &[u32], io: &BaryIo) -> Result<Vec<u32>, String> {
    let er = |e: rspirv::dr::Error| format!("barycentrics: {e}");
    let m = dr::load_words(words).map_err(|e| format!("barycentrics: parse: {e}"))?;
    let main = m.entry_points.first().ok_or("barycentrics: no entry point")?.operands[1].unwrap_id_ref();
    let at = |l: u32| {
        m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[1] == Operand::Decoration(Decoration::Location) && a.operands[2] == Operand::LiteralBit32(l)
            && m.types_global_values.iter().any(|v| v.class.opcode == Op::Variable && v.result_id == Some(a.operands[0].unwrap_id_ref()) && v.operands[0] == Operand::StorageClass(StorageClass::Input)))
        .map(|a| a.operands[0].unwrap_id_ref())
    };
    let vars: Vec<(u32, bool)> = [(io.bary[0], false), (io.bary[1], true)].into_iter().filter_map(|(l, linear)| Some((at(l)?, linear))).collect();
    // Whether anything takes the variable's value past the entry's load and shuffle.
    let code = || m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter());
    let users = |id: u32| code().filter(move |i| i.operands.contains(&Operand::IdRef(id)));
    let read = |v: u32| users(v).any(|l| l.result_id.is_none_or(|l| users(l).any(|s| s.class.opcode != Op::VectorShuffle || s.result_id.is_none_or(|s| users(s).next().is_some()))));
    let linear = vars.iter().any(|&(v, lin)| lin && read(v)) && !vars.iter().any(|&(v, lin)| !lin && read(v));
    let mut b = Builder::new_from_module(m);
    let f32t = b.type_float(32, None);
    let v3 = b.type_vector(f32t, 3);
    let v4 = b.type_vector(f32t, 4);
    b.capability(Capability::FragmentBarycentricKHR);
    b.extension("SPV_KHR_fragment_shader_barycentric");
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let input = b.variable(p_in, None, StorageClass::Input, None);
    b.decorate(input, Decoration::BuiltIn, [Operand::BuiltIn(if linear { BuiltIn::BaryCoordNoPerspKHR } else { BuiltIn::BaryCoordKHR })]);
    let p_priv = b.type_pointer(None, StorageClass::Private, v4);
    let zero = b.constant_bit32(f32t, 0);
    let m = b.module_mut();
    let every = m.header.as_ref().is_some_and(|h| h.version() >= (1, 4));
    for &(v, _) in &vars {
        m.annotations.retain(|a| !(a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(v)));
        let at = m.types_global_values.iter().position(|i| i.result_id == Some(v)).unwrap();
        let mut d = m.types_global_values.remove(at);
        d.result_type = Some(p_priv);
        d.operands[0] = Operand::StorageClass(StorageClass::Private);
        m.types_global_values.push(d);
        // (Before SPIR-V 1.4 an entry point lists inputs and outputs only.)
        if !every {
            let ep = &mut m.entry_points[0].operands;
            let keep: Vec<Operand> = ep.drain(3..).filter(|o| *o != Operand::IdRef(v)).collect();
            ep.extend(keep);
        }
    }
    m.entry_points[0].operands.push(Operand::IdRef(input));
    // Filled first thing in the entry function.
    let (l, x) = (b.id(), b.id());
    let mut first = vec![
        dr::Instruction::new(Op::Load, Some(v3), Some(l), vec![Operand::IdRef(input)]),
        dr::Instruction::new(Op::CompositeConstruct, Some(v4), Some(x), vec![Operand::IdRef(l), Operand::IdRef(zero)]),
    ];
    first.extend(vars.iter().map(|&(v, _)| dr::Instruction::new(Op::Store, None, None, vec![Operand::IdRef(v), Operand::IdRef(x)])));
    let f = b.module_mut().functions.iter_mut().find(|f| f.def.as_ref().and_then(|d| d.result_id) == Some(main)).ok_or("barycentrics: no entry function")?;
    let bl = &mut f.blocks[0].instructions;
    let at = bl.iter().position(|i| i.class.opcode != Op::Variable).unwrap_or(bl.len());
    bl.splice(at..at, first);
    let _ = er;
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    /// A glslang vertex stage (tools/metal-checks/mesh-vertex/vs.vert) converts to a mesh stage
    /// with the expected entry point and modes. (The GPU check is tools/metal-checks/mesh-vertex.)
    #[test]
    fn converts_a_vertex_stage() {
        use rspirv::spirv::{ExecutionMode, ExecutionModel, Op};
        let bytes = include_bytes!("../../tests/data/mesh_test_vs.spv");
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let io = super::BaryIo { per_vertex: vec![(1, [20, 21])], bary: [24, 25] };
        let spec = super::MeshSpec { io: &io, ps_in_mask: 0b11 | (1 << 20) | (1 << 21) | (1 << 24), batch: false, draw_binding: 30 };
        let out = super::vertex_to_mesh(&words, &spec).unwrap();
        let m = rspirv::dr::load_words(&out).unwrap();
        assert_eq!(m.header.as_ref().unwrap().version(), (1, 4));
        let ep = &m.entry_points[0];
        assert_eq!(ep.operands[0], rspirv::dr::Operand::ExecutionModel(ExecutionModel::MeshEXT));
        let modes: Vec<ExecutionMode> = m.execution_modes.iter().map(|i| i.operands[1].unwrap_execution_mode()).collect();
        for want in [ExecutionMode::LocalSize, ExecutionMode::OutputVertices, ExecutionMode::OutputPrimitivesEXT, ExecutionMode::OutputTrianglesEXT] {
            assert!(modes.contains(&want), "{want:?}");
        }
        // No Input/Output pointer is left from the vertex stage apart from the mesh interface.
        let calls = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == Op::FunctionCall).count();
        assert_eq!(calls, 1);
        // Converting a non-vertex stage is refused.
        assert!(super::vertex_to_mesh(&out, &spec).is_err());
    }

    /// `MESH_SPV_IN=<dir of vertex-stage .spv>` `MESH_SPV_OUT=<dir>`: converts each and writes the
    /// mesh stages (for spirv-val, spirv-cross and the Metal compiler).
    #[test]
    fn lds_for_a_program_whose_rsrc2_asks_none() {
        // ds_write_b32 v0, v1; s_endpgm
        let ds = crate::decode_program(&[0xD834_0000, 0x0000_0100, 0xBF81_0000]).unwrap();
        let none = crate::decode_program(&[0xBF81_0000]).unwrap();
        assert_eq!(super::ngg_lds_rsrc2(0x0003_0010, &ds), (super::NGG_LDS_DEFAULT_BYTES / 512) << 15);
        assert_eq!(super::ngg_lds_rsrc2(0x0003_0010, &none), 0);
        // (Asked for: as asked.)
        assert_eq!(super::ngg_lds_rsrc2(0x0003_0010 | 4 << 19, &ds), 4 << 15);
    }

    #[test]
    fn convert_dumped_vertex_stages() {
        let (Ok(inp), Ok(out)) = (std::env::var("MESH_SPV_IN"), std::env::var("MESH_SPV_OUT")) else { return };
        let io = super::BaryIo { per_vertex: vec![(1, [20, 21]), (2, [22, 23])], bary: [24, 25] };
        let spec = super::MeshSpec { io: &io, ps_in_mask: 0b111 | (0b11_1111 << 20), batch: false, draw_binding: 30 };
        let (mut ok, mut fail) = (0, 0);
        for e in std::fs::read_dir(&inp).unwrap() {
            let p = e.unwrap().path();
            let bytes = std::fs::read(&p).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            match super::vertex_to_mesh(&words, &spec) {
                Ok(w) => {
                    let o: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    std::fs::write(std::path::Path::new(&out).join(p.file_name().unwrap()), o).unwrap();
                    ok += 1;
                }
                Err(e) => {
                    eprintln!("{}: {e}", p.display());
                    fail += 1;
                }
            }
        }
        eprintln!("mesh conversions: {ok} ok, {fail} failed");
    }
}
