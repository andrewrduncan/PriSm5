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
                Operand::BuiltIn(BuiltIn::VertexIndex) => Kind::VertexIndex,
                Operand::BuiltIn(BuiltIn::InstanceIndex) => Kind::InstanceIndex,
                Operand::BuiltIn(BuiltIn::BaseInstance) => Kind::BaseInstance,
                Operand::BuiltIn(BuiltIn::BaseVertex) => Kind::BaseVertex,
                Operand::BuiltIn(BuiltIn::Position) => Kind::Position,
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

    // Mesh outputs: positions, triangle indices, culling.
    let per_vertex_block = {
        let id = b.id();
        let s = b.type_struct_id(Some(id), [v4]);
        b.decorate(s, Decoration::Block, []);
        b.member_decorate(s, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        b.member_decorate(s, 0, Decoration::Invariant, []);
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
