//! Graphics on Metal 4: pipelines (`build_graphics`), render passes, dynamic state and draws.
//!
//! **Pipelines.** Each SPIR-V stage goes through `shader::to_msl` (one argument buffer per stage,
//! push constants at index 1) and Metal's compiler; pipeline states are cached by everything they
//! are made from. The core sends a vertex stage, optionally a generated geometry stage, and a pixel
//! stage. Metal has no geometry stages, so the two kinds the core generates take other routes:
//! - The rect-list stage (`rdna::translate::gs::rect_list_gs`): the vertex function is wrapped in
//!   MSL (`rect_list_msl`) to draw six vertices per rect: corners 0-2 run the vertex stage as is,
//!   the fourth corner runs it for the rect's three vertices and takes v1 + v2 - v0 of every
//!   output, as the geometry stage did. Locations the pixel stage reads and the vertex stage does
//!   not write are written as zeros.
//! - The per-vertex stage (`gs::bary_gs`, for pixel stages that read each vertex's value): a mesh
//!   pipeline. The vertex stage is converted by `rdna::translate::mesh::vertex_to_mesh` with the
//!   locations the geometry stage was made for, read back from its SPIR-V (`bary_io`); the pixel
//!   stage must have been translated with `rdna::translate::BARY_MESH` (per-primitive inputs).
//!   A draw becomes a mesh dispatch of 32 triangles per threadgroup, with the draw's description
//!   and index buffer in the mesh stage's argument buffer (`vertex_to_mesh` documents both).
//! - An NGG primitive shader that makes its own primitives (`rdna::translate::mesh::ngg_to_mesh`,
//!   a mesh stage the core sends alone with its pixel stage): a mesh pipeline of the stage's own
//!   workgroup size, drawn by `draw_mesh_tasks` (`draw_mesh`), as Vulkan's VK_EXT_mesh_shader.
//! Tessellation stages are refused.
//!
//! **Render passes.** `begin_rendering` opens a render encoder (load actions clear, load or
//! don't care; a clear of part of an attachment, when the render area is not all of it, is drawn
//! as a quad). Work that needs another encoder inside a pass (indirect-draw pre-passes, timestamps,
//! labels, copies) ends the render encoder; the next draw opens a new one that loads what the last
//! stored. `clear_attachments` draws quads with an internal pipeline made for the pass's formats.
//!
//! **State.** Dynamic state is kept per command buffer and applied before a draw when it changed
//! (and on every new encoder). Depth-stencil states are cached by their settings. Viewports keep
//! Vulkan's orientation: a negative height (the core's y-up convention) is Metal's positive one.
//! Depth bounds are native on Apple10 GPUs (`setDepthTestMinBound`); below, they are not applied
//! (logged once): a shader cannot read the depth attachment to emulate the test. Depth clamp is the
//! pipeline's, applied with it (`setDepthClipMode`).
//!
//! **Draws.** Direct and indirect draws map onto Metal's. Triangle fans become indexed lists
//! (indices made on the CPU, or by a small kernel from the draw's index buffer). Indirect draws of
//! rect lists and fans have their arguments rewritten by a kernel (`indirect_shapes`). Draws with a count
//! in a buffer, and indirect draws of mesh pipelines, run a small kernel first that writes the
//! draws' arguments (zero past the count) or mesh threadgroup counts and descriptions.

pub(super) mod notes;
pub(super) mod quiet;

use super::*;
use crate::gpu::hal::{BlendState, LoadOp};
use objc2_metal::{
    MTLColorWriteMask, MTLCullMode, MTLDepthClipMode, MTLTriangleFillMode, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLIndexType, MTLMeshRenderPipelineDescriptor,
    MTLPrimitiveTopologyClass, MTLScissorRect, MTLStencilDescriptor,
};
use objc2::Message;
use rdna::translate::gs::BaryIo;
use rspirv::dr::Operand;
use rspirv::spirv::{Decoration, ExecutionMode, Op, StorageClass};

/// Threads per mesh threadgroup (three per triangle).
const MESH_THREADS: usize = rdna::translate::mesh::TRIS_PER_GROUP as usize * 3;

// ---- pipelines ---------------------------------------------------------------------------------

/// How a pipeline draws.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Route {
    /// A vertex stage.
    Vertex,
    /// A vertex stage drawing rect lists (six vertices per rect).
    Rect,
    /// A mesh stage made from the vertex stage; its draw description and index words at these
    /// bindings of its argument buffer.
    Mesh { draw_binding: u32 },
    /// An NGG primitive shader's mesh stage, `threads` a threadgroup (`draw_mesh`).
    Ngg { threads: u32 },
}

/// A graphics pipeline.
pub(super) struct Gfx {
    state: Mtl<dyn MTLRenderPipelineState>,
    route: Route,
    /// The vertex (or mesh) stage's argument buffer and push constants.
    vlayout: shader::Layout,
    vpush: bool,
    flayout: shader::Layout,
    fpush: bool,
    class: Topology,
    depth_clamp: bool,
    /// Triangle fill (`GfxBuild::fill`), applied with the pipeline (`setTriangleFillMode`).
    fill: u8,
    /// The stages whose shaders write memory (`shader::writes_memory`).
    wrote: MTLStages,
    /// The vertex (or mesh) stage reads images.
    vimages: bool,
    /// Its second state, without the emulator's page reports.
    quiet: Option<Box<quiet::Quiet>>,
    /// The pixel stage's own notes, drawn apart from it.
    notes: Option<Box<notes::Notes>>,
    /// The vertex stage writes memory, be it only the emulator's reports.
    tells: bool,
}
unsafe impl Send for Gfx {}
unsafe impl Sync for Gfx {}

/// A stage's MSL through the pipeline store (converted once, kept across runs).
fn msl(words: &[u32]) -> Result<shader::Msl, String> {
    Ok((*super::super::super::store::global().to_msl(words, false)?).clone())
}

/// A stage's library, compiled once per MSL source in this process: pipelines are cached per
/// stage combination and state (`compile`), and every new combination compiled its stages again
/// (newLibraryWithSource on the recording thread: ~10% of the graphics command processor's time in
/// steady play at the Outpost, 2026-12-09).
fn lib(source: &str, entry: &str, what: &str) -> Result<Mtl<dyn MTLLibrary>, String> {
    static LIBS: Mutex<Option<HashMap<u64, Shared<Mtl<dyn MTLLibrary>>>>> = Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut h);
    let key = h.finish();
    if let Some(l) = LIBS.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        LIB_HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(l.0.clone());
    }
    let l = super::super::super::store::global().library(source, entry, &compile_options_for(source)).map_err(|e| format!("Metal compile of the {what}: {e}"))?;
    LIB_MISSES.fetch_add(1, Ordering::Relaxed);
    LIBS.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, Shared(l.clone()));
    Ok(l)
}

/// Stage libraries taken from `lib`'s cache / compiled.
pub static LIB_HITS: AtomicU64 = AtomicU64::new(0);
pub static LIB_MISSES: AtomicU64 = AtomicU64::new(0);

fn function(l: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Result<Mtl<dyn objc2_metal::MTLFunction>, String> {
    l.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| format!("Metal: no function {name}"))
}

/// Locations of a stage's `storage` interface variables (built-ins aside).
fn locations(words: &[u32], storage: StorageClass) -> Result<u32, String> {
    let m = rspirv::dr::load_words(words).map_err(|e| format!("spir-v: {e}"))?;
    let mut mask = 0u32;
    for v in m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(storage)) {
        let id = v.result_id.unwrap();
        if let Some(a) = m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(Decoration::Location)) {
            mask |= 1u32.checked_shl(a.operands[2].unwrap_literal_bit32()).unwrap_or(0);
        }
    }
    Ok(mask)
}

/// Whether a generated geometry stage is the rect-list one (four vertices out) rather than the
/// per-vertex one (three).
fn is_rect_list(gs: &[u32]) -> Result<bool, String> {
    let m = rspirv::dr::load_words(gs).map_err(|e| format!("spir-v: {e}"))?;
    let out = m.execution_modes.iter().find(|i| i.operands[1] == Operand::ExecutionMode(ExecutionMode::OutputVertices)).map(|i| i.operands[2].unwrap_literal_bit32());
    match out {
        Some(4) => Ok(true),
        Some(3) => Ok(false),
        o => Err(format!("a geometry stage with {o:?} output vertices is not one the core generates")),
    }
}

/// The locations a per-vertex geometry stage (`gs::bary_gs`) was made for, read back from it:
/// its outputs in declaration order are the parameters passed through, then each per-vertex
/// location's three values (flat, the location for vertex 0 first), then the perspective-correct
/// and linear barycentrics, then a batched draw's varying (flat, `BATCH_VARYING`).
pub(super) fn bary_io(gs: &[u32]) -> Result<(BaryIo, bool), String> {
    let m = rspirv::dr::load_words(gs).map_err(|e| format!("spir-v: {e}"))?;
    let ep = m.entry_points.first().ok_or("geometry stage without an entry point")?;
    let deco = |id: u32, d: Decoration| m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(d));
    let mut flat = Vec::new();
    let mut plain = Vec::new();
    let mut linear = None;
    let mut batch = false;
    for o in &ep.operands[3..] {
        let id = o.unwrap_id_ref();
        let Some(v) = m.types_global_values.iter().find(|i| i.result_id == Some(id)) else { continue };
        if v.operands[0] != Operand::StorageClass(StorageClass::Output) {
            continue;
        }
        let Some(loc) = deco(id, Decoration::Location).map(|a| a.operands[2].unwrap_literal_bit32()) else { continue };
        if loc == rdna::translate::BATCH_VARYING && deco(id, Decoration::Flat).is_some() {
            batch = true;
        } else if deco(id, Decoration::Flat).is_some() {
            flat.push(loc);
        } else if deco(id, Decoration::NoPerspective).is_some() {
            linear = Some(loc);
        } else {
            plain.push(loc);
        }
    }
    let linear = linear.ok_or("not a per-vertex geometry stage (no linear barycentrics)")?;
    let persp = *plain.last().ok_or("not a per-vertex geometry stage (no barycentrics)")?;
    if flat.len() % 3 != 0 {
        return Err(format!("per-vertex geometry stage with {} flat outputs", flat.len()));
    }
    let per_vertex = flat.chunks(3).map(|c| (c[0], [c[1], c[2]])).collect();
    Ok((BaryIo { per_vertex, bary: [persp, linear] }, batch))
}

/// The vertex function of `msl` (SPIRV-Cross output) wrapped to draw rect lists: six vertices per
/// rect, its corners taken from the one at the right angle c on (opposite the longest edge, as
/// `rdna::translate::gs::rect_list_gs` does) and the fourth a + b - c of every output; `zeros`: locations to write as zeros.
/// The rect draw's description is `RectDraw` at vertex buffer 2 (first vertex or index, index
/// size: 0 none, 1 16-bit, 2 32-bit; vertex offset), the index buffer at vertex buffer 3.
pub(super) fn rect_list_msl(msl: &str, zeros: u32) -> Result<String, String> {
    const ENTRY: &str = "vertex main0_out main0(";
    let at = msl.find(ENTRY).ok_or("rect list: no vertex entry point main0")?;
    let params_at = at + ENTRY.len();
    let close = msl[params_at..].find(")\n").ok_or("rect list: entry point parameters")? + params_at;
    let params: Vec<&str> = msl[params_at..close].split(", ").collect();
    // (type and name, attribute) of each parameter.
    let mut plain = Vec::new();
    let mut call_args = Vec::new();
    let mut entry_params = Vec::new();
    let mut has_vid = false;
    for p in &params {
        let (decl, attr) = match p.find(" [[") {
            Some(i) => (&p[..i], p[i + 3..].trim_end_matches("]]")),
            None => (*p, ""),
        };
        let name = decl.rsplit([' ', '&', '*']).next().unwrap_or(decl);
        plain.push(decl.to_string());
        match attr {
            "vertex_id" => {
                has_vid = true;
                call_args.push("VID".to_string());
                entry_params.push("uint rect_vid [[vertex_id]]".to_string());
            }
            "base_vertex" => {
                call_args.push("rect_draw.base_vertex".to_string());
            }
            _ => {
                call_args.push(name.to_string());
                entry_params.push(p.to_string());
            }
        }
    }
    if !has_vid {
        entry_params.push("uint rect_vid [[vertex_id]]".to_string());
    }
    entry_params.push("constant RectDraw& rect_draw [[buffer(2)]]".to_string());
    entry_params.push("device const uint* rect_idx [[buffer(3)]]".to_string());
    // The output struct's members (each combined), and the zeros added to it.
    let st_at = msl.find("struct main0_out\n{\n").ok_or("rect list: no main0_out")? + "struct main0_out\n{\n".len();
    let st_end = msl[st_at..].find("};").ok_or("rect list: main0_out")? + st_at;
    let mut members = Vec::new();
    let mut position = None;
    for line in msl[st_at..st_end].lines() {
        let line = line.trim().trim_end_matches(';');
        let decl = line.split(" [[").next().unwrap_or(line);
        let mut it = decl.split_whitespace();
        let (Some(ty), Some(name)) = (it.next(), it.next()) else { continue };
        if !ty.starts_with("float") || name.contains('[') {
            return Err(format!("rect list: output {line} is not a float vector"));
        }
        if line.contains("[[position") {
            position = Some(name.to_string());
        }
        // (An array after the attribute, `float gl_ClipDistance [[clip_distance]] [2]`: combined
        // an element at a time.)
        let len = match line.rsplit_once("]] [") {
            Some((_, n)) => Some(n.trim_end_matches(']').parse::<u32>().map_err(|_| format!("rect list: output {line}"))?),
            None => None,
        };
        members.push((name.to_string(), len));
    }
    let pos = position.ok_or("rect list: no position output")?;
    let mut added = String::new();
    for l in 0..32 {
        if zeros & (1 << l) != 0 {
            added.push_str(&format!("    float4 rect_zero{l} [[user(locn{l})]];\n"));
        }
    }
    let mut out = String::with_capacity(msl.len() + 2048);
    out.push_str(&msl[..st_end]);
    out.push_str(&added);
    out.push_str(&msl[st_end..at]);
    out.push_str("static inline __attribute__((always_inline)) main0_out main0_body(");
    out.push_str(&plain.join(", "));
    out.push_str(&msl[close..]);
    let body = |vid: &str| format!("main0_body({})", call_args.join(", ").replace("VID", vid));
    let combine: String = members
        .iter()
        .flat_map(|(m, len)| match len {
            None => vec![format!("    o.{m} = o1.{m} + o2.{m} - o0.{m};\n")],
            Some(n) => (0..*n).map(|i| format!("    o.{m}[{i}] = o1.{m}[{i}] + o2.{m}[{i}] - o0.{m}[{i}];\n")).collect(),
        })
        .collect();
    out.push_str(&format!(
        "\nstruct RectDraw {{ uint first; uint index_size; int base_vertex; uint pad; }};\n\
         static inline uint rect_vertex(constant RectDraw& d, device const uint* idx, uint n)\n{{\n\
         \x20   n += d.first;\n\
         \x20   if (d.index_size == 1u) return uint(int((idx[n >> 1] >> ((n & 1u) * 16u)) & 0xffffu) + d.base_vertex);\n\
         \x20   if (d.index_size == 2u) return uint(int(idx[n]) + d.base_vertex);\n\
         \x20   return n;\n}}\n\
         vertex main0_out main0({})\n{{\n\
         \x20   uint rect = rect_vid / 6u, c = rect_vid % 6u;\n\
         \x20   // The strip c a b d as two triangles: (c, a, b), (b, a, d).\n\
         \x20   uint k = c == 3u ? 2u : c == 4u ? 1u : c == 5u ? 3u : c;\n\
         \x20   main0_out v[3] = {{ {}, {}, {} }};\n\
         \x20   float2 p0 = v[0].{pos}.xy / v[0].{pos}.w, p1 = v[1].{pos}.xy / v[1].{pos}.w, p2 = v[2].{pos}.xy / v[2].{pos}.w;\n\
         \x20   float e0 = dot(p1 - p2, p1 - p2), e1 = dot(p2 - p0, p2 - p0), e2 = dot(p0 - p1, p0 - p1);\n\
         \x20   uint at = (e1 > e0 && e1 > e2) ? 1u : (e2 > e0 && e2 > e1) ? 2u : 0u;\n\
         \x20   if (k < 3u)\n    {{\n        return v[(at + k) % 3u];\n    }}\n\
         \x20   main0_out o0 = v[at], o1 = v[(at + 1u) % 3u], o2 = v[(at + 2u) % 3u];\n\
         \x20   main0_out o = o1;\n{combine}\
         \x20   return o;\n}}\n",
        entry_params.join(", "),
        body("rect_vertex(rect_draw, rect_idx, rect * 3u)"),
        body("rect_vertex(rect_draw, rect_idx, rect * 3u + 1u)"),
        body("rect_vertex(rect_draw, rect_idx, rect * 3u + 2u)"),
    ));
    Ok(out)
}

struct Cached(Arc<Gfx>);

fn color_write(m: u8) -> MTLColorWriteMask {
    let mut w = MTLColorWriteMask::None;
    for (bit, f) in [(1, MTLColorWriteMask::Red), (2, MTLColorWriteMask::Green), (4, MTLColorWriteMask::Blue), (8, MTLColorWriteMask::Alpha)] {
        if m & bit != 0 {
            w |= f;
        }
    }
    w
}

fn mtl_format(f: Format) -> MTLPixelFormat {
    pixel_format(f).map_or(MTLPixelFormat::Invalid, |p| p.0)
}

/// Depth and stencil attachment formats of a depth/stencil format.
fn ds_formats(f: Format) -> (MTLPixelFormat, MTLPixelFormat) {
    match pixel_format(f).map(|p| p.0) {
        Some(MTLPixelFormat::Stencil8) => (MTLPixelFormat::Invalid, MTLPixelFormat::Stencil8),
        Some(MTLPixelFormat::Depth32Float_Stencil8) => (MTLPixelFormat::Depth32Float_Stencil8, MTLPixelFormat::Depth32Float_Stencil8),
        Some(p) => (p, MTLPixelFormat::Invalid),
        None => (MTLPixelFormat::Invalid, MTLPixelFormat::Invalid),
    }
}

/// The graphics pipeline of `b` (module documentation), cached by everything it is made from.
pub(super) fn compile(b: &GfxBuild) -> Result<Arc<Gfx>, String> {
    let Some((plain, notes)) = notes::apart(b) else { return compile_as(b, None) };
    let stages: Vec<crate::gpu::hal::GfxStage> = b.stages.iter().map(|s| crate::gpu::hal::GfxStage { kind: s.kind, spirv: if s.kind == StageKind::Fragment { &plain } else { s.spirv }, name: s.name.clone() }).collect();
    compile_as(&GfxBuild { stages: &stages, ..*b }, Some(notes))
}

/// `b` as it is, with the pixel stage's notes that were taken from it (`notes::apart`).
fn compile_as(b: &GfxBuild, notes: Option<Box<notes::Notes>>) -> Result<Arc<Gfx>, String> {
    static CACHE: Mutex<Option<HashMap<u64, Cached>>> = Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for s in b.stages {
        s.kind.hash(&mut h);
        s.spirv.hash(&mut h);
    }
    (b.colors, b.blend, b.depth, b.topology_class, b.depth_clamp, b.patches, b.fill, notes.is_some()).hash(&mut h);
    let key = h.finish();
    if let Some(c) = CACHE.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        return Ok(c.0.clone());
    }
    // (Big programs a few at a time, and `DS_COMPILE_WORKERS`, as on Vulkan: `compile::big_permit`.)
    // (One made before is only read from the store: it takes no turn, as in `compile_compute_new`.)
    let store = super::super::super::store::global();
    let _big = (!store.has('G', key)).then(|| crate::gpu::compile::big_permit(b.stages.iter().map(|s| s.spirv.len()).sum()));
    let _permit = crate::gpu::compile::driver_permit();
    let find = |k: StageKind| b.stages.iter().find(|s| s.kind == k);
    if b.patches || find(StageKind::TessControl).is_some() || find(StageKind::TessEval).is_some() {
        return Err("tessellation stages are not supported on Metal (the per-vertex route uses a mesh stage)".into());
    }
    // (A mesh stage comes alone with its pixel stage: an NGG primitive shader. For per-vertex
    // values the core sends the vertex stage and the generated geometry stage; this backend makes
    // that mesh stage itself.)
    let ngg = find(StageKind::Mesh);
    if let Some(m) = ngg {
        if find(StageKind::Vertex).is_some() || find(StageKind::Geometry).is_some() {
            return Err(format!("mesh stage {}: with a vertex or geometry stage (send the vertex stage and the generated per-vertex geometry stage; the Metal backend makes that mesh stage)", m.name));
        }
    }
    let vs = ngg.or_else(|| find(StageKind::Vertex)).ok_or("graphics pipeline without a vertex stage")?;
    let fs = find(StageKind::Fragment);
    let route_gs = find(StageKind::Geometry);
    // (Metal's vertex functions have no subgroups; its mesh functions do.)
    let alone = if ngg.is_none() { rdna::translate::link::one_lane(vs.spirv)? } else { None };
    let vs_alone = alone.as_deref().unwrap_or(vs.spirv);
    // (A mesh's outputs over Metal's limit: without what the pixel stage does not read.)
    let narrowed = match (ngg, fs) {
        (Some(m), Some(f)) => rdna::translate::link::narrow(m.spirv, f.spirv, MESH_BYTES)?,
        _ => None,
    };
    let (ngg_spirv, fs_spirv) = narrowed.as_ref().map_or((vs.spirv, fs.map(|f| f.spirv)), |(m, f)| (m, Some(f)));
    let mut again = None;
    // The vertex (or mesh) function.
    let (route, vmsl) = match route_gs {
        _ if ngg.is_some() => (Route::Ngg { threads: mesh_threads(vs.spirv)? }, msl(ngg_spirv)?),
        None => (Route::Vertex, msl(vs_alone)?),
        Some(gs) if is_rect_list(gs.spirv)? => {
            let mut m = msl(vs_alone)?;
            let zeros = locations(gs.spirv, StorageClass::Output)? & !locations(vs.spirv, StorageClass::Output)?;
            m.source = rect_list_msl(&m.source, zeros)?;
            (Route::Rect, m)
        }
        Some(gs) => {
            if b.topology_class != Topology::TriangleList {
                return Err(format!("per-vertex geometry stage {} for a {:?} pipeline", gs.name, b.topology_class));
            }
            let fs = fs.ok_or("per-vertex geometry stage without a pixel stage")?;
            let (io, batch) = bary_io(gs.spirv)?;
            let ps_in_mask = locations(fs.spirv, StorageClass::Input)?;
            let (_, vl, _) = shader::reflect(vs.spirv)?;
            let draw_binding = vl.slots.last().map_or(0, |s| s.binding + 1);
            let spec = rdna::translate::mesh::MeshSpec { io: &io, ps_in_mask, batch, draw_binding };
            let mesh = rdna::translate::mesh::vertex_to_mesh(vs.spirv, &spec).map_err(|e| format!("{}: {e}", vs.name))?;
            // (Its second state: a vertex pipeline, where the pixel stage only interpolates the
            // vertices' values, without the reports where they are all the vertex stage writes; else
            // the mesh stage without them.)
            let own = if matches!(b.writes, Some([false, _])) { shader::without_address_writes(vs_alone) } else { None };
            let (quieter, alone) = (own.is_some(), own.unwrap_or_else(|| vs_alone.to_vec()));
            let (io, pixels) = (io.clone(), fs.spirv.to_vec());
            use rdna::translate::corners;
            again = Some(Box::new(move |vertex: bool| {
                if vertex {
                    // (By what the answer follows from: kept across sessions, a refusal too.)
                    let more: Vec<u32> = io.bary.iter().copied().chain(io.per_vertex.iter().flat_map(|(l, [a, b])| [*l, *a, *b])).collect();
                    let from = super::super::super::store::hash(&[&alone, &pixels, &more, &[corners::SOURCE as u32, (corners::SOURCE >> 32) as u32]]);
                    let (v, f) = super::super::super::store::global().msl_pair(from, || corners::to_vertex(&alone, &pixels, &io))?;
                    return Ok((v, Some(f)));
                }
                if !quieter {
                    return Err("no reports to leave out".into());
                }
                let spec = rdna::translate::mesh::MeshSpec { io: &io, ps_in_mask, batch, draw_binding };
                Ok((msl(&rdna::translate::mesh::vertex_to_mesh(&alone, &spec)?)?, None))
            }) as quiet::Stages);
            (Route::Mesh { draw_binding }, msl(&mesh)?)
        }
    };
    let fmsl = fs_spirv.map(msl).transpose()?;
    let vlib = lib(&vmsl.source, &vmsl.entry, &vs.name)?;
    let vf = function(&vlib, &vmsl.entry)?;
    let ff = match (&fmsl, fs) {
        (Some(m), Some(f)) => Some(function(&*lib(&m.source, &m.entry, &f.name)?, &m.entry)?),
        _ => None,
    };
    let (dpf, spf) = ds_formats(b.depth);
    let colors = |att: &dyn Fn(usize) -> Retained<objc2_metal::MTLRenderPipelineColorAttachmentDescriptor>| {
        for (i, f) in b.colors.iter().enumerate() {
            let a = att(i);
            a.setPixelFormat(mtl_format(*f));
            let bl: BlendState = b.blend.get(i).copied().unwrap_or(BlendState {
                enable: false,
                src_color: crate::gpu::hal::BlendFactor::One,
                dst_color: crate::gpu::hal::BlendFactor::Zero,
                color_op: crate::gpu::hal::BlendOp::Add,
                src_alpha: crate::gpu::hal::BlendFactor::One,
                dst_alpha: crate::gpu::hal::BlendFactor::Zero,
                alpha_op: crate::gpu::hal::BlendOp::Add,
                write_mask: 0xf,
            });
            a.setWriteMask(color_write(bl.write_mask));
            if bl.enable && blendable(a.pixelFormat()) {
                a.setBlendingEnabled(true);
                a.setSourceRGBBlendFactor(state::blend_factor(bl.src_color));
                a.setDestinationRGBBlendFactor(state::blend_factor(bl.dst_color));
                a.setRgbBlendOperation(state::blend_op(bl.color_op));
                a.setSourceAlphaBlendFactor(state::blend_factor(bl.src_alpha));
                a.setDestinationAlphaBlendFactor(state::blend_factor(bl.dst_alpha));
                a.setAlphaBlendOperation(state::blend_op(bl.alpha_op));
            }
        }
    };
    let store = super::super::super::store::global();
    // The pipeline's key in the store: everything that makes it.
    let (fsrc, fentry) = fmsl.as_ref().map_or(("", ""), |m| (m.source.as_str(), m.entry.as_str()));
    let state_desc = format!("{:?}", (b.colors, b.blend, b.depth, b.topology_class, route, MESH_THREADS));
    let pkey = super::super::super::store::hash_bytes(&[vmsl.source.as_bytes(), vmsl.entry.as_bytes(), fsrc.as_bytes(), fentry.as_bytes(), state_desc.as_bytes()]);
    let mut quiet = None;
    let state = match route {
        Route::Mesh { .. } | Route::Ngg { .. } => {
            let d = MTLMeshRenderPipelineDescriptor::new();
            unsafe { d.setMeshFunction(Some(&vf)) };
            unsafe { d.setFragmentFunction(ff.as_deref()) };
            colors(&|i| unsafe { d.colorAttachments().objectAtIndexedSubscript(i) });
            d.setDepthAttachmentPixelFormat(dpf);
            d.setStencilAttachmentPixelFormat(spf);
            d.setMaxTotalThreadsPerMeshThreadgroup(match route {
                Route::Ngg { threads } => threads as usize,
                _ => MESH_THREADS,
            });
            if let Some(stages) = again.take() {
                let rest = super::super::super::store::hash_bytes(&[fsrc.as_bytes(), fentry.as_bytes(), state_desc.as_bytes()]);
                let v = MTLRenderPipelineDescriptor::new();
                colors(&|i| unsafe { v.colorAttachments().objectAtIndexedSubscript(i) });
                v.setDepthAttachmentPixelFormat(dpf);
                v.setStencilAttachmentPixelFormat(spf);
                unsafe { v.setInputPrimitiveTopology(MTLPrimitiveTopologyClass::Triangle) };
                quiet = Some(Box::new(quiet::Quiet::of(stages, &vs.name, quiet::Desc::Mesh(objc2_foundation::NSCopying::copy(&*d), v), rest)));
            }
            store.mesh_pipeline(pkey, &d)?
        }
        _ => {
            let d = MTLRenderPipelineDescriptor::new();
            d.setVertexFunction(Some(&vf));
            d.setFragmentFunction(ff.as_deref());
            colors(&|i| unsafe { d.colorAttachments().objectAtIndexedSubscript(i) });
            d.setDepthAttachmentPixelFormat(dpf);
            d.setStencilAttachmentPixelFormat(spf);
            let class = match b.topology_class {
                Topology::PointList => MTLPrimitiveTopologyClass::Point,
                Topology::LineList | Topology::LineStrip => MTLPrimitiveTopologyClass::Line,
                _ => MTLPrimitiveTopologyClass::Triangle,
            };
            unsafe { d.setInputPrimitiveTopology(class) };
            // (Only where the title's program writes nothing: what is written is the emulator's.)
            if matches!((route, b.writes), (Route::Vertex, Some([false, _]))) {
                let rest = super::super::super::store::hash_bytes(&[fsrc.as_bytes(), fentry.as_bytes(), state_desc.as_bytes()]);
                quiet = quiet::Quiet::new(vs_alone, &vs.name, &d, rest).map(Box::new);
            }
            store.render_pipeline(pkey, &d)?
        }
    };
    let (flayout, fpush) = fmsl.map_or((shader::Layout::default(), false), |m| (m.layout, m.push_constants));
    let [geometry, pixels] = b.writes.unwrap_or_else(|| [shader::writes_memory(ngg_spirv) || shader::writes_memory(vs_alone), fs_spirv.is_some_and(shader::writes_memory)]);
    let mut wrote = MTLStages::empty();
    if geometry {
        wrote |= super::GEOMETRY_STAGES;
    }
    if pixels {
        wrote |= MTLStages::Fragment;
    }
    let vimages = vmsl.layout.slots.iter().any(|s| s.image.is_some());
    let g = Arc::new(Gfx { state, route, vlayout: vmsl.layout, vpush: vmsl.push_constants, flayout, fpush, class: b.topology_class, depth_clamp: b.depth_clamp, fill: b.fill, wrote, vimages, quiet, notes, tells: shader::writes_memory(vs_alone) });
    CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, Cached(g.clone()));
    store.note('G', key);
    Ok(g)
}

/// The most bytes a mesh's outputs take (Metal's limit, by its pipeline creation's error).
const MESH_BYTES: u32 = 32 << 10;

/// A mesh stage's workgroup size (its LocalSize, x × y × z).
fn mesh_threads(spirv: &[u32]) -> Result<u32, String> {
    let m = rspirv::dr::load_words(spirv).map_err(|e| format!("mesh stage: {e}"))?;
    m.execution_modes
        .iter()
        .find(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::LocalSize)))
        .map(|i| i.operands[2..5].iter().map(|o| o.unwrap_literal_bit32()).product())
        .filter(|&n: &u32| (1..=1024).contains(&n))
        .ok_or_else(|| "mesh stage without a workgroup size of 1 to 1024 threads".to_string())
}

// ---- dynamic state -----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Face {
    pub fail: StencilOp,
    pub pass: StencilOp,
    pub depth_fail: StencilOp,
    pub compare: CompareOp,
    pub read_mask: u8,
    pub write_mask: u8,
}

impl Default for Face {
    fn default() -> Self {
        Face { fail: StencilOp::Keep, pass: StencilOp::Keep, depth_fail: StencilOp::Keep, compare: CompareOp::Always, read_mask: 0xff, write_mask: 0xff }
    }
}

/// The settings of a depth-stencil state.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct DepthStencil {
    pub test: bool,
    pub write: bool,
    pub compare: CompareOp,
    pub stencil: bool,
    pub faces: [Face; 2],
}

impl Default for DepthStencil {
    fn default() -> Self {
        DepthStencil { test: false, write: false, compare: CompareOp::Always, stencil: false, faces: [Face::default(); 2] }
    }
}

struct DsState(Mtl<dyn MTLDepthStencilState>);
unsafe impl Send for DsState {}

fn depth_stencil_state(k: &DepthStencil) -> Mtl<dyn MTLDepthStencilState> {
    static CACHE: Mutex<Option<HashMap<DepthStencil, DsState>>> = Mutex::new(None);
    let mut c = CACHE.lock().unwrap();
    let c = c.get_or_insert_with(HashMap::new);
    if let Some(s) = c.get(k) {
        return s.0.clone();
    }
    let d = MTLDepthStencilDescriptor::new();
    // (Vulkan writes depth only where the test is on.)
    d.setDepthCompareFunction(if k.test { state::compare(k.compare) } else { objc2_metal::MTLCompareFunction::Always });
    d.setDepthWriteEnabled(k.test && k.write);
    if k.stencil {
        let face = |f: &Face| {
            let s = MTLStencilDescriptor::new();
            s.setStencilCompareFunction(state::compare(f.compare));
            s.setStencilFailureOperation(state::stencil_op(f.fail));
            s.setDepthFailureOperation(state::stencil_op(f.depth_fail));
            s.setDepthStencilPassOperation(state::stencil_op(f.pass));
            s.setReadMask(f.read_mask as u32);
            s.setWriteMask(f.write_mask as u32);
            s
        };
        d.setFrontFaceStencil(Some(&face(&k.faces[0])));
        d.setBackFaceStencil(Some(&face(&k.faces[1])));
    }
    let s = device().dev.newDepthStencilStateWithDescriptor(&d).expect("Metal: depth-stencil state");
    c.insert(*k, DsState(s.clone()));
    s
}

/// Graphics bindings and dynamic state of a command buffer.
pub(super) struct GfxState {
    pub pipeline: Option<Arc<Gfx>>,
    pub binds: Binds,
    pub viewport: Option<Viewport>,
    pub scissor: Option<Rect>,
    pub cull: CullMode,
    pub front: FrontFace,
    pub topology: Topology,
    pub restart: bool,
    pub discard: bool,
    pub ds: DepthStencil,
    pub reference: [u32; 2],
    pub bias_on: bool,
    /// Constant, clamp, slope.
    pub bias: [f32; 3],
    pub bounds_on: bool,
    pub bounds: [f32; 2],
    pub blend: [f32; 4],
    pub index: Option<(Buffer, u64, IndexType)>,
    /// The state changed since it was applied to the encoder (or the encoder is new).
    pub dirty: bool,
    /// What the open encoder was last given (None: nothing yet, or overwritten by clear quads);
    /// `apply` sends only what differs.
    pub applied: Option<Applied>,
}

/// The encoder state `apply` set last.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Applied {
    pipeline: *const Gfx,
    clamp: bool,
    fill: u8,
    cull: CullMode,
    front: FrontFace,
    viewport: (f64, f64, f64, f64, f64, f64),
    scissor: (usize, usize, usize, usize),
    ds: DepthStencil,
    reference: [u32; 2],
    bias: [f32; 3],
    blend: [f32; 4],
    bounds: [f32; 2],
}
unsafe impl Send for Applied {}

impl Default for GfxState {
    fn default() -> Self {
        GfxState {
            pipeline: None,
            binds: Binds::default(),
            viewport: None,
            scissor: None,
            cull: CullMode::None,
            front: FrontFace::CounterClockwise,
            topology: Topology::TriangleList,
            restart: false,
            discard: false,
            ds: DepthStencil::default(),
            reference: [0; 2],
            bias_on: false,
            bias: [0.0; 3],
            bounds_on: false,
            bounds: [0.0, 1.0],
            blend: [0.0; 4],
            index: None,
            dirty: true,
            applied: None,
        }
    }
}

impl GfxState {
    pub fn set(&mut self, f: impl FnOnce(&mut Self)) {
        f(self);
        self.dirty = true;
    }

    /// A pipeline bound: a new pushed set (the core pushes it whole).
    pub fn bind(&mut self, g: Arc<Gfx>) {
        self.pipeline = Some(g);
        self.binds.pushed.clear();
        self.binds.pushed_layout = 0;
        self.dirty = true;
    }
}

/// Vulkan's viewport as Metal's. The same window coordinates come out: a Vulkan viewport with a
/// negative height (y up, as the core sets it) is a Metal one with a positive height from the
/// other edge, and a positive Vulkan height is a negative Metal one.
fn viewport(v: &Viewport) -> MTLViewport {
    MTLViewport { originX: v.x as f64, originY: (v.y + v.height) as f64, width: v.width as f64, height: -v.height as f64, znear: v.min_depth as f64, zfar: v.max_depth as f64 }
}

fn apply(r: &mut Rec, e: &ProtocolObject<dyn MTL4RenderCommandEncoder>, g: &Gfx) {
    if !r.gfx.dirty {
        return;
    }
    let (w, h) = r.pass.as_ref().map_or((1, 1), |p| (p.width, p.height));
    let s = &r.gfx;
    let vp = viewport(&s.viewport.unwrap_or(Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 }));
    let sc = scissor(&s.scissor.unwrap_or(Rect { x: 0, y: 0, width: w as u32, height: h as u32 }), w, h);
    let bias = if s.bias_on { s.bias } else { [0.0; 3] };
    let bounds = if s.bounds_on { s.bounds } else { [0.0, 1.0] };
    let now = Applied {
        pipeline: g as *const Gfx,
        clamp: g.depth_clamp,
        fill: g.fill,
        cull: s.cull,
        front: s.front,
        viewport: (vp.originX, vp.originY, vp.width, vp.height, vp.znear, vp.zfar),
        scissor: (sc.x, sc.y, sc.width, sc.height),
        ds: s.ds,
        reference: s.reference,
        bias,
        blend: s.blend,
        bounds,
    };
    // Only what differs from what the encoder holds (a new encoder or clear quads: everything).
    let old = s.applied;
    let changed = |f: &dyn Fn(&Applied) -> bool| old.as_ref().is_none_or(f);
    if changed(&|o| o.pipeline != now.pipeline) {
        e.setRenderPipelineState(&g.state);
    }
    if changed(&|o| o.clamp != now.clamp) {
        e.setDepthClipMode(if now.clamp { MTLDepthClipMode::Clamp } else { MTLDepthClipMode::Clip });
    }
    if changed(&|o| o.fill != now.fill) {
        // (Metal has no point fill: points are drawn as lines.)
        e.setTriangleFillMode(if now.fill == 0 { MTLTriangleFillMode::Fill } else { MTLTriangleFillMode::Lines });
    }
    if changed(&|o| o.cull != now.cull) {
        e.setCullMode(state::cull(now.cull).unwrap_or(MTLCullMode::None));
    }
    if changed(&|o| o.front != now.front) {
        e.setFrontFacingWinding(state::winding(now.front));
    }
    if changed(&|o| o.viewport != now.viewport) {
        e.setViewport(vp);
    }
    if changed(&|o| o.scissor != now.scissor) {
        e.setScissorRect(sc);
    }
    if changed(&|o| o.ds != now.ds) {
        e.setDepthStencilState(Some(&depth_stencil_state(&now.ds)));
    }
    if changed(&|o| o.reference != now.reference) {
        e.setStencilFrontReferenceValue_backReferenceValue(now.reference[0], now.reference[1]);
    }
    if changed(&|o| o.bias != now.bias) {
        e.setDepthBias_slopeScale_clamp(bias[0], bias[2], bias[1]);
    }
    if changed(&|o| o.blend != now.blend) {
        e.setBlendColorRed_green_blue_alpha(now.blend[0], now.blend[1], now.blend[2], now.blend[3]);
    }
    if device().caps.depth_bounds {
        if changed(&|o| o.bounds != now.bounds) {
            e.setDepthTestMinBound_maxBound(bounds[0], bounds[1]);
        }
    } else if s.bounds_on {
        once!("metal: the depth bounds test needs an Apple10 GPU; not applied");
    }
    r.gfx.applied = Some(now);
    r.gfx.dirty = false;
}

/// A scissor rect clamped to the attachments (Metal refuses one outside them).
fn scissor(r: &Rect, w: usize, h: usize) -> MTLScissorRect {
    let x0 = (r.x.max(0) as usize).min(w);
    let y0 = (r.y.max(0) as usize).min(h);
    let x1 = ((r.x as i64 + r.width as i64).max(0) as usize).min(w);
    let y1 = ((r.y as i64 + r.height as i64).max(0) as usize).min(h);
    MTLScissorRect { x: x0, y: y0, width: x1.saturating_sub(x0), height: y1.saturating_sub(y0) }
}

// ---- render passes -------------------------------------------------------------------------------

struct Att {
    tex: Mtl<dyn MTLTexture>,
    load: MTLLoadAction,
    /// The depth plane of a 3D texture's view.
    plane: usize,
}

/// A begun render pass.
pub(super) struct Pass {
    colors: Vec<Option<Att>>,
    /// The depth/stencil view, attached as depth and/or stencil.
    depth: Option<(Att, bool, bool)>,
    clear_depth: f32,
    clear_stencil: u32,
    clear_colors: Vec<MTLClearColor>,
    pub width: usize,
    pub height: usize,
    /// The first encoder was opened (later ones load).
    started: bool,
    /// Clears of a render area smaller than the attachments, drawn when the pass opens.
    area_clears: Vec<ClearAttachment>,
    area: Rect,
}

fn load_action(l: LoadOp) -> MTLLoadAction {
    match l {
        LoadOp::Load => MTLLoadAction::Load,
        LoadOp::Clear => MTLLoadAction::Clear,
        LoadOp::DontCare => MTLLoadAction::DontCare,
    }
}

pub(super) fn begin(r: &mut Rec, d: &RenderingDesc<ImageView>) {
    r.close();
    let ended = r.ended.take();
    let view = |v: ImageView| unsafe { view_object(v) }.map(|t| t.retain());
    let mut size = None;
    let mut area_clears = Vec::new();
    let full = |t: &ProtocolObject<dyn MTLTexture>| d.area.x <= 0 && d.area.y <= 0 && d.area.x as i64 + d.area.width as i64 >= t.width() as i64 && d.area.y as i64 + d.area.height as i64 >= t.height() as i64;
    let mut clear_colors = Vec::new();
    let mut colors = Vec::new();
    for (i, c) in d.colors.iter().enumerate() {
        clear_colors.push(c.map_or(MTLClearColor { red: 0.0, green: 0.0, blue: 0.0, alpha: 0.0 }, |c| clear_color(c.clear)));
        let Some(c) = c else {
            colors.push(None);
            continue;
        };
        let Some(tex) = view(c.view) else {
            colors.push(None);
            continue;
        };
        size.get_or_insert((tex.width(), tex.height()));
        let mut load = load_action(c.load);
        if load == MTLLoadAction::Clear && !full(&tex) {
            load = MTLLoadAction::Load;
            area_clears.push(ClearAttachment::Color { index: i as u32, value: c.clear });
        }
        colors.push(Some(Att { tex, load, plane: super::super::view_plane(c.view) }));
    }
    let mut depth = None;
    if let Some(a) = d.depth {
        if let Some(tex) = view(a.view) {
            size.get_or_insert((tex.width(), tex.height()));
            let mut load = load_action(a.load);
            if load == MTLLoadAction::Clear && !full(&tex) {
                load = MTLLoadAction::Load;
                area_clears.push(match (a.depth, a.stencil) {
                    (true, true) => ClearAttachment::DepthStencil(a.clear_depth, a.clear_stencil),
                    (true, false) => ClearAttachment::Depth(a.clear_depth),
                    _ => ClearAttachment::Stencil(a.clear_stencil),
                });
            }
            depth = Some((Att { tex, load, plane: 0 }, a.depth, a.stencil));
        }
    }
    let (width, height) = size.unwrap_or(((d.area.x.max(0) as u32 + d.area.width) as usize, (d.area.y.max(0) as u32 + d.area.height) as usize));
    r.pass = Some(Pass {
        colors,
        clear_depth: d.depth.map_or(1.0, |a| a.clear_depth),
        clear_stencil: d.depth.map_or(0, |a| a.clear_stencil),
        depth,
        clear_colors,
        width: width.max(1),
        height: height.max(1),
        started: false,
        area_clears,
        area: d.area,
    });
    if route_stats_on() {
        let p = r.pass.as_ref().unwrap();
        let loads = p.colors.iter().flatten().all(|c| c.load == MTLLoadAction::Load) && p.depth.as_ref().is_none_or(|(a, _, _)| a.load == MTLLoadAction::Load) && p.area_clears.is_empty();
        note_begin(ended.map(|(a, between)| (a == p.attachments(), between)), loads);
    }
    // Opened now: a pass that only clears still clears.
    let _ = open(r);
}

impl Pass {
    /// Its attachments' textures (colour slots, then depth), for comparing passes.
    pub(super) fn attachments(&self) -> Vec<usize> {
        let id = |t: &Mtl<dyn MTLTexture>| &**t as *const _ as *const u8 as usize;
        self.colors.iter().map(|c| c.as_ref().map_or(0, |c| id(&c.tex))).chain(self.depth.as_ref().map(|(a, d, s)| id(&a.tex) ^ (*d as usize) << 1 ^ *s as usize)).collect()
    }
}

/// `DS_METAL_ROUTE_STATS=1`: who closed a begun pass's render encoder (so the pass's next draw
/// reopens it, loading and storing its attachments again), by the closing call's source line.
pub(super) fn note_reopen(at: &'static std::panic::Location<'static>) {
    static M: Mutex<Option<HashMap<(&'static str, u32), u64>>> = Mutex::new(None);
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let mut m = M.lock().unwrap();
    *m.get_or_insert_with(HashMap::new).entry((at.file(), at.line())).or_insert(0) += 1;
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now >= last + 5 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let mut v: Vec<_> = m.take().unwrap_or_default().into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let s: Vec<String> = v.iter().take(12).map(|((f, l), n)| format!("{}:{l} {n}", f.rsplit('/').next().unwrap_or(f))).collect();
        crate::warn!("metal pass encoders closed inside the pass (5 s): {}", s.join(", "));
    }
}

/// `DS_METAL_ROUTE_STATS=1`: work for a compute encoder, asked at `at` (`opens`: it opens one).
/// Every 5 s, the encoders by where the pass before them ended, what opened them and how much
/// they held.
pub(super) fn note_compute(at: &'static std::panic::Location<'static>, opens: bool) {
    type Key = ((&'static str, u32), u32, usize);
    static M: Mutex<Option<(std::time::Instant, HashMap<Key, u64>)>> = Mutex::new(None);
    thread_local!(static CUR: std::cell::Cell<Option<((&'static str, u32), u32, usize)>> = const { std::cell::Cell::new(None) });
    if !opens {
        CUR.set(CUR.get().map(|(e, l, n)| (e, l, n + 1)));
        return;
    }
    let end = crate::gpu::exec::draw::PASS_END_AT.take().map_or(("-", 0), |l| (l.file().rsplit('/').next().unwrap_or("?"), l.line()));
    let Some((e, l, n)) = CUR.replace(Some((end, at.line(), 1))) else { return };
    let mut m = M.lock().unwrap();
    let (since, map) = m.get_or_insert_with(|| (std::time::Instant::now(), HashMap::new()));
    *map.entry((e, l, n.next_power_of_two())).or_insert(0) += 1;
    if since.elapsed().as_secs() >= 5 {
        let mut v: Vec<_> = std::mem::take(map).into_iter().collect();
        *since = std::time::Instant::now();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let s: Vec<String> = v.iter().take(24).map(|(((f, a), l, n), c)| format!("{c} after {f}:{a} opened at {l} with up to {n}")).collect();
        crate::warn!("metal compute encoders (5 s): {}", s.join("; "));
    }
}

/// `DS_METAL_ROUTE_STATS=1`: a pass begun right after one with the same attachments (`same`:
/// Some((same attachments, other work in between))), and whether it only loads them.
fn note_begin(same: Option<(bool, bool)>, loads: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    // [begun, after a pass with the same attachments: nothing between and loading, nothing
    // between and clearing, compute between and loading, compute between and clearing]
    static S: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    S[0].fetch_add(1, Relaxed);
    // (Where the instance before ended, for those begun again with nothing between.)
    static ENDS: Mutex<Option<HashMap<(&'static str, u32), u64>>> = Mutex::new(None);
    if let Some((true, false)) = same {
        let end = crate::gpu::exec::draw::PASS_END_AT.get().map_or(("-", 0), |l| (l.file().rsplit('/').next().unwrap_or("?"), l.line()));
        *ENDS.lock().unwrap().get_or_insert_with(HashMap::new).entry(end).or_insert(0) += 1;
    }
    if let Some((true, between)) = same {
        S[1 + 2 * between as usize + !loads as usize].fetch_add(1, Relaxed);
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now >= last + 5 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let v: Vec<u64> = S.iter().map(|a| a.swap(0, Relaxed)).collect();
        crate::warn!("metal pass begins (5 s): {}; after a pass with the same attachments: {} with nothing between (loading), {} (clearing), {} with compute between (loading), {} (clearing)", v[0], v[1], v[2], v[3], v[4]);
        let mut e: Vec<_> = ENDS.lock().unwrap().take().into_iter().flatten().collect();
        e.sort_by(|a, b| b.1.cmp(&a.1));
        crate::warn!("metal passes begun again with nothing between (5 s), by where the one before ended: {}", e.iter().take(12).map(|((f, l), n)| format!("{n} {f}:{l}")).collect::<Vec<_>>().join(", "));
    }
}

/// The render encoder of the begun pass, opened if needed (None: no pass).
fn open(r: &mut Rec) -> Option<Mtl<dyn MTL4RenderCommandEncoder>> {
    if let Enc::Render(e) = &r.enc {
        return Some(e.clone());
    }
    r.pass.as_ref()?;
    r.close();
    let p = r.pass.as_mut().unwrap();
    let rp = MTL4RenderPassDescriptor::new();
    let first = !p.started;
    for (i, c) in p.colors.iter().enumerate() {
        let Some(c) = c else { continue };
        let a = unsafe { rp.colorAttachments().objectAtIndexedSubscript(i) };
        a.setTexture(Some(&c.tex));
        a.setDepthPlane(c.plane);
        a.setLoadAction(if first { c.load } else { MTLLoadAction::Load });
        a.setStoreAction(MTLStoreAction::Store);
        a.setClearColor(p.clear_colors[i]);
    }
    if let Some((att, d, s)) = &p.depth {
        let load = if first { att.load } else { MTLLoadAction::Load };
        if *d {
            let a = rp.depthAttachment();
            a.setTexture(Some(&att.tex));
            a.setLoadAction(load);
            a.setStoreAction(MTLStoreAction::Store);
            a.setClearDepth(p.clear_depth as f64);
        }
        if *s {
            let a = rp.stencilAttachment();
            a.setTexture(Some(&att.tex));
            a.setLoadAction(load);
            a.setStoreAction(MTLStoreAction::Store);
            a.setClearStencil(p.clear_stencil);
        }
    }
    rp.setRenderTargetWidth(p.width);
    rp.setRenderTargetHeight(p.height);
    unsafe { rp.setDefaultRasterSampleCount(1) };
    if route_stats_on() {
        note_pass(first, p.width * p.height * (p.colors.iter().flatten().count() + p.depth.is_some() as usize));
    }
    p.started = true;
    let clears = std::mem::take(&mut p.area_clears);
    let area = p.area;
    let e = super::encoder(|| r.cb.renderCommandEncoderWithDescriptor(&rp)).expect("Metal: render encoder");
    if let Some(l) = &r.label {
        e.setLabel(Some(l));
    }
    if !r.scoped_in(&*e, RENDER_STAGES) && !r.barred.is_empty() {
        super::render_barrier(&e, r.barred, RENDER_STAGES, true);
        if !super::sticky_barrier() {
            r.barred = MTLStages::empty();
        }
    }
    e.setArgumentTable_atStages(&r.vtable, MTLRenderStages::Vertex | MTLRenderStages::Object | MTLRenderStages::Mesh);
    e.setArgumentTable_atStages(&r.ftable, MTLRenderStages::Fragment);
    r.enc = Enc::Render(e.clone());
    r.gfx.dirty = true;
    r.gfx.applied = None;
    if !clears.is_empty() {
        clear_quads(r, &e, &clears, &[area]);
    }
    Some(e)
}

// ---- clears inside a pass ------------------------------------------------------------------------

/// What an attachment's clear value is written as (integer formats as integers).
fn kind_of(pf: MTLPixelFormat) -> &'static str {
    use MTLPixelFormat as P;
    match pf {
        P::R8Uint | P::RG8Uint | P::R16Uint | P::R32Uint | P::RG16Uint | P::RGBA8Uint | P::RGB10A2Uint | P::RG32Uint | P::RGBA16Uint | P::RGBA32Uint => "uint4",
        P::R8Sint | P::RG8Sint | P::R16Sint | P::R32Sint | P::RG16Sint | P::RGBA8Sint | P::RG32Sint | P::RGBA16Sint | P::RGBA32Sint => "int4",
        _ => "float4",
    }
}

/// Whether a target of this format blends: integer ones never do, whatever the state asks for (as
/// on the console), and Metal ends the process over it (GTA VI's R8_UINT target, 2026-12-26).
fn blendable(pf: MTLPixelFormat) -> bool {
    kind_of(pf) == "float4"
}

/// The quad pipeline clearing `mask`'s colours (and depth with the depth-stencil state) of a pass
/// with these formats.
fn clear_pipeline(colors: &[MTLPixelFormat], mask: u32, depth: MTLPixelFormat, stencil: MTLPixelFormat) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
    static CACHE: Mutex<Option<HashMap<(Vec<usize>, u32, usize, usize), RenderState>>> = Mutex::new(None);
    let key = (colors.iter().map(|p| p.0).collect::<Vec<_>>(), mask, depth.0, stencil.0);
    if let Some(p) = CACHE.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        return Ok(p.0.clone());
    }
    let mut outs = String::new();
    let mut sets = String::new();
    for (i, pf) in colors.iter().enumerate() {
        if mask & (1 << i) != 0 && *pf != MTLPixelFormat::Invalid {
            let ty = kind_of(*pf);
            outs.push_str(&format!("    {ty} c{i} [[color({i})]];\n"));
            sets.push_str(&format!("    o.c{i} = as_type<{ty}>(v.c[{i}]);\n"));
        }
    }
    let fragment = if outs.is_empty() {
        "fragment void clear_fs() {}\n".to_string()
    } else {
        format!("struct FOut {{\n{outs}}};\nfragment FOut clear_fs(constant V& v [[buffer(1)]]) {{\n    FOut o;\n{sets}    return o;\n}}\n")
    };
    let src = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct V {{ uint4 c[8]; float depth; uint cond; }};\n\
         struct VOut {{ float4 pos [[position]]; }};\n\
         vertex VOut clear_vs(uint vid [[vertex_id]], constant V& v [[buffer(1)]], device const uint* k [[buffer(2)]]) {{\n\
         \x20   float2 p = float2((vid << 1) & 2, vid & 2);\n\
         \x20   // (A conditional clear: its dword 0, every vertex at one point, nothing drawn.)\n\
         \x20   if (v.cond != 0 && k[0] == 0) p = float2(0.0);\n\
         \x20   VOut o; o.pos = float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, v.depth, 1.0); return o;\n}}\n{fragment}"
    );
    let dev = &device().dev;
    let l = lib(&src, "clear_vs", "clear quad")?;
    let vf = function(&l, "clear_vs")?;
    let ff = function(&l, "clear_fs")?;
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(Some(&vf));
    d.setFragmentFunction(Some(&ff));
    for (i, pf) in colors.iter().enumerate() {
        let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(i) };
        a.setPixelFormat(*pf);
        a.setWriteMask(if mask & (1 << i) != 0 { MTLColorWriteMask::All } else { MTLColorWriteMask::None });
    }
    d.setDepthAttachmentPixelFormat(depth);
    d.setStencilAttachmentPixelFormat(stencil);
    let p = dev.newRenderPipelineStateWithDescriptor_error(&d).map_err(|e| format!("clear quad pipeline: {}", e.localizedDescription()))?;
    CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, RenderState(p.clone()));
    Ok(p)
}

/// Clears inside the pass: a quad per rect.
fn clear_quads(r: &mut Rec, e: &ProtocolObject<dyn MTL4RenderCommandEncoder>, clears: &[ClearAttachment], rects: &[Rect]) {
    let Some(p) = r.pass.as_ref() else { return };
    let colors: Vec<MTLPixelFormat> = p.colors.iter().map(|c| c.as_ref().map_or(MTLPixelFormat::Invalid, |c| c.tex.pixelFormat())).collect();
    let (dpf, spf) = match &p.depth {
        Some((a, d, s)) => (if *d { a.tex.pixelFormat() } else { MTLPixelFormat::Invalid }, if *s { a.tex.pixelFormat() } else { MTLPixelFormat::Invalid }),
        None => (MTLPixelFormat::Invalid, MTLPixelFormat::Invalid),
    };
    let (w, h) = (p.width, p.height);
    let mut vals = [0u8; 8 * 16 + 16];
    let mut mask = 0u32;
    let (mut depth, mut stencil) = (None, None);
    for c in clears {
        match *c {
            ClearAttachment::Color { index, value } if (index as usize) < colors.len() && index < 8 => {
                mask |= 1 << index;
                let words: [u32; 4] = match value {
                    ClearColor::Float(f) => f.map(f32::to_bits),
                    ClearColor::Uint(u) => u,
                    ClearColor::Sint(i) => i.map(|x| x as u32),
                };
                for (k, w) in words.iter().enumerate() {
                    let o = index as usize * 16 + k * 4;
                    vals[o..o + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
            ClearAttachment::Color { .. } => {}
            ClearAttachment::Depth(d) => depth = Some(d),
            ClearAttachment::Stencil(s) => stencil = Some(s),
            ClearAttachment::DepthStencil(d, s) => (depth, stencil) = (Some(d), Some(s)),
        }
    }
    let depth = depth.filter(|_| dpf != MTLPixelFormat::Invalid);
    let stencil = stencil.filter(|_| spf != MTLPixelFormat::Invalid);
    if mask == 0 && depth.is_none() && stencil.is_none() {
        return;
    }
    vals[128..132].copy_from_slice(&depth.unwrap_or(0.0).to_le_bytes());
    // (Inside `begin_conditional`: the vertex stage reads the deciding dword at index 2.)
    let cond = r.cond;
    vals[132..136].copy_from_slice(&((cond != 0) as u32).to_le_bytes());
    let pipeline = match clear_pipeline(&colors, mask, dpf, spf) {
        Ok(p) => p,
        Err(e) => {
            once!("metal: {e}");
            return;
        }
    };
    let a = r.ring.write(&vals);
    unsafe {
        r.vtable.setAddress_atIndex(a.gpu, 1);
        r.ftable.setAddress_atIndex(a.gpu, 1);
        // (Unconditional: any valid address; the stage does not read it.)
        r.vtable.setAddress_atIndex(if cond != 0 { cond } else { a.gpu }, 2);
    }
    let face = Face { fail: StencilOp::Replace, pass: StencilOp::Replace, depth_fail: StencilOp::Replace, compare: CompareOp::Always, read_mask: 0xff, write_mask: 0xff };
    let ds = DepthStencil { test: depth.is_some(), write: depth.is_some(), compare: CompareOp::Always, stencil: stencil.is_some(), faces: [face; 2] };
    e.setRenderPipelineState(&pipeline);
    e.setDepthStencilState(Some(&depth_stencil_state(&ds)));
    e.setStencilReferenceValue(stencil.unwrap_or(0));
    e.setCullMode(MTLCullMode::None);
    e.setDepthBias_slopeScale_clamp(0.0, 0.0, 0.0);
    e.setDepthClipMode(MTLDepthClipMode::Clamp);
    e.setTriangleFillMode(MTLTriangleFillMode::Fill);
    for rc in rects {
        let sc = scissor(rc, w, h);
        if sc.width == 0 || sc.height == 0 {
            continue;
        }
        e.setViewport(MTLViewport { originX: sc.x as f64, originY: sc.y as f64, width: sc.width as f64, height: sc.height as f64, znear: 0.0, zfar: 1.0 });
        e.setScissorRect(sc);
        unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
    }
    r.gfx.dirty = true;
    r.gfx.applied = None;
}

pub(super) fn clear_attachments(r: &mut Rec, clears: &[ClearAttachment], rects: &[Rect]) {
    let Some(e) = open(r) else {
        once!("metal: clear_attachments outside a render pass; ignored");
        return;
    };
    clear_quads(r, &e, clears, rects);
}

// ---- draws -----------------------------------------------------------------------------------------

/// A draw as the contract gives it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Call {
    Direct { count: u32, instances: u32, first: u32, vertex_offset: i32, first_instance: u32, indexed: bool },
    /// `max` draws from `args` (`stride` apart), or as many as the count in `count` (at most
    /// `max`).
    Indirect { args: (Buffer, u64), stride: u32, max: u32, count: Option<(Buffer, u64)>, indexed: bool },
}

/// Draws and vertices per route (`DS_METAL_ROUTE_STATS=1`): logged every 5 s.
pub(super) fn route_stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_METAL_ROUTE_STATS").is_ok_and(|v| v == "1"))
}

/// Render encoders opened (`DS_METAL_ROUTE_STATS=1`): a pass's first, and reopened ones (after
/// compute work inside the pass), each reopening loading and storing its attachments again.
fn note_pass(first: bool, pixels: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static P: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    P[first as usize].fetch_add(1, Relaxed);
    if !first {
        P[2].fetch_add(pixels as u64, Relaxed);
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now >= last + 5 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let v: Vec<u64> = P.iter().map(|a| a.swap(0, Relaxed)).collect();
        crate::warn!("metal passes (5 s): {} begun, {} reopened ({} Mpixel-attachments reloaded)", v[1], v[0], v[2] >> 20);
    }
}

fn note_route(route: &Route, call: &Call) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    // Per route (vertex, rect, mesh): direct draws, vertices × instances, indirect draws.
    static S: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    static LAST: AtomicU64 = AtomicU64::new(0);
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    let k = match route { Route::Vertex => 0, Route::Rect => 3, Route::Mesh { .. } | Route::Ngg { .. } => 6 };
    match *call {
        Call::Direct { count, instances, .. } => {
            S[k].fetch_add(1, Relaxed);
            S[k + 1].fetch_add(count as u64 * instances.max(1) as u64, Relaxed);
        }
        Call::Indirect { max, .. } => {
            S[k + 2].fetch_add(max as u64, Relaxed);
        }
    }
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now >= last + 5 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let v: Vec<u64> = S.iter().map(|a| a.swap(0, Relaxed)).collect();
        crate::warn!(
            "metal routes (5 s): vertex {} draws {} verts {} indirect; rect {} {} {}; mesh {} draws {} verts {} indirect",
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]
        );
    }
}

/// The kernels draws run first (module documentation).
fn draw_kernels() -> Result<&'static [Compiled; 6], String> {
    static K: OnceLock<Result<[Compiled; 6], String>> = OnceLock::new();
    K.get_or_init(|| {
        let src = "#include <metal_stdlib>\nusing namespace metal;\n\
            // Indirect draw arguments up to a count: a.x stride (words), a.y draws, a.z words per draw.\n\
            kernel void count_args(device const uint* src [[buffer(0)]], device const uint* cnt [[buffer(1)]], device uint* dst [[buffer(2)]], constant uint4& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n\
                if (i >= a.y) return;\n\
                uint n = min(cnt[0], a.y);\n\
                for (uint w = 0; w < a.z; w++) dst[i * a.z + w] = i < n ? src[i * a.x + w] : 0u;\n\
            }\n\
            // Mesh draws from indirect arguments: a.x stride (words), a.y draws, a.z indexed, a.w the\n\
            // description's flags; b.x a count is given, b.y added to the first index. Per draw, 8 words:\n\
            // the description (5) and the threadgroup counts (3).\n\
            kernel void mesh_args(device const uint* src [[buffer(0)]], device const uint* cnt [[buffer(1)]], device uint* dst [[buffer(2)]], constant uint4& a [[buffer(3)]], constant uint4& b [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n\
                if (i >= a.y) return;\n\
                uint n = b.x != 0u ? min(cnt[0], a.y) : a.y;\n\
                device const uint* s = src + i * a.x;\n\
                uint count = s[0], inst = s[1], first = s[2], voff = 0u, finst;\n\
                if (a.z != 0u) { first += b.y; voff = s[3]; finst = s[4]; } else { finst = s[3]; }\n\
                uint topo = (a.w >> 2) & 3u;\n\
                uint prims = topo == 0u ? count / 3u : (count >= 3u ? count - 2u : 0u);\n\
                if (i >= n) { prims = 0u; inst = 0u; }\n\
                device uint* d = dst + i * 8u;\n\
                d[0] = prims; d[1] = first; d[2] = voff; d[3] = a.w; d[4] = finst;\n\
                d[5] = (prims + 31u) / 32u; d[6] = inst; d[7] = 1u;\n\
            }\n\
            // A triangle fan's indices as a list: a.x first index, a.y triangles, a.z index size (1 16-bit,\n\
            // 2 32-bit).\n\
            static inline uint fan_index(device const uint* idx, uint size, uint n) {\n\
                return size == 1u ? (idx[n >> 1] >> ((n & 1u) * 16u)) & 0xffffu : idx[n];\n\
            }\n\
            // An indexed strip or fan with primitive restart as a triangle list (32-bit indices): a.x\n\
            // first index, a.y indices, a.z index size, a.w 1 strip, 2 fan. One thread walks the indices\n\
            // (a restart starts a new strip or fan, its winding from its own first triangle); the list\n\
            // has a triangle per strip position, those past the last made degenerate.\n\
            kernel void restart_list(device const uint* idx [[buffer(0)]], device uint* dst [[buffer(2)]], constant uint4& a [[buffer(3)]], uint t [[thread_position_in_grid]]) {\n\
                if (t != 0u) return;\n\
                uint restart = a.z == 1u ? 0xffffu : 0xffffffffu;\n\
                uint out = 0u, run = 0u, v0 = 0u, v1 = 0u, center = 0u;\n\
                for (uint i = 0u; i < a.y; i++) {\n\
                    uint v = fan_index(idx, a.z, a.x + i);\n\
                    if (v == restart) { run = 0u; continue; }\n\
                    if (a.w == 2u) {\n\
                        if (run == 0u) center = v;\n\
                        else if (run >= 2u) { dst[out * 3u] = v1; dst[out * 3u + 1u] = v; dst[out * 3u + 2u] = center; out++; }\n\
                        v1 = v;\n\
                    } else {\n\
                        if (run >= 2u) {\n\
                            bool odd = ((run - 2u) & 1u) != 0u;\n\
                            dst[out * 3u] = odd ? v1 : v0; dst[out * 3u + 1u] = odd ? v0 : v1; dst[out * 3u + 2u] = v; out++;\n\
                        }\n\
                        v0 = v1; v1 = v;\n\
                    }\n\
                    run++;\n\
                }\n\
                uint total = a.y >= 2u ? a.y - 2u : 0u;\n\
                for (; out < total; out++) { dst[out * 3u] = 0u; dst[out * 3u + 1u] = 0u; dst[out * 3u + 2u] = 0u; }\n\
            }\n\
            kernel void fan_list(device const uint* idx [[buffer(0)]], device uint* dst [[buffer(2)]], constant uint4& a [[buffer(3)]], uint t [[thread_position_in_grid]]) {\n\
                if (t >= a.y) return;\n\
                dst[t * 3u] = fan_index(idx, a.z, a.x + t + 1u);\n\
                dst[t * 3u + 1u] = fan_index(idx, a.z, a.x + t + 2u);\n\
                dst[t * 3u + 2u] = fan_index(idx, a.z, a.x);\n\
            }\n\
            // Indirect draws of rect lists and triangle fans as Metal's (`indirect_shapes`). p[0]: x stride\n\
            // (words), y draws, z indexed, w 0 rect list, 1 fan; p[1]: x a count is given, y indices before\n\
            // the bound offset in its word, z index size (1 16-bit, 2 32-bit), w triangles a fan may have.\n\
            static inline void ind_draw(device const uint* src, device const uint* cnt, constant uint4* p, uint i, thread uint& count, thread uint& inst, thread uint& first, thread uint& voff, thread uint& finst) {\n\
                uint n = p[1].x != 0u ? min(cnt[0], p[0].y) : p[0].y;\n\
                device const uint* s = src + i * p[0].x;\n\
                count = s[0]; inst = s[1]; first = s[2]; voff = 0u;\n\
                if (p[0].z != 0u) { voff = s[3]; finst = s[4]; } else { finst = s[3]; }\n\
                if (i >= n) { count = 0u; inst = 0u; }\n\
            }\n\
            // Per draw 8 words: a rect list's non-indexed arguments (six vertices a rect) and its RectDraw\n\
            // description; a fan's indexed arguments (its list: the fan pattern, or `indirect_fans`').\n\
            kernel void indirect_args(device const uint* src [[buffer(0)]], device const uint* cnt [[buffer(1)]], device uint* dst [[buffer(2)]], constant uint4* p [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n\
                if (i >= p[0].y) return;\n\
                uint count, inst, first, voff, finst;\n\
                ind_draw(src, cnt, p, i, count, inst, first, voff, finst);\n\
                device uint* d = dst + i * 8u;\n\
                bool ix = p[0].z != 0u;\n\
                if (p[0].w == 0u) {\n\
                    d[0] = count / 3u * 6u; d[1] = inst; d[2] = 0u; d[3] = finst;\n\
                    d[4] = ix ? first + p[1].y : first; d[5] = ix ? p[1].z : 0u; d[6] = ix ? voff : 0u; d[7] = 0u;\n\
                } else {\n\
                    uint tris = min(count >= 3u ? count - 2u : 0u, p[1].w);\n\
                    d[0] = tris * 3u; d[1] = inst; d[2] = ix ? i * p[1].w * 3u : 0u; d[3] = ix ? voff : first; d[4] = finst;\n\
                    d[5] = 0u; d[6] = 0u; d[7] = 0u;\n\
                }\n\
            }\n\
            // Indexed fans' lists (32-bit indices): thread g makes triangle g % p[1].w of draw g / p[1].w.\n\
            kernel void indirect_fans(device const uint* src [[buffer(0)]], device const uint* cnt [[buffer(1)]], device uint* dst [[buffer(2)]], constant uint4* p [[buffer(3)]], device const uint* idx [[buffer(4)]], uint g [[thread_position_in_grid]]) {\n\
                uint cap = p[1].w, i = g / cap, t = g % cap;\n\
                if (i >= p[0].y) return;\n\
                uint count, inst, first, voff, finst;\n\
                ind_draw(src, cnt, p, i, count, inst, first, voff, finst);\n\
                if (t >= min(count >= 3u ? count - 2u : 0u, cap)) return;\n\
                uint at = first + p[1].y;\n\
                dst[g * 3u] = fan_index(idx, p[1].z, at + t + 1u);\n\
                dst[g * 3u + 1u] = fan_index(idx, p[1].z, at + t + 2u);\n\
                dst[g * 3u + 2u] = fan_index(idx, p[1].z, at);\n\
            }\n";
        let l = lib(src, "count_args", "draw kernels")?;
        let k = |name: &str| -> Result<Compiled, String> {
            let state = device().dev.newComputePipelineStateWithFunction_error(&*function(&l, name)?).map_err(|e| format!("{name}: {}", e.localizedDescription()))?;
            Ok(Compiled { simd: 32, state, layout: Default::default(), local: MTLSize { width: 64, height: 1, depth: 1 }, push_constants: false, dispatch_base: false })
        };
        Ok([k("count_args")?, k("mesh_args")?, k("fan_list")?, k("restart_list")?, k("indirect_args")?, k("indirect_fans")?])
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Runs kernel `k` for `n` threads with buffers 0-4 at these addresses (0: unbound), in a compute
/// encoder (ending the pass's render encoder); later encoders wait for it.
fn prepass(r: &mut Rec, k: &Compiled, n: u32, bufs: [u64; 5]) {
    let e = r.compute();
    for (i, a) in bufs.iter().enumerate() {
        // (Every buffer the kernel declares is bound: the unused ones to the null buffer.)
        unsafe { r.table.setAddress_atIndex(if *a != 0 { *a } else { nulls().gpu }, i) };
    }
    e.setComputePipelineState(&k.state);
    e.dispatchThreads_threadsPerThreadgroup(MTLSize { width: n.max(1) as usize, height: 1, depth: 1 }, k.local);
    r.barred |= MTLStages::Dispatch;
}

fn words4(v: [u32; 4]) -> [u8; 16] {
    let mut b = [0u8; 16];
    for (i, x) in v.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    b
}

/// The bound index buffer: its address (at the bound offset), bytes left, Metal type and size.
fn index_buffer(s: &GfxState) -> Option<(u64, usize, MTLIndexType, u32)> {
    let (buf, off, ty) = s.index?;
    let a = buffer_gpu_address(buf);
    if a == 0 {
        return None;
    }
    let len = buffer_obj(buf).map_or(0, |b| b.length()).saturating_sub(off as usize);
    Some(match ty {
        IndexType::U16 => (a + off, len, MTLIndexType::UInt16, 2),
        IndexType::U32 => (a + off, len, MTLIndexType::UInt32, 4),
    })
}

/// The bound index buffer as the 32-bit words the mesh stage and the fan kernel read: the word
/// address at or below the bound offset, and the indices before the offset in that word.
fn index_words(s: &GfxState) -> Option<(u64, u32, u32)> {
    let (a, _, _, size) = index_buffer(s)?;
    let skip = ((a % 4) / size as u64) as u32;
    Some((a - a % 4, skip, if size == 2 { 1 } else { 2 }))
}

/// Triangles a fan drawn indirectly may have (more are left out): the fan pattern's, and the most
/// an indexed fan's list holds for all of one call's draws.
const FAN_TRIS: u32 = 1 << 16;

/// The fan pattern: triangle t (t + 1, t + 2, 0), 32-bit, for fans without indices drawn
/// indirectly (the draw's first vertex its base vertex).
fn fan_pattern() -> u64 {
    static P: OnceLock<u64> = OnceLock::new();
    *P.get_or_init(|| {
        let b = Metal::create_buffer(FAN_TRIS as u64 * 12, BufUsage::INDEX | BufUsage::STORAGE, Placement::Host).expect("Metal: fan pattern");
        let idx: Vec<u32> = (0..FAN_TRIS).flat_map(|t| [t + 1, t + 2, 0]).collect();
        unsafe { std::ptr::copy_nonoverlapping(idx.as_ptr() as *const u8, b.ptr, idx.len() * 4) };
        let a = buffer_gpu_address(b.buffer);
        // (Kept for the process.)
        std::mem::forget(b);
        a
    })
}

/// Indirect draws of rect lists or triangle fans made Metal's (`indirect_shapes`): per draw 32
/// bytes at `args` (`indirect_args`), and the 32-bit list fans are drawn from with its length.
#[derive(Clone, Copy)]
struct Shapes {
    args: u64,
    index_words: u64,
    fan_list: Option<(u64, usize)>,
}

/// Kernels turn the indirect draws of a rect-list pipeline or of triangle fans, whose counts only
/// the GPU knows, into Metal draws: a rect list's six vertices a rect with its description, a fan
/// an indexed list (the fan pattern, or a list made from the draw's indices, `indirect_fans`).
#[allow(clippy::too_many_arguments)]
fn indirect_shapes(r: &mut Rec, rect: bool, args: (Buffer, u64), stride: u32, max: u32, count: Option<(Buffer, u64)>, indexed: bool, ib: Option<(u64, usize, MTLIndexType, u32)>) -> Option<Shapes> {
    let k = draw_kernels().ok()?;
    let src = buffer_gpu_address(args.0);
    if src == 0 || max == 0 {
        return None;
    }
    let cnt = count.map_or(0, |c| buffer_gpu_address(c.0) + c.1);
    let (words, skip, size) = if indexed { index_words(&r.gfx)? } else { (nulls().gpu, 0, 0) };
    let cap = match (rect, ib) {
        (true, _) => 0,
        (false, Some((_, len, _, bytes))) => (FAN_TRIS / max).min((len / bytes as usize).saturating_sub(2) as u32).max(1),
        (false, None) => FAN_TRIS,
    };
    let out = r.ring.alloc(max as u64 * 32, RING_ALIGN);
    let mut p = [0u8; 32];
    p[..16].copy_from_slice(&words4([stride / 4, max, indexed as u32, !rect as u32]));
    p[16..].copy_from_slice(&words4([count.is_some() as u32, skip, size, cap]));
    let p = r.ring.write(&p);
    prepass(r, &k[4], max, [src + args.1, cnt, out.gpu, p.gpu, 0]);
    let fan_list = match (rect, indexed) {
        (true, _) => None,
        (false, false) => Some((fan_pattern(), FAN_TRIS as usize * 12)),
        (false, true) => {
            let len = max as u64 * cap as u64 * 12;
            let list = r.ring.alloc(len, RING_ALIGN);
            prepass(r, &k[5], max * cap, [src + args.1, cnt, list.gpu, p.gpu, words]);
            Some((list.gpu, len as usize))
        }
    };
    Some(Shapes { args: out.gpu, index_words: words, fan_list })
}

pub(super) fn draw(r: &mut Rec, call: Call) {
    draw_once(r, call);
    if let Some(g) = r.gfx.pipeline.clone().filter(|g| g.notes.is_some() && r.pass.is_some()) {
        let geometry = match call {
            Call::Direct { count, .. } => count as u64,
            Call::Indirect { .. } => 0,
        };
        notes::follow(r, &g, geometry, |r| draw_once(r, call));
    }
}

fn draw_once(r: &mut Rec, call: Call) {
    let Some(g) = r.gfx.pipeline.clone() else {
        once!("metal: draw without a graphics pipeline; skipped");
        return;
    };
    if route_stats_on() {
        note_route(&g.route, &call);
    }
    if r.pass.is_none() {
        once!("metal: draw outside a render pass; skipped");
        return;
    }
    if r.gfx.cull == CullMode::FrontAndBack {
        return;
    }
    if r.gfx.discard {
        once!("metal: draws with rasterizer discard are skipped (Metal bakes it into the pipeline)");
        return;
    }
    let topology = match (g.class, r.gfx.topology) {
        (Topology::TriangleList, Topology::PointList | Topology::LineList | Topology::LineStrip) | (_, Topology::PatchList) => {
            once!("metal: draw topology {:?} for a {:?} pipeline; skipped", r.gfx.topology, g.class);
            return;
        }
        (_, t) => t,
    };
    let mut g = g;
    let mut picked = false;
    if let Route::Mesh { draw_binding } = g.route {
        // (A vertex pipeline in its place: right for lists, `rdna::translate::corners`.)
        if let Some(other) = pick(&g, &call, topology) {
            if r.gfx.applied.is_some_and(|a| a.pipeline != &*other as *const Gfx) {
                r.gfx.dirty = true;
            }
            g = other;
            picked = true;
            #[cfg(test)]
            quiet::VERTEX.set(quiet::VERTEX.get() + (g.route == Route::Vertex) as u32);
        } else if r.gfx.applied.is_some_and(|a| a.pipeline != &*g as *const Gfx) {
            r.gfx.dirty = true;
        }
        if g.route != Route::Vertex {
            return mesh_draw(r, &g, call, topology, draw_binding);
        }
    }
    if let Route::Ngg { .. } = g.route {
        once!("metal: a vertex draw of an NGG mesh pipeline (drawn by draw_mesh_tasks); skipped");
        return;
    }
    let indexed = match call {
        Call::Direct { indexed, .. } | Call::Indirect { indexed, .. } => indexed,
    };
    let ib = if indexed {
        match index_buffer(&r.gfx) {
            Some(i) => Some(i),
            None => {
                once!("metal: indexed draw without an index buffer; skipped");
                return;
            }
        }
    } else {
        None
    };
    // Work in compute encoders first (the pass's encoder ends and reopens).
    let mut fan = None;
    let mut counted = None;
    let mut shapes = None;
    match call {
        Call::Direct { count, first, indexed: true, .. } if topology == Topology::TriangleFan => {
            let Ok(k) = draw_kernels() else { return };
            let tris = count.saturating_sub(2);
            let Some((words, skip, size)) = index_words(&r.gfx) else { return };
            let out = r.ring.alloc(tris as u64 * 12, RING_ALIGN);
            let a = r.ring.write(&words4([first + skip, tris, size, 0]));
            prepass(r, &k[2], tris, [words, 0, out.gpu, a.gpu, 0]);
            fan = Some((out.gpu, tris));
        }
        Call::Indirect { args, stride, max, count, indexed } if g.route == Route::Rect || topology == Topology::TriangleFan => {
            shapes = indirect_shapes(r, g.route == Route::Rect, args, stride, max, count, indexed, ib);
            if shapes.is_none() {
                return;
            }
        }
        Call::Indirect { args, stride, max, count: Some(cnt), indexed } => {
            let Ok(k) = draw_kernels() else { return };
            let (src, cnt) = (buffer_gpu_address(args.0) + args.1, buffer_gpu_address(cnt.0) + cnt.1);
            let per = if indexed { 5 } else { 4 };
            let out = r.ring.alloc(max as u64 * per * 4, RING_ALIGN);
            let a = r.ring.write(&words4([stride / 4, max, per as u32, 0]));
            prepass(r, &k[0], max, [src, cnt, out.gpu, a.gpu, 0]);
            counted = Some((out.gpu, per as u32 * 4));
        }
        _ => {}
    }
    let g = if picked { g } else { pick(&g, &call, topology).unwrap_or(g) };
    if r.gfx.applied.is_some_and(|a| a.pipeline != Arc::as_ptr(&g)) {
        r.gfx.dirty = true;
    }
    let Some(e) = open(r) else { return };
    apply(r, &e, &g);
    bind_args(r, &g, &[]);
    let prim = state::primitive(if topology == Topology::TriangleFan { Topology::TriangleList } else { topology }).unwrap();
    match call {
        Call::Direct { count, instances, first, vertex_offset, first_instance, .. } => {
            if count == 0 || instances == 0 {
                return;
            }
            if g.route == Route::Rect {
                let rects = count / 3;
                let (addr, size, base) = match ib {
                    Some((a, _, _, s)) => {
                        let (w, skip, sz) = index_words(&r.gfx).unwrap();
                        let _ = (a, s);
                        (w, (sz, skip), vertex_offset)
                    }
                    None => (nulls().gpu, (0, 0), 0),
                };
                let d = r.ring.write(&words4([first + size.1, size.0, base as u32, 0]));
                unsafe {
                    r.vtable.setAddress_atIndex(d.gpu, 2);
                    r.vtable.setAddress_atIndex(addr, 3);
                    e.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(MTLPrimitiveType::Triangle, 0, rects as usize * 6, instances as usize, first_instance as usize);
                }
                return;
            }
            if let Some((list, tris)) = fan {
                unsafe { e.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(MTLPrimitiveType::Triangle, tris as usize * 3, MTLIndexType::UInt32, list, tris as usize * 12, instances as usize, vertex_offset as isize, first_instance as usize) };
                return;
            }
            if topology == Topology::TriangleFan {
                // A fan without indices: its list made here.
                let tris = count.saturating_sub(2);
                let mut idx = Vec::with_capacity(tris as usize * 12);
                for t in 0..tris {
                    for v in [first + t + 1, first + t + 2, first] {
                        idx.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let a = r.ring.write(&idx);
                unsafe { e.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(prim, tris as usize * 3, MTLIndexType::UInt32, a.gpu, idx.len(), instances as usize, 0, first_instance as usize) };
                return;
            }
            match ib {
                Some((a, len, ty, size)) => unsafe {
                    let skip = first as u64 * size as u64;
                    e.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(prim, count as usize, ty, a + skip, len.saturating_sub(skip as usize), instances as usize, vertex_offset as isize, first_instance as usize)
                },
                None => unsafe { e.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(prim, first as usize, count as usize, instances as usize, first_instance as usize) },
            }
        }
        Call::Indirect { max, .. } if shapes.is_some() => {
            let s: Shapes = shapes.unwrap();
            for i in 0..max as u64 {
                let at = s.args + i * 32;
                match s.fan_list {
                    None => unsafe {
                        r.vtable.setAddress_atIndex(at + 16, 2);
                        r.vtable.setAddress_atIndex(s.index_words, 3);
                        e.drawPrimitives_indirectBuffer(MTLPrimitiveType::Triangle, at);
                    },
                    Some((list, len)) => unsafe { e.drawIndexedPrimitives_indexType_indexBuffer_indexBufferLength_indirectBuffer(MTLPrimitiveType::Triangle, MTLIndexType::UInt32, list, len, at) },
                }
            }
        }
        Call::Indirect { args, stride, max, .. } => {
            let (base, step) = match counted {
                Some(c) => c,
                None => (buffer_gpu_address(args.0) + args.1, stride),
            };
            if base == 0 {
                return;
            }
            for i in 0..max as u64 {
                let at = base + i * step as u64;
                match ib {
                    Some((a, len, ty, _)) => unsafe { e.drawIndexedPrimitives_indexType_indexBuffer_indexBufferLength_indirectBuffer(prim, ty, a, len, at) },
                    None => e.drawPrimitives_indirectBuffer(prim, at),
                }
            }
        }
    }
}

/// The argument buffers (vertex or mesh stage, pixel stage) and push constants of a draw.
/// What a draw means for the order of geometry work (`geometry_fence`): later passes' geometry waits
/// for what its shaders write, and its own for the images earlier passes drew when it reads any.
fn order_geometry(r: &mut Rec, g: &Gfx) {
    r.wrote |= g.wrote;
    if g.vimages && !r.geometry_waits && super::geometry_fence().is_some() {
        r.geometry_waits = true;
        if let Enc::Render(e) = &r.enc {
            e.barrierAfterQueueStages_beforeStages_visibilityOptions(super::ALL_STAGES, super::GEOMETRY_STAGES, super::visibility());
            super::GEOMETRY_WAITS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn bind_args(r: &mut Rec, g: &Gfx, extra: &[(u32, u64)]) {
    order_geometry(r, g);
    if let Some(a) = write_args(&mut r.ring, &g.vlayout, &r.gfx.binds, extra) {
        unsafe { r.vtable.setAddress_atIndex(a, shader::ARGUMENT_BUFFER_INDEX as usize) };
    }
    if let Some(a) = write_args(&mut r.ring, &g.flayout, &r.gfx.binds, &[]) {
        unsafe { r.ftable.setAddress_atIndex(a, shader::ARGUMENT_BUFFER_INDEX as usize) };
    }
    if g.vpush || g.fpush {
        let push = r.push;
        let a = r.ring.write(&push);
        unsafe {
            r.vtable.setAddress_atIndex(a.gpu, shader::PUSH_CONSTANT_INDEX as usize);
            r.ftable.setAddress_atIndex(a.gpu, shader::PUSH_CONSTANT_INDEX as usize);
        }
    }
}

/// An indexed strip or fan with primitive restart on a mesh pipeline: a kernel makes the triangle
/// list (`restart_list`), drawn as an indexed list.
fn mesh_restart_draw(r: &mut Rec, g: &Gfx, draw_binding: u32, topo: u32, [count, instances, first, first_instance]: [u32; 4], vertex_offset: i32) {
    let prims = count.saturating_sub(2);
    if prims == 0 || instances == 0 {
        return;
    }
    let (Ok(k), Some((words, skip, size))) = (draw_kernels(), index_words(&r.gfx)) else { return };
    let list = r.ring.alloc(prims as u64 * 12, RING_ALIGN);
    let a = r.ring.write(&words4([first + skip, count, size, topo]));
    prepass(r, &k[3], 1, [words, 0, list.gpu, a.gpu, 0]);
    let mut desc = [0u8; 32];
    // (A list of 32-bit indices: flags 2.)
    for (i, v) in [prims, 0, vertex_offset as u32, 2, first_instance].iter().enumerate() {
        desc[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let d = r.ring.write(&desc);
    let Some(e) = open(r) else { return };
    apply(r, &e, g);
    bind_args(r, g, &[(draw_binding, d.gpu), (draw_binding + 1, list.gpu)]);
    let groups = prims.div_ceil(rdna::translate::mesh::TRIS_PER_GROUP);
    let one = MTLSize { width: 1, height: 1, depth: 1 };
    e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(MTLSize { width: groups as usize, height: instances as usize, depth: 1 }, one, MTLSize { width: MESH_THREADS, height: 1, depth: 1 });
}

/// How `draw_mesh` gets its threadgroup counts.
#[derive(Clone, Copy)]
pub(super) enum MeshCall {
    Direct([u32; 3]),
    /// `count` records of (x, y, z) words, `stride` bytes apart, at this buffer's offset.
    Indirect { args: (Buffer, u64), count: u32, stride: u32 },
}

/// A draw of an NGG mesh pipeline (`Route::Ngg`): (x, y, z) threadgroups of the stage's size.
pub(super) fn draw_mesh(r: &mut Rec, call: MeshCall) {
    draw_mesh_once(r, call);
    if let Some(g) = r.gfx.pipeline.clone().filter(|g| g.notes.is_some() && r.pass.is_some()) {
        notes::follow(r, &g, 0, |r| draw_mesh_once(r, call));
    }
}

fn draw_mesh_once(r: &mut Rec, call: MeshCall) {
    let Some(g) = r.gfx.pipeline.clone() else {
        once!("metal: mesh draw without a graphics pipeline; skipped");
        return;
    };
    let Route::Ngg { threads } = g.route else {
        once!("metal: mesh draw of a {:?} pipeline; skipped", g.route);
        return;
    };
    if r.pass.is_none() {
        once!("metal: mesh draw outside a render pass; skipped");
        return;
    }
    if r.gfx.cull == CullMode::FrontAndBack {
        return;
    }
    if r.gfx.discard {
        once!("metal: draws with rasterizer discard are skipped (Metal bakes it into the pipeline)");
        return;
    }
    if route_stats_on() {
        let n = match call {
            MeshCall::Direct([x, y, z]) => Call::Direct { count: x * y * z, instances: 1, first: 0, vertex_offset: 0, first_instance: 0, indexed: false },
            MeshCall::Indirect { count, .. } => Call::Indirect { args: (Buffer::default(), 0), stride: 0, max: count, count: None, indexed: false },
        };
        note_route(&g.route, &n);
    }
    let tg = MTLSize { width: threads as usize, height: 1, depth: 1 };
    let one = MTLSize { width: 1, height: 1, depth: 1 };
    match call {
        MeshCall::Direct([x, y, z]) => {
            if x == 0 || y == 0 || z == 0 {
                return;
            }
            let Some(e) = open(r) else { return };
            apply(r, &e, &g);
            bind_args(r, &g, &[]);
            e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(MTLSize { width: x as usize, height: y as usize, depth: z as usize }, one, tg);
        }
        MeshCall::Indirect { args, count, stride } => {
            let a = buffer_gpu_address(args.0);
            if a == 0 || count == 0 {
                return;
            }
            let Some(e) = open(r) else { return };
            apply(r, &e, &g);
            bind_args(r, &g, &[]);
            // (VK_EXT_mesh_shader's records are Metal's: three threadgroup counts.)
            for i in 0..count as u64 {
                e.drawMeshThreadgroupsWithIndirectBuffer_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(a + args.1 + i * stride as u64, one, tg);
            }
        }
    }
}

/// The state to draw `call` with in place of `g` (`quiet::pick`).
fn pick(g: &Arc<Gfx>, call: &Call, topology: Topology) -> Option<Arc<Gfx>> {
    let other = match *call {
        Call::Direct { count, instances, .. } => quiet::pick(g, count as u64 * instances as u64, count as u64),
        // (Counts only the GPU knows: such draws report in turn.)
        Call::Indirect { max, .. } => quiet::pick(g, max as u64 * 256, 0),
    }?;
    // (In a mesh stage's place only for lists: vertex 0 of a strip's odd triangles isn't its first.)
    (matches!(g.route, Route::Vertex | Route::Rect) || other.route != Route::Vertex || topology == Topology::TriangleList).then_some(other)
}

/// A draw of a mesh pipeline: mesh threadgroups of 32 triangles, one instance per Y.
fn mesh_draw(r: &mut Rec, g: &Gfx, call: Call, topology: Topology, draw_binding: u32) {
    let topo = match topology {
        Topology::TriangleList => 0u32,
        Topology::TriangleStrip => 1,
        Topology::TriangleFan => 2,
        t => {
            once!("metal: mesh pipeline draw of {t:?}; skipped");
            return;
        }
    };
    let indexed = match call {
        Call::Direct { indexed, .. } | Call::Indirect { indexed, .. } => indexed,
    };
    // Primitive restart in an indexed strip or fan: resolved into a triangle list first.
    if topo != 0 && indexed && r.gfx.restart {
        match call {
            Call::Direct { count, instances, first, vertex_offset, first_instance, .. } => return mesh_restart_draw(r, g, draw_binding, topo, [count, instances, first, first_instance], vertex_offset),
            Call::Indirect { .. } => once!("metal: primitive restart in indirect strips through the mesh route is not resolved; drawn without it"),
        }
    }
    let (words, skip, flags) = if indexed {
        match index_words(&r.gfx) {
            Some((w, skip, size)) => (w, skip, size | (topo << 2)),
            None => {
                once!("metal: indexed draw without an index buffer; skipped");
                return;
            }
        }
    } else {
        (nulls().gpu, 0, topo << 2)
    };
    let tg = MTLSize { width: MESH_THREADS, height: 1, depth: 1 };
    let one = MTLSize { width: 1, height: 1, depth: 1 };
    match call {
        Call::Direct { count, instances, first, vertex_offset, first_instance, .. } => {
            let prims = if topo == 0 { count / 3 } else { count.saturating_sub(2) };
            if prims == 0 || instances == 0 {
                return;
            }
            let mut desc = [0u8; 32];
            for (i, v) in [prims, first + skip, vertex_offset as u32, flags, first_instance].iter().enumerate() {
                desc[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            let d = r.ring.write(&desc);
            let Some(e) = open(r) else { return };
            apply(r, &e, g);
            bind_args(r, g, &[(draw_binding, d.gpu), (draw_binding + 1, words)]);
            let groups = prims.div_ceil(rdna::translate::mesh::TRIS_PER_GROUP);
            e.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(MTLSize { width: groups as usize, height: instances as usize, depth: 1 }, one, tg);
        }
        Call::Indirect { args, stride, max, count, indexed } => {
            let Ok(k) = draw_kernels() else { return };
            let src = buffer_gpu_address(args.0) + args.1;
            let cnt = count.map_or(0, |c| buffer_gpu_address(c.0) + c.1);
            let out = r.ring.alloc(max as u64 * 32, RING_ALIGN);
            let a = r.ring.write(&words4([stride / 4, max, indexed as u32, flags]));
            let b = r.ring.write(&words4([count.is_some() as u32, skip, 0, 0]));
            prepass(r, &k[1], max, [src, cnt, out.gpu, a.gpu, b.gpu]);
            let Some(e) = open(r) else { return };
            apply(r, &e, g);
            for i in 0..max as u64 {
                let d = out.gpu + i * 32;
                bind_args(r, g, &[(draw_binding, d), (draw_binding + 1, words)]);
                e.drawMeshThreadgroupsWithIndirectBuffer_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(d + 20, one, tg);
            }
        }
    }
}

#[cfg(test)]
mod tests;
