//! SPIR-V stages to Metal Shading Language (SPIRV-Cross), with the argument buffer layout the
//! backend writes for each stage.
//!
//! Bindings: every descriptor of set 0 goes in one argument buffer per stage, bound at
//! `ARGUMENT_BUFFER_INDEX` and written directly by the CPU (GPU addresses of buffers,
//! `gpuResourceID`s of textures and samplers: Metal 3 argument buffers, tier 2). Written that way a
//! member's offset follows the struct's declaration order, not its `[[id]]` (measured on an M4 Max:
//! tools/metal-checks), so the layout is fixed here: the stage's set-0 variables in binding order,
//! 8 bytes per descriptor (arrays: 8 per element), and SPIRV-Cross is given ids in that order and
//! told to keep every declared resource (`force_active_argument_buffer_resources`). Each stage has
//! its own argument buffer (a mesh or vertex stage and a pixel stage declare different resources).
//! Push constants go in `PUSH_CONSTANT_INDEX` (an address in the argument table). Compute stages
//! translated for `vkCmdDispatchBase` read their base workgroup from `DISPATCH_BASE_INDEX` (a
//! `uint3`; SPIRV-Cross adds it to the workgroup and global invocation ids).

use rspirv::dr::Operand;
use rspirv::spirv::{Decoration, Dim, ExecutionModel, Op, StorageClass};
use spirv_cross2::compile::CompilableTarget;
use spirv_cross2::compile::msl::{ArgumentBuffersTier, BindTarget, MslVersion, ResourceBinding};
use spirv_cross2::targets::Msl as MslTarget;
use spirv_cross2::{Compiler, Module};

/// Buffer index of a stage's argument buffer (descriptor set 0).
pub const ARGUMENT_BUFFER_INDEX: u32 = 0;
/// Buffer index of the push constants.
pub const PUSH_CONSTANT_INDEX: u32 = 1;
/// Where the bindings given to the second and later variables of an aliased binding start.
pub const ALIAS_BASE: u32 = 0x1_0000;

/// Buffer index of the base workgroup (`to_msl_with(.., dispatch_base: true)`).
pub const DISPATCH_BASE_INDEX: u32 = 2;
/// MSL 3.1: mesh shaders, argument buffers tier 2 with direct writes; every Apple7+ GPU on macOS 14+.
pub const MSL_VERSION: (u32, u32) = (3, 1);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
    Mesh,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotKind {
    /// A storage buffer: its GPU address.
    Buffer,
    /// A uniform buffer: its GPU address.
    UniformBuffer,
    /// A sampled texture: its `gpuResourceID`.
    Texture,
    /// A read/write texture: its `gpuResourceID`.
    StorageTexture,
    /// A sampler: its `gpuResourceID`.
    Sampler,
}

/// A texture binding's type (for a stand-in where the binding is null).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageShape {
    pub dim: ImageDimKind,
    pub sample: SampleKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ImageDimKind {
    D1,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

/// The component type a texture binding reads or writes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SampleKind {
    Float,
    Uint,
    Sint,
}

/// One binding's place in a stage's argument buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Slot {
    pub binding: u32,
    /// The binding SPIRV-Cross is given for this variable: `binding`, or for the second and later
    /// variables of an aliased binding (several variables on one binding, as Vulkan allows) a
    /// binding of its own from `ALIAS_BASE` (each variable is its own argument buffer member).
    pub spirv_binding: u32,
    pub kind: SlotKind,
    /// Textures: their type.
    pub image: Option<ImageShape>,
    /// Descriptors (array elements).
    pub count: u32,
    /// Byte offset of the first in the argument buffer.
    pub offset: u32,
}

/// A stage's argument buffer.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Layout {
    pub slots: Vec<Slot>,
    /// Bytes.
    pub size: u32,
}

impl Layout {
    pub fn slot(&self, binding: u32) -> Option<&Slot> {
        self.slots.iter().find(|s| s.binding == binding)
    }
}

/// A stage in MSL.
#[derive(Clone, Debug)]
pub struct Msl {
    pub source: String,
    pub stage: Stage,
    /// The entry function's name in `source`.
    pub entry: String,
    pub layout: Layout,
    /// It reads push constants (`PUSH_CONSTANT_INDEX`).
    pub push_constants: bool,
    /// Threads per workgroup (compute stages; LocalSize, or the WorkgroupSize constant).
    pub local_size: [u32; 3],
}

/// The stage and set-0 argument buffer layout of a SPIR-V module.
pub fn reflect(words: &[u32]) -> Result<(Stage, Layout, bool), String> {
    reflect_vars(words).map(|(s, l, p, _)| (s, l, p))
}

/// `reflect`, with each slot's variable id (in slot order).
fn reflect_vars(words: &[u32]) -> Result<(Stage, Layout, bool, Vec<u32>), String> {
    let m = rspirv::dr::load_words(words).map_err(|e| format!("spir-v: {e}"))?;
    let stage = match m.entry_points.first().map(|e| &e.operands[0]) {
        Some(Operand::ExecutionModel(ExecutionModel::Vertex)) => Stage::Vertex,
        Some(Operand::ExecutionModel(ExecutionModel::Fragment)) => Stage::Fragment,
        Some(Operand::ExecutionModel(ExecutionModel::GLCompute)) => Stage::Compute,
        Some(Operand::ExecutionModel(ExecutionModel::MeshEXT)) => Stage::Mesh,
        other => return Err(format!("spir-v: entry point {other:?} not supported")),
    };
    let def = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id));
    let deco = |id: u32, d: Decoration| {
        m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(d)).and_then(|a| a.operands.get(2)).map(|o| o.unwrap_literal_bit32())
    };
    let mut slots: Vec<(Slot, u32)> = Vec::new();
    let mut push_constants = false;
    for v in m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable) {
        let sc = v.operands[0].unwrap_storage_class();
        if sc == StorageClass::PushConstant {
            push_constants = true;
            continue;
        }
        if !matches!(sc, StorageClass::StorageBuffer | StorageClass::Uniform | StorageClass::UniformConstant) {
            continue;
        }
        let id = v.result_id.unwrap();
        if deco(id, Decoration::DescriptorSet).unwrap_or(0) != 0 {
            return Err(format!("spir-v: %{id} in a descriptor set other than 0"));
        }
        let binding = deco(id, Decoration::Binding).ok_or_else(|| format!("spir-v: %{id} without a binding"))?;
        let ptr = def(v.result_type.unwrap()).ok_or("spir-v: variable type")?;
        let mut ty = def(ptr.operands[1].unwrap_id_ref()).ok_or("spir-v: pointee")?;
        let mut count = 1;
        if ty.class.opcode == Op::TypeArray {
            let len = def(ty.operands[1].unwrap_id_ref()).ok_or("spir-v: array length")?;
            count = len.operands[0].unwrap_literal_bit32();
            ty = def(ty.operands[0].unwrap_id_ref()).ok_or("spir-v: element")?;
        } else if ty.class.opcode == Op::TypeRuntimeArray {
            return Err(format!("spir-v: binding {binding} is an unsized array"));
        }
        let mut image = None;
        if ty.class.opcode == Op::TypeImage {
            let arrayed = ty.operands[3].unwrap_literal_bit32() != 0;
            let dim = match (ty.operands[1].unwrap_dim(), arrayed) {
                (Dim::Dim1D, _) => ImageDimKind::D1,
                (Dim::Dim2D, false) => ImageDimKind::D2,
                (Dim::Dim2D, true) => ImageDimKind::D2Array,
                (Dim::Dim3D, _) => ImageDimKind::D3,
                (Dim::DimCube, false) => ImageDimKind::Cube,
                (Dim::DimCube, true) => ImageDimKind::CubeArray,
                (d, _) => return Err(format!("spir-v: binding {binding}: image dim {d:?} not supported")),
            };
            let st = def(ty.operands[0].unwrap_id_ref()).ok_or("spir-v: sampled type")?;
            let sample = match st.class.opcode {
                Op::TypeInt if st.operands[1].unwrap_literal_bit32() != 0 => SampleKind::Sint,
                Op::TypeInt => SampleKind::Uint,
                _ => SampleKind::Float,
            };
            image = Some(ImageShape { dim, sample });
        }
        let kind = match (sc, ty.class.opcode) {
            (StorageClass::StorageBuffer, _) => SlotKind::Buffer,
            // (A BufferBlock-decorated Uniform block is a storage buffer in older SPIR-V.)
            (StorageClass::Uniform, _) if m.annotations.iter().any(|a| a.operands[0] == Operand::IdRef(ty.result_id.unwrap()) && a.operands[1] == Operand::Decoration(Decoration::BufferBlock)) => SlotKind::Buffer,
            (StorageClass::Uniform, _) => SlotKind::UniformBuffer,
            (_, Op::TypeSampler) => SlotKind::Sampler,
            (_, Op::TypeImage) => {
                if ty.operands[1] == Operand::Dim(Dim::DimBuffer) {
                    return Err(format!("spir-v: binding {binding} is a texel buffer"));
                }
                match ty.operands[5].unwrap_literal_bit32() {
                    2 => SlotKind::StorageTexture,
                    _ => SlotKind::Texture,
                }
            }
            (_, op) => return Err(format!("spir-v: binding {binding}: {op:?} not supported")),
        };
        slots.push((Slot { binding, spirv_binding: binding, kind, image, count, offset: 0 }, id));
    }
    // By binding, aliases of one binding in declaration order (a stable sort).
    slots.sort_by_key(|s| s.0.binding);
    let class = |k: SlotKind| match k {
        SlotKind::Buffer | SlotKind::UniformBuffer => "a buffer",
        SlotKind::Texture | SlotKind::StorageTexture => "an image",
        SlotKind::Sampler => "a sampler",
    };
    let mut alias = ALIAS_BASE;
    for i in 1..slots.len() {
        let (prev, cur) = (slots[i - 1].0, slots[i].0);
        if prev.binding == cur.binding {
            // (One descriptor fills every variable of a binding: they must take the same kind of value.)
            if class(prev.kind) != class(cur.kind) {
                return Err(format!("spir-v: binding {} aliased as {} and {}", cur.binding, class(prev.kind), class(cur.kind)));
            }
            slots[i].0.spirv_binding = alias;
            alias += 1;
        }
    }
    let mut at = 0;
    for (s, _) in &mut slots {
        s.offset = at;
        at += 8 * s.count;
    }
    let vars = slots.iter().map(|s| s.1).collect();
    Ok((stage, Layout { slots: slots.into_iter().map(|s| s.0).collect(), size: at }, push_constants, vars))
}

/// Threads per workgroup of a compute stage: its LocalSize execution mode, or the WorkgroupSize
/// built-in constant ([1, 1, 1] when neither is given).
pub fn local_size(words: &[u32]) -> Result<[u32; 3], String> {
    let m = rspirv::dr::load_words(words).map_err(|e| format!("spir-v: {e}"))?;
    let mut size = [1, 1, 1];
    for i in &m.execution_modes {
        if i.operands.get(1) == Some(&Operand::ExecutionMode(rspirv::spirv::ExecutionMode::LocalSize)) {
            for (k, o) in i.operands[2..].iter().take(3).enumerate() {
                size[k] = o.unwrap_literal_bit32();
            }
        }
    }
    let def = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id));
    let wg = m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn)) && a.operands.get(2) == Some(&Operand::BuiltIn(rspirv::spirv::BuiltIn::WorkgroupSize)));
    if let Some(c) = wg.and_then(|a| def(a.operands[0].unwrap_id_ref())).filter(|c| matches!(c.class.opcode, Op::ConstantComposite | Op::SpecConstantComposite)) {
        for (k, o) in c.operands.iter().take(3).enumerate() {
            if let Some(v) = def(o.unwrap_id_ref()) {
                size[k] = v.operands[0].unwrap_literal_bit32();
            }
        }
    }
    Ok(size)
}

/// The MSL of a SPIR-V stage (module documentation).
pub fn to_msl(words: &[u32]) -> Result<Msl, String> {
    to_msl_with(words, false)
}

/// `words` with each aliasing variable's binding replaced by its slot's `spirv_binding` (SPIRV-Cross
/// maps resources by binding, so each variable needs its own).
fn unalias(words: &[u32], layout: &Layout, vars: &[u32]) -> Result<Option<Vec<u32>>, String> {
    if layout.slots.iter().all(|s| s.spirv_binding == s.binding) {
        return Ok(None);
    }
    let mut m = rspirv::dr::load_words(words).map_err(|e| format!("spir-v: {e}"))?;
    for (s, &var) in layout.slots.iter().zip(vars) {
        if s.spirv_binding == s.binding {
            continue;
        }
        let a = m
            .annotations
            .iter_mut()
            .find(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(var) && a.operands[1] == Operand::Decoration(Decoration::Binding))
            .ok_or_else(|| format!("spir-v: %{var}'s binding"))?;
        a.operands[2] = Operand::LiteralBit32(s.spirv_binding);
    }
    use rspirv::binary::Assemble;
    Ok(Some(m.assemble()))
}

/// Image forms the translator emits that SPIR-V (and so SPIRV-Cross's MSL) does not allow, made
/// valid before conversion (None: nothing to change):
/// - Multisampled image types become single-sampled: the runtime makes every image single-sampled
///   (`hal::ImageDesc`), so a multisampled declaration never matches the texture bound (in MSL a
///   `texture2d_ms` over a `texture2d`), and depth-compare samples of one are invalid SPIR-V
///   (Metal: no `spvDepthCast` for `texture2d_ms_array`). Fetches of sample N become fetches of
///   level 0; size queries take level 0.
/// - Explicit gradients with fewer components than the image has dimensions (a 2D or 2D-array
///   instruction's two on a 3D image: invalid SPIR-V, no `gradient3d` from two components) are
///   padded with zeros.
pub fn fix_images(words: &[u32]) -> Result<Option<Vec<u32>>, String> {
    use rspirv::dr::Instruction;
    use rspirv::spirv::ImageOperands;
    let mut m = rspirv::dr::load_words(words).map_err(|e| format!("spir-v: {e}"))?;
    // Image types: id -> (dim, multisampled).
    let mut images: std::collections::HashMap<u32, (Dim, bool)> = Default::default();
    let mut changed = false;
    for i in m.types_global_values.iter_mut().filter(|i| i.class.opcode == Op::TypeImage) {
        let ms = i.operands[4].unwrap_literal_bit32() != 0;
        images.insert(i.result_id.unwrap(), (i.operands[1].unwrap_dim(), ms));
        if ms {
            i.operands[4] = Operand::LiteralBit32(0);
            changed = true;
        }
    }
    let ms_any = changed;
    // Every id's type (globals and function results), and sampled image types' images.
    let mut ty_of: std::collections::HashMap<u32, u32> = Default::default();
    let mut sampled_image: std::collections::HashMap<u32, u32> = Default::default();
    let mut vec_of: std::collections::HashMap<u32, (u32, u32)> = Default::default();
    let mut float32 = None;
    let mut int32 = None;
    for i in &m.types_global_values {
        if let (Some(r), Some(t)) = (i.result_id, i.result_type) {
            ty_of.insert(r, t);
        }
        match i.class.opcode {
            Op::TypeSampledImage => {
                sampled_image.insert(i.result_id.unwrap(), i.operands[0].unwrap_id_ref());
            }
            Op::TypeVector => {
                vec_of.insert(i.result_id.unwrap(), (i.operands[0].unwrap_id_ref(), i.operands[1].unwrap_literal_bit32()));
            }
            Op::TypeFloat if i.operands[0].unwrap_literal_bit32() == 32 => float32 = float32.or(i.result_id),
            Op::TypeInt if i.operands[0].unwrap_literal_bit32() == 32 && i.operands[1].unwrap_literal_bit32() == 1 => int32 = int32.or(i.result_id),
            _ => {}
        }
    }
    for f in &m.functions {
        for b in &f.blocks {
            for i in &b.instructions {
                if let (Some(r), Some(t)) = (i.result_id, i.result_type) {
                    ty_of.insert(r, t);
                }
            }
        }
    }
    let image_of = |id: u32| -> Option<(Dim, bool)> {
        let t = *ty_of.get(&id)?;
        images.get(sampled_image.get(&t).unwrap_or(&t)).copied()
    };
    let mut bound = m.header.as_ref().map_or(1, |h| h.bound);
    let mut new_globals: Vec<Instruction> = Vec::new();
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // Lazily made: an int 0, a float 0, float vectors of 2 and 3.
    let (mut int_zero, mut float_zero, mut fvec): (Option<u32>, Option<u32>, [Option<u32>; 4]) = (None, None, [None; 4]);
    for f in &mut m.functions {
        for b in &mut f.blocks {
            let mut out = Vec::with_capacity(b.instructions.len());
            for mut i in std::mem::take(&mut b.instructions) {
                let op = i.class.opcode;
                let img = |i: &Instruction| i.operands.first().and_then(|o| if let Operand::IdRef(x) = o { image_of(*x) } else { None });
                // (1) Multisampled images, now single-sampled.
                if ms_any && op == Op::ImageFetch && img(&i).is_some_and(|d| d.1) {
                    if let Some(at) = i.operands.iter().position(|o| matches!(o, Operand::ImageOperands(_))) {
                        if let Operand::ImageOperands(mask) = i.operands[at] {
                            if mask.contains(ImageOperands::SAMPLE) {
                                // (The sample operand is the last: SAMPLE is the highest bit fetches use.)
                                let z = *int_zero.get_or_insert_with(|| {
                                    let t = int32.unwrap_or_else(|| {
                                        let t = fresh();
                                        new_globals.push(Instruction::new(Op::TypeInt, None, Some(t), vec![Operand::LiteralBit32(32), Operand::LiteralBit32(1)]));
                                        int32 = Some(t);
                                        t
                                    });
                                    let c = fresh();
                                    new_globals.push(Instruction::new(Op::Constant, Some(t), Some(c), vec![Operand::LiteralBit32(0)]));
                                    c
                                });
                                let rest = mask & !ImageOperands::SAMPLE;
                                i.operands.pop();
                                if rest.contains(ImageOperands::LOD) {
                                    i.operands[at] = Operand::ImageOperands(rest);
                                } else {
                                    // (LOD is the lowest operand bit: its id goes first.)
                                    i.operands[at] = Operand::ImageOperands(rest | ImageOperands::LOD);
                                    i.operands.insert(at + 1, Operand::IdRef(z));
                                }
                            }
                        }
                    }
                }
                if ms_any && op == Op::ImageQuerySize && img(&i).is_some_and(|d| d.1) {
                    let z = *int_zero.get_or_insert_with(|| {
                        let t = int32.unwrap_or_else(|| {
                            let t = fresh();
                            new_globals.push(Instruction::new(Op::TypeInt, None, Some(t), vec![Operand::LiteralBit32(32), Operand::LiteralBit32(1)]));
                            int32 = Some(t);
                            t
                        });
                        let c = fresh();
                        new_globals.push(Instruction::new(Op::Constant, Some(t), Some(c), vec![Operand::LiteralBit32(0)]));
                        c
                    });
                    let mut ops = i.operands.clone();
                    ops.push(Operand::IdRef(z));
                    i = Instruction::new(Op::ImageQuerySizeLod, i.result_type, i.result_id, ops);
                }
                // (2) Gradients short of the image's dimensions.
                if matches!(op, Op::ImageSampleExplicitLod | Op::ImageSampleDrefExplicitLod | Op::ImageSparseSampleExplicitLod | Op::ImageSparseSampleDrefExplicitLod) {
                    let dims = match img(&i).map(|d| d.0) {
                        Some(Dim::Dim1D) => 1,
                        Some(Dim::Dim3D | Dim::DimCube) => 3,
                        Some(_) => 2,
                        None => 0,
                    };
                    let at = i.operands.iter().position(|o| matches!(o, Operand::ImageOperands(_)));
                    if let Some(at) = at {
                        if let Operand::ImageOperands(mask) = i.operands[at] {
                            if mask.contains(ImageOperands::GRAD) {
                                // Operands after the mask in bit order: Bias (no), Lod (no with Grad), Grad dx, dy.
                                for k in [at + 1, at + 2] {
                                    let g = i.operands[k].unwrap_id_ref();
                                    let comps = ty_of.get(&g).and_then(|t| vec_of.get(t)).map_or(1, |v| v.1);
                                    if comps >= dims {
                                        continue;
                                    }
                                    let f32t = float32.ok_or("spir-v: gradients without a float type")?;
                                    let zero = *float_zero.get_or_insert_with(|| {
                                        let c = fresh();
                                        new_globals.push(Instruction::new(Op::Constant, Some(f32t), Some(c), vec![Operand::LiteralBit32(0)]));
                                        c
                                    });
                                    let vt = match fvec[dims as usize] {
                                        Some(t) => t,
                                        None => {
                                            let t = vec_of.iter().find(|(_, v)| **v == (f32t, dims)).map(|(id, _)| *id).unwrap_or_else(|| {
                                                let t = fresh();
                                                new_globals.push(Instruction::new(Op::TypeVector, None, Some(t), vec![Operand::IdRef(f32t), Operand::LiteralBit32(dims)]));
                                                t
                                            });
                                            fvec[dims as usize] = Some(t);
                                            t
                                        }
                                    };
                                    let padded = fresh();
                                    let mut parts = vec![Operand::IdRef(g)];
                                    parts.extend((comps..dims).map(|_| Operand::IdRef(zero)));
                                    out.push(Instruction::new(Op::CompositeConstruct, Some(vt), Some(padded), parts));
                                    i.operands[k] = Operand::IdRef(padded);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                out.push(i);
            }
            b.instructions = out;
        }
    }
    if !changed {
        return Ok(None);
    }
    m.types_global_values.extend(new_globals);
    if let Some(h) = m.header.as_mut() {
        h.bound = bound;
    }
    use rspirv::binary::Assemble;
    Ok(Some(m.assemble()))
}

/// `to_msl`; `dispatch_base`: a compute stage reads its base workgroup from `DISPATCH_BASE_INDEX`.
/// SPIRV-Cross's precise float helpers (NoContraction) without `[[clang::optnone]]`, under
/// `#pragma METAL fp contract(off)`: inlined, rounding as before (bit-identical over 16.7 M random
/// multiply-add chains on an M4 Max), Outpost Passage 11.1 -> 18.1 fps with the same work per
/// frame (2026-12-09). `DS_MSL_INLINE_PRECISE=0`: the out-of-line helpers, as before.
pub fn inline_precise() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MSL_INLINE_PRECISE").ok().as_deref() != Some("0"))
}

/// What besides the SPIR-V shapes the MSL (the MSL store's key): 2 with the inlined helpers and
/// the contraction pragma.
pub fn msl_variant() -> u32 {
    if inline_precise() { 2 } else { 0 }
}

pub fn to_msl_with(words: &[u32], dispatch_base: bool) -> Result<Msl, String> {
    let (stage, layout, push_constants, vars) = reflect_vars(words)?;
    let unaliased = unalias(words, &layout, &vars)?;
    let words = unaliased.as_deref().unwrap_or(words);
    let fixed = fix_images(words)?;
    let words = fixed.as_deref().unwrap_or(words);
    let local_size = if stage == Stage::Compute { local_size(words)? } else { [1, 1, 1] };
    let model = match stage {
        Stage::Vertex => spirv_cross2::spirv::ExecutionModel::Vertex,
        Stage::Fragment => spirv_cross2::spirv::ExecutionModel::Fragment,
        Stage::Compute => spirv_cross2::spirv::ExecutionModel::GLCompute,
        Stage::Mesh => spirv_cross2::spirv::ExecutionModel::MeshEXT,
    };
    let err = |e: spirv_cross2::SpirvCrossError| format!("spirv-cross: {e}");
    let mut c = Compiler::<MslTarget>::new(Module::from_words(words)).map_err(err)?;
    // Argument buffer ids in layout order (the order SPIRV-Cross declares the members in).
    let mut id = 0;
    for s in &layout.slots {
        let t = BindTarget { buffer: id, texture: id, sampler: id, count: std::num::NonZeroU32::new(s.count) };
        c.add_resource_binding(model, ResourceBinding::Qualified { set: 0, binding: s.spirv_binding }, &t).map_err(err)?;
        id += s.count;
    }
    let ab = BindTarget { buffer: ARGUMENT_BUFFER_INDEX, texture: 0, sampler: 0, count: None };
    c.add_resource_binding(model, ResourceBinding::ArgumentBuffer(0), &ab).map_err(err)?;
    let pc = BindTarget { buffer: PUSH_CONSTANT_INDEX, texture: 0, sampler: 0, count: None };
    c.add_resource_binding(model, ResourceBinding::PushConstantBuffer, &pc).map_err(err)?;
    let mut o = MslTarget::options();
    o.version = MslVersion { major: MSL_VERSION.0, minor: MSL_VERSION.1, patch: 0 };
    o.argument_buffers = true;
    o.argument_buffers_tier = ArgumentBuffersTier::Tier2;
    o.force_active_argument_buffer_resources = true;
    if dispatch_base && stage == Stage::Compute {
        o.dispatch_base = true;
        o.indirect_params_buffer_index = DISPATCH_BASE_INDEX;
    }
    let mut source = c.compile(&o).map_err(err)?.to_string();
    if inline_precise() {
        // SPIRV-Cross's helpers for NoContraction (spvFMul: fma(l, r, 0); spvFAdd: fma(1, l, r))
        // are `[[clang::optnone]]`, which also keeps them out of line: a call per float multiply
        // and add. The fma bodies alone round exactly as the hardware does (an fma with a zero
        // addend cannot be folded into a fused multiply-add: its -0 differs), so they may inline.
        // (And no contraction anywhere in the shader, as a second guarantee.)
        source = format!("#pragma METAL fp contract(off)\n{}", source.replace("[[clang::optnone]] ", ""));
    }
    if o.dispatch_base {
        // SPIRV-Cross reads the base from `[[grid_origin]]`, which only a stage-in region sets
        // (no Metal 4 compute encoder has one): read it from a buffer instead.
        source = source.replace("uint3 spvDispatchBase [[grid_origin]]", &format!("constant uint3& spvDispatchBase [[buffer({DISPATCH_BASE_INDEX})]]"));
        if source.contains("[[grid_origin]]") {
            return Err("msl: dispatch base left on [[grid_origin]]".into());
        }
    }
    Ok(Msl { source, stage, entry: "main0".into(), layout, push_constants, local_size })
}

#[cfg(test)]
mod tests {
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion};

    /// `METAL_SPV_IN=<dir of .spv>`: every stage through `to_msl` and Metal's compiler, in
    /// process. `METAL_OUT=<dir>`: each stage's MSL and layout written there
    /// (tools/metal-checks/layout checks the layouts against Metal's reflection).
    #[test]
    fn compile_dumped_stages() {
        let Ok(inp) = std::env::var("METAL_SPV_IN") else { return };
        let out = std::env::var("METAL_OUT").ok();
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let (mut ok, mut cross, mut metal) = (0, 0, 0);
        let mut first_errors: Vec<String> = Vec::new();
        let mut paths: Vec<_> = std::fs::read_dir(&inp).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
        paths.sort();
        for p in paths {
            let bytes = std::fs::read(&p).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let name = p.file_stem().unwrap().to_string_lossy().to_string();
            let msl = match super::to_msl(&words) {
                Ok(m) => m,
                Err(e) => {
                    cross += 1;
                    if first_errors.len() < 12 {
                        first_errors.push(format!("{name}: {e}"));
                    }
                    continue;
                }
            };
            let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(&msl.source), Some(&opts));
            match lib {
                Ok(_) => ok += 1,
                Err(e) => {
                    metal += 1;
                    if first_errors.len() < 12 {
                        let d = e.localizedDescription().to_string();
                        first_errors.push(format!("{name}: metal: {}", d.lines().find(|l| l.contains("error")).unwrap_or(&d)));
                    }
                }
            }
            if let Some(dir) = &out {
                let dir = std::path::Path::new(dir);
                std::fs::write(dir.join(format!("{name}.metal")), &msl.source).unwrap();
                let slots: Vec<String> = msl.layout.slots.iter().map(|s| format!("{} {:?} {} {}", s.binding, s.kind, s.count, s.offset)).collect();
                std::fs::write(dir.join(format!("{name}.layout")), format!("{:?} {}\n{}\n", msl.stage, msl.layout.size, slots.join("\n"))).unwrap();
            }
        }
        for e in &first_errors {
            eprintln!("{e}");
        }
        eprintln!("metal shaders: {ok} compiled, {cross} failed in SPIRV-Cross, {metal} failed in Metal");
    }
}
