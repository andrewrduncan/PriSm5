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

/// Whether cross-lane results are pinned (`pin_cross_lane`; `DS_MSL_PIN_CROSS_LANE=0` leaves them
/// forwarded).
pub fn pin_cross_lane_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MSL_PIN_CROSS_LANE").ok().as_deref() != Some("0"))
}

/// Whether `op` is a cross-lane operation: OpGroupNonUniform* (333-366) or a KHR subgroup
/// instruction (4421-4432). Each has a result type and id.
fn cross_lane(op: u32) -> bool {
    (333..=366).contains(&op) || (4421..=4432).contains(&op)
}

/// Whether a SPIR-V module has cross-lane operations.
pub fn has_cross_lane_ops(words: &[u32]) -> bool {
    let mut i = 5;
    while i < words.len() {
        let (n, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if cross_lane(op) {
            return true;
        }
        i += n.max(1);
    }
    false
}

/// Every cross-lane result through a function variable, so SPIRV-Cross writes the operation as
/// its own statement: `%r = OpGroupNonUniformShuffle ..` becomes `%t = ..; OpStore %v %t;
/// %r = OpLoad %v` (uses of %r unchanged). Forwarded, SPIRV-Cross folds a result used once into
/// the expression that uses it, and an `OpSelect` becomes a `?:` (an `OpLogicalAnd` a `&&`) that
/// evaluates only the operand it picks: a shuffle or ballot folded into one ran only in the lanes
/// that took that side, and a lane reading a lane that skipped it got an undefined value (an
/// inactive DPP8 source read its live value instead of 0: AnyPS5's Dpp8 / Permlane16 execution
/// tests). SPIR-V computes both operands. (SPIRV-Cross's `force_temporary` does this for every
/// result: Demon's Souls' frames went from 36 ms to 134, Metal's compiler doing far worse with
/// it.) None when the module has no cross-lane operation.
pub fn pin_cross_lane(words: &[u32]) -> Option<Vec<u32>> {
    use std::collections::HashMap;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_FUNCTION: u32 = 54;
    const OP_LABEL: u32 = 248;
    const FUNCTION_CLASS: u32 = 7;
    if words.len() < 5 || !has_cross_lane_ops(words) {
        return None;
    }
    let mut bound = words[3];
    // Pointer types to Function storage already declared, by pointee.
    let mut ptr: HashMap<u32, u32> = HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        if words[i] & 0xFFFF == OP_TYPE_POINTER && n == 4 && words[i + 2] == FUNCTION_CLASS {
            ptr.entry(words[i + 3]).or_insert(words[i + 1]);
        }
        i += n;
    }
    // Per function (by its OpFunction's index): its pinned results' (type, variable).
    let mut vars: Vec<(usize, Vec<(u32, u32)>)> = Vec::new();
    let mut new_ptrs: Vec<(u32, u32)> = Vec::new();
    let mut body = Vec::with_capacity(words.len() + 64);
    let mut first_fn = None;
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        let w = &words[i..(i + n).min(words.len())];
        let op = w[0] & 0xFFFF;
        if op == OP_FUNCTION {
            first_fn.get_or_insert(i);
            vars.push((body.len(), Vec::new()));
        }
        if cross_lane(op) && w.len() >= 3 && !vars.is_empty() {
            let (ty, r) = (w[1], w[2]);
            let p = match ptr.get(&ty) {
                Some(&p) => p,
                None => {
                    let p = bound;
                    bound += 1;
                    new_ptrs.push((p, ty));
                    ptr.insert(ty, p);
                    p
                }
            };
            let (t, v) = (bound, bound + 1);
            bound += 2;
            vars.last_mut().unwrap().1.push((p, v));
            body.extend_from_slice(w);
            let at = body.len() - w.len();
            body[at + 2] = t;
            body.extend([(3 << 16) | OP_STORE, v, t, (4 << 16) | OP_LOAD, ty, r, v]);
        } else {
            body.extend_from_slice(w);
        }
        i += n;
    }
    let first_fn = first_fn?;
    // Globals (with the new pointer types before the first function), then each function with
    // its variables first in its first block.
    let mut out = words[..5].to_vec();
    out[3] = bound;
    out.extend_from_slice(&words[5..first_fn]);
    for (p, ty) in new_ptrs {
        out.extend([(4 << 16) | OP_TYPE_POINTER, p, FUNCTION_CLASS, ty]);
    }
    let body = &body[first_fn - 5..];
    let starts: Vec<usize> = vars.iter().map(|(s, _)| s - (first_fn - 5)).chain([body.len()]).collect();
    for (k, (_, fv)) in vars.iter().enumerate() {
        let f = &body[starts[k]..starts[k + 1]];
        let mut j = 0;
        let mut placed = false;
        while j < f.len() {
            let n = ((f[j] >> 16) as usize).max(1);
            out.extend_from_slice(&f[j..(j + n).min(f.len())]);
            if !placed && f[j] & 0xFFFF == OP_LABEL {
                for &(p, v) in fv {
                    out.extend([(4 << 16) | OP_VARIABLE, p, v, FUNCTION_CLASS]);
                }
                placed = true;
            }
            j += n;
        }
    }
    Some(out)
}

/// Each instruction of a module: (offset, opcode, words).
fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u32, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let w = *words.get(at)?;
        let n = ((w >> 16) as usize).max(1);
        let i = (at, w & 0xFFFF, words.get(at..at + n)?);
        at += n;
        Some(i)
    })
}

/// Whether a module writes memory other work can read: a storage buffer, memory by address, or an
/// image.
pub fn writes_memory(words: &[u32]) -> bool {
    use rspirv::spirv::StorageClass;
    let shared = |c: u32| [StorageClass::StorageBuffer, StorageClass::PhysicalStorageBuffer, StorageClass::Uniform].iter().any(|&s| s as u32 == c);
    let types: std::collections::HashSet<u32> = instructions(words).filter(|(_, op, i)| *op == Op::TypePointer as u32 && shared(i[2])).map(|(_, _, i)| i[1]).collect();
    // (Any instruction whose first operand is such a type makes a pointer of it: chains, casts,
    // variables, parameters.)
    let pointers: std::collections::HashSet<u32> = instructions(words).filter(|(_, _, i)| i.len() > 2 && types.contains(&i[1])).map(|(_, _, i)| i[2]).collect();
    instructions(words).any(|(_, op, i)| match op {
        o if o == Op::ImageWrite as u32 || o == Op::ImageTexelPointer as u32 => true,
        o if o == Op::Store as u32 || o == Op::CopyMemory as u32 || o == Op::AtomicStore as u32 => pointers.contains(&i[1]),
        o if (Op::AtomicExchange as u32..=Op::AtomicXor as u32).contains(&o) || o == Op::AtomicFAddEXT as u32 || o == Op::AtomicFMinEXT as u32 || o == Op::AtomicFMaxEXT as u32 => pointers.contains(&i[3]),
        _ => false,
    })
}

/// The module without its writes to memory by address (stores, and atomics, whose results become
/// their operands). None: it has none, or it writes in other ways too.
pub fn without_address_writes(words: &[u32]) -> Option<Vec<u32>> {
    without_writes(words, &[rspirv::spirv::StorageClass::PhysicalStorageBuffer])
}

/// The module without any of its writes to buffers, for one whose writes are all the emulator's: as
/// `without_address_writes`, storage buffers' too.
pub fn without_own_writes(words: &[u32]) -> Option<Vec<u32>> {
    use rspirv::spirv::StorageClass;
    without_writes(words, &[StorageClass::PhysicalStorageBuffer, StorageClass::StorageBuffer])
}

/// Whether a pixel stage has its tests before it runs.
pub fn tests_early(words: &[u32]) -> bool {
    has_mode(words, rspirv::spirv::ExecutionMode::EarlyFragmentTests)
}

/// Whether a pixel stage gives its own depth.
pub fn gives_depth(words: &[u32]) -> bool {
    has_mode(words, rspirv::spirv::ExecutionMode::DepthReplacing)
}

fn has_mode(words: &[u32], mode: rspirv::spirv::ExecutionMode) -> bool {
    instructions(words).any(|(_, op, i)| op == Op::ExecutionMode as u32 && i[2] == mode as u32)
}

/// A pixel stage with its depth and stencil tests before it runs.
pub fn with_early_tests(words: &[u32]) -> Vec<u32> {
    let mut out = words.to_vec();
    // (Execution modes follow the entry points.)
    if let Some((at, _, i)) = instructions(words).filter(|(_, op, _)| *op == Op::EntryPoint as u32).last() {
        let mode = [3 << 16 | Op::ExecutionMode as u32, i[2], rspirv::spirv::ExecutionMode::EarlyFragmentTests as u32];
        out.splice(at + i.len()..at + i.len(), mode);
    }
    out
}

fn without_writes(words: &[u32], classes: &[rspirv::spirv::StorageClass]) -> Option<Vec<u32>> {
    let types: std::collections::HashSet<u32> =
        instructions(words).filter(|(_, op, i)| *op == Op::TypePointer as u32 && classes.iter().any(|c| i[2] == *c as u32)).map(|(_, _, i)| i[1]).collect();
    let pointers: std::collections::HashSet<u32> = instructions(words).filter(|(_, _, i)| i.len() > 2 && types.contains(&i[1])).map(|(_, _, i)| i[2]).collect();
    let mut out = words.get(..5)?.to_vec();
    let mut found = false;
    for (_, op, i) in instructions(words) {
        if op == Op::Store as u32 && pointers.contains(&i[1]) {
            found = true;
        } else if (Op::AtomicIAdd as u32..=Op::AtomicXor as u32).contains(&op) && pointers.contains(&i[3]) {
            // (Type, result, pointer, scope, semantics, value.)
            out.extend([4 << 16 | Op::CopyObject as u32, i[1], i[2], *i.get(6)?]);
            found = true;
        } else {
            out.extend_from_slice(i);
        }
    }
    (found && !writes_memory(&out)).then_some(out)
}

/// Whether a module loads memory with the Volatile operand: the translator's reads that must see
/// what other workgroups write meanwhile (`rdna`'s glc loads).
fn has_volatile_loads(words: &[u32]) -> bool {
    instructions(words).any(|(_, op, i)| op == Op::Load as u32 && i.get(4).is_some_and(|m| m & 1 != 0))
}

/// `METAL_COHERENT=0` leaves buffers as they are; needs MSL 3.2 (as `memory_fences`).
fn coherent_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("METAL_COHERENT").ok().as_deref() != Some("0") && memory_fences())
}

/// A module with volatile loads, its writable storage buffers decorated Coherent (None: it has
/// none). SPIRV-Cross drops the Volatile operand of a load, and a plain `device` load may be
/// answered by the GPU core's own cache: workgroups building a tree together (GTA VI's ray tracing
/// library, up from the leaves) read what a neighbour had already replaced. `coherent device` is
/// what MSL 3.2 has for it. All of them, as two bindings may be the same memory.
fn coherent_buffers(words: &[u32]) -> Option<Vec<u32>> {
    if !coherent_on() || !has_volatile_loads(words) {
        return None;
    }
    let decorated = |id: u32, d: Decoration| instructions(words).any(|(_, op, i)| op == Op::Decorate as u32 && i[1] == id && i[2] == d as u32);
    let vars: Vec<u32> = instructions(words)
        .filter(|(_, op, i)| *op == Op::Variable as u32 && i[3] == rspirv::spirv::StorageClass::StorageBuffer as u32)
        .map(|(_, _, i)| i[2])
        .filter(|&v| !decorated(v, Decoration::NonWritable) && !decorated(v, Decoration::Coherent))
        .collect();
    let at = instructions(words).find(|(_, op, _)| *op == Op::Decorate as u32)?.0;
    if vars.is_empty() {
        return None;
    }
    let mut out = words[..at].to_vec();
    out.extend(vars.iter().flat_map(|&v| [3 << 16 | Op::Decorate as u32, v, Decoration::Coherent as u32]));
    out.extend_from_slice(&words[at..]);
    Some(out)
}

/// What besides the SPIR-V shapes a module's MSL (the MSL store's key): 2 with the inlined helpers
/// and the contraction pragma, 8 with cross-lane results pinned (`pin_cross_lane`), 16 for the
/// signed-zero multiply helper (always), 32 for a mesh stage (`own_outputs`), 64 with coherent
/// buffers (`coherent_buffers`).
pub fn msl_variant(words: &[u32]) -> u32 {
    let mesh = words.get(5..).is_some_and(|w| {
        let mut i = 0;
        while i + 1 < w.len() && w[i] & 0xFFFF != 15 {
            i += ((w[i] >> 16) as usize).max(1);
        }
        w.get(i + 1) == Some(&(ExecutionModel::MeshEXT as u32))
    });
    (if mesh { 32 } else { 0 }) | (if inline_precise() { 2 } else { 0 }) | (if pin_cross_lane_on() && has_cross_lane_ops(words) { 8 } else { 0 }) | (if coherent_on() && has_volatile_loads(words) { 64 } else { 0 }) | 16
}

/// The 64-bit texel writes that stand for an atomic minimum or maximum
/// (`rdna::translate::TEXEL_MAX64`) made that: `t.write(ulong4(v, MARK, 0ul, 0ul), c)` becomes
/// `t.atomic_max(c, v)`.
fn texel_atomics64(mut s: String) -> Result<String, String> {
    const WRITE: &str = ".write(ulong4(";
    let mut made = false;
    for (mark, op) in [(rdna::translate::TEXEL_MIN64, "atomic_min"), (rdna::translate::TEXEL_MAX64, "atomic_max")] {
        let mark = format!(", {mark}ul, 0ul, 0ul), ");
        while let Some(m) = s.find(&mark) {
            let w = s[..m].rfind(WRITE).ok_or("msl: a 64-bit texel atomic's write not found")?;
            let at = m + mark.len();
            let mut depth = 1;
            let end = s[at..]
                .find(|c| {
                    depth += (c == '(') as i32 - (c == ')') as i32;
                    depth == 0
                })
                .ok_or("msl: a 64-bit texel atomic's coordinates not found")?;
            let new = format!(".{op}({}, {}", &s[at..at + end], &s[w + WRITE.len()..m]);
            s.replace_range(w..at + end, &new);
            made = true;
        }
        if s.contains(mark.trim_start_matches(", ").split(',').next().unwrap()) {
            return Err("msl: a 64-bit texel atomic left as a write".into());
        }
    }
    // (Only written, as SPIRV-Cross saw it: atomics need both.)
    if made {
        s = s.replace("<ulong, access::write>", "<ulong, access::read_write>");
    }
    Ok(s)
}

/// SPIR-V's `OpMemoryBarrier` (the translator's memory-only barriers: LDS ordering in divergent
/// code).
const OP_MEMORY_BARRIER: u32 = 225;

/// Whether the module holds a memory-only barrier.
fn has_memory_barrier(words: &[u32]) -> bool {
    let mut i = 5;
    while i < words.len() {
        if words[i] & 0xFFFF == OP_MEMORY_BARRIER {
            return true;
        }
        i += ((words[i] >> 16) as usize).max(1);
    }
    false
}

/// The module without its memory-only barriers.
fn strip_memory_barriers(words: &[u32]) -> Vec<u32> {
    let mut out = words[..5.min(words.len())].to_vec();
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        if words[i] & 0xFFFF != OP_MEMORY_BARRIER {
            out.extend_from_slice(&words[i..(i + n).min(words.len())]);
        }
        i += n;
    }
    out
}

/// Bytes of workgroup memory the module declares (its `Workgroup` variables: the translator's
/// LDS array and vote slots). Types it cannot size count 0.
pub fn workgroup_bytes(words: &[u32]) -> u64 {
    use std::collections::HashMap;
    #[derive(Clone)]
    enum T {
        Scalar(u64),
        Array(u32, u32),
        Vector(u32, u64),
        Struct(Vec<u32>),
    }
    let mut types: HashMap<u32, T> = HashMap::new();
    let mut consts: HashMap<u32, u64> = HashMap::new();
    let mut ptrs: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut vars: Vec<u32> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        let w = &words[i..(i + n).min(words.len())];
        match (w[0] & 0xFFFF, w.len()) {
            (21 | 22, 3..) => drop(types.insert(w[1], T::Scalar(w[2] as u64 / 8))),
            (23, 4..) => drop(types.insert(w[1], T::Vector(w[2], w[3] as u64))),
            (28, 4..) => drop(types.insert(w[1], T::Array(w[2], w[3]))),
            (30, 2..) => drop(types.insert(w[1], T::Struct(w[2..].to_vec()))),
            (43, 4..) => drop(consts.insert(w[2], w[3] as u64)),
            (32, 4..) => drop(ptrs.insert(w[1], (w[2], w[3]))),
            (59, 4..) if w[3] == StorageClass::Workgroup as u32 => vars.push(w[1]),
            _ => {}
        }
        i += n;
    }
    fn size(t: u32, types: &HashMap<u32, T>, consts: &HashMap<u32, u64>, depth: u32) -> u64 {
        if depth > 8 {
            return 0;
        }
        match types.get(&t) {
            Some(T::Scalar(b)) => *b,
            Some(T::Vector(e, n)) => size(*e, types, consts, depth + 1) * n,
            Some(T::Array(e, len)) => size(*e, types, consts, depth + 1) * consts.get(len).copied().unwrap_or(0),
            Some(T::Struct(m)) => m.iter().map(|&x| size(x, types, consts, depth + 1)).sum(),
            None => 0,
        }
    }
    vars.iter().filter_map(|pt| ptrs.get(pt)).map(|&(_, t)| size(t, &types, &consts, 0)).sum()
}

/// MSL 3.2 (macOS 15) has a memory-only fence, `atomic_thread_fence`. Before it SPIRV-Cross can
/// only lower a memory barrier to `simdgroup_barrier` / `threadgroup_barrier`, which are execution
/// barriers: in divergent code (where the translator puts its memory barriers) they would be
/// reached by some threads only. Checked once by compiling a fence.
pub fn memory_fences() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLCompileOptions, MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion};
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return false };
        let o = MTLCompileOptions::new();
        o.setLanguageVersion(MTLLanguageVersion::Version3_2);
        let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(threadgroup uint* t [[threadgroup(0)]]) { t[0] = 1u; atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_simdgroup); }";
        let on = dev.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&o)).is_ok();
        if !on {
            crate::warn!("metal: no MSL 3.2 memory fences (macOS 15+): LDS accesses in divergent code go unordered");
        }
        on
    })
}

/// The MSL version a source needs: 3.2 where it uses memory-only fences, else `MSL_VERSION`.
pub fn language_version(source: &str) -> (u32, u32) {
    if source.contains("atomic_thread_fence") || source.contains("coherent device") { (3, 2) } else { MSL_VERSION }
}

/// A mesh stage's `source` with the threadgroup arrays of an element a thread (`threads`), each
/// thread using its own only, as variables of the thread. SPIRV-Cross keeps every mesh output in
/// such an array and copies element i out in thread i: the outputs of 256 vertices and primitives
/// alone went past Metal's 32 KiB of threadgroup memory. An array with any other use stays.
fn own_outputs(source: String, threads: u32) -> String {
    const DECL: &str = "    threadgroup spvUnsafeArray<";
    let end = format!(", {threads}> ");
    let own = |name: &str| {
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        source.match_indices(name).all(|(at, _)| {
            let (before, after) = (&source[..at], &source[at + name.len()..]);
            if before.ends_with(word) || after.starts_with(word) {
                return true;
            }
            // Its declaration, a parameter, an argument, or its thread's element.
            let passed = after.starts_with([',', ')', ';']) && !before.ends_with(['&', '*']) && (before.ends_with([' ', '(']));
            let element = ["[gl_LocalInvocationIndex]", "[spvVI]", "[spvPI]"].iter().any(|i| after.starts_with(i));
            passed || element && !before.ends_with(['&', '*'])
        })
    };
    let mut moved: Vec<(String, String)> = Vec::new();
    for line in source.lines() {
        let Some(rest) = line.strip_prefix(DECL).and_then(|r| r.strip_suffix(';')) else { continue };
        let Some((elem, name)) = rest.split_once(&end) else { continue };
        if own(name) {
            moved.push((elem.into(), name.into()));
        }
    }
    if moved.is_empty() {
        return source;
    }
    let mut out = source;
    for (elem, name) in &moved {
        out = out.replace(&format!("threadgroup spvUnsafeArray<{elem}{end}{name};"), &format!("spvOwn<{elem}> {name};"));
        out = out.replace(&format!("threadgroup spvUnsafeArray<{elem}, {threads}>& {name}"), &format!("thread spvOwn<{elem}>& {name}"));
    }
    let at = out.find("using namespace metal;").map_or(0, |i| i + "using namespace metal;".len());
    out.insert_str(at, "\n\ntemplate<typename T>\nstruct spvOwn\n{\n    T own;\n    thread T& operator [] (uint) thread { return own; }\n};\n");
    out
}

pub fn to_msl_with(words: &[u32], dispatch_base: bool) -> Result<Msl, String> {
    let (stage, layout, push_constants, vars) = reflect_vars(words)?;
    // Memory-only barriers: MSL 3.2's fences, or dropped where there are none (never lowered to
    // execution barriers, see `memory_fences`).
    let fenced = has_memory_barrier(words);
    let stripped = (fenced && !memory_fences()).then(|| strip_memory_barriers(words));
    let words = stripped.as_deref().unwrap_or(words);
    let fenced = fenced && stripped.is_none();
    let unaliased = unalias(words, &layout, &vars)?;
    let words = unaliased.as_deref().unwrap_or(words);
    let fixed = fix_images(words)?;
    let words = fixed.as_deref().unwrap_or(words);
    let pinned = if pin_cross_lane_on() { pin_cross_lane(words) } else { None };
    let words = pinned.as_deref().unwrap_or(words);
    let coherent = coherent_buffers(words);
    let words = coherent.as_deref().unwrap_or(words);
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
    let version = if fenced || coherent.is_some() { (3, 2) } else { MSL_VERSION };
    o.version = MslVersion { major: version.0, minor: version.1, patch: 0 };
    o.argument_buffers = true;
    o.argument_buffers_tier = ArgumentBuffersTier::Tier2;
    o.force_active_argument_buffer_resources = true;
    if dispatch_base && stage == Stage::Compute {
        o.dispatch_base = true;
        o.indirect_params_buffer_index = DISPATCH_BASE_INDEX;
    }
    // SPIRV-Cross's precise multiply is fma(l, r, +0), which makes a -0 product +0 (-0 + +0): a
    // plain multiply, which nothing contracts (the helpers are out of line, or under
    // `fp contract(off)`).
    let mut source = c.compile(&o).map_err(err)?.to_string().replace("return fma(l, r, T(0));", "return l * r;");
    source = texel_atomics64(source)?;
    if inline_precise() {
        // SPIRV-Cross's helpers for NoContraction (spvFMul: fma(l, r, 0); spvFAdd: fma(1, l, r))
        // are `[[clang::optnone]]`, which also keeps them out of line: a call per float multiply
        // and add. The fma bodies alone round exactly as the hardware does (an fma with a zero
        // addend cannot be folded into a fused multiply-add: its -0 differs), so they may inline.
        // (And no contraction anywhere in the shader, as a second guarantee.)
        source = format!("#pragma METAL fp contract(off)\n{}", source.replace("[[clang::optnone]] ", ""));
    }
    if stage == Stage::Mesh {
        source = own_outputs(source, self::local_size(words)?.iter().product());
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

    /// Cross-lane operations are found by opcode, past other instructions' operands.
    #[test]
    fn cross_lane_ops_by_opcode() {
        let header = [0x0723_0203, 0x0001_0500, 0, 10, 0];
        // OpNop (1 word), then an instruction whose operand word looks like opcode 345.
        let mut w = header.to_vec();
        w.extend([1 << 16, (3 << 16) | 62, 345, 7]);
        assert!(!super::has_cross_lane_ops(&w));
        // OpGroupNonUniformShuffle (345): result type, id, scope, value, lane.
        w.extend([(6 << 16) | 345, 1, 2, 3, 4, 5]);
        assert!(super::has_cross_lane_ops(&w));
    }

    /// Pinned cross-lane results stay valid SPIR-V (spirv-val, when installed) and become MSL
    /// statements of their own: no subgroup call inside a `?:`.
    #[test]
    fn cross_lane_results_pinned() {
        for f in ["divergent_lds.spv", "guest_global.spv"] {
            let path = format!("{}/../rdna/tests/data/{f}", env!("CARGO_MANIFEST_DIR"));
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let pinned = super::pin_cross_lane(&words).expect("cross-lane ops");
            if let Ok(out) = std::process::Command::new("spirv-val").arg("--target-env").arg("vulkan1.2").arg("-").stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().and_then(|mut c| {
                use std::io::Write;
                c.stdin.take().unwrap().write_all(&pinned.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
                c.wait_with_output()
            }) {
                assert!(out.status.success(), "{f}: {}", String::from_utf8_lossy(&out.stderr));
            }
            let msl = super::to_msl(&words).unwrap();
            for line in msl.source.lines().filter(|l| l.contains("simd_")) {
                assert!(!line.contains('?'), "{f}: a subgroup call in a conditional: {line}");
            }
        }
    }

    /// A program reaching guest memory through the guest page table (device addresses,
    /// `rdna::translate::Output::guest_reads`; the rdna test's module) converts and compiles.
    #[test]
    fn guest_address_programs_compile() {
        let Ok(bytes) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../rdna/tests/data/guest_global.spv")) else { return };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let m = super::to_msl(&words).unwrap();
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        dev.newLibraryWithSource_options_error(&NSString::from_str(&m.source), Some(&opts)).unwrap_or_else(|e| panic!("{e:?}\n{}", m.source));
    }

    /// Loads that must see other workgroups' writes (glc: Volatile in the SPIR-V, which
    /// SPIRV-Cross drops) read `coherent device` buffers, and Metal's compiler takes the source,
    /// atomics on them included; the same program without glc is left as it was.
    #[test]
    fn volatile_loads_read_coherent_buffers() {
        use rdna::translate::{self as tr, ResSpec, Spec};
        let msl = |glc: u32| {
            let w = [
                0xE030_2000 | glc << 14, 0x8000_0100, // buffer_load_dword v1, v0, s[0:3], 0 idxen
                0xE0CC_6000, 0x8000_0100,             // buffer_atomic_sub v1, v0, s[0:3], 0 idxen glc
                0xE070_6000, 0x8000_0100,             // buffer_store_dword v1, v0, s[0:3], 0 idxen glc
                0xBF81_0000,
            ];
            let code = rdna::decode_program(&w).unwrap();
            assert_eq!((code[0].name(), code[1].name()), (Some("buffer_load_dword"), Some("buffer_atomic_sub")));
            let plan = rdna::analysis::analyze(&code, 4, 0);
            let mut spec = Spec::compute([64, 1, 1]);
            spec.user_sgprs = 4;
            spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 20, dst_sel: 0x204 }).collect();
            let words = tr::translate(&code, &plan, &spec).unwrap().spirv;
            (super::msl_variant(&words) & 64 != 0, super::to_msl(&words).unwrap().source)
        };
        let (plain, source) = msl(0);
        assert!(!plain && !source.contains("coherent"), "{source}");
        if super::memory_fences() {
            let (on, source) = msl(1);
            assert!(on && source.contains("coherent device"), "{source}");
            assert_eq!(super::language_version(&source), (3, 2));
            let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
            dev.newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts)).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
        }
    }

    /// A memory-only barrier becomes MSL 3.2's fence (never an execution barrier), and the
    /// source asks for MSL 3.2; without fences the barrier is dropped.
    #[test]
    fn memory_barriers_become_fences() {
        let Ok(bytes) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../rdna/tests/data/divergent_lds.spv")) else { return };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert!(super::has_memory_barrier(&words));
        // 128 dwords of LDS (the test program's), plus the translator's own slots.
        assert!(super::workgroup_bytes(&words) >= 512, "{}", super::workgroup_bytes(&words));
        let stripped = super::strip_memory_barriers(&words);
        assert!(!super::has_memory_barrier(&stripped) && stripped.len() == words.len() - 2 * 3);
        let m = super::to_msl(&words).unwrap();
        assert!(!m.source.contains("simdgroup_barrier") && !m.source.contains("threadgroup_barrier("), "{}", m.source);
        if super::memory_fences() {
            assert!(m.source.contains("atomic_thread_fence"));
            assert_eq!(super::language_version(&m.source), (3, 2));
            let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
            dev.newLibraryWithSource_options_error(&NSString::from_str(&m.source), Some(&opts)).expect("compiles");
        }
    }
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
