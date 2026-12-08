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
//! Push constants go in `PUSH_CONSTANT_INDEX` (`setBytes`).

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

/// One binding's place in a stage's argument buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Slot {
    pub binding: u32,
    pub kind: SlotKind,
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
}

/// The stage and set-0 argument buffer layout of a SPIR-V module.
pub fn reflect(words: &[u32]) -> Result<(Stage, Layout, bool), String> {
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
    let mut slots: Vec<Slot> = Vec::new();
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
        slots.push(Slot { binding, kind, count, offset: 0 });
    }
    slots.sort_by_key(|s| s.binding);
    if let Some(w) = slots.windows(2).find(|w| w[0].binding == w[1].binding) {
        return Err(format!("spir-v: binding {} declared twice", w[0].binding));
    }
    let mut at = 0;
    for s in &mut slots {
        s.offset = at;
        at += 8 * s.count;
    }
    Ok((stage, Layout { slots, size: at }, push_constants))
}

/// The MSL of a SPIR-V stage (module documentation).
pub fn to_msl(words: &[u32]) -> Result<Msl, String> {
    let (stage, layout, push_constants) = reflect(words)?;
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
        c.add_resource_binding(model, ResourceBinding::Qualified { set: 0, binding: s.binding }, &t).map_err(err)?;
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
    let out = c.compile(&o).map_err(err)?;
    Ok(Msl { source: out.to_string(), stage, entry: "main0".into(), layout, push_constants })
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
