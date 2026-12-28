//! `GpuBackend` on the real GPU. Run with `MTL_DEBUG_LAYER=1` as well (API validation).
//!
//! The SPIR-V stages here are compiled from the `.comp` files next to them (each names its
//! glslangValidator command). `translated_compute_stages` takes the runtime's own translated
//! stages from `METAL_SPV_IN` (default: ~/Games/prism5-mac/spv-title) when they are there.

use super::*;
use crate::gpu::hal::{AddressMode, BorderColor, GfxStage, ImageDesc, ImageDim, ImageLayers, ImageUsage, Offset3D, ViewDesc, ViewDim, ViewUsage};

type M = Metal;

const MIX: &[u8] = include_bytes!("mix.spv");
const BASE: &[u8] = include_bytes!("base.spv");
const CHAIN: &[u8] = include_bytes!("chain.spv");
const ALIAS: &[u8] = include_bytes!("alias.spv");

/// One storage buffer bound once and declared twice (two block types on binding 0), read and
/// written through both views; pushed and in a set.
#[test]
fn aliased_bindings() {
    let spirv = words(ALIAS);
    let (_, layout, _) = shader::reflect(&spirv).unwrap();
    assert_eq!(layout.slots.iter().filter(|s| s.binding == 0).count(), 2, "one slot per variable: {layout:?}");
    assert_eq!(layout.slots.iter().filter(|s| s.spirv_binding >= shader::ALIAS_BASE).count(), 1);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    for push in [true, false] {
        let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: push, push_constants: &[], cache_key: None, program_hash: None, temporary: None }).unwrap();
        let shared = host(4096);
        for (i, w) in u32s(&shared).iter_mut().enumerate() {
            *w = i as u32 + 1;
        }
        let out = host(256);
        let bufs = [(0, DescKind::StorageBuffer, M::buffer_range(shared.buffer, 0, 4096)), (1, DescKind::StorageBuffer, M::buffer_range(out.buffer, 0, 256))];
        let pool = M::create_desc_pool(1, &[(DescKind::StorageBuffer, 2)]).unwrap();
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
            if push {
                M::push_bindings(c, BindPoint::Compute, built.layout, &bufs, &[]);
            } else {
                let set = M::allocate_set(pool, built.set_layout).unwrap();
                M::write_set(set, &bufs, &[]);
                M::bind_set(c, BindPoint::Compute, built.layout, set);
            }
            M::dispatch(c, 1, 1, 1);
        });
        let (w, o) = (u32s(&shared), u32s(&out));
        for i in 0..64u32 {
            assert_eq!(o[i as usize], (2 * i + 1) * 1000 + (2 * i + 2), "read through both views, invocation {i}");
            assert_eq!((w[128 + 2 * i as usize], w[129 + 2 * i as usize]), (i, i + 7), "written through the pair view");
            assert_eq!(w[256 + i as usize], i * 3, "written through the word view");
        }
        M::destroy_desc_pool(pool);
    }
}

/// The title run's compute stages that failed before `shader::fix_images` (from its
/// `METAL_SPV_DUMP`): a depth-compare sample of an image declared multisampled (2), and explicit
/// gradients of two components on a 3D image (4). Each builds and, where spirv-val is on PATH,
/// the SPIR-V given to SPIRV-Cross validates.
#[test]
fn title_stages_with_invalid_image_forms() {
    let stages: [(&str, &[u8]); 6] = [
        ("7197884761ced1e2", include_bytes!("title/7197884761ced1e2.spv")),
        ("15f5ef66855a080d", include_bytes!("title/15f5ef66855a080d.spv")),
        ("cc3af1fe222ca16a", include_bytes!("title/cc3af1fe222ca16a.spv")),
        ("51509a523fcfcb36", include_bytes!("title/51509a523fcfcb36.spv")),
        ("3ce5ec519dadb829", include_bytes!("title/3ce5ec519dadb829.spv")),
        ("202917c4e81b90b8", include_bytes!("title/202917c4e81b90b8.spv")),
    ];
    for (name, bytes) in stages {
        let w = words(bytes);
        let fixed = shader::fix_images(&w).unwrap().unwrap_or_else(|| panic!("{name}: nothing fixed"));
        if let Some(e) = spirv_val(&fixed) {
            panic!("{name}: fixed SPIR-V invalid: {e}");
        }
        let (_, layout, push) = shader::reflect(&w).unwrap();
        let bindings: Vec<BindingDesc> = layout
            .slots
            .iter()
            .map(|s| BindingDesc {
                binding: s.binding,
                kind: match s.kind {
                    SlotKind::Buffer => DescKind::StorageBuffer,
                    SlotKind::UniformBuffer => DescKind::UniformBuffer,
                    SlotKind::Texture => DescKind::SampledImage,
                    SlotKind::StorageTexture => DescKind::StorageImage,
                    SlotKind::Sampler => DescKind::Sampler,
                },
                count: s.count,
                stages: ShaderStages::COMPUTE,
            })
            .collect();
        let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 128 }];
        M::build_compute(&ComputeBuild { spirv: &w, bindings: &bindings, push_mode: true, push_constants: if push { &pc } else { &[] }, cache_key: None, program_hash: None, temporary: None }).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// spirv-val's complaint about `words` (Vulkan 1.2), if spirv-val is on PATH or in the SDK next to
/// the captures.
fn spirv_val(words: &[u32]) -> Option<String> {
    use std::io::Write;
    let sdk = format!("{}/Games/prism5-mac/vksdk/1.4.363.1/macOS/bin/spirv-val", std::env::var("HOME").unwrap_or_default());
    let exe = if std::path::Path::new(&sdk).exists() { sdk } else { "spirv-val".into() };
    let mut child = std::process::Command::new(exe).args(["--target-env", "vulkan1.2", "-"]).stdin(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().ok()?;
    child.stdin.take()?.write_all(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).ok()?;
    let out = child.wait_with_output().ok()?;
    (!out.status.success()).then(|| String::from_utf8_lossy(&out.stderr).lines().next().unwrap_or("").to_string())
}

/// Every captured stage of the title (`METAL_SPV_IN`: a directory of `.spv`, e.g. a
/// `METAL_SPV_DUMP` of a run; default ~/Games/prism5-mac/spv-title) through `build_compute` and `build_graphics`: compute stages as
/// translated programs; vertex stages with no pixel stage; pixel stages after a generated vertex
/// stage writing what they read, into targets of their outputs' types. Prints each failure
/// reason with its count.
#[test]
fn captured_stages_build() {
    let home = std::env::var("HOME").unwrap_or_default();
    let dirs: Vec<String> = match std::env::var("METAL_SPV_IN") {
        Ok(d) => vec![d],
        Err(_) => vec![format!("{home}/Games/prism5-mac/spv-title")],
    };
    let mut total_failures = 0;
    for dir in dirs {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        let mut paths: Vec<_> = rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
        paths.sort();
        let mut reasons: std::collections::BTreeMap<String, (u32, String)> = Default::default();
        let (mut ok, mut aliased, mut n) = ([0u32; 4], 0, 0);
        for path in &paths {
            let w = words(&std::fs::read(path).unwrap());
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            let r = (|| -> Result<usize, String> {
                if rspirv::dr::load_words(&w).is_ok_and(|m| m.entry_points.first().is_some_and(|e| e.operands[0] == rspirv::dr::Operand::ExecutionModel(rspirv::spirv::ExecutionModel::Geometry))) {
                    return Ok(3);
                }
                let (stage, layout, push) = shader::reflect(&w)?;
                if layout.slots.iter().any(|s| s.spirv_binding != s.binding) {
                    aliased += 1;
                }
                let bindings: Vec<BindingDesc> = layout
                    .slots
                    .iter()
                    .map(|s| BindingDesc {
                        binding: s.binding,
                        kind: match s.kind {
                            SlotKind::Buffer => DescKind::StorageBuffer,
                            SlotKind::UniformBuffer => DescKind::UniformBuffer,
                            SlotKind::Texture => DescKind::SampledImage,
                            SlotKind::StorageTexture => DescKind::StorageImage,
                            SlotKind::Sampler => DescKind::Sampler,
                        },
                        count: s.count,
                        stages: ShaderStages::COMPUTE | ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    })
                    .collect();
                let pc = [PushRange { stages: ShaderStages::COMPUTE | ShaderStages::VERTEX | ShaderStages::FRAGMENT, offset: 0, size: 128 }];
                let pc: &[PushRange] = if push { &pc } else { &[] };
                let gfx = |stages: &[GfxStage], colors: &[Format]| {
                    let blend: Vec<crate::gpu::hal::BlendState> = colors.iter().map(|_| crate::gpu::hal::BlendState { enable: false, src_color: crate::gpu::hal::BlendFactor::One, dst_color: crate::gpu::hal::BlendFactor::Zero, color_op: crate::gpu::hal::BlendOp::Add, src_alpha: crate::gpu::hal::BlendFactor::One, dst_alpha: crate::gpu::hal::BlendFactor::Zero, alpha_op: crate::gpu::hal::BlendOp::Add, write_mask: 0xf }).collect();
                    M::build_graphics(&GfxBuild { stages, bindings: &bindings, push_mode: true, push_constants: pc, topology_class: Topology::TriangleList, patches: false, depth_clamp: false, viewport_clamp: false, fill: 0, colors, blend: &blend, depth: Format::UNDEFINED, cache_key: 0, code_fingerprint: 0, writes: None, describe: &|| String::new() }).map(|_| ())
                };
                match stage {
                    shader::Stage::Compute => {
                        M::build_compute(&ComputeBuild { spirv: &w, bindings: &bindings, push_mode: true, push_constants: pc, cache_key: None, program_hash: None, temporary: None })?;
                        Ok(0)
                    }
                    shader::Stage::Vertex => {
                        gfx(&[GfxStage { kind: StageKind::Vertex, spirv: &w, name: name.clone() }], &[])?;
                        Ok(1)
                    }
                    // (Vulkan-only forms: pixel stages for hardware barycentrics, geometry stages.)
                    shader::Stage::Fragment if rspirv::dr::load_words(&w).is_ok_and(|m| m.annotations.iter().any(|a| a.operands.get(1) == Some(&rspirv::dr::Operand::Decoration(rspirv::spirv::Decoration::PerVertexKHR)))) => Ok(3),
                    shader::Stage::Fragment => {
                        let (vs, colors) = vertex_stage_for(&w)?;
                        gfx(&[GfxStage { kind: StageKind::Vertex, spirv: &vs, name: "generated vs".into() }, GfxStage { kind: StageKind::Fragment, spirv: &w, name: name.clone() }], &colors)?;
                        Ok(2)
                    }
                    s => Err(format!("{s:?} stage")),
                }
            })();
            n += 1;
            match r {
                Ok(k) => ok[k] += 1,
                Err(e) => {
                    // (The reason without its specifics: ids, binding numbers, program names.)
                    let line = e.lines().find(|l| l.contains("error") || l.contains("spir")).unwrap_or(e.lines().next().unwrap_or("")).to_string();
                    let reason: String = line.split(" (").next().unwrap_or("").chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect();
                    let r = reasons.entry(reason).or_insert((0, name.clone()));
                    r.0 += 1;
                }
            }
        }
        let failed: u32 = reasons.values().map(|r| r.0).sum();
        total_failures += failed;
        eprintln!("{dir}: {n} stages, {aliased} with aliased bindings; built: {} compute, {} vertex, {} pixel; {} Vulkan-only (PerVertexKHR pixel stages, geometry stages); {failed} failed", ok[0], ok[1], ok[2], ok[3]);
        for (reason, (count, example)) in &reasons {
            eprintln!("  {count:5}  {reason}   (e.g. {example})");
        }
    }
    let _ = total_failures;
}

/// A vertex stage writing zeros at every location `fs` reads, with the same types, and colour
/// formats for its outputs (float: RGBA16F, uint: RGBA32Uint, int: RGBA32Sint).
fn vertex_stage_for(fs: &[u32]) -> Result<(Vec<u32>, Vec<Format>), String> {
    use rspirv::binary::Assemble;
    use rspirv::dr::{Builder, Operand};
    use rspirv::spirv::{AddressingModel, BuiltIn, Capability, Decoration, ExecutionModel, FunctionControl, MemoryModel, Op, StorageClass};
    let m = rspirv::dr::load_words(fs).map_err(|e| format!("spir-v: {e}"))?;
    let def = |id: u32| m.types_global_values.iter().find(|i| i.result_id == Some(id));
    let deco = |id: u32, d: Decoration| m.annotations.iter().find(|a| a.class.opcode == Op::Decorate && a.operands[0] == Operand::IdRef(id) && a.operands[1] == Operand::Decoration(d)).map(|a| a.operands.get(2).map(|o| o.unwrap_literal_bit32()).unwrap_or(1));
    // (component type: 0 float, 1 uint, 2 int; components) of a scalar or vector type.
    let shape = |ty: u32| -> Option<(u32, u32)> {
        let t = def(ty)?;
        let (base, n) = if t.class.opcode == Op::TypeVector { (def(t.operands[0].unwrap_id_ref())?, t.operands[1].unwrap_literal_bit32()) } else { (t, 1) };
        match base.class.opcode {
            Op::TypeFloat => Some((0, n)),
            Op::TypeInt => Some((if base.operands[1].unwrap_literal_bit32() != 0 { 2 } else { 1 }, n)),
            _ => None,
        }
    };
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    for v in m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable) {
        let sc = v.operands[0].unwrap_storage_class();
        if sc != StorageClass::Input && sc != StorageClass::Output {
            continue;
        }
        let id = v.result_id.unwrap();
        let Some(loc) = deco(id, Decoration::Location) else { continue };
        let pointee = def(v.result_type.unwrap()).unwrap().operands[1].unwrap_id_ref();
        let Some(sh) = shape(pointee) else { return Err(format!("pixel stage input/output type at location {loc}")) };
        if sc == StorageClass::Input {
            ins.push((loc, sh, deco(id, Decoration::Flat).is_some() || sh.0 != 0, deco(id, Decoration::NoPerspective).is_some()));
        } else {
            outs.push((loc, sh));
        }
    }
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let fnt = b.type_function(void, []);
    let p_pos = b.type_pointer(None, StorageClass::Output, v4);
    let pos = b.variable(p_pos, None, StorageClass::Output, None);
    b.decorate(pos, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
    let mut iface = vec![pos];
    let mut stores = Vec::new();
    for (loc, (comp, n), flat, noperspective) in &ins {
        let base = match comp {
            0 => b.type_float(32, None),
            1 => b.type_int(32, 0),
            _ => b.type_int(32, 1),
        };
        let ty = if *n == 1 { base } else { b.type_vector(base, *n) };
        let p = b.type_pointer(None, StorageClass::Output, ty);
        let v = b.variable(p, None, StorageClass::Output, None);
        b.decorate(v, Decoration::Location, [Operand::LiteralBit32(*loc)]);
        if *flat {
            b.decorate(v, Decoration::Flat, []);
        }
        if *noperspective {
            b.decorate(v, Decoration::NoPerspective, []);
        }
        let zero = b.constant_null(ty);
        iface.push(v);
        stores.push((v, zero));
    }
    let zero4 = b.constant_null(v4);
    let main = b.begin_function(void, None, FunctionControl::NONE, fnt).map_err(|e| e.to_string())?;
    b.begin_block(None).map_err(|e| e.to_string())?;
    b.store(pos, zero4, None, []).map_err(|e| e.to_string())?;
    for (v, z) in stores {
        b.store(v, z, None, []).map_err(|e| e.to_string())?;
    }
    b.ret().map_err(|e| e.to_string())?;
    b.end_function().map_err(|e| e.to_string())?;
    b.entry_point(ExecutionModel::Vertex, main, "main", iface);
    let n = outs.iter().map(|o| o.0 + 1).max().unwrap_or(0);
    let colors = (0..n)
        .map(|l| match outs.iter().find(|o| o.0 == l).map(|o| o.1 .0) {
            Some(1) => Format::R32G32B32A32_UINT,
            Some(2) => Format::R32G32B32A32_SINT,
            Some(_) => Format::R16G16B16A16_SFLOAT,
            None => Format::UNDEFINED,
        })
        .collect();
    Ok((b.module().assemble(), colors))
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

const SECOND: u64 = 1_000_000_000;

/// Records `f` into a fresh command buffer, submits it with a fence and waits.
fn one_shot(f: impl FnOnce(Cmd)) {
    let p = M::create_cmd_pool(Queue::Main, true).unwrap();
    let c = M::allocate_cmds(p, 1).unwrap()[0];
    M::begin(c, true).unwrap();
    f(c);
    M::end(c).unwrap();
    let fence = M::create_fence(false).unwrap();
    M::submit(Queue::Main, &[c], &[], &[], Some(fence)).unwrap();
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap(), "GPU work did not finish");
    assert!(M::fence_status(fence).unwrap());
    M::destroy_fence(fence);
    M::destroy_cmd_pool(p);
}

fn host(size: u64) -> OwnedBuffer<Metal> {
    let b = M::create_buffer(size, BufUsage::STORAGE | BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Host).unwrap();
    unsafe { b.ptr.write_bytes(0, size as usize) };
    b
}

fn bytes(b: &OwnedBuffer<Metal>) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(b.ptr, b.size as usize) }
}

fn u32s(b: &OwnedBuffer<Metal>) -> &mut [u32] {
    unsafe { std::slice::from_raw_parts_mut(b.ptr as *mut u32, b.size as usize / 4) }
}

fn image2d(format: Format, w: u32, h: u32, layers: u32, levels: u32, usage: ImageUsage) -> Image {
    let d = ImageDesc { format, dim: ImageDim::D2, width: w, height: h, depth_or_layers: layers, levels, usage: usage | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST, cube: false, mutable_format: false, block_views: false, samples: 1 };
    M::create_image(&d, false).unwrap_or_else(|e| panic!("{format:?}: {e}")).0
}

fn view(image: Image, format: Format, usage: ViewUsage) -> ImageView {
    let d = ViewDesc { format, dim: ViewDim::D2, swizzle: [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A], range: Subresources::COLOR, usage, min_lod: 0.0 };
    M::create_view(image, &d).unwrap()
}

fn layers(aspect: Aspects, level: u32, base: u32, n: u32) -> ImageLayers {
    ImageLayers { aspect_mask: aspect, mip_level: level, base_array_layer: base, layer_count: n }
}

fn region(aspect: Aspects, w: u32, h: u32, d: u32, n: u32) -> BufferImageCopy {
    BufferImageCopy { image_subresource: layers(aspect, 0, 0, n), image_extent: Extent3D { width: w, height: h, depth: d }, ..Default::default() }
}

fn full() -> Stages {
    Stages::ALL
}

fn barrier(c: Cmd) {
    M::barrier(c, full(), full(), &[MemoryBarrier::new(crate::gpu::hal::Access::MEMORY_WRITE, crate::gpu::hal::Access::MEMORY_READ)], &[]);
}

fn mix_bindings() -> Vec<BindingDesc> {
    let c = ShaderStages::COMPUTE;
    let b = |binding, kind| BindingDesc { binding, kind, count: 1, stages: c };
    vec![b(0, DescKind::StorageBuffer), b(1, DescKind::StorageBuffer), b(2, DescKind::SampledImage), b(3, DescKind::StorageImage), b(4, DescKind::SampledImage), b(5, DescKind::Sampler), b(6, DescKind::UniformBuffer)]
}

/// The binding test's resources, uploaded.
struct Mix {
    built: Built<Pipeline, PipelineLayout, BindLayout>,
    inb: OwnedBuffer<Metal>,
    outb: OwnedBuffer<Metal>,
    uni: OwnedBuffer<Metal>,
    img: ImageView,
    simg: (Image, ImageView),
    ftex: ImageView,
    smp: Sampler,
}

fn mix_setup(push: bool) -> Mix {
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let spirv = words(MIX);
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &mix_bindings(), push_mode: push, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    assert_eq!(built.push, push);
    let inb = host(256);
    for (i, v) in u32s(&inb).iter_mut().enumerate() {
        *v = i as u32 * 3;
    }
    let outb = host(256);
    let uni = host(256);
    u32s(&uni)[0] = 7;
    let img = image2d(Format::R32_UINT, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let ftex = image2d(Format::R8G8B8A8_UNORM, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let simg = image2d(Format::R32_UINT, 8, 8, 1, 1, ImageUsage::STORAGE);
    let up = host(256);
    for (i, v) in u32s(&up).iter_mut().enumerate() {
        *v = i as u32 * 100;
    }
    let up2 = host(256);
    for (i, t) in bytes(&up2).chunks_mut(4).enumerate() {
        t.copy_from_slice(&[i as u8, 0, 0, 255]);
    }
    one_shot(|c| {
        M::copy_buffer_to_image(c, up.buffer, img, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::copy_buffer_to_image(c, up2.buffer, ftex, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
    });
    M::destroy_buffer(up);
    M::destroy_buffer(up2);
    let smp = M::create_sampler(&nearest_sampler(AddressMode::ClampToEdge)).unwrap();
    Mix { built, inb, outb, uni, img: view(img, Format::R32_UINT, ViewUsage::Sampled), simg: (simg, view(simg, Format::R32_UINT, ViewUsage::Storage)), ftex: view(ftex, Format::R8G8B8A8_UNORM, ViewUsage::Sampled), smp }
}

impl Mix {
    fn buffers(&self) -> [(u32, DescKind, BufferRange); 3] {
        [
            (0, DescKind::StorageBuffer, M::buffer_range(self.inb.buffer, 0, 256)),
            (1, DescKind::StorageBuffer, M::buffer_range(self.outb.buffer, 0, 256)),
            (6, DescKind::UniformBuffer, M::buffer_range(self.uni.buffer, 0, 16)),
        ]
    }

    /// Dispatches (with `bind` binding) and checks the results; `img_zero`: binding 2 is null.
    fn run(&self, bind: impl FnOnce(Cmd), img_zero: bool) {
        u32s(&self.outb).fill(0);
        let rb = host(256);
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, self.built.pipeline);
            bind(c);
            let mut pc = [0u8; 8];
            pc[..4].copy_from_slice(&5u32.to_le_bytes());
            pc[4..].copy_from_slice(&2u32.to_le_bytes());
            M::push_constants(c, self.built.layout, ShaderStages::COMPUTE, 0, &pc);
            M::dispatch(c, 1, 1, 1);
            barrier(c);
            M::copy_image_to_buffer(c, self.simg.0, Layout::General, rb.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        });
        for i in 0..64u32 {
            let t = if img_zero { 0 } else { i * 100 };
            assert_eq!(u32s(&self.outb)[i as usize], i * 3 * 2 + 5 + t + i * 1000 + 7, "out[{i}]");
            assert_eq!(u32s(&rb)[i as usize], i * 2 + 1, "storage image texel {i}");
        }
        M::destroy_buffer(rb);
    }
}

#[test]
fn bindings_pushed_and_in_sets_agree() {
    // Pushed, whole.
    let m = mix_setup(true);
    let imgs = |m: &Mix| [[M::image_binding(m.img)], [M::image_binding(m.simg.1)], [M::image_binding(m.ftex)], [M::sampler_binding(m.smp)]];
    let i = imgs(&m);
    m.run(
        |c| {
            let images: [(u32, DescKind, &[ImageBinding]); 4] = [(2, DescKind::SampledImage, &i[0]), (3, DescKind::StorageImage, &i[1]), (4, DescKind::SampledImage, &i[2]), (5, DescKind::Sampler, &i[3])];
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &m.buffers(), &images);
        },
        false,
    );
    // Pushed in two parts (the core pushes what changed; the rest is kept).
    m.run(
        |c| {
            let b = m.buffers();
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &b[..2], &[(2, DescKind::SampledImage, &i[0]), (3, DescKind::StorageImage, &i[1])]);
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &b[2..], &[(4, DescKind::SampledImage, &i[2]), (5, DescKind::Sampler, &i[3])]);
        },
        false,
    );
    // A null sampled image reads zero.
    let null = [M::image_binding(ImageView::NULL)];
    m.run(
        |c| {
            let images: [(u32, DescKind, &[ImageBinding]); 4] = [(2, DescKind::SampledImage, &null), (3, DescKind::StorageImage, &i[1]), (4, DescKind::SampledImage, &i[2]), (5, DescKind::Sampler, &i[3])];
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &m.buffers(), &images);
        },
        true,
    );
    // An allocated, written and bound set.
    let s = mix_setup(false);
    let si = imgs(&s);
    let pool = M::create_desc_pool(4, &[(DescKind::StorageBuffer, 8)]).unwrap();
    let set = M::allocate_set(pool, s.built.set_layout).unwrap();
    M::write_set(set, &s.buffers(), &[(2, DescKind::SampledImage, &si[0]), (3, DescKind::StorageImage, &si[1]), (4, DescKind::SampledImage, &si[2]), (5, DescKind::Sampler, &si[3])]);
    s.run(|c| M::bind_set(c, BindPoint::Compute, s.built.layout, set), false);
    M::reset_desc_pool(pool);
    M::destroy_desc_pool(pool);
    eprintln!("bindings: whole push, partial pushes, a null image and a set give the expected 64 results each");
}

#[test]
fn dispatch_base_offsets_workgroup_ids() {
    let spirv = words(BASE);
    let b = BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[b], push_mode: true, push_constants: &[], cache_key: Some(1), program_hash: None, temporary: None }).unwrap();
    let out = host(4 * 64 * 6);
    one_shot(|c| {
        M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
        M::push_bindings(c, BindPoint::Compute, built.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(out.buffer, 0, out.size))], &[]);
        M::dispatch_base(c, [2, 0, 0], [2, 1, 1]);
        M::dispatch(c, 1, 1, 1);
    });
    let o = u32s(&out);
    for i in 0..64 * 6 {
        let want = match i / 64 {
            0 => 1000,
            2 => 1002,
            3 => 1003,
            _ => 0,
        };
        assert_eq!(o[i], want, "invocation {i}");
    }
}

/// Labels: the last value of each place is there once the command buffer completed, whether kept
/// (`tune metal_stages` 2) or written at once, with places that overlap in part in order.
#[test]
fn labels_hold_their_last_values() {
    let a = host(64);
    u32s(&a).iter_mut().for_each(|v| *v = 0xAAAA_AAAA);
    one_shot(|c| {
        let put = |at: u64, v: &[u8]| {
            barrier(c);
            M::update_label(c, a.buffer, at, 0x1000 + at, v);
            barrier(c);
        };
        put(0, &0u32.to_le_bytes());
        put(0, &1u32.to_le_bytes());
        put(8, &7u64.to_le_bytes());
        put(12, &9u32.to_le_bytes());
        put(16, &3u32.to_le_bytes());
        M::fill_buffer(c, a.buffer, 32, 8, 5);
        barrier(c);
        put(16, &4u32.to_le_bytes());
    });
    assert_eq!(u32s(&a)[..10], [1, 0xAAAA_AAAA, 7, 9, 4, 0xAAAA_AAAA, 0xAAAA_AAAA, 0xAAAA_AAAA, 5, 5]);
}

#[test]
fn shaders_that_write_memory_are_known() {
    assert!(crate::gpu::hal::metal::shader::writes_memory(&words(CHAIN)));
    assert!(!crate::gpu::hal::metal::shader::writes_memory(&words(include_bytes!("render/draw_fs.spv"))));
}

/// dispatch -> copy -> dispatch over 4 MiB, ordered only by barriers (resources untracked).
#[test]
fn barriers_order_dispatch_copy_dispatch() {
    const N: u64 = 1 << 20;
    let spirv = words(CHAIN);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: true, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let a = host(N * 4);
    for (i, v) in u32s(&a).iter_mut().enumerate() {
        *v = i as u32;
    }
    let dev = |n| M::create_buffer(n, BufUsage::STORAGE | BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Device).unwrap();
    let (b, c_) = (dev(N * 4), dev(N * 4));
    let d = host(N * 4);
    let pass = |c: Cmd, src: Buffer, dst: Buffer, mul: u32, add: u32| {
        let r = |b| M::buffer_range(b, 0, N * 4);
        M::push_bindings(c, BindPoint::Compute, built.layout, &[(0, DescKind::StorageBuffer, r(src)), (1, DescKind::StorageBuffer, r(dst))], &[]);
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&mul.to_le_bytes());
        p[4..].copy_from_slice(&add.to_le_bytes());
        M::push_constants(c, built.layout, ShaderStages::COMPUTE, 0, &p);
        M::dispatch(c, (N / 256) as u32, 1, 1);
    };
    one_shot(|c| {
        M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
        pass(c, a.buffer, b.buffer, 3, 1);
        M::barrier(c, Stages::COMPUTE, Stages::TRANSFER, &[], &[]);
        M::copy_buffer(c, b.buffer, c_.buffer, &[BufferCopy { src_offset: 0, dst_offset: 0, size: N * 4 }]);
        M::barrier(c, Stages::TRANSFER, Stages::COMPUTE, &[], &[]);
        pass(c, c_.buffer, d.buffer, 2, 5);
    });
    for (i, v) in u32s(&d).iter().enumerate() {
        assert_eq!(*v, (i as u32 * 3 + 1) * 2 + 5, "element {i}");
    }
    eprintln!("barriers: {N} elements through dispatch -> copy -> dispatch");
}

/// A chain of dispatches, each in a command buffer of its own that starts with a full barrier (as a
/// batch's prologue does), reads what the one before wrote: submitted together, by twos (a prologue
/// and its batch) and one by one.
#[test]
fn a_barrier_at_a_command_buffers_start_orders_it_after_the_queues_earlier_ones() {
    const N: u64 = 1 << 20;
    const LINKS: usize = 32;
    let spirv = words(CHAIN);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: true, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (a, b) = (host(N * 4), host(N * 4));
    let pool = M::create_cmd_pool(Queue::Main, true).unwrap();
    for together in [LINKS, 2, 1] {
        for (i, v) in u32s(&a).iter_mut().enumerate() {
            *v = i as u32;
        }
        u32s(&b).fill(0);
        let cmds = M::allocate_cmds(pool, LINKS as u32).unwrap();
        for (k, &c) in cmds.iter().enumerate() {
            let (src, dst) = if k % 2 == 0 { (a.buffer, b.buffer) } else { (b.buffer, a.buffer) };
            let r = |b| M::buffer_range(b, 0, N * 4);
            M::begin(c, true).unwrap();
            barrier(c);
            M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
            M::push_bindings(c, BindPoint::Compute, built.layout, &[(0, DescKind::StorageBuffer, r(src)), (1, DescKind::StorageBuffer, r(dst))], &[]);
            let mut p = [0u8; 8];
            p[..4].copy_from_slice(&1u32.to_le_bytes());
            p[4..].copy_from_slice(&(k as u32 + 1).to_le_bytes());
            M::push_constants(c, built.layout, ShaderStages::COMPUTE, 0, &p);
            M::dispatch(c, (N / 256) as u32, 1, 1);
            M::end(c).unwrap();
        }
        let fence = M::create_fence(false).unwrap();
        let groups: Vec<&[Cmd]> = cmds.chunks(together).collect();
        for (k, g) in groups.iter().enumerate() {
            M::submit(Queue::Main, g, &[], &[], (k + 1 == groups.len()).then_some(fence)).unwrap();
        }
        assert!(M::wait_fence(fence, 10 * SECOND).unwrap(), "GPU work did not finish");
        M::destroy_fence(fence);
        let sum = (1..=LINKS as u32).sum::<u32>();
        let wrong = u32s(&a).iter().enumerate().filter(|&(i, v)| *v != i as u32 + sum).count();
        assert_eq!(wrong, 0, "{together} command buffers a submission");
    }
    M::destroy_cmd_pool(pool);
}

/// `split`: the command buffer between runs after what was recorded before it and before what was
/// recorded after, whenever its own dispatches are recorded; again with the recycled ones.
#[test]
fn a_split_command_buffer_runs_between() {
    const N: u64 = 1 << 20;
    const SPLITS: u32 = 8;
    let spirv = words(CHAIN);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: true, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (a, b) = (host(N * 4), host(N * 4));
    let pass = |c: Cmd, src: Buffer, dst: Buffer, mul: u32, add: u32| {
        let r = |b| M::buffer_range(b, 0, N * 4);
        M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
        M::push_bindings(c, BindPoint::Compute, built.layout, &[(0, DescKind::StorageBuffer, r(src)), (1, DescKind::StorageBuffer, r(dst))], &[]);
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&mul.to_le_bytes());
        p[4..].copy_from_slice(&add.to_le_bytes());
        M::push_constants(c, built.layout, ShaderStages::COMPUTE, 0, &p);
        M::dispatch(c, (N / 256) as u32, 1, 1);
    };
    for _ in 0..3 {
        for (i, v) in u32s(&a).iter_mut().enumerate() {
            *v = i as u32;
        }
        u32s(&b).fill(0);
        // a -> b (x1 + 1) in the command buffer, b -> a (x3 + k) in the one split off after it.
        one_shot(|c| {
            let mut sides = Vec::new();
            for _ in 0..SPLITS {
                pass(c, a.buffer, b.buffer, 1, 1);
                sides.push(M::split(c).expect("a split"));
            }
            pass(c, a.buffer, b.buffer, 1, 0);
            for (k, side) in sides.into_iter().enumerate().rev() {
                pass(side, b.buffer, a.buffer, 3, k as u32);
            }
        });
        let want = |i: u32| (0..SPLITS).fold(i, |v, k| v.wrapping_add(1).wrapping_mul(3).wrapping_add(k));
        let wrong = u32s(&b).iter().enumerate().filter(|&(i, v)| *v != want(i as u32)).count();
        assert_eq!(wrong, 0);
    }
}

#[test]
fn buffer_transfers() {
    let a = host(4096);
    let b = host(4096);
    for (i, x) in bytes(&a).iter_mut().enumerate() {
        *x = (i * 7) as u8;
    }
    let data: Vec<u8> = (0..256u32).flat_map(|i| (i ^ 0x5a5a).to_le_bytes()).collect();
    one_shot(|c| {
        M::copy_buffer(c, a.buffer, b.buffer, &[BufferCopy { src_offset: 16, dst_offset: 0, size: 1024 }, BufferCopy { src_offset: 0, dst_offset: 2048, size: 16 }]);
        M::fill_buffer(c, b.buffer, 1024, 256, 0x0101_0101);
        M::fill_buffer(c, b.buffer, 1280, 256, 0xdead_beef);
        M::update_buffer(c, b.buffer, 3072, &data[..1024]);
    });
    let bb = bytes(&b);
    for i in 0..1024 {
        assert_eq!(bb[i], ((i + 16) * 7) as u8);
    }
    assert!(bb[1024..1280].iter().all(|x| *x == 1));
    assert!(u32s(&b)[320..384].iter().all(|x| *x == 0xdead_beef));
    assert_eq!(&bb[2048..2064], &bytes(&a)[..16]);
    assert_eq!(&bb[3072..4096], &data[..1024]);
    // To the end (WHOLE_SIZE), with a pattern.
    one_shot(|c| M::fill_buffer(c, b.buffer, 4000, u64::MAX, 0x0102_0304));
    assert!(u32s(&b)[1000..].iter().all(|x| *x == 0x0102_0304));
    assert_eq!(bytes(&b)[3999], data[927]);
}

/// Bytes through buffer -> image -> buffer for several formats, layers and a 3D image.
#[test]
fn buffer_image_round_trips() {
    let cases: &[(Format, Aspects, u32)] = &[
        (Format::R8G8B8A8_UNORM, Aspects::COLOR, 4),
        (Format::R16_SFLOAT, Aspects::COLOR, 2),
        (Format::R32G32B32A32_SFLOAT, Aspects::COLOR, 16),
        (Format::A2B10G10R10_UNORM_PACK32, Aspects::COLOR, 4),
        (Format::BC1_RGBA_UNORM_BLOCK, Aspects::COLOR, 8),
        (Format::BC7_UNORM_BLOCK, Aspects::COLOR, 16),
        (Format::D32_SFLOAT, Aspects::DEPTH, 4),
        (Format::D16_UNORM, Aspects::DEPTH, 2),
        (Format::S8_UINT, Aspects::STENCIL, 1),
        (Format::D32_SFLOAT_S8_UINT, Aspects::DEPTH, 4),
        (Format::D32_SFLOAT_S8_UINT, Aspects::STENCIL, 1),
    ];
    let (w, h, n) = (16u32, 16u32, 2u32);
    for &(f, aspect, unit) in cases {
        let block = if f.is_compressed() { 4 } else { 1 };
        let size = ((w / block) * (h / block) * unit * n) as u64;
        let src = host(size);
        for (i, x) in bytes(&src).iter_mut().enumerate() {
            // Depth values stay in [0, 1] (floats with a small exponent byte).
            *x = if aspect == Aspects::DEPTH && unit == 4 && i % 4 == 3 { 0x3e } else { (i * 13 + 1) as u8 };
        }
        let dst = host(size);
        let usage = if aspect == Aspects::COLOR { ImageUsage::SAMPLED } else { ImageUsage::DEPTH_TARGET };
        let img = image2d(f, w, h, n, 1, usage);
        let r = region(aspect, w, h, 1, n);
        one_shot(|c| {
            M::copy_buffer_to_image(c, src.buffer, img, Layout::General, &[r]);
            barrier(c);
            M::copy_image_to_buffer(c, img, Layout::General, dst.buffer, &[r]);
        });
        assert_eq!(bytes(&src), bytes(&dst), "{f:?} {aspect:?}");
        M::destroy_image(img, NoMemory);
    }
    // 3D: 8x8x4 RGBA8, with a row length and an offset.
    let d = ImageDesc { format: Format::R8G8B8A8_UNORM, dim: ImageDim::D3, width: 8, height: 8, depth_or_layers: 4, levels: 1, usage: ImageUsage::SAMPLED | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST, cube: false, mutable_format: false, block_views: false, samples: 1 };
    let (img, _, _) = M::create_image(&d, false).unwrap();
    let src = host(64 + 10 * 8 * 4 * 4);
    for (i, x) in bytes(&src).iter_mut().enumerate() {
        *x = i as u8;
    }
    let dst = host(8 * 8 * 4 * 4);
    one_shot(|c| {
        let up = BufferImageCopy { buffer_offset: 64, buffer_row_length: 10, buffer_image_height: 8, image_subresource: layers(Aspects::COLOR, 0, 0, 1), image_offset: Offset3D::default(), image_extent: Extent3D { width: 8, height: 8, depth: 4 } };
        M::copy_buffer_to_image(c, src.buffer, img, Layout::General, &[up]);
        barrier(c);
        M::copy_image_to_buffer(c, img, Layout::General, dst.buffer, &[region(Aspects::COLOR, 8, 8, 4, 1)]);
    });
    for z in 0..4 {
        for y in 0..8 {
            let s = 64 + (z * 80 + y * 10) * 4;
            let o = (z * 64 + y * 8) * 4;
            assert_eq!(&bytes(&dst)[o..o + 32], &bytes(&src)[s..s + 32], "3D row {y} of slice {z}");
        }
    }
    eprintln!("buffer <-> image: {} format/aspect cases with 2 layers, and a 3D image with a row pitch", cases.len());
}

#[test]
fn image_copies_blits_and_clears() {
    let rgba = Format::R8G8B8A8_UNORM;
    // copy_image: same format (a region), and R32_UINT into RGBA8 (same texel size).
    let a = image2d(rgba, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let b = image2d(rgba, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let u = image2d(Format::R32_UINT, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let src = host(256);
    for (i, x) in bytes(&src).iter_mut().enumerate() {
        *x = i as u8;
    }
    let out = host(256);
    let out2 = host(256);
    let whole = layers(Aspects::COLOR, 0, 0, 1);
    one_shot(|c| {
        M::clear_color_image(c, b, Layout::General, ClearColor::Float([0.0, 0.0, 0.0, 0.0]), &[Subresources::COLOR]);
        M::copy_buffer_to_image(c, src.buffer, a, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::copy_buffer_to_image(c, src.buffer, u, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        barrier(c);
        let r = ImageCopy { src_subresource: whole, src_offset: Offset3D { x: 2, y: 2, z: 0 }, dst_subresource: whole, dst_offset: Offset3D { x: 0, y: 0, z: 0 }, extent: Extent3D { width: 4, height: 4, depth: 1 } };
        M::copy_image(c, a, Layout::General, b, Layout::General, &[r]);
        let all = ImageCopy { src_subresource: whole, dst_subresource: whole, extent: Extent3D { width: 8, height: 8, depth: 1 }, ..Default::default() };
        M::copy_image(c, u, Layout::General, a, Layout::General, &[all]);
        barrier(c);
        M::copy_image_to_buffer(c, b, Layout::General, out.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::copy_image_to_buffer(c, a, Layout::General, out2.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
    });
    let (s, o) = (bytes(&src), bytes(&out));
    for y in 0..8 {
        for x in 0..8 {
            let want = if x < 4 && y < 4 { &s[((y + 2) * 8 + x + 2) * 4..][..4] } else { &[0u8; 4][..] };
            assert_eq!(&o[(y * 8 + x) * 4..][..4], want, "copy_image texel {x},{y}");
        }
    }
    assert_eq!(bytes(&out2), s, "R32_UINT -> RGBA8 copy");

    // blit: 8x8 -> 4x4 nearest (dst (x, y) = src (2x+1, 2y+1)), and a mirrored same-size blit.
    let small = image2d(rgba, 4, 4, 1, 1, ImageUsage::SAMPLED);
    let flip = image2d(rgba, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let o_small = host(64);
    let o_flip = host(256);
    one_shot(|c| {
        M::copy_buffer_to_image(c, src.buffer, a, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        barrier(c);
        let o = |x, y| Offset3D { x, y, z: 0 };
        M::blit_image(c, a, Layout::General, small, Layout::General, &[ImageBlit { src_subresource: whole, src_offsets: [o(0, 0), o(8, 8)], dst_subresource: whole, dst_offsets: [o(0, 0), o(4, 4)] }], Filter::Nearest);
        M::blit_image(c, a, Layout::General, flip, Layout::General, &[ImageBlit { src_subresource: whole, src_offsets: [o(0, 0), o(8, 8)], dst_subresource: whole, dst_offsets: [o(8, 0), o(0, 8)] }], Filter::Nearest);
        barrier(c);
        M::copy_image_to_buffer(c, small, Layout::General, o_small.buffer, &[region(Aspects::COLOR, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, flip, Layout::General, o_flip.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
    });
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(&bytes(&o_small)[(y * 4 + x) * 4..][..4], &s[((2 * y + 1) * 8 + 2 * x + 1) * 4..][..4], "downscaled texel {x},{y}");
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(&bytes(&o_flip)[(y * 8 + x) * 4..][..4], &s[(y * 8 + 7 - x) * 4..][..4], "mirrored texel {x},{y}");
        }
    }

    // Clears: a float colour, an integer colour on one layer and level only, depth, stencil.
    let arr = image2d(Format::R32_UINT, 4, 4, 3, 2, ImageUsage::SAMPLED);
    let d32 = image2d(Format::D32_SFLOAT, 4, 4, 1, 1, ImageUsage::DEPTH_TARGET);
    let ds = image2d(Format::D32_SFLOAT_S8_UINT, 4, 4, 1, 1, ImageUsage::DEPTH_TARGET);
    let (c_rgba, c_arr, c_arr1, c_d, c_dd, c_ds) = (host(64), host(48 * 4), host(16), host(64), host(64), host(16));
    one_shot(|c| {
        M::clear_color_image(c, b, Layout::General, ClearColor::Float([1.0, 0.5, 0.0, 1.0]), &[Subresources::COLOR]);
        M::clear_color_image(c, arr, Layout::General, ClearColor::Uint([9, 0, 0, 0]), &[Subresources::COLOR]);
        M::clear_depth_stencil_image(c, d32, Layout::General, 0.25, 0, &[Subresources::all(Aspects::DEPTH)]);
        M::clear_depth_stencil_image(c, ds, Layout::General, 0.75, 7, &[Subresources::all(Aspects::DEPTH | Aspects::STENCIL)]);
        barrier(c);
        let one = Subresources { aspects: Aspects::COLOR, base_level: 0, levels: 1, base_layer: 1, layers: 1 };
        M::clear_color_image(c, arr, Layout::General, ClearColor::Uint([0x1234_5678, 0, 0, 0]), &[one]);
        barrier(c);
        M::copy_image_to_buffer(c, b, Layout::General, c_rgba.buffer, &[region(Aspects::COLOR, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, arr, Layout::General, c_arr.buffer, &[region(Aspects::COLOR, 4, 4, 1, 3)]);
        let mut l1 = region(Aspects::COLOR, 2, 2, 1, 1);
        l1.image_subresource = layers(Aspects::COLOR, 1, 1, 1);
        M::copy_image_to_buffer(c, arr, Layout::General, c_arr1.buffer, &[l1]);
        M::copy_image_to_buffer(c, d32, Layout::General, c_d.buffer, &[region(Aspects::DEPTH, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, ds, Layout::General, c_dd.buffer, &[region(Aspects::DEPTH, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, ds, Layout::General, c_ds.buffer, &[region(Aspects::STENCIL, 4, 4, 1, 1)]);
    });
    assert!(bytes(&c_rgba).chunks(4).all(|t| t == [255, 128, 0, 255]), "{:?}", &bytes(&c_rgba)[..4]);
    let arr_v = u32s(&c_arr);
    assert!(arr_v[..16].iter().all(|v| *v == 9) && arr_v[16..32].iter().all(|v| *v == 0x1234_5678) && arr_v[32..].iter().all(|v| *v == 9), "{arr_v:?}");
    assert!(u32s(&c_arr1)[..4].iter().all(|v| *v == 9), "level 1 of layer 1 kept");
    assert!(u32s(&c_d).iter().all(|v| f32::from_bits(*v) == 0.25));
    assert!(u32s(&c_dd).iter().all(|v| f32::from_bits(*v) == 0.75));
    assert!(bytes(&c_ds).iter().all(|v| *v == 7));
    eprintln!("copy_image (same and reinterpreted formats), blits (downscale, mirror) and clears (float, uint per layer, depth, stencil) checked");
}

#[test]
fn fences_and_timelines() {
    let host_t = M::create_timeline(0).unwrap();
    let gpu_t = M::create_timeline(0).unwrap();
    let fence = M::create_fence(false).unwrap();
    assert!(!M::fence_status(fence).unwrap());
    let p = M::create_cmd_pool(Queue::Main, false).unwrap();
    let c = M::allocate_cmds(p, 1).unwrap()[0];
    let buf = host(16);
    M::begin(c, true).unwrap();
    M::fill_buffer(c, buf.buffer, 0, 16, 0x2a2a_2a2a);
    M::end(c).unwrap();
    // The GPU waits for the host.
    M::submit(Queue::Main, &[c], &[(host_t, 1, Wait::All)], &[(gpu_t, 5)], Some(fence)).unwrap();
    assert!(!M::wait_timeline(gpu_t, 5, 50_000_000).unwrap(), "ran before the host signalled");
    assert!(!M::wait_fence(fence, 1_000_000).unwrap());
    assert_eq!(u32s(&buf)[0], 0);
    M::signal_timeline(host_t, 1).unwrap();
    assert!(M::wait_timeline(gpu_t, 5, 10 * SECOND).unwrap());
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap());
    assert_eq!(M::timeline_value(gpu_t), 5);
    assert_eq!(u32s(&buf)[0], 0x2a2a_2a2a);
    // Reset, and signalled again by an empty submission.
    M::reset_fence(fence).unwrap();
    assert!(!M::fence_status(fence).unwrap());
    M::submit(Queue::Main, &[], &[], &[], Some(fence)).unwrap();
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap());
    // The runtime's timelines: batches in one submission, and progress.
    let tl = M::timelines();
    assert!(tl.copied.is_none() && tl.compute.is_none());
    let before = M::progress_value();
    let next = M::timeline_value(tl.batches) + 1;
    M::reset_cmd_pool(p);
    M::begin(c, true).unwrap();
    M::fill_buffer(c, buf.buffer, 0, 16, 0x0303_0303);
    M::end(c).unwrap();
    M::submit_batches(&[(&[c], 0, next, 0), (&[], 0, next + 1, 0)], Some(fence)).unwrap();
    assert!(M::wait_timeline(tl.batches, next + 1, 10 * SECOND).unwrap());
    assert!(M::progress_value() > before);
    assert!(M::wait_timeline(tl.progress, M::progress_value(), 10 * SECOND).unwrap());
    assert_eq!(u32s(&buf)[0], 0x0303_0303);
    M::destroy_cmd_pool(p);
    M::destroy_fence(fence);
    M::destroy_timeline(host_t);
    M::destroy_timeline(gpu_t);
}

/// `calibrate`: a GPU timestamp written between two host counter readings maps (through the
/// calibration and `timestamp_period`) to a host time between them; two calibrations a while
/// apart agree on the tick rate.
#[test]
fn calibrated_timestamps() {
    let (g0, h0, err) = calibrate_with_error().expect("calibration");
    eprintln!("calibration: gpu {g0}, host {h0} ns, window {err} ns");
    assert!(err < 1_000_000, "{err} ns between the host readings");
    let period = M::timestamp_period() as f64;
    let q = M::create_query_pool(1).unwrap();
    let before = host_counter();
    one_shot(|c| {
        M::reset_queries(c, q, 0, 1);
        M::write_timestamp(c, q, 0);
    });
    let after = host_counter();
    let mut t = [0u64; 1];
    assert!(M::query_ticks(q, 0, &mut t, true).unwrap());
    let at = h0 as f64 + (t[0] as f64 - g0 as f64) * period;
    eprintln!("timestamp at host {:.0} ns: {:.0} ns after the submission began, {:.0} ns before its wait ended", at, at - before as f64, after as f64 - at);
    // (Half a millisecond either side: the calibration's window and the clocks' granularity.)
    assert!(at > before as f64 - 500_000.0 && at < after as f64 + 500_000.0, "the GPU timestamp maps outside the submission");
    std::thread::sleep(std::time::Duration::from_millis(200));
    let (g1, h1, _) = calibrate_with_error().unwrap();
    let rate = (h1 - h0) as f64 / (g1 - g0) as f64;
    eprintln!("calibration: {rate:.4} ns per tick over 200 ms, timestamp_period {period:.4}");
    assert!((rate / period - 1.0).abs() < 0.001, "the ticks' rate {rate} against timestamp_period {period}");
    M::destroy_query_pool(q);
}

#[test]
fn timestamps() {
    let q = M::create_query_pool(4).unwrap();
    let a = host(1 << 20);
    let b = host(1 << 20);
    one_shot(|c| {
        M::reset_queries(c, q, 0, 4);
        M::write_timestamp(c, q, 0);
        M::copy_buffer(c, a.buffer, b.buffer, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 1 << 20 }]);
        M::write_timestamp(c, q, 1);
    });
    let mut t = [0u64; 2];
    assert!(M::query_ticks(q, 0, &mut t, true).unwrap());
    assert!(t[0] > 0 && t[1] >= t[0], "{t:?}");
    let mut av = [[9u64; 2]; 2];
    M::query_ticks_available(q, 2, &mut av).unwrap();
    assert_eq!(av, [[0, 0]; 2], "unwritten");
    let mut u = [0u64; 1];
    assert!(!M::query_ticks(q, 3, &mut u, false).unwrap());
    let period = M::timestamp_period();
    assert!(period > 0.0);
    eprintln!("timestamps: copy of 1 MiB between ticks {} and {} ({:.1} us, {period} ns/tick)", t[0], t[1], (t[1] - t[0]) as f64 * period as f64 / 1000.0);
    M::destroy_query_pool(q);
}

/// The runtime's translated compute stages: each built and dispatched once, every buffer bound
/// to a zeroed buffer of its own, images and samplers left null (stand-ins).
#[test]
fn translated_compute_stages() {
    let dir = std::env::var("METAL_SPV_IN").unwrap_or_else(|_| format!("{}/Games/prism5-mac/spv-title", std::env::var("HOME").unwrap_or_default()));
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("translated stages: {dir} not there; skipped");
        return;
    };
    let mut paths: Vec<_> = rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
    paths.sort();
    let scratch = M::create_buffer(1 << 20, BufUsage::STORAGE, Placement::Device).unwrap();
    let (mut built_n, mut failed, mut dispatched) = (0, Vec::new(), 0);
    let t0 = std::time::Instant::now();
    for path in &paths {
        let spirv = words(&std::fs::read(path).unwrap());
        let Ok((stage, layout, push)) = shader::reflect(&spirv) else { continue };
        if stage != shader::Stage::Compute {
            continue;
        }
        let bindings: Vec<BindingDesc> = layout
            .slots
            .iter()
            .map(|s| BindingDesc {
                binding: s.binding,
                kind: match s.kind {
                    SlotKind::Buffer => DescKind::StorageBuffer,
                    SlotKind::UniformBuffer => DescKind::UniformBuffer,
                    SlotKind::Texture => DescKind::SampledImage,
                    SlotKind::StorageTexture => DescKind::StorageImage,
                    SlotKind::Sampler => DescKind::Sampler,
                },
                count: s.count,
                stages: ShaderStages::COMPUTE,
            })
            .collect();
        let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 128 }];
        let b = match M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &bindings, push_mode: true, push_constants: if push { &pc } else { &[] }, cache_key: None, program_hash: None, temporary: None }) {
            Ok(b) => b,
            Err(e) => {
                failed.push(format!("{}: {e}", path.file_name().unwrap().to_string_lossy()));
                continue;
            }
        };
        built_n += 1;
        let bufs: Vec<(u32, DescKind, BufferRange)> = bindings.iter().filter(|x| x.kind.is_buffer()).map(|x| (x.binding, x.kind, M::buffer_range(scratch.buffer, 0, 1 << 20))).collect();
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, b.pipeline);
            M::push_bindings(c, BindPoint::Compute, b.layout, &bufs, &[]);
            M::push_constants(c, b.layout, ShaderStages::COMPUTE, 0, &[0u8; 128]);
            M::dispatch(c, 1, 1, 1);
        });
        dispatched += 1;
        M::destroy_pipeline(b.pipeline);
        M::destroy_pipeline_layout(b.layout);
        M::destroy_bind_layout(b.set_layout);
    }
    for f in failed.iter().take(10) {
        eprintln!("  {f}");
    }
    eprintln!("translated compute stages: {built_n} built, {dispatched} dispatched and completed, {} failed ({:.1} s)", failed.len(), t0.elapsed().as_secs_f64());
    assert!(failed.is_empty());
    assert!(built_n > 0);
}

#[test]
fn refusals_and_draws_outside_passes() {
    let spirv = words(CHAIN);
    let st = [crate::gpu::hal::GfxStage { kind: StageKind::Geometry, spirv: &spirv, name: "gs".into() }];
    let gb = GfxBuild {
        stages: &st,
        bindings: &[],
        push_mode: true,
        push_constants: &[],
        topology_class: Topology::TriangleList,
        patches: false,
        depth_clamp: false, viewport_clamp: false, fill: 0,
        colors: &[],
        blend: &[],
        depth: Format::UNDEFINED,
        cache_key: 0,
        code_fingerprint: 0, writes: None,
        describe: &|| String::new(),
    };
    assert!(M::build_graphics(&gb).unwrap_err().contains("without a vertex stage"));
    assert!(!M::checkpoints_on());
    // A layout with push constants only.
    let l = M::create_pipeline_layout(None, &[PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 16 }]).unwrap();
    M::destroy_pipeline_layout(l);
    // Draw commands outside a render pass record nothing and do not disturb the command buffer.
    one_shot(|c| {
        M::set_viewport(c, Viewport::default());
        M::draw(c, 3, 1, 0, 0);
        M::end_rendering(c);
    });
    let _ = (BorderColor::OpaqueBlack, Swizzle::R);
}

/// New images and buffers read as zero, after many of the same kinds were filled with a pattern
/// (infinities for half floats) and freed: a 3D RGBA16F volume with two levels, an R32F array,
/// BC7 with three levels, D32S8 (both planes) and a cube; device and host buffers.
/// `METAL_NO_ZEROING=1` (the clears off) shows what new images hold without them.
#[test]
fn new_images_and_buffers_read_zero() {
    struct Kind {
        format: Format,
        dim: ImageDim,
        size: [u32; 3],
        levels: u32,
        cube: bool,
        /// (aspect, bytes per texel or 4x4 block, block size)
        planes: &'static [(Aspects, u32, u32)],
    }
    let kinds = [
        Kind { format: Format::R16G16B16A16_SFLOAT, dim: ImageDim::D3, size: [64, 64, 16], levels: 2, cube: false, planes: &[(Aspects::COLOR, 8, 1)] },
        Kind { format: Format::R32_SFLOAT, dim: ImageDim::D2, size: [256, 256, 2], levels: 1, cube: false, planes: &[(Aspects::COLOR, 4, 1)] },
        Kind { format: Format::BC7_UNORM_BLOCK, dim: ImageDim::D2, size: [128, 128, 1], levels: 3, cube: false, planes: &[(Aspects::COLOR, 16, 4)] },
        Kind { format: Format::D32_SFLOAT_S8_UINT, dim: ImageDim::D2, size: [128, 128, 1], levels: 1, cube: false, planes: &[(Aspects::DEPTH, 4, 1), (Aspects::STENCIL, 1, 1)] },
        Kind { format: Format::R8G8B8A8_UNORM, dim: ImageDim::D2, size: [32, 32, 6], levels: 2, cube: true, planes: &[(Aspects::COLOR, 4, 1)] },
    ];
    let make = |k: &Kind| {
        let usage = if k.format.is_depth() { ImageUsage::DEPTH_TARGET } else { ImageUsage::SAMPLED };
        let d = ImageDesc { format: k.format, dim: k.dim, width: k.size[0], height: k.size[1], depth_or_layers: k.size[2], levels: k.levels, usage: usage | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST, cube: k.cube, mutable_format: false, block_views: false, samples: 1 };
        M::create_image(&d, false).unwrap().0
    };
    // Every (level, plane) region of an image, and its bytes.
    let regions = |k: &Kind| -> Vec<(BufferImageCopy, u64)> {
        let mut v = Vec::new();
        let mut off = 0;
        for &(aspect, texel, block) in k.planes {
            for level in 0..k.levels {
                let (w, h) = ((k.size[0] >> level).max(1), (k.size[1] >> level).max(1));
                let (d, n) = if k.dim == ImageDim::D3 { ((k.size[2] >> level).max(1), 1) } else { (1, k.size[2]) };
                let bytes = (w.div_ceil(block) * h.div_ceil(block) * texel * d * n) as u64;
                let r = BufferImageCopy { buffer_offset: off, image_subresource: layers(aspect, level, 0, n), image_extent: Extent3D { width: w, height: h, depth: d }, ..Default::default() };
                v.push((r, bytes));
                off += bytes.next_multiple_of(16);
            }
        }
        v
    };
    let total = |k: &Kind| regions(k).iter().map(|r| r.1.next_multiple_of(16)).sum::<u64>();
    // Filled with a pattern (0x7c: +inf in the high byte of each half), then freed, many times.
    for _ in 0..6 {
        let mut made = Vec::new();
        for k in &kinds {
            let img = make(k);
            let src = host(total(k));
            for (i, b) in bytes(&src).iter_mut().enumerate() {
                *b = if k.format.is_depth() { [0x00, 0x00, 0x80, 0x3f][i % 4] } else { 0x7c };
            }
            made.push((img, src));
        }
        one_shot(|c| {
            for (k, (img, src)) in kinds.iter().zip(&made) {
                let r: Vec<BufferImageCopy> = regions(k).into_iter().map(|r| r.0).collect();
                M::copy_buffer_to_image(c, src.buffer, *img, Layout::General, &r);
            }
        });
        for (img, src) in made {
            M::destroy_image(img, NoMemory);
            M::destroy_buffer(src);
        }
    }
    let off = std::env::var("METAL_NO_ZEROING").is_ok_and(|v| v == "1");
    let t0 = std::time::Instant::now();
    let fresh: Vec<Image> = kinds.iter().map(make).collect();
    let made_in = t0.elapsed();
    if off {
        ZEROING.lock().unwrap().clear();
    }
    let outs: Vec<OwnedBuffer<Metal>> = kinds.iter().map(|k| host(total(k))).collect();
    for o in &outs {
        bytes(o).fill(0xee);
    }
    let t1 = std::time::Instant::now();
    one_shot(|c| {
        for ((k, img), out) in kinds.iter().zip(&fresh).zip(&outs) {
            let r: Vec<BufferImageCopy> = regions(k).into_iter().map(|r| r.0).collect();
            M::copy_image_to_buffer(c, *img, Layout::General, out.buffer, &r);
        }
    });
    let read_in = t1.elapsed();
    let mut nonzero = 0;
    for ((k, out), img) in kinds.iter().zip(&outs).zip(fresh) {
        for (r, n) in regions(k) {
            let b = &bytes(out)[r.buffer_offset as usize..][..n as usize];
            let bad = b.iter().filter(|x| **x != 0).count();
            nonzero += bad;
            if !off {
                assert_eq!(bad, 0, "{:?} level {} {:?}: {bad} of {n} bytes not zero", k.format, r.image_subresource.mip_level, r.image_subresource.aspect_mask);
            }
        }
        M::destroy_image(img, NoMemory);
    }
    eprintln!("new images: {} made in {made_in:?}, cleared and read back in {read_in:?}; {nonzero} bytes not zero{}", kinds.len(), if off { " (clears off)" } else { "" });
    // The cost: a 3840x2160 RGBA16F target and a 256^3 RGBA16F volume (190 MB), cleared by the
    // next submission (an empty one here).
    let big = [
        ImageDesc { format: Format::R16G16B16A16_SFLOAT, dim: ImageDim::D2, width: 3840, height: 2160, depth_or_layers: 1, levels: 1, usage: ImageUsage::COLOR_TARGET | ImageUsage::SAMPLED, cube: false, mutable_format: false, block_views: false, samples: 1 },
        ImageDesc { format: Format::R16G16B16A16_SFLOAT, dim: ImageDim::D3, width: 256, height: 256, depth_or_layers: 256, levels: 1, usage: ImageUsage::STORAGE | ImageUsage::SAMPLED, cube: false, mutable_format: false, block_views: false, samples: 1 },
    ];
    let imgs: Vec<Image> = big.iter().map(|d| M::create_image(d, false).unwrap().0).collect();
    let t2 = std::time::Instant::now();
    one_shot(|_| {});
    eprintln!("clearing 190 MB of new images: {:?} (submission to completion)", t2.elapsed());
    for i in imgs {
        M::destroy_image(i, NoMemory);
    }
    // Buffers: device-local ones filled on the GPU and host ones by the CPU, freed, made again.
    for _ in 0..6 {
        let d = M::create_buffer(1 << 20, BufUsage::STORAGE | BufUsage::TRANSFER_DST, Placement::Device).unwrap();
        let h = M::create_buffer(1 << 20, BufUsage::STORAGE, Placement::Host).unwrap();
        unsafe { h.ptr.write_bytes(0xab, 1 << 20) };
        one_shot(|c| M::fill_buffer(c, d.buffer, 0, 1 << 20, 0xabab_abab));
        M::destroy_buffer(d);
        M::destroy_buffer(h);
    }
    let d = M::create_buffer(1 << 20, BufUsage::STORAGE | BufUsage::TRANSFER_SRC, Placement::Device).unwrap();
    let h = M::create_buffer(1 << 20, BufUsage::STORAGE, Placement::Host).unwrap();
    let out = host(1 << 20);
    bytes(&out).fill(0xee);
    one_shot(|c| M::copy_buffer(c, d.buffer, out.buffer, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 1 << 20 }]));
    assert!(bytes(&out).iter().all(|x| *x == 0), "a new device buffer reads zero");
    assert!(unsafe { std::slice::from_raw_parts(h.ptr, 1 << 20) }.iter().all(|x| *x == 0), "a new host buffer reads zero");
}

/// Command buffers submitted back to back: CB1 writes a 16 MiB buffer and a small vertex buffer
/// with compute; CB2 reads the first with compute and the second in a render pass, with no
/// barrier but the full one the core records at a batch's start. Every iteration's results come
/// from that iteration's CB1. `METAL_ORDER_TEST_BARRIER=0` leaves CB2's barrier out (then only
/// the command buffers' own order holds it: `METAL_CB_ORDER=0` too shows Metal overlapping
/// them).
#[test]
fn submissions_are_ordered() {
    const N: u64 = 1 << 22;
    let with_barrier = std::env::var("METAL_ORDER_TEST_BARRIER").ok().as_deref() != Some("0");
    let iters: u32 = std::env::var("METAL_ORDER_TEST_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let spirv = words(CHAIN);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let chain = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: true, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (vs, fs) = (words(include_bytes!("render/draw_vs.spv")), words(include_bytes!("render/draw_fs.spv")));
    let vb = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::VERTEX }];
    let vpc = [PushRange { stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT, offset: 0, size: 16 }];
    let st = [GfxStage { kind: StageKind::Vertex, spirv: &vs, name: "vs".into() }, GfxStage { kind: StageKind::Fragment, spirv: &fs, name: "fs".into() }];
    let f32x4 = Format::R32G32B32A32_SFLOAT;
    let blend = [crate::gpu::hal::BlendState { enable: false, src_color: crate::gpu::hal::BlendFactor::One, dst_color: crate::gpu::hal::BlendFactor::Zero, color_op: crate::gpu::hal::BlendOp::Add, src_alpha: crate::gpu::hal::BlendFactor::One, dst_alpha: crate::gpu::hal::BlendFactor::Zero, alpha_op: crate::gpu::hal::BlendOp::Add, write_mask: 0xf }];
    let draw = M::build_graphics(&GfxBuild { stages: &st, bindings: &vb, push_mode: true, push_constants: &vpc, topology_class: Topology::TriangleList, patches: false, depth_clamp: false, viewport_clamp: false, fill: 0, colors: &[f32x4], blend: &blend, depth: Format::UNDEFINED, cache_key: 0, code_fingerprint: 0, writes: None, describe: &|| String::new() }).unwrap();
    let target = M::create_image(&ImageDesc { format: f32x4, dim: ImageDim::D2, width: 8, height: 8, depth_or_layers: 1, levels: 1, usage: ImageUsage::COLOR_TARGET | ImageUsage::TRANSFER_SRC, cube: false, mutable_format: false, block_views: false, samples: 1 }, false).unwrap().0;
    let tview = M::create_view(target, &ViewDesc { format: f32x4, dim: ViewDim::D2, swizzle: [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A], range: Subresources::COLOR, usage: ViewUsage::ColorTarget, min_lod: 0.0 }).unwrap();
    let dev = |n| M::create_buffer(n, BufUsage::STORAGE | BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Device).unwrap();
    let a = host(N * 4);
    for (i, w) in u32s(&a).iter_mut().enumerate() {
        *w = i as u32;
    }
    let (b, c_) = (dev(N * 4), host(N * 4));
    // The vertices' source: a full-screen triangle (position, colour 0.5) and the buffer CB1
    // writes them to, each word plus the iteration (the colour's bits then name it).
    let a2 = host(1024);
    let tri: [[f32; 8]; 3] = [[-1.0, -1.0, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5], [3.0, -1.0, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5], [-1.0, 3.0, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5]];
    for (i, v) in tri.iter().flatten().enumerate() {
        u32s(&a2)[i] = v.to_bits();
    }
    let v = dev(1024);
    let readback = host(8 * 8 * 16);
    let r = |buf: Buffer, n: u64| M::buffer_range(buf, 0, n);
    let push2 = |c: Cmd, l: PipelineLayout, x: u32, y: u32| {
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&x.to_le_bytes());
        p[4..].copy_from_slice(&y.to_le_bytes());
        M::push_constants(c, l, ShaderStages::COMPUTE, 0, &p);
    };
    let pools = [M::create_cmd_pool(Queue::Main, true).unwrap(), M::create_cmd_pool(Queue::Main, true).unwrap()];
    let cbs = [M::allocate_cmds(pools[0], 1).unwrap()[0], M::allocate_cmds(pools[1], 1).unwrap()[0]];
    let fence = M::create_fence(false).unwrap();
    let (mut bad_compute, mut bad_render) = (0, 0);
    let t0 = std::time::Instant::now();
    for k in 1..=iters {
        let (c1, c2) = (cbs[0], cbs[1]);
        M::begin(c1, true).unwrap();
        M::bind_pipeline(c1, BindPoint::Compute, chain.pipeline);
        M::push_bindings(c1, BindPoint::Compute, chain.layout, &[(0, DescKind::StorageBuffer, r(a.buffer, N * 4)), (1, DescKind::StorageBuffer, r(b.buffer, N * 4))], &[]);
        push2(c1, chain.layout, k, 1);
        M::dispatch(c1, (N / 256) as u32, 1, 1);
        M::push_bindings(c1, BindPoint::Compute, chain.layout, &[(0, DescKind::StorageBuffer, r(a2.buffer, 1024)), (1, DescKind::StorageBuffer, r(v.buffer, 1024))], &[]);
        push2(c1, chain.layout, 1, k);
        M::dispatch(c1, 1, 1, 1);
        M::end(c1).unwrap();
        M::submit(Queue::Main, &[c1], &[], &[], None).unwrap();
        M::begin(c2, true).unwrap();
        if with_barrier {
            M::barrier(c2, Stages::ALL, Stages::ALL, &[MemoryBarrier::new(crate::gpu::hal::Access::MEMORY_WRITE, crate::gpu::hal::Access::MEMORY_READ)], &[]);
        }
        M::bind_pipeline(c2, BindPoint::Compute, chain.pipeline);
        M::push_bindings(c2, BindPoint::Compute, chain.layout, &[(0, DescKind::StorageBuffer, r(b.buffer, N * 4)), (1, DescKind::StorageBuffer, r(c_.buffer, N * 4))], &[]);
        push2(c2, chain.layout, 2, 5);
        M::dispatch(c2, (N / 256) as u32, 1, 1);
        let colors = [Some(crate::gpu::hal::ColorAttachment { view: tview, load: crate::gpu::hal::LoadOp::Clear, clear: ClearColor::Float([0.0; 4]) })];
        M::begin_rendering(c2, &RenderingDesc { colors: &colors, depth: None, area: Rect { x: 0, y: 0, width: 8, height: 8 }, layers: 1 });
        M::bind_pipeline(c2, BindPoint::Graphics, draw.pipeline);
        M::push_bindings(c2, BindPoint::Graphics, draw.layout, &[(0, DescKind::StorageBuffer, r(v.buffer, 1024))], &[]);
        M::push_constants(c2, draw.layout, ShaderStages::VERTEX, 0, &[0u8; 16]);
        M::set_viewport(c2, Viewport { x: 0.0, y: 8.0, width: 8.0, height: -8.0, min_depth: 0.0, max_depth: 1.0 });
        M::set_scissor(c2, Rect { x: 0, y: 0, width: 8, height: 8 });
        M::draw(c2, 3, 1, 0, 0);
        M::end_rendering(c2);
        // (Reading the results back is the test's, after a barrier of its own.)
        M::barrier(c2, Stages::ALL, Stages::ALL, &[], &[]);
        M::copy_image_to_buffer(c2, target, Layout::General, readback.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::end(c2).unwrap();
        M::reset_fence(fence).unwrap();
        M::submit(Queue::Main, &[c2], &[], &[], Some(fence)).unwrap();
        assert!(M::wait_fence(fence, 10 * SECOND).unwrap());
        let out = u32s(&c_);
        if (0..N as usize).step_by(4093).chain([N as usize - 1]).any(|i| out[i] != (i as u32 * k + 1) * 2 + 5) {
            bad_compute += 1;
        }
        if u32s(&readback)[4 * (4 * 8 + 4)] != 0.5f32.to_bits() + k {
            bad_render += 1;
        }
    }
    eprintln!(
        "ordering ({}, METAL_CB_ORDER {}): {iters} iterations in {:.2} s; stale reads: compute {bad_compute}, render pass {bad_render}",
        if with_barrier { "CB2 begins with a barrier" } else { "no barrier" },
        if order_submissions() { "on" } else { "off" },
        t0.elapsed().as_secs_f64()
    );
    if with_barrier || order_submissions() {
        assert_eq!((bad_compute, bad_render), (0, 0));
    }
    M::destroy_fence(fence);
    for p in pools {
        M::destroy_cmd_pool(p);
    }
}

/// The cost of ordering command buffers: `METAL_ORDER_BENCH=1` submits 2000 small command
/// buffers (one dispatch each) and prints the time; compare runs with `METAL_CB_ORDER=0`.
#[test]
fn ordering_cost() {
    if std::env::var("METAL_ORDER_BENCH").ok().as_deref() != Some("1") {
        return;
    }
    let spirv = words(CHAIN);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let chain = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: true, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (a, b) = (host(1 << 20), host(1 << 20));
    let pool = M::create_cmd_pool(Queue::Main, true).unwrap();
    let cmds = M::allocate_cmds(pool, 2000).unwrap();
    for (i, &c) in cmds.iter().enumerate() {
        M::begin(c, true).unwrap();
        M::bind_pipeline(c, BindPoint::Compute, chain.pipeline);
        // Separate halves alternately: no data dependency between neighbours.
        let (src, dst) = if i % 2 == 0 { (a.buffer, b.buffer) } else { (b.buffer, a.buffer) };
        let _ = (src, dst);
        M::push_bindings(c, BindPoint::Compute, chain.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(a.buffer, (i as u64 % 2) * (1 << 19), 1 << 19)), (1, DescKind::StorageBuffer, M::buffer_range(b.buffer, (i as u64 % 2) * (1 << 19), 1 << 19))], &[]);
        M::push_constants(c, chain.layout, ShaderStages::COMPUTE, 0, &[1, 0, 0, 0, 1, 0, 0, 0]);
        M::dispatch(c, 512, 1, 1);
        M::end(c).unwrap();
    }
    let fence = M::create_fence(false).unwrap();
    let t0 = std::time::Instant::now();
    for (i, &c) in cmds.iter().enumerate() {
        M::submit(Queue::Main, &[c], &[], &[], if i + 1 == cmds.len() { Some(fence) } else { None }).unwrap();
    }
    assert!(M::wait_fence(fence, 30 * SECOND).unwrap());
    let t = t0.elapsed().as_secs_f64();
    eprintln!("ordering cost (METAL_CB_ORDER {}, METAL_SERIAL {}): 2000 command buffers of one 128k-thread dispatch in {:.1} ms ({:.1} us each)", if order_submissions() { "on" } else { "off" }, if serial() { "on" } else { "off" }, t * 1e3, t * 1e6 / 2000.0);
    M::destroy_fence(fence);
    M::destroy_cmd_pool(pool);
}

/// `rdna::subvote`'s subgroup-decided branches against the workgroup votes they replace, as
/// A compute program of 64 lanes (wave64) with 512 bytes of LDS that reads no resources, its registers
/// dumped after the instruction at `pc` (workgroup 0).
fn lds_spec(pc: u32) -> rdna::translate::Spec {
    use rdna::translate as tr;
    tr::Spec {
        stage: tr::Stage::Compute,
        user_sgprs: 2,
        user_base: 0,
        code_base: 0x1000,
        wave64: true,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: false,
        bary_gs: false,
        mrt: [tr::MrtSpec::default(); 8],
        cs_local_size: [64, 1, 1],
        cs_rsrc2: 1 << 15,
        resources: Vec::new(),
        binding_base: 0,
        probe: None,
        dump: Some((pc, [0, 0, 0])),
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: false,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: false,
        lod_lean: false,
        learn: rdna::translate::Learn::No,
        early_tests: false,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
        early_ok: false,
        depth_side: Default::default(),
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: 0,
        sg_waves: false,
        sg_appends: false,
        known_active: false,
        hw_bounds: false,
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr: None,
        sgpr_pc: None,
        addresses: false,
        batched: false,
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        marks_lean: false,
        sgpr_ubo: 0,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        pops_interlock: false,
        ms_real: false,
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: None,
        pos_xform: 0,
    }
}

/// 64-bit LDS atomics (`rdna`'s `lds_locked_x2`: Metal's workgroup memory has 32-bit ones only), every
/// lane on the same address: no update is lost or torn. An exchange hands each value on exactly
/// once; a maximum is the largest value; a compare-exchange loop (as RE Requiem's hair rasterizer
/// has) counts every lane in both halves. Synthetic code, no title data.
#[test]
fn lds_atomics_of_64_bits_are_whole() {
    use rdna::translate::{self as tr, BindingKind as B};
    let ds = |op: u32, offset: u32, addr: u32, d0: u32, d1: u32, dst: u32| [0x36 << 26 | op << 18 | offset, addr | d0 << 8 | d1 << 16 | dst << 24];
    let (write, read, swap, max, cmpst) = (0x4D, 0x76, 0x6D, 0x68, 0x70);
    let mut w: Vec<u32> = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
    ];
    for at in [0, 8, 16] {
        w.extend(ds(write, at, 1, 2, 0, 0)); // ds_write_b64 [v1 + at], v[2:3]
    }
    w.extend([
        0xBF8A_0000, // s_barrier
        0x4A0C_0081, // v_add_u32 v6, 1, v0
        0x7E0E_6F06, // v_not_b32 v7, v6
        0x3A14_00AA, // v_xor_b32 v10, 42, v0
        0x2C16_0082, // v_lshrrev_b32 v11, 2, v0
    ]);
    w.extend(ds(swap, 0, 1, 6, 0, 4)); // ds_wrxchg_rtn_b64 v[4:5], [v1], v[6:7]
    w.extend(ds(max, 8, 1, 10, 0, 8)); // ds_max_rtn_u64 v[8:9], [v1 + 8], v[10:11]
    w.extend(ds(read, 16, 1, 0, 0, 16)); // ds_read_b64 v[16:17], [v1 + 16]
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    w.extend([0x4A24_2081, 0x4A26_2281]); // again: v_add_u32 v18, 1, v16; v_add_u32 v19, 1, v17
    w.extend(ds(cmpst, 16, 1, 16, 18, 20)); // ds_cmpst_rtn_b64 v[20:21], [v1 + 16], v[16:17], v[18:19]
    w.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7DEA_2114, // v_cmpx_ne_u64 v[20:21], v[16:17]
        0xBF88_0003, // s_cbranch_execz done
        0x7E20_0314, // v_mov_b32 v16, v20
        0x7E22_0315, // v_mov_b32 v17, v21
        0xBF82_FFF6, // s_branch again
        0xBEFE_04C1, // done: s_mov_b64 exec, -1
        0xBF8A_0000, // s_barrier
    ]);
    for (at, dst) in [(0, 12), (8, 14), (16, 22)] {
        w.extend(ds(read, at, 1, 0, 0, dst));
    }
    // (Dumped after the last read.)
    let last = 4 * (w.len() as u32 - 2);
    w.push(0xBF8C_C07F);
    w.push(0xBF81_0000); // s_endpgm
    let code = rdna::decode_program(&w).unwrap();
    let plan = rdna::analysis::analyze(&code, 0, 0);
    for wave64 in [true, false] {
        let mut spec = lds_spec(last);
        spec.wave64 = wave64;
        let o = tr::translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect();
        let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
        let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
        let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
        let (sgpr, debug, other) = (host(1 << 16), host(tr::DUMP_DWORDS as u64 * 4), host(1 << 16));
        let binds: Vec<(u32, DescKind, BufferRange)> = o
            .bindings
            .iter()
            .map(|b| {
                let buf = match b.kind {
                    B::SgprData => &sgpr,
                    B::Debug => &debug,
                    _ => &other,
                };
                (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
            })
            .collect();
        let stride = tr::DUMP_STRIDE as usize;
        for round in 0..50 {
            u32s(&debug).fill(0);
            one_shot(|c| {
                M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
                M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
                if o.sgpr_pc.is_some() {
                    M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
                }
                M::dispatch(c, 16, 1, 1);
            });
            let lanes: Vec<&[u32]> = u32s(&debug)[..64 * stride].chunks(stride).collect();
            let at = format!("wave64 {wave64}, round {round}");
            let mut handed: Vec<(u32, u32)> = lanes.iter().map(|v| (v[4], v[5])).collect();
            handed.push((lanes[0][12], lanes[0][13]));
            handed.sort_unstable();
            let all: Vec<(u32, u32)> = std::iter::once((0, 0)).chain((1..=64).map(|k| (k, !k))).collect();
            assert_eq!(handed, all, "{at}: exchanged values");
            for (l, v) in lanes.iter().enumerate() {
                assert_eq!((v[14], v[15]), (23, 15), "{at} lane {l}: the maximum");
                assert!((v[9], v[8]) <= (15, 23), "{at} lane {l}: a maximum before");
                assert_eq!((v[22], v[23]), (64, 64), "{at} lane {l}: lanes counted");
            }
        }
    }
}

/// Metal runs a translated wave64 program (two 32-lane simdgroups): a lane-dependent EXEC mask
/// (`v_cmpx_lt_u32 s0, v0`, lanes above the user value s0), an `s_cbranch_execz` over a region
/// writing a VGPR under it and an SGPR dead after it, then an LDS exchange between the halves
/// (each lane reads lane ^ 32). For thresholds leaving both halves, one half or none active,
/// the registers dumped at the end must agree between the forms and with the expected values;
/// the subgroup form must have fewer workgroup barriers. Synthetic code, no title data.
#[test]
fn subgroup_votes_match_workgroup_votes() {
    use rdna::translate::{self as tr, BindingKind as B};
    let code_words: [u32; 18] = [
        // (Lanes the mask turns off keep these: a register nothing wrote has no value, not zero,
        // `rdna::translate::undef_regs`.)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0x7DA2_0000, // v_cmpx_lt_u32 s0, v0
        0xBF88_0002, // s_cbranch_execz 0x1c
        0x4A02_0100, // v_add_u32 v1, v0, v0
        0xBE94_0301, // s_mov_b32 s20, s1 (dead after the region)
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0xD834_0000, 0x0000_0104, // ds_write_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x3A0A_08FF, 0x0000_0080, // v_xor_b32 v5, 0x80, v4
        0xD8D8_0000, 0x0300_0005, // ds_read_b32 v3, v5
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF81_0000, // s_endpgm
    ];
    let code = rdna::decode_program(&code_words).unwrap();
    let plan = rdna::analysis::analyze(&code, 2, 0);
    let spec = lds_spec(0x38);

    // OpControlBarriers (the subgroup form decides with OpGroupNonUniformAny instead).
    let barriers = |w: &[u32]| {
        let (mut i, mut n) = (5, 0);
        while i < w.len() {
            n += usize::from(w[i] & 0xffff == 224);
            i += ((w[i] >> 16) as usize).max(1);
        }
        n
    };
    let forms: Vec<_> = [false, true].iter().map(|&on| tr::translate_forms(&code, &plan, &spec, on).unwrap_or_else(|e| panic!("subgroup votes {on}: {e}"))).collect();
    let counts: Vec<usize> = forms.iter().map(|o| barriers(&o.spirv)).collect();
    assert!(counts[1] < counts[0], "subgroup form must drop the vote's barrier: {counts:?}");
    let pipes: Vec<_> = forms
        .iter()
        .map(|o| {
            let bindings: Vec<BindingDesc> = o
                .bindings
                .iter()
                .map(|b| {
                    assert!(matches!(b.kind, B::SgprData | B::Debug | B::Watchdog | B::Gds), "binding {:?}", b.kind);
                    BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }
                })
                .collect();
            let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
            let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
            M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap()
        })
        .collect();
    let stride = tr::DUMP_STRIDE as usize;
    for s0 in [0u32, 20, 31, 32, 40, 63, 64] {
        let mut dumps = Vec::new();
        for (o, p) in forms.iter().zip(&pipes) {
            let sgpr = host(1 << 16);
            u32s(&sgpr)[..2].copy_from_slice(&[s0, 0x5eed]);
            let debug = host(tr::DUMP_DWORDS as u64 * 4);
            let other = host(1 << 16);
            let binds: Vec<(u32, DescKind, BufferRange)> = o
                .bindings
                .iter()
                .map(|b| {
                    let buf = match b.kind {
                        B::SgprData => &sgpr,
                        B::Debug => &debug,
                        _ => &other,
                    };
                    (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
                })
                .collect();
            one_shot(|c| {
                M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
                M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
                if o.sgpr_pc.is_some() {
                    M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
                }
                M::dispatch(c, 1, 1, 1);
            });
            dumps.push(u32s(&debug)[..64 * stride].to_vec());
        }
        for l in 0..64usize {
            let (off, sub) = (&dumps[0][l * stride..], &dumps[1][l * stride..]);
            let v1 = |l: usize| if l as u32 > s0 { 2 * l as u32 } else { 0 };
            let want = [l as u32, v1(l), 0, v1(l ^ 32), 4 * l as u32, (4 * l as u32) ^ 0x80];
            assert_eq!(off[385], 1, "s0 {s0} lane {l}: dumped once");
            assert_eq!(&off[..6], &want, "s0 {s0} lane {l}: workgroup votes");
            assert_eq!(&sub[..6], &want, "s0 {s0} lane {l}: subgroup votes");
            assert_eq!(&sub[256..276], &off[256..276], "s0 {s0} lane {l}: s0-s19");
            assert_eq!(sub[384..386], off[384..386], "s0 {s0} lane {l}: SCC, count");
        }
    }
}

/// Metal honours `[[position, invariant]]` only in libraries built to preserve it.
#[test]
fn invariant_positions_are_compiled_as_such() {
    assert!(compile_options_for("struct main0_out\n{\n    float4 gl_Position [[position, invariant]];\n};").preserveInvariance());
    assert!(!compile_options_for("struct main0_out\n{\n    float4 gl_Position [[position]];\n};").preserveInvariance());
}

/// 64-bit unsigned maxima and minima on an image (a software rasterizer's visibility buffer: depth
/// in the high dword, the triangle's id in the low one): 65536 lanes on four texels keep each
/// texel's exact winner, and the program's plain loads and stores of the image move both dwords.
/// Synthetic code, no title data.
#[test]
fn image_atomics_of_64_bits_are_whole() {
    use rdna::translate::{self as tr, BindingKind as B};
    if !super::super::texel_atomics64() {
        eprintln!("skipped: no 64-bit texture atomics on this GPU (Apple8)");
        return;
    }
    // (As the backend's start-up sets them on such a GPU.)
    tr::set_image_int64_minmax(true);
    tr::set_image_int64_atomics(true);
    let op = |n: &str| rdna::tables::MIMG.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
    let mimg = |n: &str, addr: u32, data: u32| [0x3C << 26 | op(n) << 18 | 3 << 8 | 1 << 3, addr | data << 8];
    // Each lane's texel (v1, 0), its id (v4) and a depth that collides now and then (v5).
    let race = |n: &str| {
        let mut w: Vec<u32> = vec![
            0x3602_0083, // v_and_b32 v1, 3, v0
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E0C_0208, // v_mov_b32 v6, s8
            0x340C_0C86, // v_lshlrev_b32 v6, 6, v6
            0x4A08_0106, // v_add_nc_u32 v4, v6, v0
            0xD569_0005, 0x0001_FF04, 0x9E37_79B1, // v_mul_lo_u32 v5, v4, 0x9E3779B1
            0x2C0A_0A94, // v_lshrrev_b32 v5, 20, v5
        ];
        w.extend(mimg(n, 1, 4));
        w.push(0xBF81_0000);
        w
    };
    // Row 0 to row 1, in a program whose image is a 64-bit one (its maximum with 0 changes nothing).
    let mut copy: Vec<u32> = vec![0x3602_0083, 0x7E04_0280, 0x7E06_0281, 0x7E08_0280, 0x7E0A_0280]; // v1 = v0 & 3; v2 = 0; v3 = 1; v4 = v5 = 0
    copy.extend(mimg("image_atomic_umax", 1, 4));
    copy.extend(mimg("image_load", 1, 8));
    copy.push(0xBF8C_0000); // s_waitcnt 0
    copy.push(0x7E04_0303); // v_mov_b32 v2, v3
    copy.extend(mimg("image_store", 1, 8));
    copy.push(0xBF81_0000);
    let build = |w: &[u32], class: tr::NumClass| {
        let code = rdna::decode_program(w).unwrap();
        let plan = rdna::analysis::analyze(&code, 8, 0);
        let mut spec = lds_spec(0);
        (spec.user_sgprs, spec.cs_rsrc2, spec.dump) = (8, 1 << 7, None);
        spec.resources = plan.resources.iter().map(|_| tr::ResSpec::Image { dim: tr::ImageDim::D2, class, depth: false, order: 0 }).collect();
        assert_eq!((tr::image_atomic64_res(&code, &plan, &spec), tr::atomic64_fallbacks(&code, &plan, &spec)), (1, [0; 3]));
        let o = tr::translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let kind = |k: &B| if matches!(k, B::StorageImage(_)) { DescKind::StorageImage } else { DescKind::StorageBuffer };
        let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: kind(&b.kind), count: 1, stages: ShaderStages::COMPUTE }).collect();
        let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
        let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
        let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
        (p, o)
    };
    let other = host(1 << 16);
    // (A float image too: hair's motion vectors, the nearest strand's kept by a depth.)
    for (format, class) in [(Format::R32G32_UINT, tr::NumClass::Uint), (Format::R32G32_SFLOAT, tr::NumClass::Float)] {
        for (name, start) in [("image_atomic_umax", 0u8), ("image_atomic_umin", 0xFF)] {
            let img = image2d(format, 4, 2, 1, 1, ImageUsage::STORAGE);
            let v = [crate::gpu::hal::image_binding(view(img, Format::R64_UINT, ViewUsage::Storage))];
            let up = host(64);
            bytes(&up).fill(start);
            let rb = host(64);
            let programs = [(build(&race(name), class), 1024), (build(&copy, class), 1)];
            one_shot(|c| {
                M::copy_buffer_to_image(c, up.buffer, img, Layout::General, &[region(Aspects::COLOR, 4, 2, 1, 1)]);
                for ((p, o), groups) in &programs {
                    barrier(c);
                    let bufs: Vec<(u32, DescKind, BufferRange)> = o.bindings.iter().filter(|b| !matches!(b.kind, B::StorageImage(_))).map(|b| (b.binding, DescKind::StorageBuffer, M::buffer_range(other.buffer, 0, other.size))).collect();
                    let image = o.bindings.iter().find(|b| matches!(b.kind, B::StorageImage(_))).unwrap().binding;
                    M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
                    M::push_bindings(c, BindPoint::Compute, p.layout, &bufs, &[(image, DescKind::StorageImage, &v)]);
                    if o.sgpr_pc.is_some() {
                        M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
                    }
                    M::dispatch(c, *groups, 1, 1);
                }
                barrier(c);
                M::copy_image_to_buffer(c, img, Layout::General, rb.buffer, &[region(Aspects::COLOR, 4, 2, 1, 1)]);
            });
            let got: Vec<u64> = u32s(&rb).chunks(2).map(|t| t[0] as u64 | (t[1] as u64) << 32).collect();
            for x in 0..4u32 {
                let all = (0..65536u32).filter(|i| i % 4 == x).map(|i| i as u64 | ((i.wrapping_mul(0x9E37_79B1) >> 20) as u64) << 32);
                let want = if name == "image_atomic_umax" { all.max() } else { all.min() }.unwrap();
                assert_eq!(got[x as usize], want, "{format:?} {name}: texel {x}");
                assert_eq!(got[4 + x as usize], want, "{format:?} {name}: texel {x} loaded and stored");
            }
        }
    }
    // Such a float image is cleared and copied by its values all the same.
    let usage = ImageUsage::STORAGE | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST | ImageUsage::COLOR_TARGET;
    let (a, plain) = (image2d(Format::R32G32_SFLOAT, 4, 2, 1, 1, usage), image2d(Format::R32G32_SFLOAT, 4, 2, 1, 1, ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST));
    let rb = host(64);
    one_shot(|c| {
        let all = Subresources { aspects: Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
        M::clear_color_image(c, a, Layout::General, ClearColor::Float([1.5, -0.25, 0.0, 0.0]), &[all]);
        barrier(c);
        let sub = ImageLayers { aspect_mask: Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let whole = ImageCopy { src_subresource: sub, src_offset: Default::default(), dst_subresource: sub, dst_offset: Default::default(), extent: Extent3D { width: 4, height: 2, depth: 1 } };
        M::copy_image(c, a, Layout::General, plain, Layout::General, &[whole]);
        barrier(c);
        M::copy_image_to_buffer(c, plain, Layout::General, rb.buffer, &[region(Aspects::COLOR, 4, 2, 1, 1)]);
    });
    assert!(u32s(&rb)[..16].chunks(2).all(|t| t == [1.5f32.to_bits(), (-0.25f32).to_bits()]), "{:x?}", &u32s(&rb)[..16]);
}

/// 64-bit buffer atomics on a device without them: a pair one lane swaps in is read whole by the
/// others that poll it with an or of 0 (a chained prefix sum's value and state: GTA VI's tree
/// building), and sums and bits of many lanes are all kept. Synthetic code, no title data.
#[test]
fn buffer_atomics_of_64_bits_are_whole() {
    use rdna::translate::{self as tr, BindingKind as B};
    let op = |n: &str| rdna::tables::MUBUF.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
    let mubuf = |n: &str, glc: u32, addr: u32, data: u32| [0x38 << 26 | op(n) << 18 | 1 << 13 | glc << 14, 0x80 << 24 | data << 8 | addr];
    let vop2 = |op: u32, d: u32, a: u32, b: u32| op << 25 | d << 17 | b << 9 | a;
    let mov = |d: u32, a: u32| 0x7E00_0200 | d << 17 | a;
    let (and, or, xor, add, shl) = (0x1B, 0x1C, 0x1D, 0x25, 0x1A);
    let v = |n: u32| 256 + n;
    let k = |n: u32| 128 + n;
    // v4 = the lane's number in the dispatch, v5 = the same; v19 = one of four slots.
    let mut w = vec![mov(4, 8), vop2(shl, 4, k(6), 4), vop2(add, 4, v(4), 0), mov(5, v(4)), vop2(and, 19, k(3), 0), mov(12, k(0)), mov(20, k(0))];
    for _ in 0..8 {
        w.extend(mubuf("buffer_atomic_swap_x2", 0, 19, 4));
        w.extend([mov(9, k(0)), mov(10, k(0))]);
        w.extend(mubuf("buffer_atomic_or_x2", 1, 19, 9));
        w.push(0xBF8C_0000); // s_waitcnt 0
        w.extend([vop2(xor, 11, v(9), 10), vop2(or, 12, v(11), 12)]);
        // (And whether it is another lane's: a read the compiler answers with the value just written tests nothing.)
        w.extend([vop2(xor, 11, v(9), 4), vop2(or, 20, v(11), 20)]);
        // (Other values the next time.)
        w.extend([vop2(xor, 4, k(64), 4), vop2(add, 4, v(4), 4), mov(5, v(4))]);
    }
    // Slot 8: any difference seen. Slot 7: values of other lanes seen. Slot 5: a sum with carries. Slot 6: a bit in each half.
    w.push(mov(13, k(8)));
    w.extend(mubuf("buffer_atomic_or", 0, 13, 12));
    w.push(mov(13, k(7)));
    w.extend(mubuf("buffer_atomic_or", 0, 13, 20));
    w.extend([mov(13, k(5)), mov(14, 193), mov(15, k(0))]); // (193: -1)
    w.extend(mubuf("buffer_atomic_add_x2", 0, 13, 14));
    w.extend([mov(16, 8), vop2(and, 16, k(31), 16)]);
    w.extend([vop2(and, 17, k(31), 0), mov(18, k(1)), vop2(shl, 14, v(17), 18), vop2(shl, 15, v(16), 18), mov(13, k(6))]);
    w.extend(mubuf("buffer_atomic_or_x2", 0, 13, 14));
    w.push(0xBF81_0000);
    let code = rdna::decode_program(&w).unwrap();
    let plan = rdna::analysis::analyze(&code, 8, 0);
    let mut spec = lds_spec(0);
    (spec.user_sgprs, spec.cs_rsrc2, spec.dump) = (8, 1 << 7, None);
    spec.resources = plan.resources.iter().map(|_| tr::ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
    let o = tr::translate(&code, &plan, &spec).unwrap();
    assert!(o.warnings.is_empty(), "{:?}", o.warnings);
    let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect();
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
    let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
    let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (sgpr, data, other) = (host(1 << 16), host(1 << 16), host(1 << 16));
    // (The V#: 8 bytes a record.)
    u32s(&sgpr)[..4].copy_from_slice(&[0, 8 << 16, 1024, 0x16204]);
    // (Its bound range: bias, stride, bytes, records.)
    let info = tr::res_info_offset(&plan) as usize;
    u32s(&sgpr)[info..info + 4].copy_from_slice(&[0, 8, 1 << 16, 1024]);
    let binds: Vec<(u32, DescKind, BufferRange)> = o
        .bindings
        .iter()
        .map(|b| {
            let buf = match b.kind {
                B::SgprData => &sgpr,
                B::Buffer(_) => &data,
                _ => &other,
            };
            (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
        })
        .collect();
    let groups = 1024u64;
    for round in 0..20 {
        u32s(&data).fill(0);
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
            M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
            if o.sgpr_pc.is_some() {
                M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
            }
            M::dispatch(c, groups as u32, 1, 1);
        });
        let d = u32s(&data);
        let slot = |i: usize| d[2 * i] as u64 | (d[2 * i + 1] as u64) << 32;
        assert!(slot(0) != 0 && d[14] != 0, "round {round}: nothing swapped in, or no lane read another's");
        assert_eq!(
            (d[16], slot(5), slot(6)),
            (0, groups * 64 * 0xFFFF_FFFF, u64::MAX),
            "round {round}: halves of different swaps read together (bits that differed), the sum, the bits"
        );
    }
}

/// Passes that each take from memory where to write, as the pass before left it (GTA VI's tree
/// building), recorded one after another without the CPU between them: with
/// `GpuLoads::Vsharps` the program makes that V# itself and stores through the guest page table.
/// Each pass writes its number at the address the last one named and names the next. Synthetic
/// code, no title data.
#[test]
fn passes_write_where_the_pass_before_them_said() {
    use rdna::analysis::GpuLoads;
    use rdna::translate::{self as tr, BindingKind as B};
    let sop2 = |op: u32, d: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | d << 16 | b << 8 | a;
    let smov = |d: u32, a: u32| 0xBE80_0300 | d << 16 | a;
    let vmov = |d: u32, a: u32| 0x7E00_0200 | d << 17 | a;
    let w = [
        0xF400_0200, 0xFA00_008C, // s_load_dword s8, s[0:1], 0x8c
        0xBF8C_0000, // s_waitcnt 0
        sop2(30, 9, 8, 131), // s_lshl_b32 s9, s8, 3
        sop2(0, 4, 0, 9), // s_add_u32 s4, s0, s9
        sop2(4, 5, 1, 128), // s_addc_u32 s5, s1, 0
        smov(6, 192), smov(7, 255), 0x16204, // 64 bytes
        smov(12, 0), smov(13, 1), smov(14, 255), 0x100, smov(15, 255), 0x16204, // the header's V#
        vmov(1, 128), vmov(2, 8), // v1 = 0, v2 = s8
        0xE070_1000, 0x8001_0201, // buffer_store_dword v2, v1, s[4:7], 0 offen
        0x7E06_0208, 0x4A06_0682, // v_mov_b32 v3, s8; v_add_nc_u32 v3, 2, v3
        0xE070_108C, 0x8003_0301, // buffer_store_dword v3, v1, s[12:15], 0 offen offset:0x8c
        0xBF81_0000,
    ];
    let code = rdna::decode_program(&w).unwrap();
    let plan = rdna::analysis::analyze_opts(&code, 2, 0, GpuLoads::Vsharps, false);
    assert!(plan.errors.is_empty() && plan.loads.is_empty(), "{:?} {:?}", plan.errors, plan.loads);
    assert_eq!(plan.resources.iter().filter(|r| r.runtime && r.written).count(), 1, "{:?}", plan.resources);
    let mut spec = lds_spec(0);
    (spec.cs_rsrc2, spec.dump, spec.wave64, spec.cs_local_size) = (0, None, false, [1, 1, 1]);
    spec.resources = plan.resources.iter().map(|r| tr::ResSpec::Buffer { format: if r.runtime { tr::FORMAT_RT } else { 0 }, dst_sel: 0 }).collect();
    let o = tr::translate(&code, &plan, &spec).unwrap();
    assert!(o.warnings.is_empty(), "{:?}", o.warnings);
    let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect();
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
    let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
    let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
    const PASSES: u32 = 128;
    const FIRST: u32 = 32;
    let (sgpr, data, other) = (host(1 << 16), host(1 << 16), host(1 << 16));
    // (One guest page, the table's second, held by `data`'s first; the rest of the table is 0.)
    let table = host(tr::PT_DIR + (tr::PT_SPACE >> tr::PT_DIR_SHIFT) * 8);
    let (at, dev) = (tr::PT_BASE + 4096, M::buffer_address(data.buffer));
    assert_eq!(dev % 4096, 0);
    u32s(&table)[2..4].copy_from_slice(&[(dev | tr::PT_KNOWN) as u32, (dev >> 32) as u32]);
    u32s(&sgpr)[..2].copy_from_slice(&[at as u32, (at >> 32) as u32]);
    let header = tr::addr_info_offset(&plan) as usize;
    let (zero, pt) = (M::buffer_address(other.buffer), M::buffer_address(table.buffer));
    u32s(&sgpr)[header..header + 4].copy_from_slice(&[zero as u32, (zero >> 32) as u32, pt as u32, (pt >> 32) as u32]);
    let info = tr::res_info_offset(&plan) as usize;
    for (r, _) in plan.resources.iter().enumerate().filter(|(_, r)| !r.runtime) {
        u32s(&sgpr)[info + 4 * r..info + 4 * r + 4].copy_from_slice(&[0, 0, 4096, 4096]);
    }
    u32s(&data)[0x8C / 4] = FIRST;
    let binds: Vec<(u32, DescKind, BufferRange)> = o
        .bindings
        .iter()
        .map(|b| {
            let buf = match b.kind {
                B::SgprData => &sgpr,
                B::Buffer(_) => &data,
                _ => &other,
            };
            (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
        })
        .collect();
    one_shot(|c| {
        M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
        M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
        if o.sgpr_pc.is_some() {
            M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
        }
        for _ in 0..PASSES {
            M::dispatch(c, 1, 1, 1);
            barrier(c);
        }
    });
    let d = u32s(&data);
    assert_eq!(d[0x8C / 4], FIRST + 2 * PASSES, "the last pass's word");
    let got: Vec<u32> = (0..PASSES).map(|k| d[2 * (FIRST + 2 * k) as usize]).collect();
    assert_eq!(got, (0..PASSES).map(|k| FIRST + 2 * k).collect::<Vec<_>>());
}

/// Waves of 64 as pairs of simdgroups (`rdna`'s `pair_waves_refusal`) in a workgroup of two
/// waves: a mask counted whole, a ds_bpermute (within each half, as on the console), lanes of
/// either half read by both, and the lower half's value added in the upper half alone, as a
/// running sum over a wave does (GTA VI's tree building). Then the same with the dispatch ending
/// inside the first wave: the lanes past its end are off, count for nothing and are read as 0.
/// Synthetic code, no title data.
#[test]
fn waves_of_64_as_pairs_exchange_between_their_halves() {
    use rdna::translate::{self as tr, BindingKind as B};
    let w: [u32; 24] = [
        0x7D82_0082, // v_cmp_lt_u32 vcc, 2, v0
        0xBE84_106A, // s_bcnt1_i32_b64 s4, vcc
        0x7E02_0204, // v_mov_b32 v1, s4
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0x3A08_08B4, // v_xor_b32 v4, 52, v4
        0xDACC_0000, 0x0200_0004, // ds_bpermute_b32 v2, v4, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD760_0005, 0x0001_3F00, // v_readlane_b32 s5, v0, 31
        0x7E06_0205, // v_mov_b32 v3, s5
        0xD760_0006, 0x0001_5100, // v_readlane_b32 s6, v0, 40
        0x7E0A_0206, // v_mov_b32 v5, s6
        0x7E0C_0300, // v_mov_b32 v6, v0
        0xBE88_047E, // s_mov_b64 s[8:9], exec
        0x92FE_A0A0, // s_bfm_b64 exec, 32, 32
        0x87FE_087E, // s_and_b64 exec, exec, s[8:9]
        0xBF88_0001, // s_cbranch_execz +1
        0x4A0C_0C05, // v_add_u32 v6, s5, v6
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xBF80_0000, // s_nop
        0xBF81_0000, // s_endpgm
    ];
    let code = rdna::decode_program(&w).unwrap();
    let text: Vec<String> = code.iter().map(rdna::disasm).collect();
    assert!(text[5].contains("ds_bpermute_b32") && text[7].contains("v_readlane_b32") && text[1].contains("s_bcnt1_i32_b64"), "{text:#?}");
    let plan = rdna::analysis::analyze(&code, 2, 0);
    // (Threads the dispatch asks for, of the group's 128: all, or ending in the first wave's
    // upper half or its lower one.)
    for threads in [128u32, 50, 45, 20] {
        let mut spec = lds_spec(4 * (w.len() as u32 - 2));
        spec.cs_local_size = [128, 1, 1];
        spec.pair_waves = true;
        spec.partial = threads < 128;
        let o = tr::translate(&code, &plan, &spec).unwrap();
        assert!(o.pair_waves && o.warnings.is_empty(), "{threads} threads: pairs {}, {:?}", o.pair_waves, o.warnings);
        let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect();
        let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
        let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
        let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
        let (sgpr, debug, other) = (host(1 << 16), host(tr::DUMP_DWORDS as u64 * 4), host(1 << 16));
        if spec.partial {
            u32s(&sgpr)[tr::thread_limit_offset(&plan) as usize] = threads;
        }
        let binds: Vec<(u32, DescKind, BufferRange)> = o
            .bindings
            .iter()
            .map(|b| {
                let buf = match b.kind {
                    B::SgprData => &sgpr,
                    B::Debug => &debug,
                    _ => &other,
                };
                (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
            })
            .collect();
        let stride = tr::DUMP_STRIDE as usize;
        for round in 0..50 {
            u32s(&debug).fill(0);
            one_shot(|c| {
                M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
                M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
                if o.sgpr_pc.is_some() {
                    M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
                }
                M::dispatch(c, 1, 1, 1);
            });
            let on = |l: u32| l < threads;
            for l in (0..threads.min(64)).filter(|&l| on(l)) {
                let v = &u32s(&debug)[l as usize * stride..][..8];
                let from = (l & 31 ^ 13) | l & 32;
                let want = [
                    l,
                    threads.min(64) - 3,
                    if on(from) { from } else { 0 },
                    v[3],
                    v[4],
                    v[5],
                    if l < 32 { l } else { l + 31 },
                ];
                assert_eq!(v[..7], want, "{threads} threads, round {round}, lane {l}");
                // (v_readlane ignores EXEC: a lane that is off gives its register all the same.)
                assert_eq!((v[3], v[5]), (31, 40), "{threads} threads, round {round}, lane {l}: lanes read");
            }
        }
    }
}

/// Pair waves of one workgroup go their own ways between barriers: each of four takes a ballot in a
/// loop it leaves after 1, 5, 9 or 13 turns, writes its count to LDS, and past an s_barrier reads the
/// next wave's. With many workgroups at once, as halves that polled for each other then kept each
/// other off the GPU until they gave up (2026-12-27, GTA VI's tile sort: 416 ms). Synthetic code, no
/// title data.
#[test]
fn pair_waves_that_part_meet_at_barriers() {
    use rdna::translate::{self as tr, BindingKind as B};
    let w: [u32; 29] = [
        0x2C02_0086, // v_lshrrev_b32 v1, 6, v0
        0x7E08_0501, // v_readfirstlane_b32 s4, v1
        0x8F05_8204, // s_lshl_b32 s5, s4, 2
        0x8005_8105, // s_add_u32 s5, s5, 1
        0xBE86_0380, // s_mov_b32 s6, 0
        0x7D86_0080, // v_cmp_le_u32 vcc, 0, v0
        0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
        0x8006_0706, // s_add_u32 s6, s6, s7
        0x8085_8105, // s_sub_u32 s5, s5, 1
        0xBF07_8005, // s_cmp_lg_u32 s5, 0
        0xBF85_FFFA, // s_cbranch_scc1 -6
        0x7E06_0206, // v_mov_b32 v3, s6
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xD834_0000, 0x0000_0302, // ds_write_b32 v2, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x4A08_04FF, 0x0000_0100, // v_add_u32 v4, 256, v2
        0x3608_08FF, 0x0000_03FC, // v_and_b32 v4, 1020, v4
        0xD8D8_0000, 0x0500_0004, // ds_read_b32 v5, v4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7E0C_0305, // v_mov_b32 v6, v5
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xBF80_0000, // s_nop
        0xBF81_0000, // s_endpgm
    ];
    let code = rdna::decode_program(&w).unwrap();
    let text: Vec<String> = code.iter().map(rdna::disasm).collect();
    assert!(text[1].contains("v_readfirstlane_b32") && text[10].contains("s_cbranch_scc1") && text[13].contains("ds_write_b32") && text[18].contains("ds_read_b32"), "{text:#?}");
    let plan = rdna::analysis::analyze(&code, 2, 0);
    let mut spec = lds_spec(4 * (w.len() as u32 - 2));
    spec.cs_local_size = [256, 1, 1];
    spec.cs_rsrc2 = 2 << 15;
    spec.pair_waves = true;
    let o = tr::translate(&code, &plan, &spec).unwrap();
    assert!(o.pair_waves && o.warnings.is_empty(), "pairs {}, {:?}", o.pair_waves, o.warnings);
    let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect();
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
    let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
    let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (sgpr, debug, other) = (host(1 << 16), host(tr::DUMP_DWORDS as u64 * 4), host(1 << 16));
    let binds: Vec<(u32, DescKind, BufferRange)> = o
        .bindings
        .iter()
        .map(|b| {
            let buf = match b.kind {
                B::SgprData => &sgpr,
                B::Debug => &debug,
                _ => &other,
            };
            (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
        })
        .collect();
    let mut times = Vec::new();
    for round in 0..20 {
        u32s(&debug).fill(0);
        let t = std::time::Instant::now();
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
            M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
            if o.sgpr_pc.is_some() {
                M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
            }
            M::dispatch(c, 1024, 1, 1);
        });
        times.push(t.elapsed());
        for l in 0..64u32 {
            let v = &u32s(&debug)[l as usize * tr::DUMP_STRIDE as usize..][..7];
            assert_eq!((v[0], v[3], v[5], v[6]), (l, 64, 5 * 64, 5 * 64), "round {round}, lane {l}: its count and the next wave's");
        }
    }
    // (About a millisecond; halves that gave up on each other took hundreds.)
    times.sort();
    assert!(times[10].as_millis() < 100, "{times:?}");
}

/// A branch on VCC in a wave of 32 looks at VCC_LO alone: VCC_HI is a scalar register like any
/// other there. Counted in, a value left in it kept GTA VI's sky lookup (2026-12-27) in a loop of 20
/// turns until the watchdog stopped it. Synthetic code, no title data.
#[test]
fn a_wave_of_32_branches_on_vcc_lo_alone() {
    use rdna::translate::{self as tr, BindingKind as B};
    let w: [u32; 14] = [
        0xBEEB_03C1, // s_mov_b32 vcc_hi, -1
        0x7E02_0280, // v_mov_b32 v1, 0
        0x3604_0083, // v_and_b32 v2, 3, v0
        0x7D88_0302, // v_cmp_gt_u32 vcc, v2, v1
        0xBF86_0002, // s_cbranch_vccz +2
        0x4A02_0281, // v_add_u32 v1, 1, v1
        0xBF82_FFFC, // s_branch -4
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0xD834_0000, 0x0000_0104, // ds_write_b32 v4, v1 (LDS: the wave decides its branches as one)
        0xBF8A_0000, // s_barrier
        0x7E06_0301, // v_mov_b32 v3, v1
        0xBF80_0000, // s_nop
        0xBF81_0000, // s_endpgm
    ];
    let code = rdna::decode_program(&w).unwrap();
    let text: Vec<String> = code.iter().map(rdna::disasm).collect();
    assert!(text[0].contains("vcc_hi") && text[3].contains("v_cmp_gt_u32") && text[4].contains("s_cbranch_vccz") && text[6].contains("s_branch") && text[8].contains("ds_write_b32"), "{text:#?}");
    let plan = rdna::analysis::analyze(&code, 2, 0);
    let mut spec = lds_spec(4 * (w.len() as u32 - 2));
    spec.wave64 = false;
    spec.cs_local_size = [64, 1, 1];
    let o = tr::translate(&code, &plan, &spec).unwrap();
    let bindings: Vec<BindingDesc> = o.bindings.iter().map(|b| BindingDesc { binding: b.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect();
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 }];
    let push_constants: &[PushRange] = if o.sgpr_pc.is_some() { &pc } else { &[] };
    let p = M::build_compute(&ComputeBuild { spirv: &o.spirv, bindings: &bindings, push_mode: true, push_constants, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let (sgpr, debug, other) = (host(1 << 16), host(tr::DUMP_DWORDS as u64 * 4), host(1 << 16));
    let binds: Vec<(u32, DescKind, BufferRange)> = o
        .bindings
        .iter()
        .map(|b| {
            let buf = match b.kind {
                B::SgprData => &sgpr,
                B::Debug => &debug,
                _ => &other,
            };
            (b.binding, DescKind::StorageBuffer, M::buffer_range(buf.buffer, 0, buf.size))
        })
        .collect();
    one_shot(|c| {
        M::bind_pipeline(c, BindPoint::Compute, p.pipeline);
        M::push_bindings(c, BindPoint::Compute, p.layout, &binds, &[]);
        if o.sgpr_pc.is_some() {
            M::push_constants(c, p.layout, ShaderStages::COMPUTE, 0, &[0; 4]);
        }
        M::dispatch(c, 1, 1, 1);
    });
    for l in 0..64u32 {
        let v = &u32s(&debug)[l as usize * tr::DUMP_STRIDE as usize..][..4];
        assert_eq!((v[0], v[1], v[3]), (l, 3, 3), "lane {l}: its wave's turns");
    }
}
