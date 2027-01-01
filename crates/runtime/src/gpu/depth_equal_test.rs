//! Native depth/EQUAL oracle: a late-tested cutout shader, with/without an SSBO note.
use super::*;
use ash::vk;
use rspirv::{binary::Assemble, dr::{Builder, Operand}, spirv::*};

fn depth_shader(vertex: bool, note: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let f = b.type_float(32, None);
    let u = b.type_int(32, 0);
    let v4 = b.type_vector(f, 4);
    let boolean = b.type_bool();
    let uz = b.constant_bit32(u, 0);
    let u1 = b.constant_bit32(u, 1);
    let u2 = b.constant_bit32(u, 2);
    let u32 = b.constant_bit32(u, 32);
    let one = b.constant_bit32(f, 1f32.to_bits());
    let two = b.constant_bit32(f, 2f32.to_bits());
    let four = b.constant_bit32(f, 4f32.to_bits());
    let z0 = b.constant_bit32(f, 0.12345679f32.to_bits());
    let zx = b.constant_bit32(f, 0.29876543f32.to_bits());
    let zy = b.constant_bit32(f, 0.19876543f32.to_bits());
    let p_in = b.type_pointer(None, StorageClass::Input, if vertex {u} else {v4});
    let input = b.variable(p_in, None, StorageClass::Input, None);
    b.decorate(input, Decoration::BuiltIn, [Operand::BuiltIn(if vertex { BuiltIn::VertexIndex } else { BuiltIn::FragCoord })]);
    let p_out = b.type_pointer(None, StorageClass::Output, v4);
    let output = b.variable(p_out, None, StorageClass::Output, None);
    if vertex {
        b.decorate(output, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        b.decorate(output, Decoration::Invariant, []);
    } else { b.decorate(output, Decoration::Location, [Operand::LiteralBit32(0)]); }
    let note_var = if note {
        let a = b.type_runtime_array(u);
        b.decorate(a, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
        let block = b.type_struct([a]);
        b.decorate(block, Decoration::Block, []);
        b.member_decorate(block, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let p = b.type_pointer(None, StorageClass::StorageBuffer, block);
        let v = b.variable(p, None, StorageClass::StorageBuffer, None);
        b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(0)]);
        Some(v)
    } else { None };
    let ft = b.type_function(void, []);
    let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
    b.begin_block(None).unwrap();
    if vertex {
        let id = b.load(u, None, input, None, []).unwrap();
        let x = b.bitwise_and(u, None, id, u1).unwrap();
        let y = b.bitwise_and(u, None, id, u2).unwrap();
        let x = b.convert_u_to_f(f, None, x).unwrap();
        let y = b.convert_u_to_f(f, None, y).unwrap();
        let zd1 = b.f_mul(f, None, x, zx).unwrap();
        let zd2 = b.f_mul(f, None, y, zy).unwrap();
        let depth = b.f_add(f, None, z0, zd1).unwrap();
        let depth = b.f_add(f, None, depth, zd2).unwrap();
        let x = b.f_mul(f, None, x, four).unwrap();
        let y = b.f_mul(f, None, y, two).unwrap();
        let x = b.f_sub(f, None, x, one).unwrap();
        let y = b.f_sub(f, None, y, one).unwrap();
        let pos = b.composite_construct(v4, None, [x, y, depth, one]).unwrap();
        b.store(output, pos, None, []).unwrap();
    } else {
        let coord = b.load(v4, None, input, None, []).unwrap();
        let x = b.composite_extract(f, None, coord, [0]).unwrap();
        let y = b.composite_extract(f, None, coord, [1]).unwrap();
        let x = b.convert_f_to_u(u, None, x).unwrap();
        let y = b.convert_f_to_u(u, None, y).unwrap();
        let parity = b.bitwise_xor(u, None, x, y).unwrap();
        let parity = b.bitwise_and(u, None, parity, u1).unwrap();
        let keep = b.i_equal(boolean, None, parity, uz).unwrap();
        let dead = b.id();
        let live = b.id();
        b.selection_merge(live, SelectionControl::NONE).unwrap();
        b.branch_conditional(keep, live, dead, []).unwrap();
        b.begin_block(Some(dead)).unwrap();
        b.kill().unwrap();
        b.begin_block(Some(live)).unwrap();
        if let Some(v) = note_var {
            let row = b.i_mul(u, None, y, u32).unwrap();
            let slot = b.i_add(u, None, row, x).unwrap();
            let z = b.composite_extract(f, None, coord, [2]).unwrap();
            let z = b.bitcast(u, None, z).unwrap();
            let p = b.type_pointer(None, StorageClass::StorageBuffer, u);
            let ptr = b.access_chain(p, None, v, [uz, slot]).unwrap();
            b.store(ptr, z, None, []).unwrap();
        }
        let color = b.composite_construct(v4, None, [one; 4]).unwrap();
        b.store(output, color, None, []).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(if vertex { ExecutionModel::Vertex } else { ExecutionModel::Fragment }, main, "main", [input, output]);
    if !vertex { b.execution_mode(main, ExecutionMode::OriginUpperLeft, []); }
    b.module().assemble()
}

#[test]
#[ignore = "requires a Vulkan GPU; run alone under the EVO turn"]
fn depth_bits_and_equal_survive_fragment_notes() {
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    let c = super::super::vk::ctx();
    let d = &c.device;
    let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
    let sl = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None).unwrap() };
    let layouts = [sl];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None).unwrap() };
    let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }];
    let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&sizes).max_sets(1), None).unwrap() };
    let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)).unwrap()[0] };
    let (notes, notes_mem, notes_at) = hal::host_buffer(4096, hal::BufUsage::STORAGE).unwrap();
    let info = [vk::DescriptorBufferInfo::default().buffer(notes).range(4096)];
    unsafe { d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)], &[]); }
    let module = |v, n| unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&depth_shader(v, n)), None).unwrap() };
    let vs = module(true, false);
    let fs = [module(false, false), module(false, true)];
    let full = vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 32, height: 32 } };
    let viewport = [vk::Viewport { x: 0., y: 0., width: 32., height: 32., min_depth: 0., max_depth: 1. }];
    let scissor = [full];
    let formats = [vk::Format::R8G8B8A8_UNORM];
    let blends = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let make = |note: usize, equal: bool| {
        let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"), vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs[note]).name(c"main")];
        let mut render = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(vk::Format::D32_SFLOAT);
        unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default().stages(&stages).layout(layout).push_next(&mut render)
            .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
            .input_assembly_state(&vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST))
            .viewport_state(&vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor))
            .rasterization_state(&vk::PipelineRasterizationStateCreateInfo::default().line_width(1.))
            .multisample_state(&vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1))
            .depth_stencil_state(&vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(!equal).depth_compare_op(if equal { vk::CompareOp::EQUAL } else { vk::CompareOp::ALWAYS }))
            .color_blend_state(&vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends))], None).unwrap()[0] }
    };
    let pipes = [[make(0, false), make(0, true)], [make(1, false), make(1, true)]];
    with(|im| {
        let key = ImageKey { base: 0x7640_0000, format: hal::Format::R8G8B8A8_UNORM, width: 32, height: 32, layers: 1, levels: 1, ty3d: false, cube: false, samples: 1 };
        let dk = ImageKey { format: hal::Format::D32_SFLOAT, ..key };
        let (color, color_mem, _) = im.create_in(key, false).unwrap();
        let (depth, depth_mem, _) = im.create_in(dk, false).unwrap();
        im.to_general(color, key.format);
        im.to_general(depth, dk.format);
        let view = |image, format, aspect| unsafe { d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).format(format).view_type(vk::ImageViewType::TYPE_2D).subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1)), None).unwrap() };
        let cv = view(color, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR);
        let dv = view(depth, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
        let barrier = |cmd| unsafe { d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_READ)], &[], &[]); };
        let draw = |cmd, pipe, clear_depth| unsafe {
            barrier(cmd);
            let col = [vk::RenderingAttachmentInfo::default().image_view(cv).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.;4] } })];
            let dep = vk::RenderingAttachmentInfo::default().image_view(dv).image_layout(vk::ImageLayout::GENERAL).load_op(if clear_depth { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD }).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1., stencil: 0 } });
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&col).depth_attachment(&dep));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
            barrier(cmd);
        };
        let mut baseline = None;
        for pre in 0..2 {
            for equal in 0..2 {
                unsafe { std::ptr::write_bytes(notes_at, 0, 4096); }
                im.one_shot(|cmd| draw(cmd, pipes[pre][0], true));
                let before = im.read_back_aspect(depth, dk.format, hal::Aspects::DEPTH, 32, 32).unwrap();
                im.one_shot(|cmd| draw(cmd, pipes[equal][1], false));
                let after = im.read_back_aspect(depth, dk.format, hal::Aspects::DEPTH, 32, 32).unwrap();
                let pixels = im.read_back(color, key.format, 32, 32).unwrap();
                let distinct: std::collections::BTreeSet<_> = before.chunks_exact(4).map(|p| u32::from_le_bytes(p.try_into().unwrap())).collect();
                assert!(distinct.len() > 100, "sloped depth actually drawn");
                assert_eq!(before.chunks_exact(4).filter(|p| *p == 1f32.to_le_bytes()).count(), 512, "cutout keeps clear depth");
                assert_eq!(before, after, "read-only EQUAL changes depth");
                if let Some(b) = &baseline { assert_eq!(&before, b, "note changes prepass depth bits"); } else { baseline = Some(before); }
                for (p, rgba) in pixels.chunks_exact(4).enumerate() {
                    let want = if ((p%32) ^ (p/32)) & 1 == 0 { [255;4] } else { [0;4] };
                    assert_eq!(rgba, want, "pre={pre} equal={equal} pixel={p}");
                }
                if pre != 0 || equal != 0 { assert!(unsafe { std::slice::from_raw_parts(notes_at,4096) }.iter().any(|&x|x!=0), "notes actually written"); }
                eprintln!("DEPTH_EQUAL pre_note={pre} equal_note={equal} covered=512 missing=0 depth_bytes=4096 identical");
            }
        }
        unsafe { d.destroy_image_view(cv,None); d.destroy_image_view(dv,None); }
        // Keep image memory until the final readback fence, as the renderer does.
        <hal::B as hal::Backend>::destroy_image(color, color_mem);
        <hal::B as hal::Backend>::destroy_image(depth, depth_mem);
    });
    unsafe {
        for row in pipes { for p in row { d.destroy_pipeline(p,None); } }
        d.destroy_shader_module(vs,None); for f in fs {d.destroy_shader_module(f,None);}
        d.destroy_descriptor_pool(pool,None); d.destroy_pipeline_layout(layout,None); d.destroy_descriptor_set_layout(sl,None);
        d.destroy_buffer(notes,None); d.free_memory(notes_mem,None);
    }
}
