use super::*;
use ash::vk;
use rspirv::{binary::Assemble, dr::{Builder, Operand}, spirv::*};

fn shader(stage: ExecutionModel, z: f32, store: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let f = b.type_float(32, None);
    let u = b.type_int(32, 0);
    let i = b.type_int(32, 1);
    let v4 = b.type_vector(f, 4);
    let i2 = b.type_vector(i, 2);
    let zero = b.constant_bit32(u, 0);
    let one = b.constant_bit32(i, 1);
    let two = b.constant_bit32(i, 2);
    let fone = b.constant_bit32(f, 1f32.to_bits());
    let ftwo = b.constant_bit32(f, 2f32.to_bits());
    let four = b.constant_bit32(f, 4f32.to_bits());
    let depth = b.constant_bit32(f, z.to_bits());
    let mut interface = Vec::new();
    let mut vertex = None;
    let mut sample = None;
    if stage == ExecutionModel::Vertex {
        let ptr = b.type_pointer(None, StorageClass::Input, i);
        let index = b.variable(ptr, None, StorageClass::Input, None);
        b.decorate(index, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::VertexIndex)]);
        let ptr = b.type_pointer(None, StorageClass::Output, v4);
        let position = b.variable(ptr, None, StorageClass::Output, None);
        b.decorate(position, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        interface.extend([index, position]);
        vertex = Some((index, position));
    } else {
        let image = b.type_image(f, Dim::Dim2D, 0, 0, 0, if store { 2 } else { 1 }, if store { ImageFormat::R32f } else { ImageFormat::Unknown }, None);
        let ptr = b.type_pointer(None, StorageClass::UniformConstant, image);
        let tex = b.variable(ptr, None, StorageClass::UniformConstant, None);
        b.decorate(tex, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(tex, Decoration::Binding, [Operand::LiteralBit32(if store { 2 } else { 0 })]);
        let arr = b.type_runtime_array(u);
        b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
        let block = b.type_struct([arr]);
        b.decorate(block, Decoration::Block, []);
        b.member_decorate(block, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let ptr = b.type_pointer(None, StorageClass::StorageBuffer, block);
        let out = b.variable(ptr, None, StorageClass::StorageBuffer, None);
        b.decorate(out, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        b.decorate(out, Decoration::Binding, [Operand::LiteralBit32(1)]);
        sample = Some((image, tex, out));
    }
    let fn_ty = b.type_function(void, []);
    let main = b.begin_function(void, None, FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    if let Some((index, position)) = vertex {
        let id = b.load(i, None, index, None, []).unwrap();
        let x = b.bitwise_and(i, None, id, one).unwrap();
        let y = b.bitwise_and(i, None, id, two).unwrap();
        let x = b.convert_s_to_f(f, None, x).unwrap();
        let y = b.convert_s_to_f(f, None, y).unwrap();
        let x = b.f_mul(f, None, x, four).unwrap();
        let y = b.f_mul(f, None, y, ftwo).unwrap();
        let x = b.f_sub(f, None, x, fone).unwrap();
        let y = b.f_sub(f, None, y, fone).unwrap();
        let pos = b.composite_construct(v4, None, [x, y, depth, fone]).unwrap();
        b.store(position, pos, None, []).unwrap();
    }
    if let Some((image, tex, out)) = sample {
        let at = b.constant_bit32(i, 16);
        let coord = b.constant_composite(i2, [at, at]);
        let tex = b.load(image, None, tex, None, []).unwrap();
        if store {
            let value = b.composite_construct(v4, None, [depth, depth, depth, fone]).unwrap();
            b.image_write(tex, coord, value, None, []).unwrap();
        } else {
            let value = b.image_fetch(v4, None, tex, coord, Some(ImageOperands::LOD), [Operand::IdRef(zero)]).unwrap();
            let value = b.composite_extract(f, None, value, [0]).unwrap();
            let value = b.bitcast(u, None, value).unwrap();
            let slot = b.constant_bit32(u, if stage == ExecutionModel::Fragment { 1 } else { 0 });
            let ptr = b.type_pointer(None, StorageClass::StorageBuffer, u);
            let dst = b.access_chain(ptr, None, out, [zero, slot]).unwrap();
            b.store(dst, value, None, []).unwrap();
        }
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(stage, main, "main", interface);
    if stage == ExecutionModel::Fragment { b.execution_mode(main, ExecutionMode::OriginUpperLeft, []); }
    if stage == ExecutionModel::GLCompute { b.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]); }
    b.module().assemble()
}

#[test]
#[ignore = "requires a Vulkan GPU; run under the GPU lock"]
fn exact_color_depth_reads_in_compute_and_fragment() {
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    let c = super::super::vk::ctx();
    let d = &c.device;
    let mut tex = Tsharp::decode(&[0; 8]);
    (tex.base, tex.format, tex.ty, tex.width, tex.height, tex.depth, tex.dst_sel) = (0x7620_0000, 22, 9, 32, 32, 1, 0x924);
    let color = Images::key_of(&tex).unwrap();
    let depth = ImageKey { format: hal::Format::D32_SFLOAT, ..color };
    let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap() };
    let set_layouts = [set_layout];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None).unwrap() };
    let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 1 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 }];
    let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).unwrap() };
    let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts)).unwrap()[0] };
    let (out, out_mem, at) = hal::host_buffer(8, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST).unwrap();
    let values = unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(at as u64) as *mut u32, 2) };
    let module = |stage, store| unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader(stage, if store { 0.25 } else { 0.625 }, store)), None).unwrap() };
    let vs = module(ExecutionModel::Vertex, false);
    let fs = module(ExecutionModel::Fragment, false);
    let cs = module(ExecutionModel::GLCompute, false);
    let store_cs = module(ExecutionModel::GLCompute, true);
    let cp = |code| unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(code).name(c"main"))], None).unwrap()[0] };
    let store_cp = cp(store_cs);
    let cp = cp(cs);
    let graphics = |sample: bool| {
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main")];
        if sample { stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main")); }
        let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);
        let viewport = [vk::Viewport { x: 0., y: 0., width: 32., height: 32., min_depth: 0., max_depth: 1. }];
        let scissor = [if sample { vk::Rect2D { offset: vk::Offset2D { x: 16, y: 16 }, extent: vk::Extent2D { width: 1, height: 1 } } } else { vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 32, height: 32 } } }];
        unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default().stages(&stages).layout(layout).push_next(&mut rendering)
            .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
            .input_assembly_state(&vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST))
            .viewport_state(&vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissor))
            .rasterization_state(&vk::PipelineRasterizationStateCreateInfo::default().line_width(1.))
            .multisample_state(&vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1))
            .depth_stencil_state(&vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(!sample).depth_compare_op(vk::CompareOp::ALWAYS))
            .color_blend_state(&vk::PipelineColorBlendStateCreateInfo::default())], None).unwrap()[0] }
    };
    let draw = graphics(false);
    let read = graphics(true);
    with(|im| {
        for key in [color, depth] {
            let (image, mem, bytes) = im.create_in(key, false).unwrap();
            im.to_general(image, key.format);
            im.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: None, checked_frame: 1,
                write_gen: 0, unsequenced_write: true, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), layer_gens: None, mip_gens: Vec::new(), span: 0, volume_guest_span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(1) });
        }
        im.gpu_bases.insert(color.base);
        let depth_view = im.attachment_view(depth, depth.format, 0, 0).unwrap();
        let whole = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let color_image = im.map[&color].image;
        im.one_shot(|cmd| unsafe { d.cmd_clear_color_image(cmd, color_image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.; 4] }, &[whole]); });
        im.map[&color].used.stamp_filled(12);
        im.note_drawn_again(&color);
        let render = |cmd, pipeline, clear| unsafe {
            let dep = vk::RenderingAttachmentInfo::default().image_view(depth_view).image_layout(vk::ImageLayout::GENERAL).load_op(if clear { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD }).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0., stencil: 0 } });
            let area = vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 32, height: 32 } };
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&dep));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
        };
        im.one_shot(|cmd| render(cmd, draw, true));
        im.map[&depth].used.stamp_drawn(12);
        im.note_drawn_again(&depth);
        for phase in 0..4 {
            if phase == 1 {
                // Production storage binding stamps the color write before recording it.
                let (view, image, _) = im.view_full(&tex, true, 12, None, None).unwrap();
                assert_eq!(image, color_image);
                let storage = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
                unsafe { d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&storage)], &[]); }
                im.one_shot(|cmd| unsafe {
                    let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                    d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, store_cp);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                });
            } else if phase == 2 {
                im.one_shot(|cmd| render(cmd, draw, false));
                im.map[&depth].used.stamp_drawn(12);
            } else if phase == 3 {
                im.one_shot(|cmd| unsafe { d.cmd_clear_color_image(cmd, color_image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.; 4] }, &[whole]); });
                im.map[&color].used.stamp_filled(12);
            }
            values.fill(u32::MAX);
            let (view, _, _) = im.view_full(&tex, false, 14, None, None).unwrap();
            let image = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
            let buffer = [vk::DescriptorBufferInfo::default().buffer(out).range(8)];
            unsafe { d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&image), vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer)], &[]); }
            im.one_shot(|cmd| unsafe {
                let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cp);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                d.cmd_dispatch(cmd, 1, 1, 1);
                render(cmd, read, false);
                let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            });
            let expected = [0.625f32, 0.25, 0.625, 0.0][phase].to_bits();
            assert_eq!(values, &[expected; 2], "compute and fragment reads, clear/depth/storage phase {phase}");
        }
    });
    unsafe { for p in [draw, read, cp, store_cp] { d.destroy_pipeline(p, None); } for m in [vs, fs, cs, store_cs] { d.destroy_shader_module(m, None); } d.destroy_descriptor_pool(pool, None); d.destroy_pipeline_layout(layout, None); d.destroy_descriptor_set_layout(set_layout, None); }
    hal::free_buffer(out, out_mem);
}
