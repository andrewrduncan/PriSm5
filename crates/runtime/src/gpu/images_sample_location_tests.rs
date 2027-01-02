//! A raster placement oracle independent of the sample-index fetch. No captured code or data.
use super::*;
use ash::vk;
use rspirv::{binary::Assemble, dr::{Builder, Operand}, spirv::*};

fn program(stage: ExecutionModel) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let f = b.type_float(32, None);
    let u = b.type_int(32, 0);
    let i = b.type_int(32, 1);
    let v4 = b.type_vector(f, 4);
    let zero = b.constant_bit32(u, 0);
    let one = b.constant_bit32(i, 1);
    let two = b.constant_bit32(i, 2);
    let fone = b.constant_bit32(f, 1f32.to_bits());
    let ftwo = b.constant_bit32(f, 2f32.to_bits());
    let four = b.constant_bit32(f, 4f32.to_bits());
    let fzero = b.constant_bit32(f, 0);
    let mut interface = Vec::new();
    let mut vertex = None;
    let mut fragment = None;
    let mut compute = None;
    match stage {
        ExecutionModel::Vertex => {
            let p = b.type_pointer(None, StorageClass::Input, i);
            let index = b.variable(p, None, StorageClass::Input, None);
            b.decorate(index, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::VertexIndex)]);
            let p = b.type_pointer(None, StorageClass::Output, v4);
            let position = b.variable(p, None, StorageClass::Output, None);
            b.decorate(position, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
            interface.extend([index, position]);
            vertex = Some((index, position));
        }
        ExecutionModel::Fragment => {
            let block = b.type_struct([f]);
            b.decorate(block, Decoration::Block, []);
            b.member_decorate(block, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
            let p = b.type_pointer(None, StorageClass::PushConstant, block);
            let value = b.variable(p, None, StorageClass::PushConstant, None);
            let p = b.type_pointer(None, StorageClass::Output, f);
            let color = b.variable(p, None, StorageClass::Output, None);
            b.decorate(color, Decoration::Location, [Operand::LiteralBit32(0)]);
            interface.push(color);
            fragment = Some((value, color));
        }
        ExecutionModel::GLCompute => {
            let v3 = b.type_vector(u, 3);
            let p = b.type_pointer(None, StorageClass::Input, v3);
            let id = b.variable(p, None, StorageClass::Input, None);
            b.decorate(id, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
            interface.push(id);
            let image = b.type_image(f, Dim::Dim2D, 0, 0, 1, 1, ImageFormat::Unknown, None);
            let p = b.type_pointer(None, StorageClass::UniformConstant, image);
            let tex = b.variable(p, None, StorageClass::UniformConstant, None);
            b.decorate(tex, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(tex, Decoration::Binding, [Operand::LiteralBit32(0)]);
            let arr = b.type_runtime_array(f);
            b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
            let block = b.type_struct([arr]);
            b.decorate(block, Decoration::Block, []);
            b.member_decorate(block, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
            let p = b.type_pointer(None, StorageClass::StorageBuffer, block);
            let out = b.variable(p, None, StorageClass::StorageBuffer, None);
            b.decorate(out, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
            b.decorate(out, Decoration::Binding, [Operand::LiteralBit32(1)]);
            compute = Some((id, v3, image, tex, out));
        }
        _ => unreachable!(),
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
        let pos = b.composite_construct(v4, None, [x, y, fzero, fone]).unwrap();
        b.store(position, pos, None, []).unwrap();
    }
    if let Some((value, color)) = fragment {
        let p = b.type_pointer(None, StorageClass::PushConstant, f);
        let p = b.access_chain(p, None, value, [zero]).unwrap();
        let value = b.load(f, None, p, None, []).unwrap();
        b.store(color, value, None, []).unwrap();
    }
    if let Some((id, v3, image, tex, out)) = compute {
        let id = b.load(v3, None, id, None, []).unwrap();
        let sample = b.composite_extract(u, None, id, [0]).unwrap();
        let i2 = b.type_vector(i, 2);
        let izero = b.constant_bit32(i, 0);
        let xy = b.constant_composite(i2, [izero, izero]);
        let tex = b.load(image, None, tex, None, []).unwrap();
        let value = b.image_fetch(v4, None, tex, xy, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)]).unwrap();
        let value = b.composite_extract(f, None, value, [0]).unwrap();
        let p = b.type_pointer(None, StorageClass::StorageBuffer, f);
        let p = b.access_chain(p, None, out, [zero, sample]).unwrap();
        b.store(p, value, None, []).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(stage, main, "main", interface);
    if stage == ExecutionModel::Fragment { b.execution_mode(main, ExecutionMode::OriginUpperLeft, []); }
    if stage == ExecutionModel::GLCompute { b.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]); }
    b.module().assemble()
}

#[test]
#[ignore = "requires a Vulkan GPU; diagnostic expected red without programmed sample locations; run under GPU lock"]
fn quarter_sample_raster_locations_and_indexed_fetch() {
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on(), "needs DS_SECTIONS=1: the card imports the test's memory");
    crate::hle::kernel::time::init();
    assert!(super::super::tune::set("msaa_real", 1));
    super::super::vk::init().unwrap();
    let c = super::super::vk::ctx();
    let d = &c.device;
    let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap() };
    let set_layouts = [set_layout];
    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).offset(0).size(4)];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push), None).unwrap() };
    let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 1 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }];
    let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).unwrap() };
    let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts)).unwrap()[0] };
    let (out, out_mem, at) = hal::host_buffer(16, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST).unwrap();
    let values = unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(at as u64) as *mut f32, 4) };
    let module = |stage| unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&program(stage)), None).unwrap() };
    let (vs, fs, cs) = (module(ExecutionModel::Vertex), module(ExecutionModel::Fragment), module(ExecutionModel::GLCompute));
    let cp = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs).name(c"main"))], None).unwrap()[0] };
    let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"), vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main")];
    let formats = [vk::Format::R32_SFLOAT];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let dynamic = [vk::DynamicState::VIEWPORT];
    let scissors = [vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 1, height: 1 } }];
    let blends = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
    // Exactly the production path today: 4x, no sample-locations extension or pNext.
    let mut make_pipeline = |pattern: Option<crate::gpu::sample_locs::Locations>| {
        let positions = pattern.map(|p| p.vk_positions()).unwrap_or_default();
        let mut locations = vk::PipelineSampleLocationsStateCreateInfoEXT::default();
        let mut ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_4);
        if let Some(p) = pattern {
            assert!(c.sample_locations.is_some_and(|l| l.accepts(p)));
            locations = locations.sample_locations_enable(true).sample_locations_info(p.info(&positions));
            ms = ms.push_next(&mut locations);
        }
    unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default().stages(&stages).layout(layout).push_next(&mut rendering)
        .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
        .input_assembly_state(&vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST))
        .viewport_state(&vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissors(&scissors))
        .rasterization_state(&vk::PipelineRasterizationStateCreateInfo::default().line_width(1.))
        .multisample_state(&ms)
        .color_blend_state(&vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends))
        .dynamic_state(&vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic))], None).unwrap()[0] }
    };
    let mut words = [0;16]; for pixel in 0..4 { words[pixel*4] = 0x444cc4cc; }
    super::super::tune::set("sample_locations", 0);
    assert_eq!(crate::gpu::sample_locs::for_words(4, words), None, "off: the standard places");
    super::super::tune::set("sample_locations", 1);
    let quarter = crate::gpu::sample_locs::for_words(4, words);
    let pipelines = [make_pipeline(None), make_pipeline(quarter)];
    let observed = with(|im| {
        let key = ImageKey { base: 0x7600_0000, format: hal::Format::R32_SFLOAT, width: 1, height: 1, layers: 1, levels: 1, ty3d: false, cube: false, samples: 4 };
        let (image, mem, bytes) = im.create_in(key, false).unwrap();
        im.to_general(image, key.format);
        im.map_insert(key, Image { image, key, views: HashMap::default(), gpu_written: true, source: None, source_gen: None, native_source_gen: None, hashes: None, checked_frame: 1, write_gen: 0, unsequenced_write: true, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), layer_gens: None, mip_gens: Vec::new(), span: 0, volume_guest_span: 0, layout: None, overwritten: false, writer: 0, mem, bytes, used: UseStamp::new(1) });
        let view = im.attachment_view(key, key.format, 0, 0).unwrap();
        let sampled_view = unsafe { d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32_SFLOAT).subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)), None).unwrap() };
        let sampled = [vk::DescriptorImageInfo::default().image_view(sampled_view).image_layout(vk::ImageLayout::GENERAL)];
        let buffer = [vk::DescriptorBufferInfo::default().buffer(out).range(16)];
        unsafe { d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&sampled), vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer)], &[]); }
        let patterns = [[(0.375f32, 0.125f32), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)], [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]];
        let mut observed = Vec::new();
        for (phase, pattern) in patterns.into_iter().enumerate() {
            values.fill(f32::NAN);
            im.one_shot(|cmd| unsafe {
                let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                let colors = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.; 4] } })];
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(scissors[0]).layer_count(1).color_attachments(&colors));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipelines[phase]);
                for (k, (x, y)) in pattern.into_iter().enumerate() {
                    let vp = [vk::Viewport { x: x - 0.03125, y: y - 0.03125, width: 0.0625, height: 0.0625, min_depth: 0., max_depth: 1. }];
                    d.cmd_set_viewport(cmd, 0, &vp);
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::FRAGMENT, 0, &((k as f32 + 1.) * 11.).to_ne_bytes());
                    d.cmd_draw(cmd, 3, 1, 0, 0);
                }
                d.cmd_end_rendering(cmd);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, cp);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                d.cmd_dispatch(cmd, 4, 1, 1);
                let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
            });
            observed.push(values.to_vec());
        }
        unsafe { d.destroy_image_view(sampled_view, None); }
        observed
    });
    unsafe { for p in [pipelines[0], pipelines[1], cp] { d.destroy_pipeline(p, None); } for m in [vs, fs, cs] { d.destroy_shader_module(m, None); } d.destroy_descriptor_pool(pool, None); d.destroy_pipeline_layout(layout, None); d.destroy_descriptor_set_layout(set_layout, None); }
    hal::free_buffer(out, out_mem);
    let guest = super::super::rundispatch::sample_location_test_fetch([0x760000,22<<20,0,0xfac | 2<<16 | 14<<28,0,0,0,0]);
    eprintln!("raster to translated indexed fetch: {guest:?}");
    assert_eq!(guest, observed[1], "translated fetch preserves independent raster sample order");
    eprintln!("sample placement standard={:?}, programmed quarters={:?}", observed[0], observed[1]);
    assert_eq!(observed[0], [11., 22., 33., 44.], "standard placement control and indexed sample order");
    assert_eq!(observed[1], [11., 22., 33., 44.], "programmed quarter sample locations must be honored");
}
