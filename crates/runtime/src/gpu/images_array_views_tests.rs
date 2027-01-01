use super::*;

#[cfg(gpu_vulkan)]
fn test_memory() -> hal::ImageMemory {
    super::super::slab::Mem::test_empty()
}
#[cfg(gpu_metal)]
fn test_memory() -> hal::ImageMemory {
    Default::default()
}

fn array_key(format: hal::Format, layers: u32) -> ImageKey {
    ImageKey { base: 0x7300_0000, format, width: 32, height: 32, layers, levels: 1, ty3d: false, cube: false, samples: 1 }
}

#[test]
fn compatible_color_arrays_merge_across_view_formats() {
    fn add(im: &mut Images, key: ImageKey, written: bool) {
        let mut layout = Tsharp::decode(&[0; 8]);
        (layout.base, layout.width, layout.height, layout.depth, layout.ty, layout.sw_mode) =
            (key.base, key.width, key.height, key.layers, 13, 27);
        im.map.insert(key, Image { image: Default::default(), key, views: HashMap::default(), gpu_written: written,
            source: None, source_gen: None, native_source_gen: None, hashes: None, checked_frame: 1,
            write_gen: 1, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), layer_gens: None,
            mip_gens: Vec::new(), span: 0, volume_guest_span: 0, layout: Some(layout), overwritten: false,
            writer: 0, mem: test_memory(), bytes: 0, used: UseStamp::new(1) });
        im.by_base.entry(key.base).or_default().push(key);
    }
    for (from, to) in [(hal::Format::R8_UNORM, hal::Format::R8_SRGB), (hal::Format::R8_SRGB, hal::Format::R8_UNORM)] {
        let small = array_key(from, 2);
        let large = array_key(to, 10);
        let mut im = Images::empty(Default::default(), Default::default(), Default::default(), Default::default());
        add(&mut im, small, true);
        add(&mut im, large, false);
        assert_eq!(im.color_to_merge(&large), Some(small), "compatible views refer to the same drawn layers");
        assert_eq!(im.color_to_merge(&ImageKey { width: 64, ..large }), None);
        let other = array_key(hal::Format::R16_UNORM, 10);
        add(&mut im, other, false);
        assert_eq!(im.color_to_merge(&other), None, "different texel sizes are separate images");
        im.map.get_mut(&small).unwrap().layout.as_mut().unwrap().sw_mode = 9;
        assert_eq!(im.color_to_merge(&large), None, "different guest tilings cannot share layer contents");
        im.map.get_mut(&small).unwrap().layout.as_mut().unwrap().sw_mode = 27;
        im.map.get_mut(&small).unwrap().gpu_written = false;
        assert_eq!(im.color_to_merge(&large), None, "an upload alone is not a GPU write to merge");
    }
}

#[test]
fn the_first_use_of_a_whole_array_names_the_layers_drawn_before() {
    fn add(im: &mut Images, key: ImageKey, written: bool) {
        let mut layout = Tsharp::decode(&[0; 8]);
        (layout.base, layout.width, layout.height, layout.depth, layout.ty, layout.sw_mode) =
            (key.base, key.width, key.height, key.layers, 13, 27);
        im.map.insert(key, Image { image: Default::default(), key, views: HashMap::default(), gpu_written: written,
            source: None, source_gen: None, native_source_gen: None, hashes: None, checked_frame: 1,
            write_gen: 1, unsequenced_write: false, block_gen: 0, gpu_parts: Vec::new(), part_gens: Vec::new(), layer_gens: None,
            mip_gens: Vec::new(), span: 0, volume_guest_span: 0, layout: Some(layout), overwritten: false,
            writer: 0, mem: test_memory(), bytes: 0, used: UseStamp::new(1) });
        im.by_base.entry(key.base).or_default().push(key);
    }
    let drawn = array_key(hal::Format::R8_UNORM, 2);
    let whole = array_key(hal::Format::R8_SRGB, 10);
    let mut im = Images::empty(Default::default(), Default::default(), Default::default(), Default::default());
    assert_eq!(im.color_before_whole(&whole), None, "nothing drawn there");
    add(&mut im, drawn, true);
    assert_eq!(im.color_to_merge(&whole), None, "the whole array has no image yet");
    assert_eq!(im.color_before_whole(&whole), Some(drawn));
    assert_eq!(im.color_before_whole(&ImageKey { layers: 2, ..whole }), None, "the image there shows all of it");
    assert_eq!(im.color_before_whole(&ImageKey { layers: 1, ..whole }), None, "one layer is no array");
    assert_eq!(im.color_before_whole(&ImageKey { width: 64, ..whole }), None, "another size");
    assert_eq!(im.color_before_whole(&ImageKey { levels: 2, ..whole }), None, "other levels");
    assert_eq!(im.color_before_whole(&ImageKey { ty3d: true, ..whole }), None, "a volume's slices are not layers");
    assert_eq!(im.color_before_whole(&ImageKey { format: hal::Format::R16_UNORM, ..whole }), None, "another texel size");
    let most = array_key(hal::Format::R8_UNORM, 4);
    add(&mut im, most, true);
    assert_eq!(im.color_before_whole(&whole), Some(most), "the one with the most layers");
    im.map.get_mut(&most).unwrap().overwritten = true;
    assert_eq!(im.color_before_whole(&whole), Some(drawn), "memory has newer bytes than that one");
    im.map.get_mut(&drawn).unwrap().gpu_written = false;
    assert_eq!(im.color_before_whole(&whole), None, "an upload alone is in memory too");
    im.map.get_mut(&drawn).unwrap().gpu_written = true;
    add(&mut im, array_key(hal::Format::R8_UNORM, 10), false);
    assert_eq!(im.color_before_whole(&whole), None, "the whole array has an image: `color_to_merge`'s");
}

#[cfg(gpu_vulkan)]
fn draw_shader(vertex: bool, value: f32) -> Vec<u32> {
    use rspirv::{binary::Assemble, dr::{Builder, Operand}, spirv::*};
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let f = b.type_float(32, None);
    let i = b.type_int(32, 1);
    let v4 = b.type_vector(f, 4);
    let fn_ty = b.type_function(void, []);
    let out_ty = b.type_pointer(None, StorageClass::Output, v4);
    let out = b.variable(out_ty, None, StorageClass::Output, None);
    if vertex { b.decorate(out, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]); }
    else { b.decorate(out, Decoration::Location, [Operand::LiteralBit32(0)]); }
    let input = if vertex {
        let ptr = b.type_pointer(None, StorageClass::Input, i);
        let var = b.variable(ptr, None, StorageClass::Input, None);
        b.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::VertexIndex)]);
        Some(var)
    } else { None };
    let zero = b.constant_bit32(f, 0);
    let one = b.constant_bit32(f, 1f32.to_bits());
    let two = b.constant_bit32(f, 2f32.to_bits());
    let four = b.constant_bit32(f, 4f32.to_bits());
    let k1 = b.constant_bit32(i, 1);
    let k2 = b.constant_bit32(i, 2);
    let color = b.constant_bit32(f, value.to_bits());
    let color = b.constant_composite(v4, [color, zero, zero, one]);
    let main = b.begin_function(void, None, FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let result = if let Some(input) = input {
        let id = b.load(i, None, input, None, []).unwrap();
        let x = b.bitwise_and(i, None, id, k1).unwrap();
        let y = b.bitwise_and(i, None, id, k2).unwrap();
        let x = b.convert_s_to_f(f, None, x).unwrap();
        let y = b.convert_s_to_f(f, None, y).unwrap();
        let x = b.f_mul(f, None, x, four).unwrap();
        let y = b.f_mul(f, None, y, two).unwrap();
        let x = b.f_sub(f, None, x, one).unwrap();
        let y = b.f_sub(f, None, y, one).unwrap();
        b.composite_construct(v4, None, [x, y, zero, one]).unwrap()
    } else { color };
    b.store(out, result, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let interface: Vec<_> = input.into_iter().chain([out]).collect();
    b.entry_point(if vertex { ExecutionModel::Vertex } else { ExecutionModel::Fragment }, main, "main", interface);
    if !vertex { b.execution_mode(main, ExecutionMode::OriginUpperLeft, []); }
    b.module().assemble()
}

#[cfg(gpu_vulkan)]
#[test]
#[ignore = "requires a Vulkan GPU; run under the GPU lock"]
fn drawn_unorm_layers_survive_a_larger_srgb_view() {
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    array_view_card(1, 128, 0x0200_0000, false);
    array_view_card(128, 1, 0x0300_0000, false);
    array_view_card(1, 128, 0x0400_0000, true);
    array_view_card(128, 1, 0x0500_0000, true);
}

/// The whole array's image made with the drawn layers, before anything read it.
#[cfg(gpu_vulkan)]
#[test]
#[ignore = "requires a Vulkan GPU; run under the GPU lock"]
fn the_first_reader_of_a_whole_array_finds_the_layers_drawn_before() {
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    array_view_card_at(1, 128, 0x0600_0000, false, true);
    array_view_card_at(128, 1, 0x0700_0000, true, true);
}

#[cfg(gpu_vulkan)]
fn array_view_card(from: u16, to: u16, offset: u64, grow: bool) {
    array_view_card_at(from, to, offset, grow, false)
}

/// `first`: the larger view's first use makes its image with the drawn layers
/// (`Images::first_whole`); else they join an image there already.
#[cfg(gpu_vulkan)]
fn array_view_card_at(from: u16, to: u16, offset: u64, grow: bool, first: bool) {
    use ash::vk;
    let mut small = Tsharp::decode(&[0; 8]);
    (small.base, small.format, small.ty, small.width, small.height, small.depth, small.sw_mode, small.dst_sel) =
        (crate::mem::GUEST_BASE + offset, from, 13, 32, 32, 2, 27, 0x924);
    let large = Tsharp { format: to, depth: 10, ..small };
    let size = guest_size(&large).unwrap().next_multiple_of(crate::mem::PAGE);
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
    crate::mem::MEM.lock().map(small.base, size, crate::mem::VmaKind::Internal, prot, 0, 0, "array view regression").unwrap();
    unsafe { std::ptr::write_bytes(::platform::guestspace::host(small.base) as *mut u8, 0, size as usize); }
    let key = Images::key_of(&small).unwrap();
    let bigger = Images::key_of(&large).unwrap();
    let c = super::super::vk::ctx();
    let d = &c.device;
    let module = |code: &[u32]| unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None).unwrap() };
    let vs = module(&draw_shader(true, 0.0));
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap() };
    with(|im| {
        let image = if grow {
            let first = Tsharp { depth: 1, ..small };
            im.view_as(&first, true, 1, Some(hal::ViewDim::D2Array)).unwrap();
            im.remake(Images::key_of(&first).unwrap(), small.depth, false, hal::GuestImageUse::Target, false).unwrap();
            im.map[&key].image
        } else {
            im.view_as(&small, true, 1, Some(hal::ViewDim::D2Array)).unwrap().1
        };
        for (layer, value) in [(0, 0.25), (1, 0.75)] {
            let fs = module(&draw_shader(false, value));
            let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main")];
            let formats = [if from == 1 { vk::Format::R8_UNORM } else { vk::Format::R8_SRGB }];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let full = vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 32, height: 32 } };
            let viewports = [vk::Viewport { x: 0., y: 0., width: 32., height: 32., min_depth: 0., max_depth: 1. }];
            let scissors = [full];
            let blends = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
            let pipe = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages).layout(layout).push_next(&mut rendering)
                .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
                .input_assembly_state(&vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST))
                .viewport_state(&vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors))
                .rasterization_state(&vk::PipelineRasterizationStateCreateInfo::default().line_width(1.))
                .multisample_state(&vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1))
                .color_blend_state(&vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends))], None).unwrap()[0] };
            let view = im.attachment_view(key, key.format, 0, layer).unwrap();
            im.one_shot(|cmd| unsafe {
                let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                let attachments = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&attachments));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
                let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            });
            unsafe { d.destroy_pipeline(pipe, None); d.destroy_shader_module(fs, None); }
        }
        assert!(im.map[&key].image == image);
        im.map.get_mut(&key).unwrap().gpu_written = true;
        im.gpu_bases.insert(key.base);
        im.index_owned(key);
        let originals: Vec<_> = (0..2).map(|layer| im.snapshot_layer(&small, layer).unwrap().1).collect();
        assert!(originals.iter().all(|v| v.iter().all(|&x| x != 0)));
        assert_ne!(originals[0], originals[1], "the two draws write different values");
        if grow { assert!(im.map[&key].layout.is_some(), "array growth must retain known tiling"); }
        let larger_image = if first {
            assert_eq!(im.color_to_merge(&bigger), None);
            let old = im.color_before_whole(&bigger).expect("the drawn compatible array");
            assert_eq!(old, key);
            assert!(im.first_whole_possible(&large, &old));
            assert!(!im.first_whole_possible(&Tsharp { sw_mode: 9, ..large }, &old), "another tiling");
            im.first_whole(&large, old, 1).unwrap();
            im.map[&bigger].image
        } else {
            let (_, larger_image) = im.view_as(&large, false, 1, Some(hal::ViewDim::D2Array)).unwrap();
            let old = im.color_to_merge(&bigger).expect("the drawn compatible array must join the sampled array");
            assert_eq!(old, key);
            im.merge_layers(old, bigger).unwrap();
            larger_image
        };
        assert_eq!(im.view_as(&large, false, 2, Some(hal::ViewDim::D2Array)).unwrap().1, larger_image);
        for layer in 0..10 {
            let (resolved, bytes) = im.snapshot_layer(&large, layer).unwrap();
            assert_eq!(resolved, bigger);
            if layer < 2 { assert_eq!(bytes, originals[layer as usize], "drawn layer {layer}"); }
            else { assert!(bytes.iter().all(|&b| b == 0), "untouched layer {layer}"); }
        }
        // A subsequent CPU write to this same memory must supersede the GPU layers.
        let mark = super::super::track::host_write(large.base, size);
        unsafe { std::ptr::write_bytes(::platform::guestspace::host(large.base) as *mut u8, 0x5a, size as usize); }
        drop(mark);
        // Publish the completed host write through the cache's range-overwrite path.
        im.note_overwrites(&[(large.base, size)]);
        assert!(im.overwrites_pending(&[bigger]));
        im.reload_overwritten(&[bigger]);
        im.view_as(&large, false, 3, Some(hal::ViewDim::D2Array)).unwrap();
        for layer in 0..10 {
            let (_, bytes) = im.snapshot_layer(&large, layer).unwrap();
            assert!(bytes.iter().all(|&b| b == 0x5a), "new CPU bytes win at layer {layer}");
        }
    });
    unsafe { d.destroy_pipeline_layout(layout, None); d.destroy_shader_module(vs, None); }
}
