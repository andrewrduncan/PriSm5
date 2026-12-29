//! The same light minimum on a full patch and a partial fragment wave.
use super::*;
use ash::vk;
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::*,
};

fn vertex(full: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let i = b.type_int(32, 1);
    let f = b.type_float(32, None);
    let v4 = b.type_vector(f, 4);
    let pi = b.type_pointer(None, StorageClass::Input, i);
    let index = b.variable(pi, None, StorageClass::Input, None);
    b.decorate(
        index,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::VertexIndex)],
    );
    let po = b.type_pointer(None, StorageClass::Output, v4);
    let position = b.variable(po, None, StorageClass::Output, None);
    b.decorate(
        position,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::Position)],
    );
    let one = b.constant_bit32(i, 1);
    let two = b.constant_bit32(i, 2);
    let z = b.constant_bit32(f, 0);
    let o = b.constant_bit32(f, 1f32.to_bits());
    let sx = b.constant_bit32(f, (if full { 4f32 } else { 2f32 }).to_bits());
    let sy = b.constant_bit32(f, (if full { 2f32 } else { 1f32 }).to_bits());
    let ft = b.type_function(void, []);
    let main = b
        .begin_function(void, None, FunctionControl::NONE, ft)
        .unwrap();
    b.begin_block(None).unwrap();
    let id = b.load(i, None, index, None, []).unwrap();
    let x = b.bitwise_and(i, None, id, one).unwrap();
    let y = b.bitwise_and(i, None, id, two).unwrap();
    let x = b.convert_s_to_f(f, None, x).unwrap();
    let y = b.convert_s_to_f(f, None, y).unwrap();
    let x = b.f_mul(f, None, x, sx).unwrap();
    let y = b.f_mul(f, None, y, sy).unwrap();
    let x = b.f_sub(f, None, x, o).unwrap();
    let y = b.f_sub(f, None, y, o).unwrap();
    let p = b.composite_construct(v4, None, [x, y, z, o]).unwrap();
    b.store(position, p, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, main, "main", [index, position]);
    b.module().assemble()
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Wait,
    RestoredExec,
    NeighbourMin,
    NeighbourMax,
    FullWordOverwrite,
}

fn masked_tree(words: &mut Vec<u32>, max: bool, value: u16, mask: u16, temp: u16, result: u16) {
    use rdna::asm::{Asm, Mods, Src::*};
    let mut a = Asm::new();
    a.sop1(
        "s_orn2_saveexec_b32",
        rdna::OP_VCC_LO,
        Code(rdna::OP_EXEC_LO),
    );
    a.vop3(
        "v_cndmask_b32",
        temp,
        &[I(if max { 0 } else { -1 }), V(value), S(mask)],
        Mods::default(),
    );
    words.extend(a.words());
    for shift in [1, 2, 4, 8] {
        let mut a = Asm::new();
        a.vop2(
            if max { "v_max_u32" } else { "v_min_u32" },
            temp,
            Code(250),
            temp,
        );
        words.extend(a.words());
        words.push(0xff00_0000 | temp as u32 | ((0x110 + shift) << 8));
    }
    let mut a = Asm::new();
    a.vop3("v_readlane_b32", 0, &[V(temp), I(15)], Mods::default());
    a.vop3("v_readlane_b32", 1, &[V(temp), I(31)], Mods::default());
    a.sop1("s_mov_b32", rdna::OP_EXEC_LO, Code(rdna::OP_VCC_LO));
    a.sop2(
        if max { "s_max_u32" } else { "s_min_u32" },
        result,
        S(0),
        S(1),
    );
    words.extend(a.words());
}

fn refused_shape(shape: Shape) -> Vec<u32> {
    use rdna::asm::{Asm, Src::*};
    let mut a = Asm::new();
    a.sop1("s_mov_b32", 88, Code(rdna::OP_EXEC_LO));
    a.vop1("v_mov_b32", 42, I(7));
    let mut words;
    let result;
    match shape {
        Shape::RestoredExec => {
            a.sop1("s_mov_b32", 16, Code(rdna::OP_EXEC_LO));
            a.sop2("s_and_b32", 17, S(16), S(88));
            a.sop2("s_and_b32", 16, S(16), S(88));
            words = a.words();
            masked_tree(&mut words, true, 42, 17, 1, 2);
            let mut a = Asm::new();
            a.sop2("s_lshr_b32", rdna::OP_VCC_LO, S(2), I(5));
            words.extend(a.words());
            masked_tree(&mut words, false, 42, 16, 3, 3);
            result = 3;
        }
        Shape::NeighbourMin => {
            a.sop2("s_and_b32", 5, Code(rdna::OP_EXEC_LO), S(88));
            a.sop1("s_mov_b32", 6, I(123)); // Does not write the wave32 mask s5.
            words = a.words();
            masked_tree(&mut words, false, 42, 5, 1, 2);
            result = 2;
        }
        Shape::NeighbourMax | Shape::FullWordOverwrite => {
            a.sop2("s_and_b32", 4, Code(rdna::OP_EXEC_LO), S(88));
            a.sop2("s_and_b32", 5, Code(rdna::OP_EXEC_LO), S(88)); // Does not write s4.
            words = a.words();
            masked_tree(&mut words, true, 42, 4, 5, 2);
            result = 2;
        }
        Shape::Wait => unreachable!(),
    }
    let mut a = Asm::new();
    a.sopc("s_cmp_eq_u32", I(0), I(0));
    if matches!(shape, Shape::FullWordOverwrite) {
        a.vop1("v_mov_b32", 44, I(0));
        a.vop1("v_mov_b32", 5, Code(249)); // SDWA: whole DWORD destination, source v44.
        words.extend(a.words());
        words.push(0x0006_0600 | 44);
        let mut a = Asm::new();
        a.vop2("v_add_u32", 0, S(result), 5);
        a.vop1("v_cvt_f32_u32", 0, V(0));
        words.extend(a.words());
    } else {
        a.vop1("v_cvt_f32_u32", 0, S(result));
        words.extend(a.words());
    }
    words.extend([0xf800_180f, 0, 0xbf81_0000]);
    words
}

fn fragment(shape: Shape) -> Vec<u32> {
    use rdna::asm::{Asm, Mods, Src::*};
    let mut a = Asm::new();
    a.sop1("s_mov_b32", 10, Code(rdna::OP_EXEC_LO));
    a.vop1("v_mov_b32", 0, I(7));
    a.sop1("s_orn2_saveexec_b32", 12, Code(rdna::OP_EXEC_LO));
    a.vop3("v_cndmask_b32", 2, &[I(-1), V(0), S(12)], Mods::default());
    let mut words = a.words();
    for shift in [1, 2, 4, 8] {
        let mut d = Asm::new();
        d.vop2("v_min_u32", 2, Code(250), 2);
        words.extend(d.words());
        words.push(0xff00_0002 | ((0x110 + shift) << 8));
    }
    let mut a = Asm::new();
    a.vop3("v_readlane_b32", 0, &[V(2), I(15)], Mods::default());
    a.vop3("v_readlane_b32", 1, &[V(2), I(31)], Mods::default());
    a.sop1("s_mov_b32", rdna::OP_EXEC_LO, S(12));
    a.sop2("s_min_u32", 2, S(0), S(1));
    a.sopp("s_waitcnt", 0);
    a.sopc("s_cmp_eq_u32", I(0), I(0)); // The minimum's SCC is dead.
    a.vop1("v_cvt_f32_u32", 0, S(2));
    words.extend(a.words());
    words.extend([0xf800_180f, 0, 0xbf81_0000]);
    let words = if matches!(shape, Shape::Wait) {
        words
    } else {
        refused_shape(shape)
    };
    let code = rdna::decode_program(&words).unwrap();
    let plan = rdna::analysis::analyze(&code, 0, 0);
    let mut mrt = [rdna::translate::MrtSpec::default(); 8];
    mrt[0].export_format = 9;
    let mut spec = super::super::shaders::pixel_spec(
        0,
        0,
        false,
        0,
        vec![],
        mrt,
        false,
        false,
        Default::default(),
        vec![],
        false,
    );
    spec.binding_base = 0;
    spec.addresses = false;
    spec.sgpr_ubo = 0;
    spec.lod_stats = false;
    spec.tr_set = rdna::translate::tr_set::GIVEN;
    let out = rdna::translate::translate(&code, &plan, &spec).unwrap();
    eprintln!(
        "partial minimum: {:?}; bindings {:?}",
        out.warnings, out.bindings
    );
    out.spirv
}

#[test]
#[ignore = "requires a Vulkan GPU; run under GPU lock; full then partial patch of the same guest shader"]
fn a_wait_after_a_light_minimum_keeps_partial_wave_pixels_lit() {
    card(Shape::Wait);
}

#[test]
#[ignore = "native partial-wave reduction oracle; GPU lock required"]
fn a_minimum_after_an_exec_restore_keeps_partial_wave_pixels_lit() {
    card(Shape::RestoredExec);
}

#[test]
#[ignore = "native partial-wave reduction oracle; GPU lock required"]
fn a_minimum_with_a_neighbour_written_keeps_partial_wave_pixels_lit() {
    card(Shape::NeighbourMin);
}

#[test]
#[ignore = "native partial-wave reduction oracle; GPU lock required"]
fn a_maximum_with_a_neighbour_written_keeps_partial_wave_pixels_lit() {
    card(Shape::NeighbourMax);
}

#[test]
#[ignore = "native partial-wave reduction oracle; GPU lock required"]
fn a_full_sdwa_write_kills_the_old_reduction_partial() {
    card(Shape::FullWordOverwrite);
}

fn card(shape: Shape) {
    eprintln!("CARD SHAPE {shape:?}");
    const W: u32 = 16;
    crate::mem::reserve_guest_range().unwrap();
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    let c = super::super::vk::ctx();
    let d = &c.device;
    assert!(c.wants_subgroup32(vk::ShaderStageFlags::FRAGMENT));
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
    let set_layout = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
            None,
        )
        .unwrap()
    };
    let layouts = [set_layout];
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
            None,
        )
        .unwrap()
    };
    let sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 1,
    }];
    let pool = unsafe {
        d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&sizes)
                .max_sets(1),
            None,
        )
        .unwrap()
    };
    let set = unsafe {
        d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )
        .unwrap()[0]
    };
    let (data, data_mem, data_at) = hal::host_buffer(4096, hal::BufUsage::STORAGE).unwrap();
    unsafe {
        std::ptr::write_bytes(
            ::platform::guestspace::host(data_at as u64) as *mut u8,
            0,
            4096,
        );
    }
    let info = [vk::DescriptorBufferInfo::default().buffer(data).range(4096)];
    unsafe {
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)],
            &[],
        );
    }
    let module = |code: &[u32]| unsafe {
        d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            .unwrap()
    };
    let fs = module(&fragment(shape));
    let vs = [module(&vertex(true)), module(&vertex(false))];
    let formats = [vk::Format::R32_SFLOAT];
    let scissors = [vk::Rect2D {
        offset: Default::default(),
        extent: vk::Extent2D {
            width: W,
            height: W,
        },
    }];
    let viewport = [vk::Viewport {
        x: 0.,
        y: 0.,
        width: W as f32,
        height: W as f32,
        min_depth: 0.,
        max_depth: 1.,
    }];
    let blend = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::R)];
    let pipes: Vec<_> = [(vs[0], W), (vs[1], W), (vs[1], 8), (vs[1], 4)]
        .into_iter()
        .map(|(vs, n)| {
            let viewport = [vk::Viewport {
                x: 0.,
                y: 0.,
                width: n as f32,
                height: n as f32,
                min_depth: 0.,
                max_depth: 1.,
            }];
            let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fs)
                    .name(c"main")
                    .push_next(&mut req),
            ];
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            unsafe {
                d.create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::GraphicsPipelineCreateInfo::default()
                        .layout(layout)
                        .stages(&stages)
                        .push_next(&mut rendering)
                        .vertex_input_state(&vk::PipelineVertexInputStateCreateInfo::default())
                        .input_assembly_state(
                            &vk::PipelineInputAssemblyStateCreateInfo::default()
                                .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                        )
                        .viewport_state(
                            &vk::PipelineViewportStateCreateInfo::default()
                                .viewports(&viewport)
                                .scissors(&scissors),
                        )
                        .rasterization_state(
                            &vk::PipelineRasterizationStateCreateInfo::default().line_width(1.),
                        )
                        .multisample_state(
                            &vk::PipelineMultisampleStateCreateInfo::default()
                                .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                        )
                        .color_blend_state(
                            &vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend),
                        )],
                    None,
                )
                .unwrap()[0]
            }
        })
        .collect();
    let (out, out_mem, at) =
        hal::host_buffer((W * W * 4) as u64, hal::BufUsage::TRANSFER_DST).unwrap();
    let values = unsafe {
        std::slice::from_raw_parts_mut(
            ::platform::guestspace::host(at as u64) as *mut f32,
            (W * W) as usize,
        )
    };
    let results = with(|im| {
        let key = ImageKey {
            base: 0x7600_0000,
            format: hal::Format::R32_SFLOAT,
            width: W,
            height: W,
            layers: 1,
            levels: 1,
            ty3d: false,
            cube: false,
            samples: 1,
        };
        let (image, memory, _) = im.create_in(key, false).unwrap();
        im.to_general(image, key.format);
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
            .unwrap()
        };
        let mut results = Vec::new();
        for &pipe in &pipes {
            values.fill(f32::NAN);
            im.one_shot(|cmd| unsafe {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                let colors = [vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: [0.; 4] },
                    })];
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(scissors[0])
                        .layer_count(1)
                        .color_attachments(&colors),
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                d.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::GENERAL,
                    out,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: W,
                            height: W,
                            depth: 1,
                        })],
                );
                let host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[host],
                    &[],
                    &[],
                );
            });
            assert!(!super::super::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire));
            results.push(values.to_vec());
        }
        unsafe {
            d.destroy_image_view(view, None);
        }
        <hal::B as hal::Backend>::destroy_image(image, memory);
        results
    });
    unsafe {
        for p in pipes {
            d.destroy_pipeline(p, None);
        }
        for v in vs {
            d.destroy_shader_module(v, None);
        }
        d.destroy_shader_module(fs, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
    }
    hal::free_buffer(out, out_mem);
    hal::free_buffer(data, data_mem);
    assert!(
        results[0].iter().all(|&x| x == 7.),
        "full-patch control: {:?}",
        results[0]
    );
    let mut wrong = 0;
    for (result, n) in results[1..].iter().zip([W, 8, 4]) {
        let mut checked = 0;
        let mut dark = 0;
        for y in 0..n {
            for x in 0..n {
                if x + y + 2 < n {
                    checked += 1;
                    dark += (result[(y * W + x) as usize] != 7.) as u32;
                }
            }
        }
        eprintln!(
            "same shader: full256 pixels exactly7, partial{n} interior {checked} checked, {dark} wrong"
        );
        assert!(checked > 0);
        wrong += dark;
    }
    assert_eq!(
        wrong, 0,
        "{shape:?}: a partial wave must keep its reduction result7"
    );
}
