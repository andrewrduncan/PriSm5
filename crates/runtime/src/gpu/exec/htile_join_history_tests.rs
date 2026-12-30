use super::*;
#[test]
#[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
fn copied_depth_keeps_its_htile_expansion_before_a_later_gate() {
    use crate::gpu::images::{self, Surface};
    use crate::mem::{MEM, PAGE, VmaKind};
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    crate::gpu::vk::init().unwrap();
    let mut results = Vec::new();
    for (case, join, fresh_clear) in [(0u64, false, false), (1, true, false), (2, true, true)] {
        let (w, h) = (32 + case as u32, 8u32);
        // These small surfaces use one 32 KiB HTILE block.
        let len = 0x8000u64.next_multiple_of(PAGE);
        // An actual uncounted/import address, above the Linux mirror ending at 96 GiB.
        let meta = 0x20_7800_0000 + case * 0x10_0000;
        assert!(!crate::gpu::fe2::in_span(meta, len), "the uncounted/import path");
        let phys = MEM.lock().dmem_allocate(0, crate::mem::DMEM_SIZE, len, PAGE, 3).unwrap();
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        MEM.lock().map(meta, len, VmaKind::Direct, prot, phys, 0, "HTILE copy history card").unwrap();
        unsafe { std::ptr::write_bytes(::platform::guestspace::host(meta as u64) as *mut u8, 0, len as usize) };
        assert!(matches!(import_missed(meta).0, Missed::Imported | Missed::Window));
        let surface = |format, stencil_base| Surface {
            base: 0x77B0_0000 + case * 0x10_0000, format, width: w, height: h, layers: 1, levels: 1,
            ty3d: false, mip: 0, slice: 0, stencil_base, planes: [None, None], meta, meta_extent: None,
            cmask: false, clear: [0, 1 << 31], samples: 1,
        };
        let plain = surface(hal::Format::D32_SFLOAT, 0);
        let old = images::target(&plain).unwrap();
        assert_eq!(old.key.format, hal::Format::D32_SFLOAT);
        images::with(|im| {
            im.note_meta_fill(meta, len, 0);
            im.htile_applied(old.key, meta, None);
        });
        // A transfer restores real depth contents after a clear. The next draw still owes
        // the hardware's HTILE expansion; a format copy must preserve that obligation.
        let n = (w * h) as usize;
        let want: Vec<u32> = (0..n).map(|i| ((i as f32 + 1.) / (n as f32 + 1.)).to_bits()).collect();
        let (upload, upload_mem, upload_ptr) = hal::host_buffer(n as u64 * 4, hal::BufUsage::TRANSFER_SRC).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(want.as_ptr(), upload_ptr as *mut u32, n) };
        let whole = hal::BufferImageCopy {
            buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0,
            image_subresource: hal::ImageLayers { aspect_mask: hal::Aspects::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_offset: Default::default(), image_extent: hal::Extent3D { width: w, height: h, depth: 1 },
        };
        images::with(|im| im.one_shot(|raw| {
            let c = hal::Cmd::raw(raw);
            c.barrier(hal::Stages::HOST, hal::Stages::TRANSFER, &[hal::MemoryBarrier::new(hal::Access::HOST_WRITE, hal::Access::TRANSFER_READ)], &[]);
            c.copy_buffer_to_image(upload, old.image, hal::Layout::General, &[whole]);
            c.barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE)], &[]);
        }));
        old.used.stamp_drawn(0);
        let target = if join {
            let both = surface(hal::Format::D32_SFLOAT_S8_UINT, plain.base + 0x80000);
            let key = images::with(|im| im.join_depth(old.key, &both)).unwrap();
            let t = images::target(&both).unwrap();
            assert_eq!(key, t.key);
            assert_ne!(old.image, t.image, "this case really copied the image");
            t
        } else { old };
        let (read, read_mem, read_ptr) = hal::host_buffer(n as u64 * 4, hal::BufUsage::TRANSFER_DST).unwrap();
        images::with(|im| im.one_shot(|raw| {
            let c = hal::Cmd::raw(raw);
            c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ)], &[]);
            c.copy_image_to_buffer(target.image, hal::Layout::General, read, &[whole]);
            c.barrier(hal::Stages::ALL, hal::Stages::HOST, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::HOST_READ)], &[]);
        }));
        assert_eq!(unsafe { std::slice::from_raw_parts(read_ptr as *const u32, n) }, want.as_slice(), "copied depth before the gate");
        let mut exec = Exec::new("htile-copy-history").unwrap();
        exec.begin();
        exec.expand_htile(target.key);
        if fresh_clear {
            assert!(exec.fill_in_place(meta, len, 0).unwrap(), "a real new clear after expansion");
        }
        exec.submit_for("HTILE copied depth history card");
        exec.wait_own();
        let words = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(meta as u64) as *const u32, 16) }.to_vec();
        // The production clear_gate's uncounted/import arm uses counter=1, before=0.
        let (gate, gate_mem, gate_ptr) = hal::host_buffer(256, hal::BufUsage::STORAGE | hal::BufUsage::PREDICATE).unwrap();
        let data = unsafe { std::slice::from_raw_parts_mut(gate_ptr as *mut u32, 64) };
        data.fill(0);
        data[rdna::kernels::CLEAR_COUNTER_AT as usize] = 1;
        data[rdna::kernels::CLEAR_WORDS_AT as usize..rdna::kernels::CLEAR_WORDS_AT as usize + 16].copy_from_slice(&words);
        data[rdna::kernels::CLEAR_MASK_AT as usize] = 0xF;
        for j in 1..8 { data[rdna::kernels::CLEAR_VALUE_AT as usize + j] = 1; }
        let pipe = images::clear_gate_pipe().unwrap();
        images::with(|im| im.one_shot(|raw| {
            let c = hal::Cmd::raw(raw);
            c.barrier(hal::Stages::HOST, hal::Stages::ALL, &[hal::MemoryBarrier::new(hal::Access::HOST_WRITE, hal::Access::MEMORY_READ)], &[]);
            c.bind_pipeline(hal::BindPoint::Compute, pipe.pipeline);
            c.push_bindings(hal::BindPoint::Compute, pipe.layout, &[(0, hal::DescKind::StorageBuffer, hal::buffer_range(gate, 0, 256))], &[]);
            let pc = [0u32; 5].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
            c.push_constants(pipe.layout, hal::ShaderStages::COMPUTE, 0, &pc);
            c.dispatch(1, 1, 1);
            c.barrier(hal::Stages::ALL, hal::Stages::ALL, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE)], &[]);
            c.begin_conditional(gate, 4 * rdna::kernels::CLEAR_OPEN_AT as u64);
            let area = hal::Rect { x: 0, y: 0, width: w, height: h };
            c.begin_rendering(&hal::RenderingDesc { colors: &[], depth: Some(hal::DepthAttachment { view: target.view, load: hal::LoadOp::Load, depth: true, stencil: images::has_stencil(target.key.format), clear_depth: 0., clear_stencil: 0 }), area, layers: 1 });
            c.clear_attachments(&[hal::ClearAttachment::Depth(0.)], &[area]);
            c.end_rendering();
            c.end_conditional();
            c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ)], &[]);
            c.copy_image_to_buffer(target.image, hal::Layout::General, read, &[whole]);
            c.barrier(hal::Stages::ALL, hal::Stages::HOST, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::HOST_READ)], &[]);
        }));
        let actual = unsafe { std::slice::from_raw_parts(read_ptr as *const u32, n) }.to_vec();
        let open = unsafe { (gate_ptr as *const u32).add(rdna::kernels::CLEAR_OPEN_AT as usize).read() };
        println!("HTILE_HISTORY_CASE case={case} copied={join} fresh_clear={fresh_clear} metadata={:08x} predicate={open} preserved={} zero={}", words[0], actual == want, actual.iter().all(|&w| w == 0));
        results.push((actual == want, actual.iter().all(|&w| w == 0), open));
        hal::free_buffer(upload, upload_mem); hal::free_buffer(read, read_mem); hal::free_buffer(gate, gate_mem);
        MEM.lock().unmap_range(meta, meta + len);
    }
    assert!(results[0].0 && results[0].2 == 0, "unchanged-format control must preserve depth");
    assert!(results[2].1 && results[2].2 == 1, "a legitimate new clear must still work");
    assert!(results[1].0 && results[1].2 == 0, "format copy lost the HTILE expansion obligation: stale clear code replayed over real copied depth");
    println!("HTILE_JOIN_HISTORY_CARD_PASS: copied contents survive stale-code recheck; real new clears remain effective");
}
