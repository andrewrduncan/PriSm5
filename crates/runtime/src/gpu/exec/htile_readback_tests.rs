use super::*;

#[test]
#[ignore = "requires a Vulkan GPU and guest sections; run alone under the GPU lock"]
fn htile_expansion_preserves_the_fill_end_and_an_unrecorded_retry() {
    use crate::gpu::images::{self, Surface};
    use crate::mem::{MEM, PAGE, VmaKind};
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    crate::gpu::vk::init().unwrap();
    let meta = 0x20_7b00_0000;
    let len = 0x10000u64.next_multiple_of(PAGE);
    let phys = MEM.lock().dmem_allocate(0, crate::mem::DMEM_SIZE, len, PAGE, 3).unwrap();
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
    MEM.lock().map(meta, len, VmaKind::Direct, prot, phys, 0, "HTILE bounded expansion oracle").unwrap();
    let ptr = ::platform::guestspace::host(meta) as *mut u32;
    for i in 0..len as usize / 4 {
        unsafe { ptr.add(i).write(if i < 16 { 0 } else { 0x1234_5678 }) };
    }
    let surface = Surface {
        base: 0x77d0_0000, format: hal::Format::D32_SFLOAT, width: 32, height: 8,
        layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0, stencil_base: 0,
        planes: [None, None], meta, meta_extent: None, cmask: false, clear: [0, 1 << 31], samples: 1,
    };
    let target = images::target(&surface).unwrap();
    // Finish import/mapping notifications before the title's fill is noted.
    assert!(span(meta, len).is_some(), "the fill has an imported, revalidated backing range");
    images::with(|im| {
        im.note_meta_fill(meta, 64, 0);
        assert!(im.htile_applied(target.key, meta, None), "the known fill must queue an expansion");
    });
    assert!(images::htile_waits_for(&target.key));
    let mut exec = Exec::new("htile-expansion-oracle").unwrap();
    // A recorder that has wrapped onto its own pending held batch cannot begin another one.
    exec.past = true;
    exec.past_grow = false;
    exec.slots[exec.cur].seq = PENDING;
    exec.expand_htile(target.key);
    let recorded = exec.recording;
    let retry = images::htile_waits_for(&target.key);
    // Restore the synthetic occupied slot before either assertion can unwind the executor.
    exec.past = false;
    exec.slots[exec.cur].seq = 0;
    exec.stopped = false;
    assert!(!recorded, "the occupied held slot must prevent recording");
    assert!(retry, "a mark that could not start recording must survive for the next draw");
    exec.expand_htile(target.key);
    exec.submit_for("HTILE bounded expansion oracle");
    exec.wait_own();
    let actual = unsafe { std::slice::from_raw_parts(ptr, len as usize / 4) };
    assert!(actual[..16].iter().all(|&w| w == images::HTILE_EXPANDED));
    assert!(actual[16..].iter().all(|&w| w == 0x1234_5678), "expansion must stop at the title's 64-byte fill");
    assert!(!images::htile_waits_for(&target.key), "a recorded mark is retired once");
}

#[test]
#[ignore = "requires a Vulkan GPU and guest sections; run alone under the GPU lock"]
fn other_htile_data_preserves_depth_and_its_pending_reload() {
    use crate::gpu::images::{self, FastClear, Surface};
    use crate::mem::{MEM, PAGE, VmaKind};

    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    crate::gpu::vk::init().unwrap();
    let len = PAGE;
    for (case, word) in [0x7e00u32, 0x1c50, 0x5d00].into_iter().enumerate() {
        let meta = 0x20_7a00_0000 + case as u64 * 0x10_0000;
        let phys = MEM.lock().dmem_allocate(0, crate::mem::DMEM_SIZE, len, PAGE, 3).unwrap();
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        MEM.lock().map(meta, len, VmaKind::Direct, prot, phys, 0, "HTILE readback oracle").unwrap();
        let ptr = ::platform::guestspace::host(meta) as *mut u32;
        for i in 0..len as usize / 4 {
            unsafe { ptr.add(i).write(word) };
        }
        let surface = Surface {
            base: 0x77c0_0000 + case as u64 * 0x10_0000, format: hal::Format::D32_SFLOAT,
            width: 8, height: 8, layers: 1, levels: 1, ty3d: false, mip: 0, slice: 0,
            stencil_base: 0, planes: [None, None], meta, meta_extent: None,
            cmask: false, clear: [0.75f32.to_bits(), 1 << 31], samples: 1,
        };
        let target = images::target(&surface).unwrap();
        images::with(|im| im.one_shot(|raw| {
            let cmd = hal::Cmd::raw(raw);
            cmd.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE)], &[]);
            cmd.clear_depth_stencil_image(target.image, hal::Layout::General, 0.25, 0, &[hal::Subresources { aspects: hal::Aspects::DEPTH, base_level: 0, levels: 1, base_layer: 0, layers: 1 }]);
            cmd.barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE)], &[]);
        }));
        let mut exec = Exec::new("htile-readback-oracle").unwrap();
        // A buffer write in this held stretch still needs its reload. Refusing a clear must
        // preserve that note as well as the texels, before the stretch is committed.
        exec.held = true;
        exec.held_over.insert(target.key);
        exec.record_fast_clears(vec![FastClear {
            key: target.key, image: target.image, meta, clear: surface.clear,
            known: None, kept: None, layers: 0,
        }], false);
        let reload = exec.held_over.contains(&target.key);
        exec.held = false;
        exec.submit_for("HTILE readback oracle");
        exec.wait_own();
        let (_, bytes) = images::with(|im| im.diagnostic_read(target.key, 0, 0, true, false)).unwrap();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        println!("HTILE {word:#x}: reload={reload}, first depth={:#x}", words[0]);
        assert_eq!(words, vec![0.25f32.to_bits(); 64], "other metadata must not clear depth");
        assert!(reload, "a refused clear must not cancel a pending reload");
    }
}
