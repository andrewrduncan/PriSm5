use super::*;
use crate::gpu::native_gfx::PieceClock;
use backend_amd::pm4::gfx12_state::{
    ColorLayout, ColorTarget, PreallocatedPieceContext, PreallocatedPieceDraw,
    D32S8Target, encode_preallocated_d32s8_piece, encode_preallocated_piece, prepare_preallocated_draw,
};
use std::os::fd::AsRawFd;

/// The first title class uses the calibrated direct-buffer ABI. All other
/// input and effect families are refused by the same program proof.
pub(crate) fn access(d: &DrawIn) -> Result<Vec<(u64, u64)>, String> {
    Ok(access_with_protection(d)?.into_iter().map(|(range, _)| range).collect())
}

fn access_with_protection(d: &DrawIn) -> Result<Vec<((u64, u64), u32)>, String> {
    let class = if d.depth_target.is_some() {
        crate::gpu::native_gfx::title_depth_writer_enabled() && d.targets.is_empty()
            && gfx12_verify::direct_program_class(d)
    } else {
        gfx12_verify::program_class(d)
    };
    if !class || d.dcc_meta != 0
        || d.depth_clear.is_some()
        || [&d.es, &d.ps].iter().any(|s| {
            s.host_images
                || !s.globals.is_empty()
                || s.samplers.iter().any(Option::is_some)
                || s.images.iter().any(Option::is_some)
                || s.writable.iter().any(|&w| w)
        })
        || crate::gpu::homes::any()
        || crate::gpu::resident::mirror_mode()
    {
        return Err("GFX12 piece requires a direct read-only buffer draw and plain colour".into());
    }
    gfx12_verify::direct_buffer_class(&d.es, 2, d.count)?;
    gfx12_verify::direct_buffer_class(&d.ps, 1, 1)?;
    let mut reads = Vec::new();
    for stage in [&d.es, &d.ps] {
        let len = (stage.words.len() as u64)
            .checked_mul(4)
            .ok_or("GFX12 piece shader range")?;
        if len == 0
            || stage.launch.code_base & 3 != 0
            || stage.launch.code_base.checked_add(len).is_none()
        {
            return Err("GFX12 piece shader range".into());
        }
        reads.push(((stage.launch.code_base, len), crate::mem::PROT_CPU_READ));
        for raw in &stage.buffers {
            reads.push((crate::gpu::native_cs::vsharp_range(
                raw.as_ref().ok_or("GFX12 piece V# missing")?,
            )?, crate::mem::PROT_CPU_READ | crate::mem::PROT_GPU_READ));
        }
    }
    Ok(reads)
}

pub(super) fn encode(
    m: &Mirror,
    mut g: parking_lot::MutexGuard<'static, Option<Shadow>>,
    draws: &[(&DrawIn, &images::NativeDrawImagePlan)],
    reads: &[(u64, u64)],
    mapping: &crate::mem::MappingRead,
) -> Result<PieceIb, String> {
    let prepare = PieceClock::now();
    let [(d, images)] = draws else {
        return Err("GFX12 title piece requires one draw".into());
    };
    let checked = access_with_protection(d)?;
    if !checked.iter().map(|(range, _)| *range).eq(reads.iter().copied()) {
        return Err("GFX12 piece Access changed".into());
    }
    let colour = if d.depth_target.is_some() {
        if !images.colors.is_empty() { return Err("GFX12 depth-only piece has a colour lease".into()); }
        None
    } else {
        let images = DrawImages::of_plan(images).ok_or("GFX12 colour piece target lease")?;
        let target = single_target(d)?;
        let expected_bytes = u64::from(target.w) * u64::from(target.h) * 8;
        if images.extent != [target.w, target.h, 1] || images.mips != 1 || images.layers != 1
            || target.format != crate::gpu::hal::Format::R16G16B16A16_SFLOAT
            || images.vk_format != ash::vk::Format::R16G16B16A16_SFLOAT
            || images.backing.offset != 0 || images.backing.modifier() != Some(0)
            || images.backing.row_pitch != u64::from(target.w) * 8 || images.backing.size != expected_bytes
        {
            return Err("GFX12 piece requires the proved linear RGBA16F backing".into());
        }
        Some((target, images.backing))
    };
    let depth = match (d.depth_target.is_some(), images.depth.as_ref()) {
        (true, Some(depth)) if depth.vk_format == ash::vk::Format::D32_SFLOAT_S8_UINT
            && depth.extent == [2560, 1440] => Some(depth),
        (false, None) => None,
        _ => return Err("GFX12 piece depth lease does not match the draw".into()),
    };
    let writes = colour.iter().map(|(t, _)| (t.base, t.span))
        .chain(depth.iter().flat_map(|depth| depth.guest.guest_ranges())).collect::<Vec<_>>();
    let mut physical = Vec::with_capacity(reads.len() + writes.len());
    let inputs = checked.into_iter().map(|(range, prot)| (range, prot, false));
    let outputs = writes.iter().copied().map(|range| (range, crate::mem::PROT_GPU_WRITE, true));
    for ((base, size), required, write) in inputs.chain(outputs) {
        let end = base.checked_add(size).ok_or("GFX12 piece Access overflow")?;
        if (!write && writes.iter().any(|&(start, len)| {
            start < end && start.checked_add(len).is_none_or(|stop| base < stop)
        })) || crate::gpu::exec::title_piece_input_pending(base, size) {
            return Err("GFX12 piece input overlaps target or has pending writes".into());
        }
        let vma = mapping
            .find(base)
            .filter(|vma| end <= vma.end() && vma.prot & required == required)
            .ok_or("GFX12 piece span is not mapped with required protection")?;
        let runs = mapping
            .phys_run(base, size)
            .ok_or("GFX12 piece input has no physical backing")?;
        let [(section, start, span)] = runs.as_slice() else {
            return Err("GFX12 piece input is fragmented".into());
        };
        physical.push((
            vma.start,
            *section,
            *start,
            start
                .checked_add(*span)
                .ok_or("GFX12 piece physical span overflow")?,
        ));
    }
    for vma in mapping.all() {
        if gfx12_verify::physical_read_alias(
            &physical,
            vma.start,
            mapping.phys_run(vma.start, vma.size),
        )? {
            return Err("GFX12 piece input has another physical VA alias".into());
        }
    }
    for stage in [&d.es, &d.ps] {
        // SAFETY: the above physical and protection proof covers both shader spans,
        // and the mapping exclusion stays held through submission.
        let current = unsafe {
            std::slice::from_raw_parts(stage.launch.code_base as *const u32, stage.words.len())
        };
        if current != stage.words.as_slice() {
            return Err("GFX12 piece shader bytes changed".into());
        }
    }
    let sh = g.as_mut().unwrap();
    if sh.q.lost().is_some() {
        return Err("STOP GFX12 piece queue lost".into());
    }
    if sh.q.completed() < sh.q.submitted() {
        return Err("GFX12 piece code slots still in use".into());
    }
    PIECE_KEEP
        .lock()
        .retain(|(seq, ..)| *seq > sh.q.completed());
    let (es, _) = stage_host_uncached(m, &d.es, &d.regs)?;
    let (ps, _) = stage_host_uncached(m, &d.ps, &d.regs)?;
    let (es_program, ps_program) = place(sh, d, &es, &ps)?;
    let backing = if let Some((_, backing)) = colour.as_ref() {
        import_cached(m, backing.id, backing.fd.as_raw_fd())?
    } else {
        let depth = depth.ok_or("GFX12 depth piece backing absent")?;
        import_cached(m, depth.backing.id, depth.backing.fd.as_raw_fd())?
    };
    let bo_list = m.vm.prepare_access_bo_list(reads, &[backing.kms], false)?;
    let preparation = prepare.elapsed_us();
    let pm4 = PieceClock::now();
    let label = sh.done.checked_add(1).ok_or("STOP GFX12 piece label exhausted")?;
    let context = PreallocatedPieceContext {
        code_va: sh.code.va,
        table_va: sh.code.va + 0x20000,
        ring_va: sh.ring.va,
        label_va: sh.label.va,
        first_label: label,
    };
    let es_bytes = es.code.len() as u32 * 4;
    let ps_bytes = ps.code.len() as u32 * 4;
    let (ib, _) = if let Some((target, layout)) = colour {
        if backing.size < layout.size { return Err("GFX12 piece import is shorter than the colour plane".into()); }
        let target = ColorTarget { va: backing.va, width: target.w, height: target.h, layout: ColorLayout::Linear };
        let template = prepare_preallocated_draw(&d.regs, target, d.count)?;
        encode_preallocated_piece(context, &[PreallocatedPieceDraw {
            template: &template, target, es: &es_program, ps: &ps_program, es_bytes, ps_bytes,
        }])?
    } else {
        let depth = depth.ok_or("GFX12 depth lease absent")?;
        let offset = graphics::gfx1201_d32s8_writer_stencil_offset(&depth.depth_descriptor,
            depth.stencil_descriptor.as_deref().ok_or("GFX12 stencil descriptor absent")?,
            depth.backing.size, depth.backing.alignment, depth.extent[0], depth.extent[1])
            .ok_or("GFX12 D32S8 import does not match the writer layout")?;
        if depth.stencil_offset != Some(offset) {
            return Err("GFX12 stencil offset changed".into());
        }
        let target = D32S8Target { va: backing.va, size: backing.size, stencil_offset: offset };
        encode_preallocated_d32s8_piece(context, &d.regs, d.count, &target, &es_program, &ps_program, es_bytes, ps_bytes)?
    };
    let emit = pm4.elapsed_us();
    crate::info!(
        "native gfx12 title piece encode: prepare wall {:.2} us CPU {:.2} us, PM4 wall {:.2} us CPU {:.2} us",
        preparation.0,
        preparation.1,
        emit.0,
        emit.1
    );
    sh.done = label;
    Ok(PieceIb {
        g,
        ib,
        keep: vec![backing],
        used: Vec::new(),
        verification: None,
        access: Some(bo_list),
    })
}

pub(crate) fn sample_due(at: u64) -> bool {
    let interval = super::super::verify_sampling::interval();
    at == 1 || interval != 0 && at % interval == 0
}
