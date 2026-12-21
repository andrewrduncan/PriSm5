//! A single typed mip dispatch, with image handback on the per-lane receipt worker.
use super::{RAW_RECORDERS, native, raw_writes};
use crate::gpu::{desc::Tsharp, exec, images, ranges::Ranges, vk};
use backend_amd::engine::{ComputeImageSources, HostComputeImage, NativeBackend, NativeHost, QueuedHostComputeError};
use backend_amd::pm4::Dispatch;
use gpu_backend::{GuestRange, QueueId, RawWriteReservation, Ticket, WaitResult, WorkList};
use guest_gpu::ir::{Dispatch as GuestDispatch, Op};
use guest_gpu::registers::Bank;
use parking_lot::Mutex;
use rdna::reenc::{ComputeHostImageTableProof, ComputeLaunch, ComputePlan, NativeGfx};
use std::os::fd::AsFd;
use std::sync::atomic::Ordering::Acquire;

pub(super) enum SubmitError {
    Refused(String),
    Terminal(String),
}

impl From<String> for SubmitError {
    fn from(reason: String) -> Self { Self::Refused(reason) }
}

impl From<&str> for SubmitError {
    fn from(reason: &str) -> Self { Self::Refused(reason.to_owned()) }
}

fn terminal(reason: String) -> SubmitError {
    exec::lose_device();
    SubmitError::Terminal(reason)
}

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::mem::env_is("DS_NATIVE_R32_MIPS", "1"))
}

pub(super) fn direct_dispatch(list: &WorkList) -> Result<(ComputeLaunch, Dispatch), SubmitError> {
    use backend_amd::engine::sh;
    let [work] = list.work() else { return Err("R32 mip route needs one isolated dispatch".into()); };
    let Op::Dispatch(GuestDispatch::Direct { groups, initiator }) = work.node.op else {
        return Err("R32 mip route needs a direct dispatch".into());
    };
    if work.node.predicated() || !list.items().is_empty() || groups.contains(&0) || initiator & 0x8000 != 0 {
        return Err("R32 mip launch has effects or unsupported dimensions".into());
    }
    let deferred = |reg| list.deferred(work.state).iter().any(|d| d.register as usize == reg);
    let fixed = [sh::PGM_LO, sh::PGM_LO + 1, sh::PGM_RSRC1, sh::PGM_RSRC2,
        sh::NUM_THREAD_X, sh::NUM_THREAD_X + 1, sh::NUM_THREAD_X + 2];
    if fixed.into_iter().any(deferred) { return Err("R32 launch has deferred registers".into()); }
    let r = |reg| list.register(work.state, Bank::Shader, reg);
    let code_base = u64::from(r(sh::PGM_LO)) << 8 | u64::from(r(sh::PGM_LO + 1) & 0xff) << 40;
    let (rsrc1, rsrc2) = (r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
    if rsrc2 & 1 != 0 { return Err("R32 mip dispatch requires scratch".into()); }
    let user = sh::USER_DATA_0..sh::USER_DATA_0 + (rsrc2 >> 1 & 31) as usize;
    if user.clone().any(deferred) { return Err("R32 launch has deferred user data".into()); }
    let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave: 64, host: NativeGfx::Gfx11 };
    let dispatch = Dispatch { code_va: code_base, rsrc1, rsrc2, rsrc3: 0,
        threads: [r(sh::NUM_THREAD_X), r(sh::NUM_THREAD_X + 1), r(sh::NUM_THREAD_X + 2)],
        groups, tmpring: 0, user: user.map(r).collect(), initiator };
    Ok((launch, dispatch))
}

/// The caller has an isolated direct node and an already-published Vulkan
/// prefix. `current` performs only preflight checks without submitting or waiting.
pub(super) fn submit(
    backend: &NativeBackend, q: QueueId, launch: ComputeLaunch, dispatch: Dispatch, point: u64,
    after: &[(u32, u64)], current: &dyn Fn(u64, u64) -> Result<(), String>,
) -> Result<(Ticket, Ticket), SubmitError> {
    if q.0 >= 0x7fff_ffff { return Err("R32 dispatch has no guest receipt queue".into()); }
    let _recorders = RAW_RECORDERS.try_write().ok_or("Vulkan recorders busy")?;
    if exec::DEVICE_LOST.load(Acquire) { return Err(terminal("device lost before R32 image dispatch".into())); }
    if !exec::queued_image_handoff_ready(point) { return Err("R32 Vulkan prefix not published".into()); }
    let c = vk::try_ctx().filter(|c| c.gfx11_image_export).ok_or("R32 image export unavailable")?;

    let repage = crate::mem::repage_seq();
    let host = native::Host;
    let size = crate::hle::libs::agc::shader_code_size(launch.code_base).map(|s| s as u64 & !3)
        .filter(|&size| (4..=0x10_0000).contains(&size)).ok_or("R32 shader extent not registered")?;
    current(launch.code_base, size)?;
    let words = host.program(launch.code_base).filter(|words| words.len() as u64 * 4 == size)
        .ok_or("R32 shader bytes unavailable")?;
    let plan = ComputePlan::new(&words, launch).map_err(|reason| reason.to_string())?;
    let sources = ComputeImageSources::inspect(&host, &plan, &dispatch, &mut |base, size| current(base, size))?;
    let [a, b] = sources.images() else { return Err("R32 requires two image views".into()); };
    let (read, write) = if a.written { (b, a) } else { (a, b) };
    if !read.read || read.written || write.read || !write.written { return Err("R32 needs distinct read and write views".into()); }
    let mut resources = vec![false; a.index.max(b.index) + 1];
    let mut writable = resources.clone();
    resources[read.index] = true;
    resources[write.index] = true;
    writable[write.index] = true;

    let aliases = crate::mem::try_shared_mapping_read().ok_or("guest mappings busy")?
        .physical_aliases(sources.raw_reads()).ok_or("R32 raw read backing unproved")?;
    for &(base, size) in &aliases { current(base, size)?; }
    let program = backend.prepare_host_compute_program(&words, launch, sources.descriptors(),
        ComputeHostImageTableProof { resources: &resources, writable_resources: &writable })?;

    let mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
    if mapping.physical_aliases(sources.raw_reads()).as_deref() != Some(aliases.as_slice())
        || aliases.iter().any(|&(base, size)| crate::mem::repaged_since(base, base.saturating_add(size), repage))
        || !words.iter().enumerate().all(|(i, &word)| native::read_mapped_word(&mapping, launch.code_base + 4 * i as u64) == Some(word))
        || !sources.descriptor_sources_match(|address| native::read_mapped_word(&mapping, address)) {
        return Err("R32 program, descriptors or raw backing changed before reservation".into());
    }
    let binding = images::prepare_r32_compute_mip_binding(&Tsharp::decode(&read.descriptor), &Tsharp::decode(&write.descriptor), &mapping)?;
    let image_aliases = mapping.physical_aliases(&[(binding.key.base, binding.guest_span)]).ok_or("R32 image backing unproved")?;
    let reserved = binding.reserve(&mapping, sources.raw_reads())?;
    let binding = &reserved.binding;
    let view_index = |written: bool| usize::from(written);
    let host_image = |image: &backend_amd::engine::ComputeImageUse| HostComputeImage {
        slot: image.index, fd: binding.backing.fd.as_fd(), size: binding.backing.size, alignment: binding.backing.alignment,
        descriptor: &binding.descriptors[view_index(image.written)], allocation_descriptor: &binding.allocation_descriptor,
    };
    let prepared = backend.prepare_host_compute_dispatch(q, &program, dispatch, &[host_image(a), host_image(b)],
        [binding.layouts[view_index(a.written)], binding.layouts[view_index(b.written)]])?;
    let timeline = vk::image_export::NativeCompletionTimeline::import(c, prepared.timeline_fd()?)?;
    let mut piece = reserved.into_piece(point)?;

    // The same receipt keeps the image and GPU raw sources stable. Include raw
    // source aliases in the hazard until the recorder distinguishes its reads
    // from writes. Disjoint work is free to record and submit.
    let mut hazards = Ranges::new();
    for (base, size) in image_aliases.into_iter().chain(aliases) { hazards.insert(base, size); }
    let mapping_ranges: Vec<_> = hazards.iter().map(|(start, size)| GuestRange { start, size }).collect();
    let receipt = raw_writes::reserve_image_handback(q, hazards);
    if !receipt.register_mapping(&mapping_ranges) {
        Box::new(receipt).cancel();
        return Err("R32 image mapping receipt registration failed".into());
    }
    let native = match prepared.submit(sources.raw_reads(), after, &mut || piece.release()) {
        Ok(native) => native,
        Err(QueuedHostComputeError::Refused(reason)) if !exec::DEVICE_LOST.load(Acquire) => {
            Box::new(receipt).cancel();
            return Err(SubmitError::Refused(reason));
        }
        Err(QueuedHostComputeError::Refused(reason) | QueuedHostComputeError::Terminal(reason)) => return Err(terminal(reason)),
    };
    let physical = native.ticket();
    let logical = receipt.receipt();
    let handback = piece.queue_handback_with_point(logical, &timeline, physical.seq, true).map_err(terminal)?;
    let completion = Mutex::new(Some((handback, native)));
    receipt.bind(physical, move |_| {
        let mut completion = completion.lock();
        let Some((handback, _)) = completion.as_ref() else { return WaitResult::Failed; };
        match handback.ready() {
            Ok(false) => WaitResult::Timeout,
            Ok(true) => {
                let (handback, native) = completion.take().unwrap();
                match native.finish().and_then(|()| handback.finish()) {
                    Ok(()) => WaitResult::Complete,
                    Err(reason) => {
                        crate::error!("R32 native image completion: {reason}");
                        WaitResult::Failed
                    }
                }
            }
            Err(reason) => {
                crate::error!("R32 native image acquire: {reason}");
                WaitResult::Failed
            }
        }
    });
    Ok((physical, logical))
}
