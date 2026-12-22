//! `prism5 --dispatch-bench`: whether the GPU overlaps consecutive small
//! dispatches. The title's particle chain records ~1,000 dispatches a frame
//! at a vista, one or a few workgroups of a long program each, at ~35 us of
//! GPU time each (FINDINGS.md 2026-10-24). Here one workgroup per dispatch
//! of a latency-bound test kernel (`rdna::kernels::latency_test`) is
//! recorded N times back to back: one pipeline or N distinct ones, with or
//! without a full barrier between dispatches, with the descriptor set bound
//! once or pushed per dispatch; each case timed by timestamps (median of a
//! few submissions), one dispatch alone for reference.

use super::vk::ctx;
use ash::vk;

pub fn run() -> i32 {
    if let Err(e) = super::vk::init() {
        crate::error!("dispatch bench: Vulkan: {e}");
        return 2;
    }
    if let Some(secs) = std::env::var("DS_SUBMIT_BENCH").ok().and_then(|v| v.parse::<u64>().ok()) {
        return match submit_bench(secs) {
            Ok(()) => 0,
            Err(e) => {
                crate::error!("submit bench: {e}");
                2
            }
        };
    }
    let copies_only = std::env::var("DS_DB_COPIES").ok().as_deref() == Some("1");
    if std::env::var("DS_DB_GAPS").ok().as_deref() == Some("3") {
        return match barrier_gaps() {
            Ok(()) => 0,
            Err(e) => {
                crate::error!("barrier bench: {e}");
                2
            }
        };
    }
    #[cfg(target_os = "linux")]
    if matches!(std::env::var("DS_DB_GAPS").ok().as_deref(), Some("1" | "2")) {
        return match gaps() {
            Ok(()) => 0,
            Err(e) => {
                crate::error!("gap bench: {e}");
                2
            }
        };
    }
    match copies().and_then(|()| if copies_only { Ok(()) } else { bench() }) {
        Ok(()) => 0,
        Err(e) => {
            crate::error!("dispatch bench: {e}");
            2
        }
    }
}

const N: usize = 256;

/// `DS_DB_GAPS=1`: how long the card has nothing to do between submissions that were handed over
/// long before. K submissions of a set length wait behind one of ~15 ms, so every one of them is in
/// the kernel's hands before the first starts; then the time between one's end and the next one's
/// start on the card, by length and by how they were submitted. (The kernel gives a ring
/// `amdgpu.sched_hw_submission` jobs at a time, 2 by default: the next one goes to it only once an
/// interrupt has told that one ended, which a short job does not cover.)
#[cfg(target_os = "linux")]
fn gaps() -> Result<(), String> {
    const K: usize = 64;
    const BLOCK: u64 = 1 << 20;
    let c = ctx();
    let d = &c.device;
    let s2 = vk::PipelineStageFlags2::ALL_COMMANDS;
    unsafe {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let (a, _am) = c.device_buffer(BLOCK, usage)?;
        let (b, _bm) = c.device_buffer(BLOCK, usage)?;
        // The job in front: copies of a large block, ~0.1 s in all, in few commands.
        const FRONT: u64 = 64 << 20;
        let (fa, _fam) = c.device_buffer(FRONT, usage)?;
        let (fb, _fbm) = c.device_buffer(FRONT, usage)?;
        // Pages of a sparse buffer, bound between submissions (as the mirror's are).
        const ROUNDS: usize = 7;
        let sparse = {
            let bi = vk::BufferCreateInfo::default().size(256 << 20).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
            d.create_buffer(&bi, None).map_err(|e| format!("sparse buffer: {e}")).and_then(|buf| {
                let req = d.get_buffer_memory_requirements(buf);
                let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory type for the sparse buffer")?;
                let ai = vk::MemoryAllocateInfo::default().allocation_size(req.alignment * K as u64).memory_type_index(ty);
                let mem = d.allocate_memory(&ai, None).map_err(|e| format!("sparse pages: {e}"))?;
                Ok((buf, mem, req.alignment))
            })
        };
        if let Err(e) = &sparse {
            crate::warn!("gap bench: no sparse binds: {e}");
        }
        let mut page = 0u64;
        let local = c.memory_type(u32::MAX, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local memory type")?;
        let cpool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("command pool: {e}"))?;
        let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(K as u32 + 1)).map_err(|e| format!("cmds: {e}"))?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * (K as u32 + 1)), None).map_err(|e| format!("query pool: {e}"))?;
        let period = c.instance.get_physical_device_properties(c.pdev).limits.timestamp_period as f64;
        let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let sem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None).map_err(|e| format!("timeline semaphore: {e}"))?;
        let mut value = 0u64;
        // A second timeline the CPU signals (as `cpu_done`), one for the compute queue's jobs, and
        // the compute queue with an empty command buffer.
        let mut tci2 = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let hsem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci2), None).map_err(|e| format!("timeline semaphore: {e}"))?;
        let mut hvalue = 0u64;
        let mut tci3 = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let xsem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci3), None).map_err(|e| format!("timeline semaphore: {e}"))?;
        let mut xvalue = 0u64;
        // (The compute-queue jobs are submissions without command buffers, only their waits and
        // signals: one command buffer would be submitted again while pending, Codex C19.)
        let xq = c.compute.as_ref();
        let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // 8 MiB each job writes last (rows 23, 24): left dirty in L2 at its end, in video memory or
        // in host memory.
        const DIRTY: u64 = 8 << 20;
        let (dirty_dev, _ddm) = c.device_buffer(DIRTY, usage)?;
        let (dirty_host, _dhm, _dhp) = c.host_buffer(DIRTY, usage)?;
        for copies in [16usize, 64, 160, 400, 1000] {
          for tail in 0..3u8 {
            // (Rows 0-22 with tail 0; 23 and 24 with their own recording.)
            if tail > 0 && copies < 160 {
                continue;
            }
            // Command buffer 0 is the long one in front.
            for (k, &cb) in cmds.iter().enumerate() {
                d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("reset: {e}"))?;
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
                if k == 0 {
                    d.cmd_reset_query_pool(cb, qp, 0, 2 * (K as u32 + 1));
                }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 2 * k as u32);
                let (from, to, size, times) = if k == 0 { (fa, fb, FRONT, 700) } else { (a, b, BLOCK, copies) };
                for _ in 0..times {
                    d.cmd_copy_buffer(cb, from, to, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
                    d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[full], &[], &[]);
                }
                if k > 0 && tail > 0 {
                    d.cmd_fill_buffer(cb, if tail == 1 { dirty_dev } else { dirty_host }, 0, DIRTY, k as u32);
                }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 2 * k as u32 + 1);
                d.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
            }
            for (how, what) in ["a call each, signalling", "a call each, waiting for the one before", "one call of all", "one submission of all", "a call each, 2 MiB allocated before it", "a call each, 2 MiB freed before it", "a call each, a sparse page bound before it", "a call each, 2 MiB of host memory imported before it (dma-buf)", "a call each, handed over when one was unfinished", "a call each, handed over when two were unfinished", "a call each, handed over when four were unfinished", "a call each, waiting for a value signalled long ago", "every CPU busy: a call each, signalling", "every CPU busy: a call each, handed over when one was unfinished", "every CPU busy: a call each, handed over when two were unfinished", "half the CPUs busy: a call each, handed over when one was unfinished", "a call each, waiting for a value the CPU signals once the one before has ended", "a call each, waiting for a value the CPU signalled just before", "a call each, waiting for an empty compute-queue job submitted just before", "a call each, waiting for a compute-queue job that waits for the one before", "handed over when one was unfinished, 2 MiB allocated before it", "handed over when one was unfinished, a sparse page bound before it", "handed over when one was unfinished, 2 MiB of host memory imported before it (dma-buf)", "a call each, each ending with 8 MiB written to video memory", "a call each, each ending with 8 MiB written to host memory"].iter().enumerate() {
                // (Each recording its own rows.)
                if (how >= 23) != (tail > 0) || (tail > 0 && how != 22 + tail as usize) {
                    continue;
                }
                if matches!(how, 6 | 21) && sparse.is_err() {
                    continue;
                }
                // (`DS_DB_GAPS=2`: the plain ways and the waits on the CPU and the compute queue only.)
                if std::env::var("DS_DB_GAPS").ok().as_deref() == Some("2") && !(how <= 1 || how >= 16) {
                    continue;
                }
                if how >= 16 && copies < 160 {
                    continue;
                }
                if matches!(how, 18 | 19) && xq.is_none() {
                    crate::warn!("gap bench: no compute queue (DS_ASYNC_COMPUTE=2): '{what}' left out");
                    continue;
                }
                // (The machine is shared: the runs with busy CPUs at two lengths only, and short.)
                if how >= 12 && !matches!(copies, 400 | 1000) {
                    continue;
                }
                let rounds = if how >= 12 { 3 } else { ROUNDS };
                let idle = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
                let busy: Vec<_> = (0..match how { 12..=14 => cpus, 15 => cpus / 2, _ => 0 })
                    .map(|_| {
                        let idle = idle.clone();
                        std::thread::spawn(move || while !idle.load(std::sync::atomic::Ordering::Relaxed) { std::hint::spin_loop() })
                    })
                    .collect();
                // (Ends them however this length's runs end.)
                struct End(std::sync::Arc<std::sync::atomic::AtomicBool>);
                impl Drop for End {
                    fn drop(&mut self) {
                        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let _end = End(idle);
                let (mut len, mut gap, mut longest, mut late) = (Vec::new(), Vec::new(), 0f64, 0usize);
                let (mut handed, mut front) = (0f64, f64::MAX);
                for _ in 0..rounds {
                    // Memory made ahead (freed between the submissions) or made between them.
                    let mut mems: Vec<vk::DeviceMemory> = Vec::new();
                    let alloc = || {
                        let ai = vk::MemoryAllocateInfo::default().allocation_size(2 << 20).memory_type_index(local);
                        d.allocate_memory(&ai, None).map_err(|e| format!("vkAllocateMemory: {e}"))
                    };
                    if how == 5 {
                        for _ in 0..K {
                            mems.push(alloc()?);
                        }
                    }
                    let fds: Vec<std::os::fd::OwnedFd> = if matches!(how, 7 | 22) { (0..K).map(|_| host_dmabuf(2 << 20)).collect::<Result<_, _>>()? } else { Vec::new() };
                    let mut fds = fds.into_iter();
                    let q = c.queue.lock();
                    let t0 = std::time::Instant::now();
                    let cbi: Vec<vk::CommandBufferSubmitInfo> = cmds.iter().map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)).collect();
                    let sig: Vec<vk::SemaphoreSubmitInfo> = (0..=K as u64).map(|k| vk::SemaphoreSubmitInfo::default().semaphore(sem).value(value + 1 + k).stage_mask(s2)).collect();
                    let wait: Vec<vk::SemaphoreSubmitInfo> = (0..=K as u64).map(|k| vk::SemaphoreSubmitInfo::default().semaphore(sem).value(value + k).stage_mask(s2)).collect();
                    let one = |k: usize, w: bool| {
                        let si = vk::SubmitInfo2::default().command_buffer_infos(&cbi[k..k + 1]).signal_semaphore_infos(&sig[k..k + 1]);
                        if w { si.wait_semaphore_infos(&wait[k..k + 1]) } else { si }
                    };
                    let submit = |list: &[vk::SubmitInfo2], last: bool| d.queue_submit2(*q, list, if last { fence } else { vk::Fence::null() }).map_err(|e| format!("vkQueueSubmit2: {e}"));
                    match how {
                        0 | 1 | 12 | 23 | 24 => {
                            for k in 0..=K {
                                submit(&[one(k, how == 1)], k == K)?;
                            }
                        }
                        4..=7 | 20..=22 => {
                            // (20-22: 4, 6 and 7 with one unfinished at a time, as a title runs.)
                            let op = match how {
                                20 => 4,
                                21 => 6,
                                22 => 7,
                                h => h,
                            };
                            for k in 0..=K {
                                if how >= 20 && k > 1 {
                                    let (sems, vals) = ([sem], [value + k as u64 - 1]);
                                    d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 10_000_000_000).map_err(|e| format!("vkWaitSemaphores: {e}"))?;
                                }
                                if k > 0 {
                                    match op {
                                        4 => mems.push(alloc()?),
                                        5 => d.free_memory(mems.pop().expect("one for each"), None),
                                        6 => {
                                            let (buf, mem, align) = *sparse.as_ref().expect("checked");
                                            let at = page % ((256 << 20) / align);
                                            page += 1;
                                            let bind = [vk::SparseMemoryBind::default().resource_offset(at * align).size(align).memory(mem).memory_offset((k as u64 - 1) * align)];
                                            let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&bind)];
                                            d.queue_bind_sparse(*q, &[vk::BindSparseInfo::default().buffer_binds(&bb)], vk::Fence::null()).map_err(|e| format!("vkQueueBindSparse: {e}"))?;
                                        }
                                        _ => mems.push(import_dmabuf(c, fds.next().expect("one for each"), 2 << 20)?),
                                    }
                                }
                                submit(&[one(k, false)], k == K)?;
                            }
                        }
                        11 => {
                            let old = [vk::SemaphoreSubmitInfo::default().semaphore(sem).value(value).stage_mask(s2)];
                            for k in 0..=K {
                                submit(&[one(k, false).wait_semaphore_infos(&old)], k == K)?;
                            }
                        }
                        8..=10 | 13..=15 => {
                            // (As `submit_hold` paces a title: the next one goes when only so many
                            // of those before it have not ended.)
                            let left = [1, 2, 4, 0, 0, 1, 2, 1][how - 8];
                            for k in 0..=K {
                                if k > left {
                                    let (sems, vals) = ([sem], [value + (k - left) as u64]);
                                    d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 10_000_000_000).map_err(|e| format!("vkWaitSemaphores: {e}"))?;
                                }
                                submit(&[one(k, false)], k == K)?;
                            }
                        }
                        16 => {
                            // (A thread signals the CPU's value k once job k - 1 has ended, as
                            // deferred CPU effects do; job k waits for it.)
                            let (dev, base, hbase) = (d.clone(), value, hvalue);
                            let signaller = std::thread::spawn(move || -> Result<(), String> {
                                for k in 1..=K as u64 {
                                    let (sems, vals) = ([sem], [base + k]);
                                    dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 10_000_000_000).map_err(|e| format!("vkWaitSemaphores: {e}"))?;
                                    dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(hsem).value(hbase + k)).map_err(|e| format!("vkSignalSemaphore: {e}"))?;
                                }
                                Ok(())
                            });
                            for k in 0..=K {
                                let hw = [vk::SemaphoreSubmitInfo::default().semaphore(hsem).value(hvalue + k as u64).stage_mask(s2)];
                                submit(&[if k > 0 { one(k, false).wait_semaphore_infos(&hw) } else { one(k, false) }], k == K)?;
                            }
                            signaller.join().map_err(|_| "signaller panicked".to_string())??;
                            hvalue += K as u64;
                        }
                        17 => {
                            for k in 0..=K {
                                hvalue += 1;
                                d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(hsem).value(hvalue)).map_err(|e| format!("vkSignalSemaphore: {e}"))?;
                                let hw = [vk::SemaphoreSubmitInfo::default().semaphore(hsem).value(hvalue).stage_mask(s2)];
                                submit(&[one(k, false).wait_semaphore_infos(&hw)], k == K)?;
                            }
                        }
                        18 | 19 => {
                            let x = xq.expect("checked");
                            for k in 0..=K {
                                if k > 0 {
                                    xvalue += 1;
                                    let xs = [vk::SemaphoreSubmitInfo::default().semaphore(xsem).value(xvalue).stage_mask(s2)];
                                    let before = [vk::SemaphoreSubmitInfo::default().semaphore(sem).value(value + k as u64).stage_mask(s2)];
                                    let mut si = vk::SubmitInfo2::default().signal_semaphore_infos(&xs);
                                    if how == 19 {
                                        si = si.wait_semaphore_infos(&before);
                                    }
                                    let xqueue = x.queue.lock();
                                    d.queue_submit2(*xqueue, &[si], vk::Fence::null()).map_err(|e| format!("vkQueueSubmit2 (compute): {e}"))?;
                                }
                                let xw = [vk::SemaphoreSubmitInfo::default().semaphore(xsem).value(xvalue).stage_mask(s2)];
                                submit(&[if k > 0 { one(k, false).wait_semaphore_infos(&xw) } else { one(k, false) }], k == K)?;
                            }
                        }
                        2 => submit(&(0..=K).map(|k| one(k, false)).collect::<Vec<_>>(), true)?,
                        _ => submit(&[vk::SubmitInfo2::default().command_buffer_infos(&cbi).signal_semaphore_infos(&sig[K..])], true)?,
                    }
                    let took = t0.elapsed().as_secs_f64() * 1e3;
                    drop(q);
                    handed = handed.max(took);
                    d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
                    d.reset_fences(&[fence]).map_err(|e| format!("reset: {e}"))?;
                    value += K as u64 + 1;
                    let mut t = [0u64; 2 * (K + 1)];
                    d.get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(|e| format!("query: {e}"))?;
                    let us = |x: u64, y: u64| (y as i64 - x as i64) as f64 * period / 1000.0;
                    // (All must be with the kernel before the long one in front ends.)
                    let f = us(t[0], t[1]) / 1e3;
                    front = front.min(f);
                    late += (took >= f) as usize;
                    for m in mems {
                        d.free_memory(m, None);
                    }
                    for k in 1..=K {
                        len.push(us(t[2 * k], t[2 * k + 1]));
                        let g = us(t[2 * k - 1], t[2 * k]);
                        longest = longest.max(g);
                        gap.push(g);
                    }
                }
                drop(_end);
                for t in busy {
                    t.join().ok();
                }
                let mean = gap.iter().sum::<f64>() / gap.len() as f64;
                for v in [&mut len, &mut gap] {
                    v.sort_by(|x, y| x.total_cmp(y));
                }
                crate::info!(
                    "gap bench: {K} submissions of {:.0} us, {what}: between two {mean:.1} us on average (median {:.1}, nine in ten below {:.1}, longest {longest:.1}); all handed over in {handed:.1} ms at most, the one in front ran {front:.1} ms at least, late rounds {late} of {rounds}",
                    len[len.len() / 2],
                    gap[gap.len() / 2],
                    gap[gap.len() * 9 / 10]
                );
            }
          }
        }
    }
    Ok(())
}

/// The barriers a batch boundary is priced with (`barrier_gaps`), by name: the one a batch's
/// command buffer ends with (`exec::finish_main`), the global one (`exec::global_barrier`: a
/// prologue's lead and tail, a batch's opening), and the global one narrowed to what a batch reads
/// and writes (R2 12:44Z).
#[derive(Clone, Copy)]
enum Bar {
    Closing,
    Global,
    Narrow,
}

/// Boundary rows of `barrier_gaps`: what is recorded between one job's end and the next one's
/// start, and what to call it.
const BOUNDARIES: [(&[Bar], &str); 10] = [
    (&[], "nothing"),
    (&[Bar::Closing], "the closing barrier (all to host, memory write to host read)"),
    (&[Bar::Closing, Bar::Global], "closing and a prologue's lead barrier (the gap the timeline shows)"),
    (&[Bar::Closing, Bar::Global, Bar::Global, Bar::Global], "the whole boundary: closing, lead, tail, opening"),
    (&[Bar::Global], "one global barrier"),
    (&[Bar::Global, Bar::Global], "two global barriers"),
    (&[Bar::Global; 4], "four global barriers"),
    (&[Bar::Global; 3], "the whole boundary with no host bits (lead, tail, opening only)"),
    (&[Bar::Narrow; 3], "the whole boundary narrowed (shader, attachment and transfer writes to shader, indirect, index, vertex, uniform and transfer accesses), no host bits"),
    (&[Bar::Narrow, Bar::Narrow, Bar::Narrow, Bar::Closing], "narrowed, with the closing barrier kept"),
];

/// Records `bars` into `cb`.
unsafe fn record_bars(d: &ash::Device, cb: vk::CommandBuffer, bars: &[Bar]) {
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    for b in bars {
        let (dst_stage, src, dst) = match b {
            Bar::Closing => (vk::PipelineStageFlags::HOST, vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::HOST_READ),
            Bar::Global => (all, vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE),
            Bar::Narrow => (
                all,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::INDIRECT_COMMAND_READ
                    | vk::AccessFlags::INDEX_READ
                    | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                    | vk::AccessFlags::UNIFORM_READ
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            ),
        };
        let mb = vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst);
        unsafe { d.cmd_pipeline_barrier(cb, all, dst_stage, vk::DependencyFlags::empty(), &[mb], &[], &[]) };
    }
}

/// `DS_DB_GAPS=3` (diagnosis, VULKAN and R2 12:43-12:44Z): what our batch boundary's barriers cost
/// the card. Galactic Racer's gfx batches leave it idle ~41-49 us at each boundary even inside
/// one command buffer submission, where the plain submission rows above show 2 us; its boundary
/// records only barriers (none with an image layout change). Here K jobs of copies, all in one
/// submission, each ending with nothing more, 2 MiB written to video memory or 2 MiB to cached
/// host memory (where a title's guest memory is), then each boundary of `BOUNDARIES` after its
/// end timestamp: the time between one job's end and the next one's start.
fn barrier_gaps() -> Result<(), String> {
    const K: usize = 64;
    const BLOCK: u64 = 1 << 20;
    const DIRTY: u64 = 2 << 20;
    const COPIES: usize = 160;
    const ROUNDS: usize = 7;
    let c = ctx();
    let d = &c.device;
    unsafe {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let (a, _am) = c.device_buffer(BLOCK, usage)?;
        let (b, _bm) = c.device_buffer(BLOCK, usage)?;
        let (dirty_dev, _ddm) = c.device_buffer(DIRTY, usage)?;
        let (dirty_host, _dhm, _dhp) = c.host_buffer(DIRTY, usage)?;
        let cpool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("command pool: {e}"))?;
        let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(K as u32)).map_err(|e| format!("cmds: {e}"))?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * K as u32), None).map_err(|e| format!("query pool: {e}"))?;
        let period = c.instance.get_physical_device_properties(c.pdev).limits.timestamp_period as f64;
        let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        for (ending, target) in [("nothing more written", None), ("2 MiB written to video memory", Some(dirty_dev)), ("2 MiB written to host memory", Some(dirty_host))] {
            for (bars, what) in BOUNDARIES {
                for (k, &cb) in cmds.iter().enumerate() {
                    d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("reset: {e}"))?;
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
                    if k == 0 {
                        d.cmd_reset_query_pool(cb, qp, 0, 2 * K as u32);
                    }
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 2 * k as u32);
                    for _ in 0..COPIES {
                        d.cmd_copy_buffer(cb, a, b, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: BLOCK }]);
                        d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
                    }
                    if let Some(t) = target {
                        d.cmd_fill_buffer(cb, t, 0, DIRTY, k as u32);
                    }
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 2 * k as u32 + 1);
                    record_bars(d, cb, bars);
                    d.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
                }
                let (mut len, mut gap, mut longest) = (Vec::new(), Vec::new(), 0f64);
                for _ in 0..ROUNDS {
                    let cbi: Vec<vk::CommandBufferSubmitInfo> = cmds.iter().map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)).collect();
                    {
                        let q = c.queue.lock();
                        d.queue_submit2(*q, &[vk::SubmitInfo2::default().command_buffer_infos(&cbi)], fence).map_err(|e| format!("vkQueueSubmit2: {e}"))?;
                    }
                    d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
                    d.reset_fences(&[fence]).map_err(|e| format!("reset: {e}"))?;
                    let mut t = [0u64; 2 * K];
                    d.get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(|e| format!("query: {e}"))?;
                    let us = |x: u64, y: u64| (y as i64 - x as i64) as f64 * period / 1000.0;
                    // (The first job's start follows the CPU's hand-over: from the second on.)
                    for k in 1..K {
                        len.push(us(t[2 * k], t[2 * k + 1]));
                        let g = us(t[2 * k - 1], t[2 * k]);
                        longest = longest.max(g);
                        gap.push(g);
                    }
                }
                let mean = gap.iter().sum::<f64>() / gap.len() as f64;
                for v in [&mut len, &mut gap] {
                    v.sort_by(|x, y| x.total_cmp(y));
                }
                crate::info!(
                    "barrier bench: {K} jobs of {:.0} us in one submission, each ending with {ending}, then {what}: between two {mean:.1} us on average (median {:.1}, nine in ten below {:.1}, longest {longest:.1})",
                    len[len.len() / 2],
                    gap[gap.len() / 2],
                    gap[gap.len() * 9 / 10]
                );
            }
        }
        reload_rows(c, cmds[0], fence, qp, period)?;
        d.destroy_query_pool(qp, None);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(cpool, None);
    }
    Ok(())
}

/// Reload rows of `RELOADS`: whether the source is first copied to a video-memory buffer, and
/// whether the reload's barriers are recorded.
const RELOADS: [(bool, bool, &str); 4] = [
    (false, true, "host memory copied into the image, with the reload's barriers (global, image, after)"),
    (false, false, "host memory copied into the image, no barriers"),
    (true, true, "host memory copied to a video-memory buffer, then into the image, with the reload's barriers"),
    (true, false, "host memory copied to a video-memory buffer, then into the image, no barriers"),
];

/// (VULKAN 12:59Z) A 3840x2160 RGBA16F image reloaded from 63 MiB of host memory as an image
/// reload records it (`images::record_upload`'s shape after `Exec::reload_on_gpu`'s global
/// barrier: the GPU path detiles by dispatches where this copies, the same bytes read and
/// written), and the same copies without barriers: the card time of one, median of a few.
unsafe fn reload_rows(c: &super::vk::Ctx, cb: vk::CommandBuffer, fence: vk::Fence, qp: vk::QueryPool, period: f64) -> Result<(), String> {
    const W: u32 = 3840;
    const H: u32 = 2160;
    const SIZE: u64 = W as u64 * H as u64 * 8;
    const TIMES: usize = 7;
    let d = &c.device;
    unsafe {
        let ii = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .extent(vk::Extent3D { width: W, height: H, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = d.create_image(&ii, None).map_err(|e| format!("vkCreateImage: {e}"))?;
        let req = d.get_image_memory_requirements(image);
        let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory type for the image")?;
        let mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).map_err(|e| format!("image memory: {e}"))?;
        d.bind_image_memory(image, mem, 0).map_err(|e| format!("bind image: {e}"))?;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let (src, _sm, _sp) = c.host_buffer(SIZE, usage)?;
        let (tb, _tm) = c.device_buffer(SIZE, usage)?;
        let color = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let layout_barrier = |old: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(color)
                .old_layout(old)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: W, height: H, depth: 1 });
        let run = |record: &dyn Fn(vk::CommandBuffer)| -> Result<f64, String> {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("reset: {e}"))?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
            d.cmd_reset_query_pool(cb, qp, 0, 2);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            record(cb);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
            d.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
            let cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
            {
                let q = c.queue.lock();
                d.queue_submit2(*q, &[vk::SubmitInfo2::default().command_buffer_infos(&cbi)], fence).map_err(|e| format!("vkQueueSubmit2: {e}"))?;
            }
            d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
            d.reset_fences(&[fence]).map_err(|e| format!("reset: {e}"))?;
            let mut t = [0u64; 2];
            d.get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(|e| format!("query: {e}"))?;
            Ok((t[1] as i64 - t[0] as i64) as f64 * period / 1000.0)
        };
        // (Once into GENERAL, as a cached image lives.)
        run(&|cb| d.cmd_pipeline_barrier(cb, all, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[layout_barrier(vk::ImageLayout::UNDEFINED)]))?;
        for (staged, barriers, what) in RELOADS {
            let mut took: Vec<f64> = Vec::with_capacity(TIMES);
            for _ in 0..TIMES {
                took.push(run(&|cb| {
                    if barriers {
                        d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
                    }
                    let from = if staged {
                        d.cmd_copy_buffer(cb, src, tb, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: SIZE }]);
                        if barriers {
                            d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[full], &[], &[]);
                        }
                        tb
                    } else {
                        src
                    };
                    if barriers {
                        d.cmd_pipeline_barrier(cb, all, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[layout_barrier(vk::ImageLayout::GENERAL)]);
                    }
                    d.cmd_copy_buffer_to_image(cb, from, image, vk::ImageLayout::GENERAL, &[region]);
                    if barriers {
                        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, all, vk::DependencyFlags::empty(), &[after], &[], &[]);
                    }
                })?);
            }
            took.sort_by(|x, y| x.total_cmp(y));
            crate::info!("reload bench: a 3840x2160 RGBA16F image (63 MiB), {what}: {:.0} us (median of {TIMES}, least {:.0}, most {:.0})", took[TIMES / 2], took[0], took[TIMES - 1]);
        }
        d.destroy_image(image, None);
        d.free_memory(mem, None);
    }
    Ok(())
}

/// `size` bytes of fresh host memory as a dma-buf (`/dev/udmabuf`), its pages touched.
#[cfg(target_os = "linux")]
fn host_dmabuf(size: u64) -> Result<std::os::fd::OwnedFd, String> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    #[repr(C)]
    struct Create {
        memfd: u32,
        flags: u32,
        offset: u64,
        size: u64,
    }
    const UDMABUF_CREATE: u64 = 0x4018_7542;
    let err = |w: &str| format!("{w}: {}", std::io::Error::last_os_error());
    unsafe {
        let m = libc::memfd_create(c"gap-bench".as_ptr(), libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC);
        if m < 0 {
            return Err(err("memfd_create"));
        }
        let m = OwnedFd::from_raw_fd(m);
        if libc::fallocate(m.as_raw_fd(), 0, 0, size as i64) != 0 {
            return Err(err("fallocate"));
        }
        if libc::fcntl(m.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) != 0 {
            return Err(err("seal"));
        }
        let dev = std::fs::File::open("/dev/udmabuf").map_err(|e| format!("/dev/udmabuf: {e}"))?;
        let req = Create { memfd: m.as_raw_fd() as u32, flags: 1, offset: 0, size };
        let fd = libc::ioctl(dev.as_raw_fd(), UDMABUF_CREATE as _, &req);
        if fd < 0 {
            return Err(err("UDMABUF_CREATE"));
        }
        Ok(OwnedFd::from_raw_fd(fd))
    }
}

/// The dma-buf as device memory (mapped into the GPU's address space by the import).
#[cfg(target_os = "linux")]
unsafe fn import_dmabuf(c: &super::vk::Ctx, fd: std::os::fd::OwnedFd, size: u64) -> Result<vk::DeviceMemory, String> {
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let ext = c.ext_fd.as_ref().ok_or("dma-buf imports are not enabled")?;
    let mut props = vk::MemoryFdPropertiesKHR::default();
    let r = (ext.fp().get_memory_fd_properties_khr)(c.device.handle(), ht, fd.as_raw_fd(), &mut props);
    if r != vk::Result::SUCCESS {
        return Err(format!("vkGetMemoryFdPropertiesKHR: {r}"));
    }
    let ty = c.memory_type(props.memory_type_bits, vk::MemoryPropertyFlags::empty()).ok_or("no memory type for the dma-buf")?;
    let raw = fd.into_raw_fd();
    let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(ht).fd(raw);
    let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp);
    c.device.allocate_memory(&ai, None).map_err(|e| {
        drop(OwnedFd::from_raw_fd(raw));
        format!("vkAllocateMemory (dma-buf): {e}")
    })
}

/// What a full barrier costs the work after it: the same block copied N times within device memory
/// (RADV copies 4 KiB and more with a compute shader, through L2), with a full barrier after each
/// copy. A driver that empties L2 at the barrier has each copy read from memory. (`DS_DB_COPIES=1`:
/// this alone.)
fn copies() -> Result<(), String> {
    let c = ctx();
    let d = &c.device;
    unsafe {
        let cpool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("command pool: {e}"))?;
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1)).map_err(|e| format!("cmd: {e}"))?[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(|e| format!("query pool: {e}"))?;
        let period = c.instance.get_physical_device_properties(c.pdev).limits.timestamp_period as f64;
        let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let barrier = || d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[full], &[], &[]);
        for kib in [4u64, 64, 512, 1024] {
            let bytes = kib << 10;
            let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let (a, am) = c.device_buffer(bytes, usage)?;
            let (b, bm) = c.device_buffer(bytes, usage)?;
            let mut ts = Vec::new();
            for _ in 0..15 {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e}"))?;
                d.cmd_reset_query_pool(cmd, qp, 0, 2);
                d.cmd_fill_buffer(cmd, a, 0, bytes, 0x5A5A_5A5A);
                barrier();
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 0);
                for _ in 0..N {
                    d.cmd_copy_buffer(cmd, a, b, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
                    barrier();
                }
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                d.end_command_buffer(cmd).map_err(|e| format!("end: {e}"))?;
                c.submit(cmd, &[], &[], fence)?;
                d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
                d.reset_fences(&[fence]).map_err(|e| format!("reset: {e}"))?;
                let mut t = [0u64; 2];
                d.get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(|e| format!("query: {e}"))?;
                ts.push(t[1].wrapping_sub(t[0]) as f64 * period / 1000.0 / N as f64);
            }
            ts.sort_by(|x, y| x.total_cmp(y));
            crate::info!("dispatch bench: {N} copies of one {kib} KiB block, a full barrier after each: {:.2} us each (shortest {:.2}, longest {:.2})", ts[ts.len() / 2], ts[0], ts[ts.len() - 1]);
            d.destroy_buffer(a, None);
            d.destroy_buffer(b, None);
            d.free_memory(am, None);
            d.free_memory(bm, None);
        }
        d.destroy_query_pool(qp, None);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(cpool, None);
    }
    Ok(())
}

/// `DS_SUBMIT_BENCH=<seconds>` (with `--dispatch-bench`): ~1,000 one-command submissions a second
/// to the main queue for that long, no title running, each call timed: whether the driver's
/// submissions of 2 ms or more (in game, ~5 a second ~170 ms apart, FINDINGS.md 2026-11-07) come
/// without the title and front end 2 around them, and their spacing.
fn submit_bench(secs: u64) -> Result<(), String> {
    let c = ctx();
    let d = &c.device;
    let (buf, _mem) = c.device_buffer(4096, vk::BufferUsageFlags::TRANSFER_DST)?;
    const K: usize = 64;
    let (cmds, fences) = unsafe {
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(|e| format!("pool: {e}"))?;
        let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(K as u32)).map_err(|e| format!("cmds: {e}"))?;
        for &cb in &cmds {
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
            d.cmd_fill_buffer(cb, buf, 0, 4, 0);
            d.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
        }
        let fences: Vec<vk::Fence> = (0..K).map(|_| d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)).collect::<Result<_, _>>().map_err(|e| format!("fence: {e}"))?;
        (cmds, fences)
    };
    // `DS_SUBMIT_BENCH_ALLOCS=<n>`: n allocations of 1 MiB held meanwhile, half device-local and
    // half host-visible (the game holds thousands: imports, slabs, the mirror's blocks): whether
    // the driver's work per submission or its periodic passes grow with them.
    let n_allocs = std::env::var("DS_SUBMIT_BENCH_ALLOCS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let mut held = Vec::with_capacity(n_allocs);
    for i in 0..n_allocs {
        let r = if i % 2 == 0 { c.device_buffer(1 << 20, vk::BufferUsageFlags::TRANSFER_DST).map(|(b, m)| (b, m)) } else { c.host_buffer(1 << 20, vk::BufferUsageFlags::TRANSFER_SRC).map(|(b, m, _)| (b, m)) };
        match r {
            Ok(x) => held.push(x),
            Err(e) => {
                crate::warn!("submit bench: allocation {i} failed: {e}");
                break;
            }
        }
    }
    if n_allocs > 0 {
        crate::info!("submit bench: {} allocations of 1 MiB held", held.len());
    }
    let start = std::time::Instant::now();
    let end = start + std::time::Duration::from_secs(secs);
    // `DS_SUBMIT_BENCH_LOAD=1`: a second thread keeps the GPU busy in bursts of varying length
    // (fills of a 512 MiB buffer, 0-30 ms apart), as a game's load varies: whether the driver's
    // clock and power changes under it stall submissions.
    let load = std::env::var("DS_SUBMIT_BENCH_LOAD").ok().as_deref() == Some("1");
    let loader = load.then(|| {
        std::thread::spawn(move || -> Result<u64, String> {
            let c = ctx();
            let d = &c.device;
            let size = 512u64 << 20;
            let (big, _bmem) = c.device_buffer(size, vk::BufferUsageFlags::TRANSFER_DST)?;
            let (cmd, fence) = unsafe {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(|e| format!("pool: {e}"))?;
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| format!("cmd: {e}"))?[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
                for _ in 0..8 {
                    d.cmd_fill_buffer(cmd, big, 0, size, 0x5a5a_5a5a);
                }
                d.end_command_buffer(cmd).map_err(|e| format!("end: {e}"))?;
                (cmd, d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?)
            };
            let mut bursts = 0u64;
            let mut x = 0x9E37_79B9u32;
            while std::time::Instant::now() < end {
                unsafe { d.reset_fences(&[fence]).map_err(|e| format!("reset: {e}"))? };
                c.submit(cmd, &[], &[], fence)?;
                unsafe { d.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| format!("wait: {e}"))? };
                bursts += 1;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                std::thread::sleep(std::time::Duration::from_millis((x % 31) as u64));
            }
            Ok(bursts)
        })
    });
    // `DS_SUBMIT_BENCH_US=<us>`: the pause between submissions (default 900; 0: none, the 64
    // fences pace them): whether the driver's slow submissions come per time or per number.
    let pause = std::env::var("DS_SUBMIT_BENCH_US").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(900);
    // `DS_SUBMIT_BENCH_TL=1`: each submission signals a timeline semaphore with its number and
    // waits for the one before (as front end 2's batches do).
    let tl = (std::env::var("DS_SUBMIT_BENCH_TL").ok().as_deref() == Some("1"))
        .then(|| {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None) }.map_err(|e| format!("timeline: {e}"))
        })
        .transpose()?;
    // `DS_SUBMIT_BENCH_SHAPE=<shape>`: what one submission holds: `cmds8` (eight command buffers
    // in one submit info), `infos8` (eight submit infos of one command buffer in one call),
    // `nofence` (one command buffer, no fence: paced by a timeline semaphore it signals): which
    // count the driver's slow submissions follow.
    let shape = std::env::var("DS_SUBMIT_BENCH_SHAPE").unwrap_or_default();
    let pace = (shape == "nofence")
        .then(|| {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None) }.map_err(|e| format!("timeline: {e}"))
        })
        .transpose()?;
    // `DS_SUBMIT_BENCH_SLOW_US=<us>`: the duration counted as slow (default 2000).
    let slow_us = std::env::var("DS_SUBMIT_BENCH_SLOW_US").ok().and_then(|v| v.parse::<u128>().ok()).unwrap_or(2000);
    let alt = if shape == "alt_queue" {
        let cq = c.compute.as_ref().ok_or("no compute queue")?;
        let (cbuf, _cmem) = c.device_buffer(4096, vk::BufferUsageFlags::TRANSFER_DST)?;
        std::mem::forget(_cmem);
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(cq.family), None).map_err(|e| format!("pool: {e}"))?;
            let ccmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(K as u32)).map_err(|e| format!("cmds: {e}"))?;
            for &cb in &ccmds {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
                d.cmd_fill_buffer(cb, cbuf, 0, 4, 0);
                d.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
            }
            let cfences: Vec<vk::Fence> = (0..K).map(|_| d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)).collect::<Result<_, _>>().map_err(|e| format!("fence: {e}"))?;
            Some((&cq.queue, ccmds, cfences))
        }
    } else {
        None
    };
    let mut slow_calls: Vec<(u64, u8)> = Vec::new();
    let mut durs: Vec<u32> = Vec::with_capacity(1 << 20);
    let (mut n, mut slow) = (0u64, Vec::new());
    let mut worst = 0u128;
    while std::time::Instant::now() < end {
        let k = (n as usize) % K;
        if let Some(sem) = pace {
            // Command buffer k is free once submission n - K completed.
            if n >= K as u64 {
                let v = [n - K as u64 + 1];
                let sems = [sem];
                unsafe { d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&v), u64::MAX) }.map_err(|e| format!("wait: {e}"))?;
            }
            let t0 = std::time::Instant::now();
            // (Raw: `submit_timeline` notes slow calls as hitches, which needs the title's clock.)
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmds[k])];
            let sig = [vk::SemaphoreSubmitInfo::default().semaphore(sem).value(n + 1).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let info = [vk::SubmitInfo2::default().command_buffer_infos(&cbs).signal_semaphore_infos(&sig)];
            let q = c.queue.lock();
            unsafe { d.queue_submit2(*q, &info, vk::Fence::null()) }.map_err(|e| format!("submit: {e}"))?;
            drop(q);
            let us = t0.elapsed().as_micros();
            worst = worst.max(us);
                durs.push(us as u32);
            if us >= slow_us {
                slow.push((start.elapsed().as_secs_f64() * 1000.0, us));
            }
            n += 1;
            if pause > 0 {
                std::thread::sleep(std::time::Duration::from_micros(pause));
            }
            continue;
        }
        if shape == "empty_half" || shape == "alt_queue" {
            // Every other call: an empty submission to the main queue (`empty_half`), or a fill on
            // the compute family's queue (`alt_queue`): whether those calls count toward the
            // driver's slow one.
            let t0 = std::time::Instant::now();
            if n % 2 == 0 {
                unsafe {
                    d.wait_for_fences(&[fences[k]], true, u64::MAX).map_err(|e| format!("wait: {e}"))?;
                    d.reset_fences(&[fences[k]]).map_err(|e| format!("reset: {e}"))?;
                }
                let t0b = std::time::Instant::now();
                c.submit(cmds[k], &[], &[], fences[k])?;
                let us = t0b.elapsed().as_micros();
                worst = worst.max(us);
                durs.push(us as u32);
                if us >= slow_us {
                    slow.push((start.elapsed().as_secs_f64() * 1000.0, us));
                    slow_calls.push((n, 0u8));
                }
            } else if shape == "empty_half" {
                let info = [vk::SubmitInfo2::default()];
                let q = c.queue.lock();
                unsafe { d.queue_submit2(*q, &info, vk::Fence::null()) }.map_err(|e| format!("submit: {e}"))?;
                drop(q);
                let us = t0.elapsed().as_micros();
                worst = worst.max(us);
                durs.push(us as u32);
                if us >= slow_us {
                    slow.push((start.elapsed().as_secs_f64() * 1000.0, us));
                    slow_calls.push((n, 1u8));
                }
            } else {
                let (cq, ccmds, cfences) = alt.as_ref().ok_or("no compute queue")?;
                unsafe {
                    d.wait_for_fences(&[cfences[k]], true, u64::MAX).map_err(|e| format!("wait: {e}"))?;
                    d.reset_fences(&[cfences[k]]).map_err(|e| format!("reset: {e}"))?;
                }
                let t0b = std::time::Instant::now();
                let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(ccmds[k])];
                let info = [vk::SubmitInfo2::default().command_buffer_infos(&cbs)];
                let q = cq.lock();
                unsafe { d.queue_submit2(*q, &info, cfences[k]) }.map_err(|e| format!("submit: {e}"))?;
                drop(q);
                let us = t0b.elapsed().as_micros();
                worst = worst.max(us);
                durs.push(us as u32);
                if us >= slow_us {
                    slow.push((start.elapsed().as_secs_f64() * 1000.0, us));
                    slow_calls.push((n, 2u8));
                }
            }
            n += 1;
            if pause > 0 {
                std::thread::sleep(std::time::Duration::from_micros(pause));
            }
            continue;
        }
        if shape == "cmds8" || shape == "infos8" {
            // Eight command buffers a submission: the fence of group k / 8 guards them.
            if k % 8 != 0 {
                n += 1;
                continue;
            }
            unsafe {
                d.wait_for_fences(&[fences[k]], true, u64::MAX).map_err(|e| format!("wait: {e}"))?;
                d.reset_fences(&[fences[k]]).map_err(|e| format!("reset: {e}"))?;
            }
            let group = &cmds[k..k + 8];
            let t0 = std::time::Instant::now();
            if shape == "cmds8" {
                c.submit_cmds(group, &[], &[], fences[k])?;
            } else {
                let cbs: Vec<[vk::CommandBufferSubmitInfo; 1]> = group.iter().map(|&cb| [vk::CommandBufferSubmitInfo::default().command_buffer(cb)]).collect();
                let infos: Vec<vk::SubmitInfo2> = cbs.iter().map(|cb| vk::SubmitInfo2::default().command_buffer_infos(cb)).collect();
                let q = c.queue.lock();
                unsafe { d.queue_submit2(*q, &infos, fences[k]) }.map_err(|e| format!("submit: {e}"))?;
            }
            let us = t0.elapsed().as_micros();
            worst = worst.max(us);
                durs.push(us as u32);
            if us >= slow_us {
                slow.push((start.elapsed().as_secs_f64() * 1000.0, us));
            }
            n += 1;
            if pause > 0 {
                std::thread::sleep(std::time::Duration::from_micros(pause));
            }
            continue;
        }
        unsafe {
            d.wait_for_fences(&[fences[k]], true, u64::MAX).map_err(|e| format!("wait: {e}"))?;
            d.reset_fences(&[fences[k]]).map_err(|e| format!("reset: {e}"))?;
        }
        let t0 = std::time::Instant::now();
        match tl {
            Some(sem) => {
                let waits: Vec<(vk::Semaphore, u64, vk::PipelineStageFlags2)> = if n > 0 { vec![(sem, n, vk::PipelineStageFlags2::ALL_COMMANDS)] } else { Vec::new() };
                let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmds[k])];
                let ws: Vec<vk::SemaphoreSubmitInfo> = waits.iter().map(|&(s2, v, st)| vk::SemaphoreSubmitInfo::default().semaphore(s2).value(v).stage_mask(st)).collect();
                let sig = [vk::SemaphoreSubmitInfo::default().semaphore(sem).value(n + 1).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                let info = [vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&ws).signal_semaphore_infos(&sig)];
                let q = c.queue.lock();
                unsafe { d.queue_submit2(*q, &info, fences[k]) }.map_err(|e| format!("submit: {e}"))?;
            }
            None => c.submit(cmds[k], &[], &[], fences[k])?,
        }
        let us = t0.elapsed().as_micros();
        worst = worst.max(us);
                durs.push(us as u32);
        if us >= slow_us {
            slow.push((start.elapsed().as_secs_f64() * 1000.0, us));
        }
        n += 1;
        if pause > 0 {
            std::thread::sleep(std::time::Duration::from_micros(pause));
        }
    }
    if let Some(h) = loader {
        match h.join() {
            Ok(Ok(b)) => crate::info!("submit bench: the load thread ran {b} bursts"),
            Ok(Err(e)) => crate::warn!("submit bench: the load thread failed: {e}"),
            Err(_) => crate::warn!("submit bench: the load thread panicked"),
        }
    }
    unsafe { d.queue_wait_idle(*c.queue.lock()).ok() };
    let gaps: Vec<f64> = slow.windows(2).map(|w| w[1].0 - w[0].0).collect();
    let mut sorted = gaps.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| sorted.get(((sorted.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0.0);
    crate::info!(
        "submit bench: {n} submissions in {:.1} s ({:.0} a second), {} took {slow_us} us or more (worst {} us); gaps between them ms: p10 {:.0}, p50 {:.0}, p90 {:.0}",
        start.elapsed().as_secs_f64(),
        n as f64 / start.elapsed().as_secs_f64(),
        slow.len(),
        worst,
        q(0.1),
        q(0.5),
        q(0.9)
    );
    if !durs.is_empty() {
        let mut v = durs.clone();
        v.sort_unstable();
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        crate::info!("submit bench: {} timed calls: mean {:.1} us, p10 {} us, p50 {} us, p90 {} us, p99 {} us", v.len(), mean, v[v.len() / 10], v[v.len() / 2], v[v.len() * 9 / 10], v[v.len() * 99 / 100]);
    }
    if !slow_calls.is_empty() {
        let v: Vec<String> = slow_calls.iter().take(24).map(|(i, w)| format!("{i}{}", ["m", "e", "c"][*w as usize])).collect();
        crate::info!("submit bench: slow calls by index (m main, e empty, c compute): {}", v.join(" "));
    }
    for (t, us) in slow.iter().take(40) {
        crate::info!("submit bench: slow submission at {t:.0} ms: {us} us");
    }
    Ok(())
}

fn bench() -> Result<(), String> {
    let c = ctx();
    let d = &c.device;
    let env = |k: &str, v: u32| std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(v);
    let iters = env("DS_DB_ITERS", 8000);
    let groups = env("DS_DB_GROUPS", 1);
    let local = rdna::kernels::LATENCY_LOCAL_SIZE;
    let words = (N as u64 + 1) * local as u64 * groups as u64;
    let (buf, _mem) = c.device_buffer(4 * words, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    unsafe {
        let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None).map_err(|e| format!("set layout: {e}"))?;
        let push_layout = d
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None)
            .map_err(|e| format!("push set layout: {e}"))?;
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(8)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&range), None).map_err(|e| format!("layout: {e}"))?;
        let playout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[push_layout]).push_constant_ranges(&range), None).map_err(|e| format!("push layout: {e}"))?;
        let make = |salt: u32, layout: vk::PipelineLayout| -> Result<vk::Pipeline, String> {
            let code = rdna::kernels::latency_test(salt);
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| format!("module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| format!("pipeline: {e}"))?[0];
            d.destroy_shader_module(module, None);
            Ok(p)
        };
        let t0 = std::time::Instant::now();
        let mut pipes = Vec::with_capacity(N);
        let mut ppipes = Vec::with_capacity(N);
        for s in 0..N as u32 {
            pipes.push(make(s, layout)?);
            ppipes.push(make(s, playout)?);
        }
        crate::info!("dispatch bench: {} pipelines made in {} ms; {iters} steps a thread, {groups} workgroup(s) of {local} a dispatch", 2 * N, t0.elapsed().as_millis());
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }];
        let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| format!("pool: {e}"))?;
        let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])).map_err(|e| format!("set: {e}"))?[0];
        let bi = [vk::DescriptorBufferInfo::default().buffer(buf).offset(0).range(vk::WHOLE_SIZE)];
        d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]);
        let cpool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("command pool: {e}"))?;
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1)).map_err(|e| format!("cmd: {e}"))?[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(|e| format!("query pool: {e}"))?;
        let period = {
            let props = c.instance.get_physical_device_properties(c.pdev);
            props.limits.timestamp_period as f64
        };
        // A case: n dispatches; distinct pipelines; a barrier between; pushed descriptors.
        let time_case = |n: usize, distinct: bool, barriers: bool, push: bool| -> Result<f64, String> {
            let mut ts = Vec::new();
            for _ in 0..7 {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e}"))?;
                d.cmd_reset_query_pool(cmd, qp, 0, 2);
                let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[full], &[], &[]);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                let lay = if push { playout } else { layout };
                if !push {
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                }
                let mut bound = vk::Pipeline::null();
                for k in 0..n {
                    let p = if push { ppipes[if distinct { k } else { 0 }] } else { pipes[if distinct { k } else { 0 }] };
                    if p != bound {
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p);
                        bound = p;
                    }
                    if push {
                        let w = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)];
                        c.push_descriptors(cmd, vk::PipelineBindPoint::COMPUTE, playout, 0, &w);
                    }
                    let pcs = [iters, (k as u32) * local * groups];
                    let bytes: Vec<u8> = pcs.iter().flat_map(|x| x.to_le_bytes()).collect();
                    d.cmd_push_constants(cmd, lay, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    d.cmd_dispatch(cmd, groups, 1, 1);
                    if barriers && k + 1 < n {
                        d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[full], &[], &[]);
                    }
                }
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                d.end_command_buffer(cmd).map_err(|e| format!("end: {e}"))?;
                c.submit(cmd, &[], &[], fence)?;
                d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
                d.reset_fences(&[fence]).ok();
                let mut t = [0u64; 2];
                d.get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(|e| format!("query: {e}"))?;
                ts.push((t[1].wrapping_sub(t[0])) as f64 * period / 1000.0);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            Ok(ts[ts.len() / 2])
        };
        // Two queues (with `DS_ASYNC_COMPUTE=2` at boot the device has a
        // compute-only family's queue, `Ctx::compute`): the chain with a
        // full barrier between dispatches split in halves, one on the main
        // queue and one there, submitted together, against the whole chain
        // on the main queue; wall time until both fences signal. Whether the
        // GPU overlaps two barrier-bound streams (front end 2's frames are
        // chains of small dispatches and drains on one queue: the schedule
        // model's two-queue bound assumes it does, FINDINGS.md 2026-11-01).
        if let Some(cq) = c.compute.as_ref() {
            let cpool2 = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(cq.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("command pool 2: {e}"))?;
            let cmd2 = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool2).command_buffer_count(1)).map_err(|e| format!("cmd 2: {e}"))?[0];
            let fence2 = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence 2: {e}"))?;
            let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            let record = |cmd: vk::CommandBuffer, from: usize, n: usize| -> Result<(), String> {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e}"))?;
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipes[0]);
                for k in from..from + n {
                    let pcs = [iters, (k as u32) * local * groups];
                    let bytes: Vec<u8> = pcs.iter().flat_map(|x| x.to_le_bytes()).collect();
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    d.cmd_dispatch(cmd, groups, 1, 1);
                    if k + 1 < from + n {
                        d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[full], &[], &[]);
                    }
                }
                d.end_command_buffer(cmd).map_err(|e| format!("end: {e}"))
            };
            // On the main queue (`main`), the compute family's (`alt`) or both.
            let wall = |main: usize, alt: usize| -> Result<f64, String> {
                let mut ts = Vec::new();
                for _ in 0..7 {
                    if main > 0 {
                        record(cmd, 0, main)?;
                    }
                    if alt > 0 {
                        record(cmd2, main, alt)?;
                    }
                    let t = std::time::Instant::now();
                    if main > 0 {
                        c.submit(cmd, &[], &[], fence)?;
                    }
                    if alt > 0 {
                        let q = cq.queue.lock();
                        d.queue_submit(*q, &[vk::SubmitInfo::default().command_buffers(&[cmd2])], fence2).map_err(|e| format!("submit 2: {e}"))?;
                    }
                    if main > 0 {
                        d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
                    }
                    if alt > 0 {
                        d.wait_for_fences(&[fence2], true, 10_000_000_000).map_err(|e| format!("wait 2: {e}"))?;
                    }
                    ts.push(t.elapsed().as_secs_f64() * 1e6);
                    d.reset_fences(&[fence, fence2]).ok();
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                Ok(ts[ts.len() / 2])
            };
            let one_q = wall(N, 0)?;
            let alt_q = wall(0, N)?;
            let two_q = wall(N / 2, N / 2)?;
            crate::info!(
                "dispatch bench: {N} dispatches with a full barrier between, wall time: main queue {one_q:.0} us, compute family {}'s queue {alt_q:.0} us, halves on both {two_q:.0} us ({:.2}x the main queue's)",
                cq.family,
                two_q / one_q
            );
        }
        // Submission boundaries: K command buffers of one dispatch each
        // after a full barrier (front end 2's batches end in a write-back's
        // barriers), submitted as K calls each signaling a timeline value
        // (the batches' way, through `submit_timeline_on`: with the compute
        // family's queue each also signals the main queue's progress), as
        // one call of K submissions each signaling, and as one submission of
        // the K command buffers with one signal; the GPU time from the first
        // one's start to the last one's end against one command buffer with
        // the K dispatches and the barriers between: what a boundary costs.
        {
            const K: usize = 64;
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let sem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None).map_err(|e| format!("timeline semaphore: {e}"))?;
            let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(K as u32)).map_err(|e| format!("cmds: {e}"))?;
            let full = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            for (k, &cb) in cmds.iter().enumerate() {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e}"))?;
                if k == 0 {
                    d.cmd_reset_query_pool(cb, qp, 0, 2);
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                }
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[full], &[], &[]);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipes[0]);
                let pcs = [iters, (k as u32) * local * groups];
                let bytes: Vec<u8> = pcs.iter().flat_map(|x| x.to_le_bytes()).collect();
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(cb, groups, 1, 1);
                if k == K - 1 {
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                }
                d.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;
            }
            let value = std::cell::Cell::new(0u64);
            // 0: K calls; 1: one call of K submissions; 2: one submission.
            let span = |how: u32| -> Result<(f64, f64), String> {
                let mut ts = Vec::new();
                let mut walls = Vec::new();
                for _ in 0..7 {
                    let t = std::time::Instant::now();
                    match how {
                        0 => {
                            for (k, &cb) in cmds.iter().enumerate() {
                                value.set(value.get() + 1);
                                c.submit_timeline_on(false, false, &[cb], &[], &[(sem, value.get())], if k == K - 1 { fence } else { vk::Fence::null() })?;
                            }
                        }
                        1 => {
                            let infos: Vec<(vk::CommandBufferSubmitInfo, vk::SemaphoreSubmitInfo)> = cmds
                                .iter()
                                .map(|&cb| {
                                    value.set(value.get() + 1);
                                    (vk::CommandBufferSubmitInfo::default().command_buffer(cb), vk::SemaphoreSubmitInfo::default().semaphore(sem).value(value.get()).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS))
                                })
                                .collect();
                            let sis: Vec<vk::SubmitInfo2> = infos.iter().map(|(cbi, ssi)| vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(cbi)).signal_semaphore_infos(std::slice::from_ref(ssi))).collect();
                            let q = c.queue.lock();
                            d.queue_submit2(*q, &sis, fence).map_err(|e| format!("vkQueueSubmit2: {e}"))?;
                        }
                        _ => {
                            value.set(value.get() + 1);
                            c.submit_timeline_on(false, false, &cmds, &[], &[(sem, value.get())], fence)?;
                        }
                    }
                    d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
                    walls.push(t.elapsed().as_secs_f64() * 1e6);
                    d.reset_fences(&[fence]).ok();
                    let mut q = [0u64; 2];
                    d.get_query_pool_results(qp, 0, &mut q, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(|e| format!("query: {e}"))?;
                    ts.push((q[1].wrapping_sub(q[0])) as f64 * period / 1000.0);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                walls.sort_by(|a, b| a.total_cmp(b));
                Ok((ts[ts.len() / 2], walls[walls.len() / 2]))
            };
            let (calls, calls_w) = span(0)?;
            let (subs, subs_w) = span(1)?;
            let (one_sub, one_w) = span(2)?;
            let reference = time_case(K, false, true, false)?;
            let per = |t: f64| (t - reference) / (K - 1) as f64;
            crate::info!(
                "dispatch bench: {K} one-dispatch command buffers behind full barriers, GPU time first to last (wall): {K} calls each signaling {calls:.0} us ({calls_w:.0}; {:.1} us a boundary), one call of {K} signaling submissions {subs:.0} us ({subs_w:.0}; {:.1}), one submission {one_sub:.0} us ({one_w:.0}; {:.1}); one command buffer with barriers between {reference:.0} us",
                per(calls),
                per(subs),
                per(one_sub)
            );
        }
        let one = time_case(1, false, false, false)?;
        crate::info!("dispatch bench: one dispatch alone {one:.1} us");
        for (distinct, barriers, push) in [(false, false, false), (true, false, false), (false, true, false), (true, true, false), (false, false, true), (true, false, true)] {
            let t = time_case(N, distinct, barriers, push)?;
            crate::info!(
                "dispatch bench: {N} dispatches, {} pipeline(s), {}, descriptors {}: {:.0} us ({:.1} us each; {:.1}x one alone; {:.0} us if serial)",
                if distinct { "distinct" } else { "one" },
                if barriers { "a full barrier between" } else { "no barriers" },
                if push { "pushed per dispatch" } else { "bound once" },
                t,
                t / N as f64,
                t / one,
                one * N as f64
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod barrier_bench_tests {
    use super::{BOUNDARIES, Bar, RELOADS};

    /// (VULKAN 12:59Z) Reloads with and without their barriers, from host memory directly and by
    /// a video-memory buffer: each of the four once.
    #[test]
    fn the_reload_rows_cover_barriers_and_staging_once_each() {
        let mut ways: Vec<(bool, bool)> = RELOADS.iter().map(|&(s, b, _)| (s, b)).collect();
        ways.sort_unstable();
        ways.dedup();
        assert_eq!(ways, [(false, false), (false, true), (true, false), (true, true)]);
    }

    /// The rows R2 and VULKAN asked for (12:43-12:44Z): nothing; the boundary as recorded
    /// (closing, then lead, tail and opening); one, two and four global barriers; without host
    /// bits; narrowed, with and without the closing one. Each named once.
    #[test]
    fn the_barrier_rows_price_the_boundary_as_recorded_and_its_variants() {
        let count = |bars: &[Bar], f: fn(&Bar) -> bool| bars.iter().filter(|b| f(b)).count();
        let shape: Vec<(usize, usize, usize)> = BOUNDARIES
            .iter()
            .map(|(bars, _)| (count(bars, |b| matches!(b, Bar::Closing)), count(bars, |b| matches!(b, Bar::Global)), count(bars, |b| matches!(b, Bar::Narrow))))
            .collect();
        assert_eq!(shape, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 3, 0), (0, 1, 0), (0, 2, 0), (0, 4, 0), (0, 3, 0), (0, 0, 3), (1, 0, 3)]);
        // The recorded boundary starts with the closing barrier, as a batch's command buffer ends.
        assert!(matches!(BOUNDARIES[3].0[0], Bar::Closing));
        let mut names: Vec<&str> = BOUNDARIES.iter().map(|(_, n)| *n).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), BOUNDARIES.len());
    }
}
