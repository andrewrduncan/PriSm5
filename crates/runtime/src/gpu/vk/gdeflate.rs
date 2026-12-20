//! B1 APR decompression. All buffers are private to the batch; the compute
//! queue signals a private timeline before the APR worker copies host results.
use super::{Ctx, FreeTracked as _, try_ctx};
use ash::vk;
use dsconfig::zar::BLOCK;
use std::{io, sync::OnceLock};

const STRIDE: usize = BLOCK + 4;
mod small_batch;

pub fn small_batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GDEFLATE_BATCH_SMALL").ok().as_deref() == Some("1"))
}

pub fn small_batch_status() -> (u64, u64, u64, usize, f64) {
    small_batch::status()
}

pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_DECODE").ok().as_deref() == Some("1"))
}

pub fn enabled() -> bool {
    requested() && try_ctx().is_some_and(|c| c.compute.is_some())
}

fn verify() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GDEFLATE_VERIFY").ok().as_deref() == Some("1"))
}

struct Pipeline {
    c: &'static Ctx,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.c.device.destroy_pipeline(self.pipeline, None);
            self.c.device.destroy_pipeline_layout(self.layout, None);
            self.c.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

fn pipeline(c: &'static Ctx) -> Result<&'static Pipeline, String> {
    static PIPE: OnceLock<Result<Pipeline, String>> = OnceLock::new();
    PIPE.get_or_init(|| unsafe {
        let d = &c.device;
        let mut p = Pipeline {
            c,
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        let bindings = [0, 1].map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        p.dsl = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| e.to_string())?;
        let sets = [p.dsl];
        let ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 4,
        }];
        p.layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| e.to_string())?;
        let code = ash::util::read_spv(&mut io::Cursor::new(include_bytes!("gdeflate.spv")))
            .map_err(|e| e.to_string())?;
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .map_err(|e| e.to_string())?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let made = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(p.layout)],
            None,
        );
        d.destroy_shader_module(module, None);
        p.pipeline = made.map_err(|(partial, e)| {
            for pipeline in partial {
                d.destroy_pipeline(pipeline, None);
            }
            e.to_string()
        })?[0];
        Ok(p)
    })
    .as_ref()
    .map_err(Clone::clone)
}

struct Buffer {
    c: &'static Ctx,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}
impl Buffer {
    fn host(c: &'static Ctx, bytes: usize, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        let (buffer, memory, mapped) = c.host_buffer(bytes as u64, usage)?;
        Ok(Self {
            c,
            buffer,
            memory,
            mapped,
        })
    }

    fn device(c: &'static Ctx, bytes: usize) -> Result<Self, String> {
        let (buffer, memory) = c.device_buffer(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        Ok(Self {
            c,
            buffer,
            memory,
            mapped: std::ptr::null_mut(),
        })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                self.c.device.unmap_memory(self.memory);
            }
            self.c.device.destroy_buffer(self.buffer, None);
            self.c.device.free_tracked(self.memory, None);
        }
    }
}

struct Batch {
    c: &'static Ctx,
    descriptors: vk::DescriptorPool,
    commands: vk::CommandPool,
    timeline: vk::Semaphore,
}
impl Drop for Batch {
    fn drop(&mut self) {
        unsafe {
            self.c.device.destroy_semaphore(self.timeline, None);
            self.c.device.destroy_command_pool(self.commands, None);
            self.c
                .device
                .destroy_descriptor_pool(self.descriptors, None);
        }
    }
}

fn valid_batch(tiles: &[&[u8]], out: &[u8]) -> bool {
    !tiles.is_empty()
        && tiles.len() <= 256
        && out.len() == tiles.len() * BLOCK
        && tiles.iter().all(|t| t.len() >= 128 && t.len() <= BLOCK * 2 && t.len() % 4 == 0)
}

fn dispatch(tiles: &[&[u8]], out: &mut [u8], check: bool) -> Result<(), String> {
    if !valid_batch(tiles, out) {
        return Err("invalid GDeflate batch".into());
    }
    // All APR readers submit to the same compute queue. Finish one private
    // batch before allocating another so concurrent read-ahead cannot
    // multiply device scratch and host-visible buffers by worker count.
    static BATCH_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _batch = BATCH_LOCK.lock();
    let c = try_ctx().ok_or("Vulkan not initialized")?;
    let q = c.compute.as_ref().ok_or("no async compute queue")?;
    if unsafe { c.instance.get_physical_device_features(c.pdev) }.shader_int64 == 0 {
        return Err("device lacks shaderInt64".into());
    }
    let p = pipeline(c)?;
    let d = &c.device;
    let header = tiles.len() * 8;
    let input_len = header + tiles.iter().map(|t| t.len()).sum::<usize>();
    let output_len = tiles.len() * STRIDE;
    let input = Buffer::host(c, input_len, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    // Back references stay in device-local memory. Copy the completed tile
    // batch to coherent host memory once for B1.
    let scratch = Buffer::device(c, output_len)?;
    let output = Buffer::host(c, output_len, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mut batch = Batch {
        c,
        descriptors: vk::DescriptorPool::null(),
        commands: vk::CommandPool::null(),
        timeline: vk::Semaphore::null(),
    };
    unsafe {
        std::ptr::write_bytes(output.mapped, 0, output_len);
        let input_bytes = std::slice::from_raw_parts_mut(input.mapped, input_len);
        let mut offset = header;
        for (i, tile) in tiles.iter().enumerate() {
            input_bytes[i * 8..i * 8 + 4].copy_from_slice(&((offset / 4) as u32).to_le_bytes());
            input_bytes[i * 8 + 4..i * 8 + 8]
                .copy_from_slice(&((tile.len() / 4) as u32).to_le_bytes());
            input_bytes[offset..offset + tile.len()].copy_from_slice(tile);
            offset += tile.len();
        }
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 2,
        }];
        batch.descriptors = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(|e| e.to_string())?;
        let layouts = [p.dsl];
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(batch.descriptors)
                    .set_layouts(&layouts),
            )
            .map_err(|e| e.to_string())?[0];
        let ib = [vk::DescriptorBufferInfo::default()
            .buffer(input.buffer)
            .range(input_len as u64)];
        let ob = [vk::DescriptorBufferInfo::default()
            .buffer(scratch.buffer)
            .range(output_len as u64)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&ib),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&ob),
        ];
        d.update_descriptor_sets(&writes, &[]);
        batch.commands = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(q.family),
                None,
            )
            .map_err(|e| e.to_string())?;
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(batch.commands)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(|e| e.to_string())?[0];
        let mut timeline =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        batch.timeline = d
            .create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                None,
            )
            .map_err(|e| e.to_string())?;
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .map_err(|e| e.to_string())?;
        d.cmd_fill_buffer(cmd, scratch.buffer, 0, output_len as u64, 0);
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        );
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
        d.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            p.layout,
            0,
            &[set],
            &[],
        );
        d.cmd_push_constants(
            cmd,
            p.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &(tiles.len() as u32).to_ne_bytes(),
        );
        d.cmd_dispatch(cmd, tiles.len() as u32, 1, 1);
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        );
        d.cmd_copy_buffer(
            cmd,
            scratch.buffer,
            output.buffer,
            &[vk::BufferCopy::default().size(output_len as u64)],
        );
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        );
        d.end_command_buffer(cmd).map_err(|e| e.to_string())?;
        c.submit_timeline_on(
            false,
            true,
            &[cmd],
            &[],
            &[(batch.timeline, 1)],
            vk::Fence::null(),
        )?;
        if let Err(e) = d.wait_semaphores(
            &vk::SemaphoreWaitInfo::default()
                .semaphores(&[batch.timeline])
                .values(&[1]),
            u64::MAX,
        ) {
            // A failed host wait does not establish completion. On non-device
            // loss, drain this queue before freeing any submitted resources.
            if e != vk::Result::ERROR_DEVICE_LOST {
                let queue = q.queue.lock();
                if d.queue_wait_idle(*queue).is_err() {
                    // Completion is unknown. Retain the submitted objects.
                    std::mem::forget(batch);
                    std::mem::forget(input);
                    std::mem::forget(scratch);
                    std::mem::forget(output);
                }
            }
            return Err(e.to_string());
        }
        let bytes = std::slice::from_raw_parts(output.mapped, output_len);
        for (i, tile) in tiles.iter().enumerate() {
            let result = &bytes[i * STRIDE..(i + 1) * STRIDE];
            if result[..4] != 1u32.to_le_bytes() {
                return Err("unsupported or invalid GPU tile".into());
            }
            if check {
                let mut cpu = vec![0; BLOCK];
                dsconfig::gdeflate::decode(tile, &mut cpu).map_err(|e| e.to_string())?;
                if cpu != result[4..] {
                    return Err(format!("GDeflate GPU/CPU mismatch at tile {i}"));
                }
            }
        }
        for (result, dest) in bytes.chunks_exact(STRIDE).zip(out.chunks_exact_mut(BLOCK)) {
            dest.copy_from_slice(&result[4..]);
        }
    }
    Ok(())
}

pub fn decode(tiles: &[&[u8]], out: &mut [u8]) -> io::Result<()> {
    if small_batch_enabled() && tiles.len() <= small_batch::MAX_TILES {
        return small_batch::submit(tiles, out);
    }
    dispatch(tiles, out, verify()).map_err(|e| {
        crate::warn!("GDeflate GPU batch failed, retrying on CPU: {e}");
        io::Error::other(e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Benchmark real GDB1 tile samples with four synchronized APR-like
    /// workers, including collector copies and CPU fallbacks. Process CPU
    /// time includes the collector and Vulkan driver threads; output equality
    /// is checked outside the measured interval.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires Vulkan, DS_GPU_DECODE=1 DS_GDEFLATE_BATCH_SMALL=1 and DS_GDEFLATE_CORPUS=path"]
    fn sampled_small_read_cost() {
        use std::sync::Barrier;
        use std::time::Instant;
        fn cpu_ms() -> f64 {
            let mut clock = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut clock) }, 0);
            clock.tv_sec as f64 * 1000.0 + clock.tv_nsec as f64 / 1e6
        }
        let corpus = std::fs::read(std::env::var_os("DS_GDEFLATE_CORPUS").unwrap()).unwrap();
        assert_eq!(&corpus[..4], b"GDB1");
        let count = u32::from_le_bytes(corpus[4..8].try_into().unwrap()) as usize;
        let mut rest = &corpus[8..];
        let mut tiles = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            tiles.push(&rest[4..4 + len]);
            rest = &rest[4 + len..];
        }
        assert!(rest.is_empty() && count >= 128 && count % 128 == 0);
        super::super::init().unwrap();
        assert!(enabled() && small_batch_enabled() && !verify());
        // Warm the pipeline outside the measurements.
        dispatch(&tiles[..4], &mut vec![0; BLOCK * 4], true).unwrap();
        let mut expected = vec![0; count * BLOCK];
        let mut output = vec![0; count * BLOCK];
        let worker_tiles = count / 4;
        for request_tiles in [1, 4, 8, 32] {
            for gpu in [false, true] {
                let target = if gpu { &mut output } else { &mut expected };
                let barrier = Barrier::new(4);
                let before = small_batch::status();
                let start_cpu = cpu_ms();
                let start = Instant::now();
                let offloaded: usize = std::thread::scope(|scope| {
                    let mut workers = Vec::new();
                    for (input, out) in tiles.chunks_exact(worker_tiles).zip(target.chunks_exact_mut(worker_tiles * BLOCK)) {
                        let barrier = &barrier;
                        workers.push(scope.spawn(move || {
                            let mut offloaded = 0;
                            for (batch, dest) in input.chunks_exact(request_tiles).zip(out.chunks_exact_mut(request_tiles * BLOCK)) {
                                barrier.wait();
                                let handled = gpu && if request_tiles == 32 {
                                    dispatch(batch, dest, false).is_ok()
                                } else {
                                    decode(batch, dest).is_ok()
                                };
                                if handled {
                                    offloaded += batch.len();
                                } else {
                                    for (tile, chunk) in batch.iter().zip(dest.chunks_exact_mut(BLOCK)) {
                                        dsconfig::gdeflate::decode(tile, chunk).unwrap();
                                    }
                                }
                            }
                            offloaded
                        }));
                    }
                    workers.into_iter().map(|worker| worker.join().unwrap()).sum()
                });
                let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
                let process_ms = cpu_ms() - start_cpu;
                let after = small_batch::status();
                println!("sampled tiles={count} request_tiles={request_tiles} gpu={gpu} wall_ms={wall_ms:.2} cpu_ms={process_ms:.2} offloaded={offloaded} batches={} collector_tiles={} fallbacks={}", after.0 - before.0, after.1 - before.1, after.2 - before.2);
                if gpu {
                    assert!(output == expected, "GPU/CPU sample output mismatch for {request_tiles}-tile reads");
                    assert!(offloaded > 0);
                    assert_eq!(after.3, 0);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Vulkan async compute queue; run under GPU lock with DS_GPU_DECODE=1"]
    fn gpu_cpu_equality() {
        super::super::init().unwrap();
        let mut seed = 42u32;
        let random: Vec<_> = (0..BLOCK)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        let data = [
            vec![7; BLOCK],
            (0..BLOCK).map(|i| ((i / 64) ^ (i % 16)) as u8).collect(),
            random,
        ];
        let packed: Vec<_> = data
            .iter()
            .map(|d| dsconfig::gdeflate::encode(d).unwrap())
            .collect();
        let tiles: Vec<_> = packed.iter().map(Vec::as_slice).collect();
        let mut output = vec![0; BLOCK * tiles.len()];
        dispatch(&tiles, &mut output, true).unwrap();
        for (chunk, expected) in output.chunks_exact(BLOCK).zip(data) {
            assert_eq!(chunk, expected);
        }
    }

    #[test]
    #[ignore = "requires Vulkan async compute queue, DS_GPU_DECODE=1 and DS_IO_DETAIL=1"]
    fn apr_host_archive_uses_gpu() {
        use dsconfig::zar::{Archive, Source};
        super::super::init().unwrap();
        let dir = std::env::temp_dir().join(format!("apr-gdeflate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("game");
        std::fs::create_dir_all(&src).unwrap();
        let expected: Vec<_> = (0..40 * BLOCK).map(|i| ((i / 64) ^ (i % 16)) as u8).collect();
        std::fs::write(src.join("asset.bin"), &expected).unwrap();
        let archive = dir.join("game.zar");
        dsconfig::convert::convert_with_gdeflate(&Source::open(&src).unwrap(), &archive, 2, true, &|_, _, _| true).unwrap();
        let a = Archive::open(&archive).unwrap();
        let node = a.lookup("asset.bin").unwrap();
        let Archive::Zar(zar) = &a else { panic!("expected .zar") };
        assert!(zar.has_gdeflate_blocks(node, 0, expected.len()));
        dsconfig::zar::take_thread_costs();
        let mut out = vec![0; expected.len()];
        assert_eq!(crate::hle::kernel::fs::read_archive_apr_host(&a, node, &mut out, 0).unwrap(), out.len());
        assert_eq!(out, expected);
        let gpu_bytes: u64 = dsconfig::zar::take_thread_costs().iter().map(|(_, costs)| costs[9]).sum();
        assert!(gpu_bytes > 0, "no GDeflate GPU output was recorded");
        drop(a);
        std::fs::remove_dir_all(dir).unwrap();
    }


    #[test]
    #[ignore = "requires Vulkan async compute, DS_GPU_DECODE=1 DS_GDEFLATE_BATCH_SMALL=1 DS_IO_DETAIL=1"]
    fn apr_small_archive_reads_use_gpu() {
        use dsconfig::zar::{Archive, Source};
        super::super::init().unwrap();
        assert!(small_batch_enabled());
        let dir = std::env::temp_dir().join(format!("apr-small-gdeflate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src = dir.join("game");
        std::fs::create_dir_all(&src).unwrap();
        let expected: Vec<_> = (0..40 * BLOCK).map(|i| ((i / 64) ^ (i % 16)) as u8).collect();
        std::fs::write(src.join("asset.bin"), &expected).unwrap();
        let archive = dir.join("game.zar");
        dsconfig::convert::convert_with_gdeflate(&Source::open(&src).unwrap(), &archive, 2, true, &|_, _, _| true).unwrap();
        let a = Archive::open(&archive).unwrap();
        let node = a.lookup("asset.bin").unwrap();
        let Archive::Zar(zar) = &a else { panic!("expected .zar") };
        let at = (3 * BLOCK) as u64;
        assert!(zar.has_gdeflate_blocks(node, at, 2 * BLOCK));
        dsconfig::zar::take_thread_costs();
        let mut out = vec![0; 2 * BLOCK];
        assert_eq!(crate::hle::kernel::fs::read_archive_apr_host(&a, node, &mut out, at).unwrap(), out.len());
        assert_eq!(out, expected[at as usize..at as usize + out.len()]);
        let gpu_bytes: u64 = dsconfig::zar::take_thread_costs().iter().map(|(_, costs)| costs[9]).sum();
        assert_eq!(gpu_bytes, 2 * BLOCK as u64);
        // A lone partial tile falls back immediately, then its cache entry
        // serves the next slice without another CPU or GPU decode.
        let at = (6 * BLOCK + 123) as u64;
        assert!(zar.has_gdeflate_data(node, at, 8192));
        assert!(!zar.has_gdeflate_blocks(node, at, 8192));
        let mut out = vec![0; 8192];
        assert_eq!(crate::hle::kernel::fs::read_archive_apr_host(&a, node, &mut out, at).unwrap(), out.len());
        assert_eq!(out, expected[at as usize..at as usize + out.len()]);
        let costs = dsconfig::zar::take_thread_costs();
        assert_eq!(costs.iter().map(|(_, c)| c[7]).sum::<u64>(), BLOCK as u64);
        assert_eq!(crate::hle::kernel::fs::read_archive_apr_host(&a, node, &mut out, at + 1).unwrap(), out.len());
        assert_eq!(out, expected[at as usize + 1..at as usize + 1 + out.len()]);
        let costs = dsconfig::zar::take_thread_costs();
        assert_eq!(costs.iter().map(|(_, c)| c[7] + c[9]).sum::<u64>(), 0);
        drop(a);
        std::fs::remove_dir_all(dir).unwrap();
    }

}
