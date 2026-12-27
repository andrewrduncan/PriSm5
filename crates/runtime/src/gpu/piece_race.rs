//! Timestamped isolated shader-piece races. No title or translated-program state.
use super::vk::{ctx, FreeTracked};
use ash::vk;
use rdna::kernels::races::{self, Bounds, Piece};

/// Invoked only by `DS_PIECE_RACE=1 prism5 --dispatch-bench`.
pub(super) fn run() -> Result<(), String> {
    if let Some(dir) = std::env::var_os("DS_RACE_COUNTER_DIR") {
        countercheck(std::path::Path::new(&dir))?;
        if std::env::var("DS_RACE_COUNTER_ONLY").ok().as_deref() == Some("1") {
            return Ok(());
        }
    }
    let piece = match std::env::var("DS_RACE_PIECE").ok().as_deref() {
        None | Some("span") => Piece::Span,
        Some("directory") => Piece::Directory,
        _ => return Err("DS_RACE_PIECE must be span or directory".into()),
    };
    let (piece_name, biased_mask) = match piece {
        Piece::Span => ("span_bounds", 0x1f_ffff_ffffu64),
        Piece::Directory => (
            "directory_bounds",
            rdna::translate::PT_SPACE.next_power_of_two() - 1,
        ),
    };
    let c = ctx();
    let d = &c.device;
    let iterations = match std::env::var("DS_RACE_ITERS") {
        Ok(v) => v
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=16384).contains(n))
            .ok_or("DS_RACE_ITERS must be 1..16384")?,
        Err(_) => 4096,
    };
    const MAX_GROUPS: u32 = 64;
    let bytes = MAX_GROUPS as u64 * races::RACE_LOCAL as u64 * 4 * 8;
    let (buffer, memory, mapped) = c.host_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
    )?;
    // host_buffer gives coherent memory. Read only after its dispatch fence signals.
    unsafe {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| e.to_string())?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(16)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| e.to_string())?;
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
        }];
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(|e| e.to_string())?;
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )
            .map_err(|e| e.to_string())?[0];
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(bytes)];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)],
            &[],
        );
        let command_pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(c.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .map_err(|e| e.to_string())?;
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .command_buffer_count(1),
            )
            .map_err(|e| e.to_string())?[0];
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| e.to_string())?;
        let queries = d
            .create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
            .map_err(|e| e.to_string())?;
        let period = c
            .instance
            .get_physical_device_properties(c.pdev)
            .limits
            .timestamp_period as f64;
        println!("race_parameters iterations={iterations} local={} bulk_groups={MAX_GROUPS} pieces_per_iteration={}", races::RACE_LOCAL, races::RACE_STEPS);
        println!("piece,mode,groups,mask,round,variant,raw_ns,empty_ns,ns_per_piece,checksum");
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos() as u32;
        for dependent in [true, false] {
            let mode = if dependent { "latency" } else { "throughput" };
            let mut pipelines = Vec::new();
            for variant in [Bounds::Empty, Bounds::Relative64, Bounds::High32] {
                let code = races::bounds(variant, dependent, piece);
                let module = d
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                    .map_err(|e| e.to_string())?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let ci = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)
                    .flags(super::pstats::flags());
                let pipeline = d
                    .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
                    .map_err(|(_, e)| e.to_string())?[0];
                d.destroy_shader_module(module, None);
                super::pstats::report(pipeline, &format!("race-{piece_name}-{mode}-{variant:?}"));
                pipelines.push(pipeline);
            }
            for groups in [if dependent { 1 } else { MAX_GROUPS }] {
                let threads = groups * races::RACE_LOCAL;
                let words = threads as usize * 4;
                for mask in [biased_mask, u64::MAX] {
                    for round in 0..24u32 {
                        let seed = nonce.wrapping_add(round.wrapping_mul(747796405));
                        let mut results = Vec::new();
                        for (index, &pipeline) in pipelines.iter().enumerate() {
                            // Fresh sentinels expose omitted stores and stale output reuse.
                            std::ptr::write_bytes(mapped, 0xa5, words * 8);
                            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                                .map_err(|e| e.to_string())?;
                            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                                .map_err(|e| e.to_string())?;
                            d.cmd_reset_query_pool(cmd, queries, 0, 2);
                            let before = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                            d.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::HOST,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[before],
                                &[],
                                &[],
                            );
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                            d.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                layout,
                                0,
                                &[set],
                                &[],
                            );
                            let mut pcs = Vec::new();
                            pcs.extend(iterations.to_le_bytes());
                            pcs.extend(seed.to_le_bytes());
                            pcs.extend(mask.to_le_bytes());
                            d.cmd_push_constants(
                                cmd,
                                layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &pcs,
                            );
                            // Let each variant reach a working clock before measuring it.
                            // A different warm-up seed and a transfer fill prevent its stores
                            // from satisfying the correctness check of the timed dispatch.
                            let mut warm = Vec::new();
                            warm.extend((iterations * 128).to_le_bytes());
                            warm.extend((seed ^ 0x5a5a5a5a).to_le_bytes());
                            warm.extend(mask.to_le_bytes());
                            d.cmd_push_constants(
                                cmd,
                                layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &warm,
                            );
                            d.cmd_dispatch(cmd, groups, 1, 1);
                            let to_fill = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                            d.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &[to_fill],
                                &[],
                                &[],
                            );
                            d.cmd_fill_buffer(cmd, buffer, 0, words as u64 * 8, 0xa5a5a5a5);
                            let to_compute = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                            d.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[to_compute],
                                &[],
                                &[],
                            );
                            d.cmd_push_constants(
                                cmd,
                                layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &pcs,
                            );
                            // TOP_OF_PIPE alone need not wait for the earlier warm-up.
                            // Drain it and the sentinel fill before the start timestamp.
                            d.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::ALL_COMMANDS,
                                vk::PipelineStageFlags::ALL_COMMANDS,
                                vk::DependencyFlags::empty(),
                                &[],
                                &[],
                                &[],
                            );
                            d.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::TOP_OF_PIPE,
                                queries,
                                0,
                            );
                            d.cmd_dispatch(cmd, groups, 1, 1);
                            d.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                queries,
                                1,
                            );
                            let after = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(vk::AccessFlags::HOST_READ);
                            d.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::HOST,
                                vk::DependencyFlags::empty(),
                                &[after],
                                &[],
                                &[],
                            );
                            d.end_command_buffer(cmd).map_err(|e| e.to_string())?;
                            c.submit(cmd, &[], &[], fence)?;
                            d.wait_for_fences(&[fence], true, 10_000_000_000)
                                .map_err(|e| e.to_string())?;
                            d.reset_fences(&[fence]).map_err(|e| e.to_string())?;
                            let mut timestamps = [0u64; 2];
                            d.get_query_pool_results(
                                queries,
                                0,
                                &mut timestamps,
                                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                            )
                            .map_err(|e| e.to_string())?;
                            let output =
                                std::slice::from_raw_parts(mapped.cast::<u64>(), words).to_vec();
                            // Full CPU oracle on the first pair; boundary and scattered samples
                            // thereafter, plus complete A/B equality on every dispatch.
                            for id in 0..threads {
                                if round == 0 || id < 8 || id + 8 >= threads || id % 257 == 0 {
                                    let expected = races::reference(
                                        id,
                                        seed,
                                        mask,
                                        iterations,
                                        dependent,
                                        index == 0,
                                        piece,
                                    );
                                    if output[id as usize * 4..id as usize * 4 + 4] != expected {
                                        return Err(format!("{mode} groups={groups} round={round} variant={index} lane={id}: {:?} != {expected:?}", &output[id as usize * 4..id as usize * 4 + 4]));
                                    }
                                }
                            }
                            let ns = timestamps[1].wrapping_sub(timestamps[0]) as f64 * period;
                            results.push((ns, output));
                        }
                        if results[1].1 != results[2].1 {
                            return Err(format!(
                                "bounds A/B mismatch: {mode} groups={groups} round={round}"
                            ));
                        }
                        if round < 4 {
                            continue;
                        }
                        let denominator = (iterations * races::RACE_STEPS) as f64
                            * if dependent { 1.0 } else { threads as f64 };
                        for index in 1..3 {
                            let checksum = results[index]
                                .1
                                .iter()
                                .fold(0u64, |a, &b| a.wrapping_add(b));
                            println!("{piece_name},{mode},{groups},{mask:016x},{},{},{:.3},{:.3},{:.8},{checksum:016x}", round-4, if index == 1 { "relative64" } else { "high32" }, results[index].0, results[0].0, (results[index].0-results[0].0)/denominator);
                        }
                    }
                }
            }
            for pipeline in pipelines {
                d.destroy_pipeline(pipeline, None);
            }
        }
        d.destroy_query_pool(queries, None);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(command_pool, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.unmap_memory(memory);
        d.destroy_buffer(buffer, None);
        d.free_tracked(memory, None);
    }
    Ok(())
}

/// Compile exact saved compute specs without executing them or opening a game.
fn countercheck(dir: &std::path::Path) -> Result<(), String> {
    let output =
        std::env::var_os("DS_RACE_COUNTER_OUT").ok_or("DS_RACE_COUNTER_OUT is required")?;
    let output = std::path::PathBuf::from(output);
    std::fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let mut specs: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "spec"))
        .collect();
    specs.sort();
    if specs.len() != 3 {
        return Err("countercheck requires exactly three saved specs".into());
    }
    for file in specs {
        let name = file
            .file_stem()
            .and_then(|v| v.to_str())
            .ok_or("bad saved spec name")?;
        let hash = u64::from_str_radix(name, 16).map_err(|e| e.to_string())?;
        let bytes = std::fs::read(file.with_extension("bin")).map_err(|e| e.to_string())?;
        if bytes.len() % 4 != 0 {
            return Err("unaligned saved code".into());
        }
        let code: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let text = std::fs::read_to_string(&file).map_err(|e| e.to_string())?;
        let mut spec =
            rdna::translate::Spec::from_words(text.trim()).ok_or("invalid saved spec")?;
        super::shaders::apply_modes(&mut spec, hash);
        let translated = super::shaders::translate_code_unkept(&code, hash, spec)?;
        let spirv = translated.spirv();
        std::fs::write(
            output.join(format!("{name}.spv")),
            spirv
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| e.to_string())?;
        println!(
            "countercheck code={name} key={:016x} words={}",
            translated.key,
            spirv.len()
        );
        super::exec::bench_compute_pipeline(&translated)?;
    }
    Ok(())
}
