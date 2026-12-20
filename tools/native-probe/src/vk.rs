//! Minimal Vulkan compute runner on RADV: one pipeline, push constants, buffer device address.
use ash::vk;
use std::ffi::CStr;

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub qfamily: u32,
    pub pool: vk::CommandPool,
    pub name: String,
    pub driver: String,
    pub ts_period_ns: f32,
    pub render_minor: i64,
}

pub struct Kernel {
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub push_size: u32,
}

fn vkerr(what: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |e| format!("{what}: {e:?}")
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        Self::new_with_timeline(false)
    }

    pub fn new_with_timeline(timeline: bool) -> Result<Gpu, String> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .map_err(vkerr("create_instance"))?;
            let mut chosen = None;
            let requested = std::env::var("NATIVE_GPU").ok();
            for pd in instance.enumerate_physical_devices().map_err(vkerr("enumerate"))? {
                let mut drv = vk::PhysicalDeviceDriverProperties::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
                instance.get_physical_device_properties2(pd, &mut p2);
                let props = p2.properties;
                drop(p2);
                if drv.driver_id == vk::DriverId::MESA_RADV {
                    let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
                    if requested.as_ref().is_some_and(|s| !name.contains(s)) {
                        continue;
                    }
                    let extensions = instance.enumerate_device_extension_properties(pd).map_err(vkerr("device extensions"))?;
                    if !extensions.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::physical_device_drm::NAME) {
                        continue;
                    }
                    let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
                    instance.get_physical_device_properties2(pd, &mut p2);
                    if drm.has_render == 0 {
                        continue;
                    }
                    let info = CStr::from_ptr(drv.driver_info.as_ptr()).to_string_lossy().into_owned();
                    let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                    if chosen.as_ref().is_none_or(|(_, _, _, _, _, best_discrete)| discrete && !best_discrete) {
                        chosen = Some((pd, name, info, props.limits.timestamp_period, drm.render_minor, discrete));
                    }
                }
            }
            let (pdev, name, driver, ts_period_ns, render_minor, _) = chosen.ok_or("no matching RADV device with a render node")?;
            let qfamily = instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or("no compute queue")? as u32;
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfamily).queue_priorities(&prio)];
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).timeline_semaphore(timeline);
            let f10 = vk::PhysicalDeviceFeatures::default().shader_int64(true);
            let mut exts = vec![ash::khr::external_memory_fd::NAME.as_ptr(), ash::ext::external_memory_dma_buf::NAME.as_ptr()];
            if timeline {
                exts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
            }
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_features(&f10)
                .enabled_extension_names(&exts)
                .push_next(&mut f12);
            let device = instance.create_device(pdev, &dci, None).map_err(vkerr("create_device"))?;
            let queue = device.get_device_queue(qfamily, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(qfamily)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(vkerr("command pool"))?;
            Ok(Gpu { entry, instance, pdev, device, queue, qfamily, pool, name, driver, ts_period_ns, render_minor })
        }
    }

    pub fn kernel(&self, spirv: &[u8], push_size: u32) -> Result<Kernel, String> {
        unsafe {
            let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(vkerr("shader module"))?;
            let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_size)];
            let layout = self
                .device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None)
                .map_err(vkerr("pipeline layout"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let pipeline = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
                .map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0];
            self.device.destroy_shader_module(module, None);
            Ok(Kernel { layout, pipeline, push_size })
        }
    }

    /// Records one dispatch (plus a shader-write -> host-read barrier), submits and waits.
    /// Returns the GPU time of the dispatch in ns from timestamps.
    pub fn dispatch(&self, k: &Kernel, push: &[u8], groups: u32, reps: u32) -> Result<f64, String> {
        unsafe {
            let d = &self.device;
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1),
                )
                .map_err(vkerr("alloc cb"))?[0];
            let qp = d
                .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)
                .map_err(vkerr("query pool"))?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(vkerr("begin"))?;
            d.cmd_reset_query_pool(cb, qp, 0, 2);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            for _ in 0..reps.max(1) {
                d.cmd_dispatch(cb, groups, 1, 1);
            }
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
            d.end_command_buffer(cb).map_err(vkerr("end"))?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vkerr("fence"))?;
            let cbs = [cb];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(vkerr("submit"))?;
            d.wait_for_fences(&[fence], true, 10_000_000_000).map_err(vkerr("wait"))?;
            let mut ts = [0u64; 2];
            d.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                .map_err(vkerr("query results"))?;
            d.destroy_fence(fence, None);
            d.destroy_query_pool(qp, None);
            d.free_command_buffers(self.pool, &cbs);
            Ok((ts[1] - ts[0]) as f64 * self.ts_period_ns as f64)
        }
    }

    /// Export a timeline semaphore as an opaque DRM syncobj fd for the native CS queue.
    pub fn timeline(&self) -> Result<(vk::Semaphore, i32), String> {
        unsafe {
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let semaphore = self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind).push_next(&mut export), None)
                .map_err(vkerr("create timeline semaphore"))?;
            let ext = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
            let fd = ext.get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)).map_err(vkerr("export timeline semaphore"))?;
            Ok((semaphore, fd))
        }
    }

    /// BDA dispatch ordered by a shared timeline. No CPU fence wait between APIs.
    pub fn enqueue_timeline(&self, k: &Kernel, push: &[u8], groups: u32, semaphore: vk::Semaphore,
                            wait: Option<u64>, signal: u64) -> Result<vk::CommandBuffer, String> {
        unsafe {
            let d = &self.device;
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))
                .map_err(vkerr("timeline command buffer"))?[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(vkerr("timeline begin"))?;
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            d.cmd_dispatch(cb, groups, 1, 1);
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
            d.end_command_buffer(cb).map_err(vkerr("timeline end"))?;
            let signals = [semaphore];
            let values = [signal];
            let waits = wait.map(|_| [semaphore]);
            let wait_values = wait.map(|value| [value]);
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let cbs = [cb];
            let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
            let mut submit = vk::SubmitInfo::default().command_buffers(&cbs).signal_semaphores(&signals);
            if let (Some(waits), Some(wait_values)) = (&waits, &wait_values) {
                timeline = timeline.wait_semaphore_values(wait_values);
                submit = submit.wait_semaphores(waits).wait_dst_stage_mask(&stages);
            }
            submit = submit.push_next(&mut timeline);
            d.queue_submit(self.queue, &[submit], vk::Fence::null()).map_err(vkerr("timeline submit"))?;
            Ok(cb)
        }
    }

    pub fn wait_timeline(&self, semaphore: vk::Semaphore, value: u64) -> Result<(), String> {
        unsafe {
            self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[semaphore]).values(&[value]), 10_000_000_000)
                .map_err(vkerr("timeline wait"))
        }
    }

    /// A RADV buffer with a device address, to show where RADV places its own allocations.
    pub fn radv_buffer_va(&self, size: u64) -> Result<u64, String> {
        unsafe {
            let d = &self.device;
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                    None,
                )
                .map_err(vkerr("buffer"))?;
            let req = d.get_buffer_memory_requirements(buf);
            let mt = req.memory_type_bits.trailing_zeros();
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = d
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut fl), None)
                .map_err(vkerr("alloc"))?;
            d.bind_buffer_memory(buf, mem, 0).map_err(vkerr("bind"))?;
            let va = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            std::mem::forget((buf, mem)); // kept for the process lifetime
            Ok(va)
        }
    }

    /// Imports a dma-buf into Vulkan (RADV then holds the BO in its global BO list). Takes the fd.
    pub fn import_dmabuf(&self, fd: i32, size: u64) -> Result<vk::DeviceMemory, String> {
        unsafe {
            let fdd = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
            let mut props = vk::MemoryFdPropertiesKHR::default();
            fdd.get_memory_fd_properties(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, fd, &mut props)
                .map_err(vkerr("fd props"))?;
            let mt = props.memory_type_bits.trailing_zeros();
            let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT).fd(fd);
            self.device
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(mt).push_next(&mut imp), None)
                .map_err(vkerr("import dmabuf"))
        }
    }
}
