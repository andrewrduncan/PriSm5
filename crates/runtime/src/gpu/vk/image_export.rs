//! Dedicated exportable guest colour images, for the experimental native handoff.
use super::Ctx;
use crate::gpu::slab::{self, Mem};
use ash::vk;
use std::ffi::{CStr, c_char};
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static MADE: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static EXPORTED: AtomicU64 = AtomicU64::new(0);
static NATIVE_WRITES: AtomicU64 = AtomicU64::new(0);

pub(super) fn device_extensions(instance: &ash::Instance, pdev: vk::PhysicalDevice, vendor: u32, has: &dyn Fn(&CStr) -> bool, enabled: &mut Vec<*const c_char>) -> bool {
    if vendor != 0x1002 || std::env::var("DS_IMAGE_EXPORT").ok().as_deref() != Some("1") {
        return false;
    }
    let required = [ash::khr::external_memory_fd::NAME, ash::ext::external_memory_dma_buf::NAME, ash::ext::image_drm_format_modifier::NAME, ash::khr::external_semaphore_fd::NAME];
    if !required.iter().all(|name| has(name)) {
        crate::warn!("image export: device lacks external memory, modifier or semaphore extensions");
        return false;
    }
    // OPAQUE_FD is a DRM syncobj on RADV. Do not expose an fd with another driver's ABI.
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    unsafe { instance.get_physical_device_properties2(pdev, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut driver)) };
    if driver.driver_id != vk::DriverId::MESA_RADV {
        return false;
    }
    let mut timeline = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD).push_next(&mut timeline);
    let mut props = vk::ExternalSemaphoreProperties::default();
    unsafe { instance.get_physical_device_external_semaphore_properties(pdev, &info, &mut props) };
    if !props.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE) {
        crate::warn!("image export: external timeline semaphores are unavailable");
        return false;
    }
    for name in required {
        if !enabled.iter().any(|&p| unsafe { CStr::from_ptr(p) } == name) {
            enabled.push(name.as_ptr());
        }
    }
    true
}

/// Prefer the non-DCC gfx11 64 KB R_X layout used by the native colour path, then linear.
/// Neither a multi-plane modifier nor an undocumented swizzle is admitted.
fn priority(modifier: u64, planes: u32) -> Option<u32> {
    if planes != 1 {
        return None;
    }
    if modifier >> 56 == 2 && modifier & 0xff == 4 && (modifier >> 8) & 0x1f == 27 && (modifier >> 13) & 1 == 0 {
        Some(0)
    } else if modifier == 0 {
        Some(1)
    } else {
        None
    }
}

fn supported(c: &Ctx, ci: &vk::ImageCreateInfo<'_>, modifier: u64) -> bool {
    let families = [c.queue_family, c.compute.as_ref().map_or(c.queue_family, |q| q.family)];
    let mut drm = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default().drm_format_modifier(modifier).sharing_mode(ci.sharing_mode);
    if ci.sharing_mode == vk::SharingMode::CONCURRENT {
        drm = drm.queue_family_indices(&families);
    }
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let info = vk::PhysicalDeviceImageFormatInfo2::default().format(ci.format).ty(ci.image_type).tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT).usage(ci.usage).flags(ci.flags).push_next(&mut drm).push_next(&mut external);
    let mut props = vk::ExternalImageFormatProperties::default();
    let mut out = vk::ImageFormatProperties2::default().push_next(&mut props);
    if unsafe { c.instance.get_physical_device_image_format_properties2(c.pdev, &info, &mut out) }.is_err() {
        return false;
    }
    let limits = out.image_format_properties;
    props.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        && props.external_memory_properties.compatible_handle_types.contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        && limits.max_extent.width >= ci.extent.width && limits.max_extent.height >= ci.extent.height
        && limits.max_array_layers >= ci.array_layers && limits.max_mip_levels >= ci.mip_levels
        && limits.sample_counts.contains(ci.samples)
}

pub fn create(c: &Ctx, ci: &vk::ImageCreateInfo<'_>) -> Option<(vk::Image, Mem, u64)> {
    let result = create_inner(c, ci);
    match result {
        Ok((image, mem, modifier)) => {
            let count = MADE.fetch_add(1, Relaxed) + 1;
            if count <= 8 {
                crate::info!("image export: dedicated colour image {}x{}x{} {:?}, modifier {modifier:#x}, {} bytes", ci.extent.width, ci.extent.height, ci.array_layers, ci.format, mem.bytes());
            }
            Some((image, mem, mem.bytes()))
        }
        Err(why) => {
            if FALLBACK.fetch_add(1, Relaxed) < 8 {
                crate::info!("image export: using ordinary colour image: {why}");
            }
            None
        }
    }
}

fn create_inner(c: &Ctx, ci: &vk::ImageCreateInfo<'_>) -> Result<(vk::Image, Mem, u64), String> {
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    unsafe { c.instance.get_physical_device_format_properties2(c.pdev, ci.format, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let mut entries = vec![vk::DrmFormatModifierPropertiesEXT::default(); list.drm_format_modifier_count as usize];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut entries);
    unsafe { c.instance.get_physical_device_format_properties2(c.pdev, ci.format, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let count = list.drm_format_modifier_count as usize;
    entries.truncate(count);
    let mut modifiers: Vec<_> = entries.iter().filter_map(|p| priority(p.drm_format_modifier, p.drm_format_modifier_plane_count).map(|rank| (rank, p.drm_format_modifier))).collect();
    modifiers.sort_unstable();
    let modifier = modifiers.into_iter().map(|(_, m)| m).find(|&m| supported(c, ci, m)).ok_or("no supported single-plane colour modifier")?;
    let mods = [modifier];
    let mut drm = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&mods);
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let info = (*ci).tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT).push_next(&mut drm).push_next(&mut external);
    let image = unsafe { c.device.create_image(&info, None) }.map_err(|e| format!("modifier image: {e}"))?;
    let req = unsafe { c.device.get_image_memory_requirements(image) };
    c.note_image_bits(req.memory_type_bits);
    let memory = match slab::alloc_export(image, req) {
        Ok(mem) => mem,
        Err(e) => {
            unsafe { c.device.destroy_image(image, None) };
            return Err(e);
        }
    };
    if let Err(e) = unsafe { c.device.bind_image_memory(image, memory.memory, 0) } {
        unsafe { c.device.destroy_image(image, None) };
        slab::free(memory);
        return Err(format!("bind export image: {e}"));
    }
    Ok((image, memory, modifier))
}

/// Physical backing information for a single-plane image. The dma-buf is owned by the caller.
pub struct Backing {
    pub fd: OwnedFd,
    pub size: u64,
    pub offset: u64,
    pub row_pitch: u64,
    pub array_pitch: u64,
    pub modifier: u64,
    pub id: u64,
}

pub fn backing(c: &Ctx, image: vk::Image, memory: Mem) -> Option<Backing> {
    let id = memory.export_id()?;
    let drm = ash::ext::image_drm_format_modifier::Device::new(&c.instance, &c.device);
    let mut prop = vk::ImageDrmFormatModifierPropertiesEXT::default();
    unsafe { drm.get_image_drm_format_modifier_properties(image, &mut prop) }.ok()?;
    let layout = unsafe { c.device.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, mip_level: 0, array_layer: 0 }) };
    if layout.offset.checked_add(layout.size)? > memory.bytes() || layout.row_pitch == 0 {
        return None;
    }
    let fd = unsafe { c.ext_fd.as_ref()?.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory.memory).handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)) }.ok()?;
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    Some(Backing { fd, size: memory.bytes(), offset: layout.offset, row_pitch: layout.row_pitch, array_pitch: layout.array_pitch, modifier: prop.drm_format_modifier, id })
}

/// The main graphics queue signals this timeline on the GPU, after its batch commands.
pub fn ready_fd(c: &Ctx) -> Option<OwnedFd> {
    let ext = ash::khr::external_semaphore_fd::Device::new(&c.instance, &c.device);
    let fd = unsafe { ext.get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(c.batches).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)) }.ok()?;
    Some(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// First native write handoff waits synchronously before giving the image back to Vulkan.
/// The fd is consumed by Vulkan only on successful import.
pub fn wait_native(c: &Ctx, fd: OwnedFd, point: u64) -> Result<(), String> {
    use std::os::fd::{AsRawFd, IntoRawFd};
    let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let sem = unsafe { c.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.map_err(|e| format!("native image semaphore: {e}"))?;
    let ext = ash::khr::external_semaphore_fd::Device::new(&c.instance, &c.device);
    let import = vk::ImportSemaphoreFdInfoKHR::default().semaphore(sem).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD).fd(fd.as_raw_fd());
    if let Err(e) = unsafe { ext.import_semaphore_fd(&import) } {
        unsafe { c.device.destroy_semaphore(sem, None) };
        return Err(format!("native image semaphore import: {e}"));
    }
    let _ = fd.into_raw_fd();
    // A host wait alone does not express the memory dependency to the next Vulkan draw.
    // Wait for the native point first with a bounded host wait, then submit the GPU wait
    // to the same main queue that will resume using the shared surface.
    if let Err(e) = unsafe { c.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[sem]).values(&[point]), 10_000_000_000) } {
        unsafe { c.device.destroy_semaphore(sem, None) };
        return Err(format!("native image completion: {e}"));
    }
    let fence = match unsafe { c.device.create_fence(&vk::FenceCreateInfo::default(), None) } {
        Ok(fence) => fence,
        Err(e) => {
            unsafe { c.device.destroy_semaphore(sem, None) };
            return Err(format!("native image handoff fence: {e}"));
        }
    };
    let submit = c.submit_timeline(false, &[], &[(sem, point, vk::PipelineStageFlags2::ALL_COMMANDS)], &[], fence);
    if submit.is_ok() {
        if let Err(e) = unsafe { c.device.wait_for_fences(&[fence], true, 10_000_000_000) } {
            // A submitted wait can still name these objects. Leave them alive on error;
            // the caller must stop the failed handoff rather than resume rendering.
            return Err(format!("native image GPU handoff: {e}"));
        }
    }
    unsafe {
        c.device.destroy_fence(fence, None);
        c.device.destroy_semaphore(sem, None);
    }
    submit
}

pub fn note_export() { EXPORTED.fetch_add(1, Relaxed); }
pub fn note_native_write() { NATIVE_WRITES.fetch_add(1, Relaxed); }

pub fn status_line() -> String {
    if !super::try_ctx().is_some_and(|c| c.image_export) { return String::new(); }
    format!("    image export: {} dedicated, {} fallback, {} exported, {} native writes\n", MADE.load(Relaxed), FALLBACK.load(Relaxed), EXPORTED.load(Relaxed), NATIVE_WRITES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_known_single_plane_colour_modifiers() {
        assert_eq!(priority(0x200000018601b04, 1), Some(0));
        assert_eq!(priority(0x200000018601b04 | (1 << 13), 1), None);
        assert_eq!(priority(0, 1), Some(1));
        assert_eq!(priority(0, 2), None);
    }

    #[test]
    #[ignore = "requires RADV GPU and DS_IMAGE_EXPORT=1 under the GPU lock"]
    fn guest_colour_backing_and_timeline() {
        use crate::gpu::hal::{self, Backend};
        use std::os::fd::AsRawFd;
        super::super::init().unwrap();
        let c = super::super::ctx();
        assert!(c.image_export, "export capability unavailable");
        let desc = hal::ImageDesc {
            format: hal::Format::R16G16B16A16_SFLOAT,
            dim: hal::ImageDim::D2,
            width: 256,
            height: 144,
            depth_or_layers: 4,
            levels: 1,
            usage: hal::ImageUsage::COLOR_TARGET | hal::ImageUsage::SAMPLED | hal::ImageUsage::STORAGE | hal::ImageUsage::TRANSFER_SRC | hal::ImageUsage::TRANSFER_DST,
            cube: false,
            mutable_format: true,
            block_views: false,
        };
        let (image, mem, bytes) = hal::vulkan::create_guest_image(&desc, false).unwrap();
        let exported = backing(c, image, mem).expect("guest colour image was not exportable");
        assert_eq!(exported.size, bytes);
        assert!(exported.row_pitch >= desc.width as u64 * 8);
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        assert_eq!(unsafe { libc::fstat(exported.fd.as_raw_fd(), stat.as_mut_ptr()) }, 0);
        let fd2 = backing(c, image, mem).unwrap();
        assert_eq!(fd2.id, exported.id);
        assert_ne!(fd2.fd.as_raw_fd(), exported.fd.as_raw_fd());
        wait_native(c, ready_fd(c).unwrap(), 0).unwrap();
        hal::B::destroy_image(image, mem);
        // A recreated image has a different allocation identity even if Vulkan recycles handles.
        let (image, mem, _) = hal::vulkan::create_guest_image(&desc, false).unwrap();
        let recreated = backing(c, image, mem).unwrap();
        assert_ne!(recreated.id, exported.id);
        hal::B::destroy_image(image, mem);
    }

}
