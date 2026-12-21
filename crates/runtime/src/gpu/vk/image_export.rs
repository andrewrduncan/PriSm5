//! Dedicated exportable guest colour images, for the experimental native handoff.
use super::Ctx;
use crate::gpu::slab::{self, Mem};
use ash::vk;
use std::ffi::{CStr, c_char};
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Release, Relaxed}};

static MADE: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static EXPORTED: AtomicU64 = AtomicU64::new(0);
static NATIVE_WRITES: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LINEAR: AtomicU64 = AtomicU64::new(0);

pub fn active() -> bool { ACTIVE.load(Acquire) }

/// The thread that started the guarded handoff now active (0: none).
static HANDOFF_OWNER: AtomicU64 = AtomicU64::new(0);

fn thread_tag() -> u64 {
    thread_local! { static TAG: u64 = { static NEXT: AtomicU64 = AtomicU64::new(1); NEXT.fetch_add(1, Relaxed) }; }
    TAG.with(|t| *t)
}

/// A guarded handoff is active and this thread started it. Other recorder threads may still
/// use their memo meanwhile: a texture whose range a native reservation holds is refused there
/// (`images::reserved_texture`).
pub fn active_here() -> bool { ACTIVE.load(Acquire) && HANDOFF_OWNER.load(Acquire) == thread_tag() }

/// (active, submitting): a guarded native handoff and a Vulkan submission exclude each other.
/// Other executors' batches reach the submitter thread at any time; one submitted inside a
/// handoff would run against images released to the native queue.
static GATE: parking_lot::Mutex<(bool, bool)> = parking_lot::Mutex::new((false, false));
static GATE_CV: parking_lot::Condvar = parking_lot::Condvar::new();

/// Starting a handoff waits for a submission in progress; ending one lets the submitter go on.
pub fn set_active(value: bool) {
    let mut g = GATE.lock();
    while value && g.1 {
        GATE_CV.wait(&mut g);
    }
    g.0 = value;
    ACTIVE.store(value, Release);
    HANDOFF_OWNER.store(if value { thread_tag() } else { 0 }, Release);
    GATE_CV.notify_all();
}

/// The submitter thread's submission, outside any handoff.
pub fn submitting<R>(f: impl FnOnce() -> R) -> R {
    {
        let mut g = GATE.lock();
        while g.0 {
            GATE_CV.wait(&mut g);
        }
        g.1 = true;
    }
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            GATE.lock().1 = false;
            GATE_CV.notify_all();
        }
    }
    let _done = Done;
    f()
}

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

fn supported(c: &Ctx, ci: &vk::ImageCreateInfo<'_>, modifier: u64, formats: &[vk::Format]) -> bool {
    let families = [c.queue_family, c.compute.as_ref().map_or(c.queue_family, |q| q.family)];
    let mut drm = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default().drm_format_modifier(modifier).sharing_mode(ci.sharing_mode);
    if ci.sharing_mode == vk::SharingMode::CONCURRENT {
        drm = drm.queue_family_indices(&families);
    }
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(formats);
    let info = vk::PhysicalDeviceImageFormatInfo2::default().format(ci.format).ty(ci.image_type).tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT).usage(ci.usage).flags(ci.flags).push_next(&mut drm).push_next(&mut external).push_next(&mut list);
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
            if modifier == 0 { LINEAR.fetch_add(1, Relaxed); }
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

fn view_formats(format: crate::gpu::hal::Format) -> Vec<vk::Format> {
    crate::gpu::hal::Format::ALL.iter().copied()
        .filter(|f| crate::gpu::images::view_compatible(format, *f) && !f.is_compressed() && *f != crate::gpu::hal::Format::X8_D24_UNORM_PACK32)
        .map(crate::gpu::hal::vulkan::format).collect()
}

fn create_inner(c: &Ctx, ci: &vk::ImageCreateInfo<'_>) -> Result<(vk::Image, Mem, u64), String> {
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    unsafe { c.instance.get_physical_device_format_properties2(c.pdev, ci.format, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let mut entries = vec![vk::DrmFormatModifierPropertiesEXT::default(); list.drm_format_modifier_count as usize];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut entries);
    unsafe { c.instance.get_physical_device_format_properties2(c.pdev, ci.format, &mut vk::FormatProperties2::default().push_next(&mut list)) };
    let count = list.drm_format_modifier_count as usize;
    entries.truncate(count);
    // Colour view compatibility follows the cache's uncompressed, same-texel-size rule.
    // Make the compatible view set explicit for modifier images with MUTABLE_FORMAT.
    let format = crate::gpu::hal::Format::from_raw(ci.format.as_raw());
    let formats = view_formats(format);
    let mut modifiers: Vec<_> = entries.iter().filter_map(|p| priority(p.drm_format_modifier, p.drm_format_modifier_plane_count).map(|rank| (rank, p.drm_format_modifier))).collect();
    modifiers.sort_unstable();
    let tiled_candidates = modifiers.iter().filter(|(rank, _)| *rank == 0).count();
    let modifier = modifiers.into_iter().map(|(_, m)| m).find(|&m| supported(c, ci, m, &formats)).ok_or("no supported single-plane colour modifier")?;
    let (image, memory) = create_modifier(c, ci, modifier, &formats)?;
    if modifier == 0 && LINEAR.load(Relaxed) < 8 {
        crate::info!("image export: linear colour {}x{} {:?}, usage {:?}, {tiled_candidates} recognized tiled candidates; none exportable for this image and view format list", ci.extent.width, ci.extent.height, ci.format, ci.usage);
    }
    Ok((image, memory, modifier))
}

fn create_modifier(c: &Ctx, ci: &vk::ImageCreateInfo<'_>, modifier: u64, formats: &[vk::Format]) -> Result<(vk::Image, Mem), String> {
    let mods = [modifier];
    let mut drm = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&mods);
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(formats);
    let info = (*ci).tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT).push_next(&mut drm).push_next(&mut external).push_next(&mut list);
    let image = unsafe { c.device.create_image(&info, None) }.map_err(|e| format!("modifier image: {e}"))?;
    let req = unsafe { c.device.get_image_memory_requirements(image) };
    c.note_image_bits(req.memory_type_bits);
    let memory = match slab::alloc_export(image, req, vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT) {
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
    Ok((image, memory))
}

#[cfg(test)]
pub(in crate::gpu) fn linear_rgba16f_test_image(c: &Ctx) -> Result<(vk::Image, Mem, u64), String> {
    let ci = vk::ImageCreateInfo::default().flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
        .image_type(vk::ImageType::TYPE_2D).format(vk::Format::R16G16B16A16_SFLOAT)
        .extent(vk::Extent3D { width: 1920, height: 540, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE);
    let formats = view_formats(crate::gpu::hal::Format::R16G16B16A16_SFLOAT);
    if !supported(c, &ci, 0, &formats) { return Err("linear RGBA16F test image not exportable".into()); }
    let (image, memory) = create_modifier(c, &ci, 0, &formats)?;
    Ok((image, memory, memory.bytes()))
}


/// Ordinary optimal-tiling sampled images use a dedicated OPAQUE_FD allocation. RADV's
/// hardware view descriptor, not a guessed pitch or swizzle, describes this backing.
pub fn create_opaque(c: &Ctx, ci: &vk::ImageCreateInfo<'_>) -> Option<(vk::Image, Mem, u64)> {
    let handle = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
    let info = vk::PhysicalDeviceImageFormatInfo2::default().format(ci.format).ty(ci.image_type).tiling(ci.tiling).usage(ci.usage).flags(ci.flags).push_next(&mut external);
    let mut props = vk::ExternalImageFormatProperties::default();
    let mut out = vk::ImageFormatProperties2::default().push_next(&mut props);
    if unsafe { c.instance.get_physical_device_image_format_properties2(c.pdev, &info, &mut out) }.is_err() {
        return None;
    }
    let limits = out.image_format_properties;
    if !props.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        || !props.external_memory_properties.compatible_handle_types.contains(handle)
        || limits.max_extent.width < ci.extent.width || limits.max_extent.height < ci.extent.height || limits.max_extent.depth < ci.extent.depth
        || limits.max_array_layers < ci.array_layers || limits.max_mip_levels < ci.mip_levels || !limits.sample_counts.contains(ci.samples) {
        return None;
    }
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
    let image = unsafe { c.device.create_image(&(*ci).push_next(&mut external), None) }.ok()?;
    let req = unsafe { c.device.get_image_memory_requirements(image) };
    c.note_image_bits(req.memory_type_bits);
    let mem = match slab::alloc_export(image, req, handle) {
        Ok(mem) => mem,
        Err(_) => {
            unsafe { c.device.destroy_image(image, None) };
            return None;
        }
    };
    if unsafe { c.device.bind_image_memory(image, mem.memory, 0) }.is_err() {
        unsafe { c.device.destroy_image(image, None) };
        slab::free(mem);
        return None;
    }
    static OPAQUE_MADE: AtomicU64 = AtomicU64::new(0);
    if OPAQUE_MADE.fetch_add(1, Relaxed) < 8 {
        crate::info!("image export: opaque sampled image {:?} {:?}, {} levels, {} layers, {} bytes", ci.format, ci.extent, ci.mip_levels, ci.array_layers, req.size);
    }
    Some((image, mem, req.size))
}

pub struct SampledBacking {
    pub fd: OwnedFd,
    pub size: u64,
    pub alignment: u64,
    pub id: u64,
    /// A single-plane, non-DCC DRM modifier for sampled colour attachments.
    pub modifier: Option<u64>,
    /// Driver-reported plane row pitch when a colour modifier backing is used.
    pub row_pitch: Option<u64>,
}

pub fn sampled_backing(c: &Ctx, memory: Mem) -> Option<SampledBacking> {
    let id = memory.export_id()?;
    let minimum_alignment = if c.sampled_export_gfx12 { 256 } else { 4096 };
    if memory.export_alignment() < minimum_alignment || !memory.export_alignment().is_power_of_two() { return None; }
    let handle = memory.export_handle();
    if handle != vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD { return None; }
    let fd = unsafe { c.ext_fd.as_ref()?.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory.memory).handle_type(handle)) }.ok()?;
    Some(SampledBacking { fd: unsafe { OwnedFd::from_raw_fd(fd) }, size: memory.bytes(), alignment: memory.export_alignment(), id, modifier: None, row_pitch: None })
}

/// A sampled colour attachment is bound at the same allocation base as the
/// exportable render target; retain the originating non-DCC modifier.
pub fn sampled_colour_backing(c: &Ctx, image: vk::Image, memory: Mem, width: u32, height: u32) -> Option<SampledBacking> {
    let alignment = memory.export_alignment();
    if !(c.gfx11_image_export || c.sampled_export_gfx12 && c.sampled_export_size != 0) || alignment < 256 || !alignment.is_power_of_two() || memory.offset != 0 || memory.slab().is_some() { return None; }
    let backing = backing(c, image, memory)?;
    let modifier = backing.modifier()?;
    if backing.offset != 0 || priority(modifier, 1).is_none() { return None; }
    if modifier == 0 {
        // Qualified linear RGBA16F layout: actual tight rows and the whole
        // allocation. The native consumer checks the actual T#.
        if backing.row_pitch != u64::from(width) * 8
            || backing.size != backing.row_pitch.checked_mul(u64::from(height))? { return None; }
    } else if !c.gfx11_image_export || alignment < 4096 { return None; }
    Some(SampledBacking { fd: backing.fd, size: backing.size, alignment, id: backing.id, modifier: Some(modifier), row_pitch: Some(backing.row_pitch) })
}

/// The exact descriptor RADV would sample through this Vulkan view.
pub fn sampled_descriptor(c: &Ctx, view: vk::ImageView) -> Option<Vec<u8>> {
    if !matches!(c.sampled_export_size, 32 | 64) { return None; }
    let ext = ash::ext::descriptor_buffer::Device::new(&c.instance, &c.device);
    let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
    let mut bytes = vec![0; c.sampled_export_size];
    unsafe { ext.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLED_IMAGE).data(vk::DescriptorDataEXT { p_sampled_image: &info }), &mut bytes) };
    Some(bytes)
}

/// The actual RADV storage descriptor, which differs from a sampled view descriptor.
pub fn storage_descriptor(c: &Ctx, view: vk::ImageView) -> Option<Vec<u8>> {
    if !matches!(c.storage_export_size, 32 | 64) { return None; }
    let ext = ash::ext::descriptor_buffer::Device::new(&c.instance, &c.device);
    let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
    let mut bytes = vec![0; c.storage_export_size];
    unsafe { ext.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_IMAGE).data(vk::DescriptorDataEXT { p_storage_image: &info }), &mut bytes) };
    Some(bytes)
}

/// Address of the allocation plane named by an actual gfx11 RADV texture descriptor.
/// Auxiliary/compressed/PRT/big-page descriptors are refused, matching the native consumer.
pub fn descriptor_address(bytes: &[u8]) -> Option<u64> {
    if !matches!(bytes.len(), 32 | 64) || bytes[32..].iter().any(|&b| b != 0) { return None; }
    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
    if !matches!(words[3] >> 28, 8..=13) || words[1] & (1 << 15) != 0 || words[5] & (1 << 26) != 0 || words[6] & ((3 << 20) | (0xff << 24)) != 0 || words[7] != 0 {
        return None;
    }
    let addr = ((u64::from(words[1] & 0xff) << 32) | u64::from(words[0])) << 8;
    (addr != 0).then_some(addr)
}

/// The colour-buffer layout of a dedicated single-plane allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourLayout {
    DrmModifier(u64),
    Optimal { attrib3: u32, fdcc_control: Option<u32> },
}

/// Physical backing information for a single-plane image. The fd is owned by the caller.
pub struct Backing {
    pub fd: OwnedFd,
    pub size: u64,
    pub offset: u64,
    pub row_pitch: u64,
    pub array_pitch: u64,
    pub colour_layout: ColourLayout,
    pub id: u64,
}

impl Backing {
    pub fn modifier(&self) -> Option<u64> {
        match self.colour_layout {
            ColourLayout::DrmModifier(modifier) => Some(modifier),
            ColourLayout::Optimal { .. } => None,
        }
    }

    pub fn colour_attrib3(&self) -> Option<u32> {
        match self.colour_layout {
            ColourLayout::DrmModifier(modifier) => backend_amd::pm4::reemit::attrib3_from_modifier(modifier),
            ColourLayout::Optimal { attrib3, .. } => Some(attrib3),
        }
    }
}

pub fn backing(c: &Ctx, image: vk::Image, memory: Mem) -> Option<Backing> {
    let id = memory.export_id()?;
    if memory.export_handle() != vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT { return None; }
    let drm = ash::ext::image_drm_format_modifier::Device::new(&c.instance, &c.device);
    let mut prop = vk::ImageDrmFormatModifierPropertiesEXT::default();
    unsafe { drm.get_image_drm_format_modifier_properties(image, &mut prop) }.ok()?;
    let layout = unsafe { c.device.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, mip_level: 0, array_layer: 0 }) };
    if layout.offset.checked_add(layout.size)? > memory.bytes() || layout.row_pitch == 0 {
        return None;
    }
    let fd = unsafe { c.ext_fd.as_ref()?.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory.memory).handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)) }.ok()?;
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    Some(Backing { fd, size: memory.bytes(), offset: layout.offset, row_pitch: layout.row_pitch, array_pitch: layout.array_pitch, colour_layout: ColourLayout::DrmModifier(prop.drm_format_modifier), id })
}

/// The gfx12 optimal colour route is separately opt-in while the typed verifier is qualified.
pub fn gfx12_optimal_colour_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_NATIVE_GFX_GFX12_OPTIMAL").ok().as_deref() == Some("1"))
}

/// The calibrated optimal RGBA16F colour allocations. Unlike a DRM-modifier
/// image, public subresource row pitches are not available here.
pub fn optimal_colour_backing(c: &Ctx, memory: Mem, descriptor: &[u8], width: u32, height: u32) -> Option<Backing> {
    if memory.export_alignment() < 65536 || !matches!(descriptor.len(), 32 | 64) || descriptor[32..].iter().any(|&byte| byte != 0) { return None; }
    let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(descriptor[i*4..i*4+4].try_into().unwrap()));
    let (address, attrib3, fdcc_control) = if c.gfx11_image_export {
        use backend_amd::device::GfxLevel;
        use backend_amd::program::graphics::{HostImageFormat, RadvSampledLayout, validate_gfx11_radv_optimal_2d_sampled};
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba16Float, width, height,
            levels: 1, base_level: 0, level_count: 1, dst_sel: 0xfac };
        let alignment = memory.export_alignment();
        let address = validate_gfx11_radv_optimal_2d_sampled(GfxLevel::Gfx11_5, descriptor, descriptor,
            memory.bytes(), alignment, layout)?;
        // Plain 64 KiB R_X colour blocks contain 128x64 eight-byte texels.
        // The exact allocation footprint leaves no host auxiliary plane.
        let bytes = u64::from(width.div_ceil(128)).checked_mul(u64::from(height.div_ceil(64)))?.checked_mul(65536)?;
        let required = bytes.checked_add(alignment - 1)? & !(alignment - 1);
        if memory.bytes() != required { return None; }
        (address, 0x0106c000, None)
    } else if c.sampled_export_gfx12 && gfx12_optimal_colour_enabled() {
        let extent = match memory.bytes() {
            8_847_360 => 0x0086c1df,
            66_846_720 => 0x021bc3bf,
            _ => return None,
        };
        if (words[1] & !0xff) != 0xc0720000
            || words[2..] != [extent, 0x90300fac, 0, 0x00400000, 0x00248000, 0] { return None; }
        ((((u64::from(words[1] & 0xff)) << 32) | u64::from(words[0])) << 8, 0x01018000, Some(0x10000044))
    } else { return None; };
    if address == 0 || address % memory.export_alignment() != 0 { return None; }
    let sampled = sampled_backing(c, memory)?;
    Some(Backing { fd: sampled.fd, size: sampled.size, offset: 0, row_pitch: 0, array_pitch: 0,
        colour_layout: ColourLayout::Optimal { attrib3, fdcc_control }, id: sampled.id })
}

/// All subresources of an image share its allocation and ownership transfer.
#[derive(Clone, Copy)]
pub struct ExternalRange {
    pub image: vk::Image,
    pub levels: u32,
    pub layers: u32,
    pub aspects: vk::ImageAspectFlags,
}

impl ExternalRange {
    pub fn colour(image: vk::Image, levels: u32, layers: u32) -> Self {
        Self { image, levels, layers, aspects: vk::ImageAspectFlags::COLOR }
    }
}

/// Release from the graphics queue to the native driver, keeping the actual image layout GENERAL.
/// The exported timeline is signalled by that GPU submission, not by a host notification.
pub fn release(c: &Ctx, image: vk::Image) -> Result<OwnedFd, String> {
    release_many(c, &[ExternalRange::colour(image, 1, 1)])
}

pub fn release_many(c: &Ctx, ranges: &[ExternalRange]) -> Result<OwnedFd, String> {
    let (fd, release) = release_many_queued(c, ranges, 0)?;
    release.finish(c)?;
    Ok(fd)
}

/// Resources used by an ownership release that has been submitted to the main queue.
/// Native submission waits on its exported syncobj. Retain until the acquire completes.
#[must_use]
pub(in crate::gpu) struct PendingRelease {
    sem: vk::Semaphore,
    transfer: SubmittedTransfer,
    finished: bool,
}

impl PendingRelease {
    pub(in crate::gpu) fn finish(mut self, c: &Ctx) -> Result<(), String> {
        self.transfer.finish(c)?;
        if !crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
            unsafe { c.device.destroy_semaphore(self.sem, None); }
        }
        self.finished = true;
        Ok(())
    }
}

impl Drop for PendingRelease {
    fn drop(&mut self) {
        if !self.finished {
            // The queue can still refer to these resources. Keep them alive until teardown.
            crate::gpu::exec::lose_device();
        }
    }
}

pub(in crate::gpu) fn release_many_queued(c: &Ctx, ranges: &[ExternalRange], batch_point: u64) -> Result<(OwnedFd, PendingRelease), String> {
    let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    let sem = unsafe { c.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind).push_next(&mut export), None) }.map_err(|e| format!("image release semaphore: {e}"))?;
    let ext = ash::khr::external_semaphore_fd::Device::new(&c.instance, &c.device);
    // Obtain the fd before changing ownership: fd exhaustion must not strand the image.
    let fd = match unsafe { ext.get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(sem).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)) } {
        Ok(fd) => unsafe { OwnedFd::from_raw_fd(fd) },
        Err(e) => {
            unsafe { c.device.destroy_semaphore(sem, None) };
            return Err(format!("image release fd: {e}"));
        }
    };
    match submit_transfer(c, ranges, true, sem, 1, batch_point) {
        Ok(transfer) => Ok((fd, PendingRelease { sem, transfer, finished: false })),
        Err(e) => {
            if !crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
                unsafe { c.device.destroy_semaphore(sem, None); }
            }
            Err(e)
        }
    }
}

/// Import the native submission's completion and acquire the image back on the graphics queue.
pub fn acquire(c: &Ctx, image: vk::Image, fd: OwnedFd, point: u64) -> Result<(), String> {
    acquire_many(c, &[ExternalRange::colour(image, 1, 1)], fd, point)
}

pub fn acquire_many(c: &Ctx, ranges: &[ExternalRange], fd: OwnedFd, point: u64) -> Result<(), String> {
    let sem = import_completion_semaphore(c, fd)?;
    let result = submit_transfer(c, ranges, false, sem, point, 0).and_then(|transfer| transfer.finish(c));
    if !crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
        unsafe { c.device.destroy_semaphore(sem, None) };
    }
    result
}

fn import_completion_semaphore(c: &Ctx, fd: OwnedFd) -> Result<vk::Semaphore, String> {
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
    Ok(sem)
}

/// An imported stable syncobj for one native queue. The piece lease keeps
/// the reservation and mapping registration through the queued acquire.
pub(in crate::gpu) struct NativeCompletionTimeline {
    semaphore: vk::Semaphore,
}

impl NativeCompletionTimeline {
    pub(in crate::gpu) fn import(c: &Ctx, fd: OwnedFd) -> Result<std::sync::Arc<Self>, String> {
        Ok(std::sync::Arc::new(Self { semaphore: import_completion_semaphore(c, fd)? }))
    }

    /// Submit the acquire without waiting for its fence. The caller must keep
    /// the lease reservation live until PendingAcquire::finish completes.
    pub(in crate::gpu) fn acquire(self: &std::sync::Arc<Self>, c: &Ctx, ranges: &[ExternalRange], point: u64) -> Result<PendingAcquire, String> {
        let transfer = submit_transfer(c, ranges, false, self.semaphore, point, 0)?;
        Ok(PendingAcquire { transfer, _timeline: self.clone(), finished: false })
    }
}

impl Drop for NativeCompletionTimeline {
    fn drop(&mut self) {
        if !crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
            unsafe { super::ctx().device.destroy_semaphore(self.semaphore, None); }
        }
    }
}

#[must_use]
pub(in crate::gpu) struct PendingAcquire {
    transfer: SubmittedTransfer,
    _timeline: std::sync::Arc<NativeCompletionTimeline>,
    finished: bool,
}

impl PendingAcquire {
    pub(in crate::gpu) fn finish(mut self, c: &Ctx) -> Result<(), String> {
        self.transfer.finish(c)?;
        self.finished = true;
        Ok(())
    }

    pub(in crate::gpu) fn ready(&self, c: &Ctx) -> Result<bool, String> {
        unsafe { c.device.get_fence_status(self.transfer.fence) }.map_err(|e| format!("image acquire fence status: {e}"))
    }
}

impl Drop for PendingAcquire {
    fn drop(&mut self) {
        // An abandoned acquire may still refer to the imported semaphore and
        // command pool; on failure retain both until device teardown.
        if !self.finished { crate::gpu::exec::lose_device(); }
    }
}

struct SubmittedTransfer {
    pool: vk::CommandPool,
    fence: vk::Fence,
}

impl SubmittedTransfer {
    fn finish(&self, c: &Ctx) -> Result<(), String> {
        if crate::gpu::exec::DEVICE_LOST.load(Relaxed) { return Err("device lost during image handoff".into()); }
        let device = &c.device;
        if let Err(e) = unsafe { device.wait_for_fences(&[self.fence], true, 10_000_000_000) } {
            crate::gpu::exec::lose_device();
            return Err(format!("image handoff completion: {e}"));
        }
        unsafe { device.destroy_fence(self.fence, None); device.destroy_command_pool(self.pool, None); }
        Ok(())
    }
}

/// A failed submitted transfer may still be in flight. Retain its resources until teardown.
fn submit_transfer(c: &Ctx, ranges: &[ExternalRange], release: bool, sem: vk::Semaphore, point: u64, batch_point: u64) -> Result<SubmittedTransfer, String> {
    let device = &c.device;
    let pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None) }.map_err(|e| format!("image handoff pool: {e}"))?;
    let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
        Ok(fence) => fence,
        Err(e) => {
            unsafe { device.destroy_command_pool(pool, None) };
            return Err(format!("image handoff fence: {e}"));
        }
    };
    let result = (|| -> Result<SubmittedTransfer, String> {
        let cmd = unsafe { device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.map_err(|e| format!("image handoff command: {e}"))?[0];
        unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.map_err(|e| format!("image handoff begin: {e}"))?;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let barriers: Vec<_> = ranges.iter().map(|r| vk::ImageMemoryBarrier2::default()
            .src_stage_mask(if release { all } else { vk::PipelineStageFlags2::NONE })
            .src_access_mask(if release { access } else { vk::AccessFlags2::NONE })
            .dst_stage_mask(if release { vk::PipelineStageFlags2::NONE } else { all })
            .dst_access_mask(if release { vk::AccessFlags2::NONE } else { access })
            .src_queue_family_index(if release { c.queue_family } else { vk::QUEUE_FAMILY_EXTERNAL })
            .dst_queue_family_index(if release { vk::QUEUE_FAMILY_EXTERNAL } else { c.queue_family })
            .old_layout(vk::ImageLayout::GENERAL).new_layout(vk::ImageLayout::GENERAL).image(r.image)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(r.aspects).level_count(r.levels).layer_count(r.layers))).collect();
        unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
        unsafe { device.end_command_buffer(cmd) }.map_err(|e| format!("image handoff end: {e}"))?;
        let submitted = if release {
            let previous = [(c.batches, batch_point, all)];
            let waits = if batch_point != 0 { previous.as_slice() } else { &[] };
            c.submit_timeline(false, &[cmd], waits, &[(sem, point)], fence)
        } else {
            c.submit_timeline(false, &[cmd], &[(sem, point, all)], &[], fence)
        };
        if let Err(e) = submitted {
            crate::gpu::exec::lose_device();
            return Err(e);
        }
        Ok(SubmittedTransfer { fence, pool })
    })();
    if result.is_err() && !crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
        unsafe { device.destroy_fence(fence, None); device.destroy_command_pool(pool, None); }
    }
    result
}

pub fn note_export() { EXPORTED.fetch_add(1, Relaxed); }
pub fn note_native_write() { NATIVE_WRITES.fetch_add(1, Relaxed); }

pub fn status_line() -> String {
    if !super::try_ctx().is_some_and(|c| c.image_export) { return String::new(); }
    format!("    image export: {} dedicated ({} linear), {} fallback, {} exported, {} native writes\n", MADE.load(Relaxed), LINEAR.load(Relaxed), FALLBACK.load(Relaxed), EXPORTED.load(Relaxed), NATIVE_WRITES.load(Relaxed))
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
    fn mutable_colour_view_list_contains_base_and_aliases() {
        use crate::gpu::hal::Format;
        let formats = view_formats(Format::R16G16B16A16_SFLOAT);
        assert!(formats.contains(&vk::Format::R16G16B16A16_SFLOAT));
        assert!(formats.contains(&vk::Format::R16G16B16A16_UINT));
        assert!(formats.contains(&vk::Format::R32G32_SFLOAT));
        assert!(!formats.contains(&vk::Format::R32G32B32A32_SFLOAT));
        assert!(!formats.contains(&vk::Format::D32_SFLOAT_S8_UINT));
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
            depth_or_layers: 1,
            levels: 1,
            usage: hal::ImageUsage::COLOR_TARGET | hal::ImageUsage::SAMPLED | hal::ImageUsage::STORAGE | hal::ImageUsage::TRANSFER_SRC | hal::ImageUsage::TRANSFER_DST,
            cube: false,
            mutable_format: true,
            block_views: false,
        };
        let (image, mem, bytes) = hal::B::create_guest_image(&desc, false, hal::GuestImageUse::Target).unwrap();
        let exported = backing(c, image, mem).expect("guest colour image was not exportable");
        assert_eq!(exported.size, bytes);
        assert!(exported.row_pitch >= desc.width as u64 * 8);
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        assert_eq!(unsafe { libc::fstat(exported.fd.as_raw_fd(), stat.as_mut_ptr()) }, 0);
        let fd2 = backing(c, image, mem).unwrap();
        assert_eq!(fd2.id, exported.id);
        assert_ne!(fd2.fd.as_raw_fd(), exported.fd.as_raw_fd());
        // Initialize to GENERAL as the real image cache does before handoff.
        let pool = unsafe { c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None) }.unwrap();
        let cmd = unsafe { c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.unwrap()[0];
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        unsafe {
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            let barrier = vk::ImageMemoryBarrier2::default().old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).image(image).subresource_range(range);
            c.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&[barrier]));
            c.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [1.0, 2.0, 3.0, 4.0] }, &[range]);
            c.device.end_command_buffer(cmd).unwrap();
        }
        let fence = unsafe { c.device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        c.submit_timeline(false, &[cmd], &[], &[], fence).unwrap();
        unsafe { c.device.wait_for_fences(&[fence], true, 10_000_000_000).unwrap(); c.device.destroy_fence(fence, None); c.device.destroy_command_pool(pool, None); }
        let ready = release(c, image).unwrap();
        acquire(c, image, ready, 1).unwrap();
        hal::B::destroy_image(image, mem);
        // A recreated image has a different allocation identity even if Vulkan recycles handles.
        let (image, mem, _) = hal::B::create_guest_image(&desc, false, hal::GuestImageUse::Target).unwrap();
        let recreated = backing(c, image, mem).unwrap();
        assert_ne!(recreated.id, exported.id);
        hal::B::destroy_image(image, mem);
        let array = hal::ImageDesc { depth_or_layers: 4, ..desc };
        let (image, mem, _) = hal::B::create_guest_image(&array, false, hal::GuestImageUse::Target).unwrap();
        assert_ne!(mem.export_handle(), vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, "array colour export must wait for per-layer proof");
        hal::B::destroy_image(image, mem);
    }

}
