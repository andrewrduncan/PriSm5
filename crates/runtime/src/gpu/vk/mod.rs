//! Vulkan device context shared by the renderer and the presenter.

#[cfg(target_os = "linux")]
pub mod clocks;
pub mod alive;
pub mod defer;
pub mod pushkeep;
pub mod hostmem;
pub mod limit;
#[cfg(target_os = "linux")]
pub mod image_export;
pub mod markers;
pub mod framewatch;
pub mod pbin;
pub mod present;
pub mod sharpen;
pub mod gdeflate;
/// (The window is the backend's neutral `gpu::window`; Vulkan code still names it here.)
pub use super::window;

// Preserve the existing presence switch, but an explicit zero disables validation.
fn validation_requested(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v != "0")
}

use ash::vk;
use parking_lot::Mutex;
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// VK_KHR_shader_fma (newer than ash's headers): multiply-adds the driver may not split.
const SHADER_FMA: &CStr = c"VK_KHR_shader_fma";

/// VkPhysicalDeviceShaderFmaFeaturesKHR.
#[repr(C)]
struct ShaderFmaFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    float16: vk::Bool32,
    float32: vk::Bool32,
    float64: vk::Bool32,
}

impl Default for ShaderFmaFeatures {
    fn default() -> Self {
        ShaderFmaFeatures { s_type: vk::StructureType::from_raw(1_000_579_000), p_next: std::ptr::null_mut(), float16: 0, float32: 0, float64: 0 }
    }
}

// SAFETY: laid out as Vulkan's structure, its type and chain pointer first.
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderFmaFeatures {}

/// The device's driver (`vk::DriverId`, raw), for choices made later in its creation.
static DRIVER_ID: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Whether the device's driver is RADV (Mesa's).
pub fn driver_radv() -> bool {
    DRIVER_ID.load(std::sync::atomic::Ordering::Relaxed) == vk::DriverId::MESA_RADV.as_raw()
}

pub struct Ctx {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: Mutex<vk::Queue>,
    pub queue_family: u32,
    /// A second queue of the graphics family, for the hidden present of runs without a window
    /// (`present::Hidden`) alone: its submissions never wait behind the main queue's work and
    /// its presents never hold the main queue's lock (None: the family has one queue).
    pub present_queue: Option<Mutex<vk::Queue>>,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    pub surface_i: ash::khr::surface::Instance,
    #[cfg(windows)]
    pub win32_i: ash::khr::win32_surface::Instance,
    pub swapchain_d: ash::khr::swapchain::Device,
    pub push_desc: ash::khr::push_descriptor::Device,
    /// VkPhysicalDevicePushDescriptorPropertiesKHR::maxPushDescriptors.
    pub max_push: u32,
    /// VK_EXT_external_memory_host (zero-copy access to guest memory).
    pub ext_host: Option<ash::ext::external_memory_host::Device>,
    /// The platform's guest-memory import backend is on (`hostmem`: udmabuf dma-bufs on
    /// Linux, no-copy Metal buffers on macOS).
    pub hostmem: bool,
    /// VK_KHR_external_memory_fd with VK_EXT_external_memory_dma_buf (Linux, `hostmem::dmabuf`).
    #[cfg(target_os = "linux")]
    pub ext_fd: Option<ash::khr::external_memory_fd::Device>,
    #[cfg(target_os = "linux")]
    pub image_export: bool,
    #[cfg(target_os = "linux")]
    pub sampled_export_size: usize,
    #[cfg(target_os = "linux")]
    pub sampled_export_gfx12: bool,
    #[cfg(target_os = "linux")]
    pub storage_export_size: usize,
    #[cfg(target_os = "linux")]
    pub gfx11_image_export: bool,
    /// Markers read back after a device loss (DS_GPU_CHECKPOINTS=1, `markers`).
    pub checkpoints: Option<markers::Markers>,
    /// VK_AMD_buffer_marker: a word written when the work before it has ended, holding nothing
    /// back (`defer::write_marker`).
    pub marker: Option<ash::amd::buffer_marker::Device>,
    /// VK_EXT_conditional_rendering: fast clears decided on the GPU (`Exec::clear_on_gpu`).
    pub conditional: Option<ash::ext::conditional_rendering::Device>,
    /// VK_KHR_pipeline_executable_properties (DS_PIPELINE_STATS=1, `gpu::pstats`).
    pub exec_props: Option<ash::khr::pipeline_executable_properties::Device>,
    pub device_name: String,
    pub validation: bool,
    /// VK_EXT_image_view_min_lod on: sampled views carry the T#'s MIN_LOD (`images`).
    pub view_min_lod: bool,
    /// Vulkan 1.2's hostQueryReset enabled: batch slots' timestamp queries
    /// are reset by the CPU when the slot is released (`exec::Slot::bq`).
    pub host_query_reset: bool,
    /// VK_EXT_debug_utils command labels (DS_GPU_LABELS=1): named ranges of
    /// the recorded work for GPU Trace (Nsight Graphics).
    pub labels: Option<ash::ext::debug_utils::Device>,
    /// VK_EXT_debug_utils object names under the validation layer
    /// (DS_VK_VALIDATION=1): its messages name the objects (`name_object`).
    pub names: Option<ash::ext::debug_utils::Device>,
    /// VK_KHR_fragment_shader_barycentric enabled.
    pub barycentric: bool,
    /// Without it: pixel stages that read per vertex get each vertex's
    /// values from a generated geometry shader (`rdna::translate::Spec::bary_gs`).
    pub bary_gs: bool,
    /// `bary_gs` through generated tessellation stages instead of a geometry shader (Metal).
    pub bary_tess: bool,
    /// VK_EXT_depth_clip_enable with its feature: pipelines clamp fragment depth to the
    /// viewport's range while still clipping (`hal::GfxBuild::viewport_clamp`).
    pub depth_clip_control: bool,
    /// VK_NV_shader_subgroup_partitioned enabled (`subgroup_partitioned`).
    pub partitioned: bool,
    /// VK_EXT_memory_budget enabled (`heap_report`).
    pub memory_budget: bool,
    /// The device's default subgroup size (32 on NVIDIA; AMD 64, Intel 8-32).
    pub subgroup_size: u32,
    /// Stages given 32-lane subgroups (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`):
    /// the translation's cross-lane code is written for subgroups of 32 (`subgroup32`).
    pub subgroup32: vk::ShaderStageFlags,
    /// Pixel programs that ask for subgroups holding their whole wave (wave64 lane reads,
    /// `rdna::translate::asks_wave_subgroups`) get subgroups of 64 lanes: the device lets a
    /// fragment stage be given that size (AMD RDNA3 and 4). `DS_WAVE_SUBGROUPS=0`: 32 as others.
    pub wave64_fragment: bool,
    /// Compute modules that ask for subgroups holding their whole wave (a single wave64 left
    /// out of lockstep, `rdna::translate::Spec::wave_sg64`) get subgroups of 64 lanes: the
    /// device lets a compute stage be given that size, with maximal reconvergence and subgroup
    /// arithmetic (AMD RDNA). `DS_WAVE_SG64=0`: never.
    pub wave64_compute: bool,
    /// Compute subgroups are exactly 32 lanes (`hal::Translation::compute_subgroups32`): the
    /// device requires that size for compute here, or has no other, with ballots and shuffles.
    pub compute_subgroups32: bool,
    /// VK_EXT_calibrated_timestamps with the device and performance-counter
    /// time domains (`gpu::timeline`: GPU timestamps on the CPU clock).
    pub calibrated: Option<ash::ext::calibrated_timestamps::Device>,
    /// VK_EXT_device_fault: the device's own account of a loss (`fault_report`).
    pub fault: Option<ash::ext::device_fault::Device>,
    /// VK_EXT_full_screen_exclusive (`present`): exclusive fullscreen acquired by the
    /// presenter, and windows the driver must not make exclusive on its own.
    pub fse: Option<ash::ext::full_screen_exclusive::Device>,
    /// VK_EXT_swapchain_colorspace: HDR10 (ST 2084) swapchains where the display offers them.
    pub colorspaces: bool,
    /// VK_EXT_hdr_metadata: the HDR10 mastering metadata of an HDR swapchain.
    pub hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    /// bufferDeviceAddress enabled: guest imports and video-memory homes get
    /// GPU addresses that fault reports name (`note_gpu_range`).
    pub device_addresses: bool,
    /// robustBufferAccess2 and nullDescriptor enabled: loads past a storage
    /// buffer binding's range read 0, and a null buffer binds as all zeros
    /// (`tune hw_bounds`).
    pub robust2_null: bool,
    /// drawIndirectCount enabled: batched draws grow after recording
    /// (`exec::draw` draw runs).
    pub draw_indirect_count: bool,
    /// VK_EXT_mesh_shader (mesh stages without task stages): NGG primitive shaders that make
    /// their own primitives run as mesh stages (`rdna::translate::Spec::ngg_mesh`).
    /// DS_MESH=0: off.
    pub mesh: Option<ash::ext::mesh_shader::Device>,
    /// sparseBinding and sparseResidencyBuffer enabled (`DS_RESIDENT=1`:
    /// the residency mirror, `gpu::resident`).
    pub sparse_buffers: bool,
    /// shaderDrawParameters and drawIndirectFirstInstance enabled: vertex
    /// shaders of indirect draws take the start instance from
    /// gl_BaseInstance (`tune cpu_args_base`).
    pub draw_parameters: bool,
    /// The copy queue (a transfer-only queue family; `DS_COPY_QUEUE=0`:
    /// none): batch-start copies run on it beside the main queue (`exec`).
    pub copy: Option<CopyQueue>,
    /// Ordered async compute (RENDERER.md; `DS_ASYNC_COMPUTE` 2 or more at
    /// boot, `async_compute_boot`): a queue of a compute-only family that the
    /// compute queues' batches run on beside the main queue.
    pub compute: Option<ComputeQueue>,
    /// With `compute`: a timeline every submission to the main queue
    /// signals with the next value of `g_count` (`progress_signal`); a batch
    /// on the compute queue waits for the value current when it is
    /// submitted, after all earlier work of the main queue.
    pub g_progress: vk::Semaphore,
    g_count: AtomicU64,
    /// The distinct queue families buffers are used by (the main queue's,
    /// the copy queue's, the compute queue's).
    pub families: Vec<u32>,
    /// A timeline semaphore each batch on the main queue signals with its
    /// sequence (`exec`: batches submitted together, completions waited for
    /// by value).
    pub batches: vk::Semaphore,
    /// A timeline semaphore the host signals with a batch's sequence once
    /// its deferred effects (CP writes the CPU performs) ran: batches whose
    /// GPU-performed CP writes follow those wait for it
    /// (`exec::Exec::order_after_cpu`).
    pub cpu_done: vk::Semaphore,
    /// VK_KHR_pipeline_binary where the device has it (`pipeline_binaries`):
    /// the pipeline store keeps the driver's binaries (`gpu::pcache`).
    pub pbin: Option<pbin::Fns>,
}

/// The pipeline store keeps the driver's pipeline binaries (VK_KHR_pipeline_binary,
/// `gpu::pcache`) where the device has them (since 2026-11-08; `DS_PIPELINE_BINARIES=0`: cache
/// data only); read when the device is made. Binaries hold the compiled code themselves; the
/// store's cache data does not on this driver: on 2026-11-21 night two boots on a store of cache
/// data compiled every creation (1.4 s each, 1,834-1,903 of them), with the driver's own cache as
/// it was and with it in an empty folder, where at 18:00 the same store had served in 1.3 ms
/// (after other runs had filled the driver's cache, which is shared with every program); on
/// 2026-11-08 a reset of that cache did the same. (A store check's four small pipelines did serve
/// from cache data alone: not the real ones.) Some drivers refuse binaries across processes (the
/// other PC's refused 2,136 of 2,670 that night): the driver's own cache stays on beside them
/// since then (`DS_PB_NO_INTERNAL=1` turns it off, as before), so a refused binary's compile is
/// served from it when it holds the pipeline, as cache data had been there.
pub fn pipeline_binaries() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PIPELINE_BINARIES").ok().as_deref() != Some("0"))
}



/// A queue of a compute-only family (`Ctx::compute`) and the timeline its
/// batches signal with their sequence.
pub struct ComputeQueue {
    pub family: u32,
    pub queue: Mutex<vk::Queue>,
    pub batches: vk::Semaphore,
}

/// Ordered async compute is set up at boot (`DS_ASYNC_COMPUTE` 2 or more
/// when the device is made): the compute family's queue, the second
/// written-bit map, images shared between the families.
pub fn async_compute_boot() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::tune::async_compute() >= 2)
}

/// A transfer-only queue for batch-start copies, and its timeline.
pub struct CopyQueue {
    pub family: u32,
    pub queue: Mutex<vk::Queue>,
    /// Timeline semaphore: reaches a batch's sequence once the copies it
    /// made on this queue are done (signalled in sequence order).
    pub copied: vk::Semaphore,
}

/// Device extensions only presentation uses, left out of the pipeline binaries' compatibility
/// identity (`binary_compatibility`): whether a session has them (a display, `DS_PRESENT_STATS`,
/// HDR output, exclusive fullscreen) changes nothing a pipeline is made from.
const PRESENTATION_EXTENSIONS: [&str; 6] = ["VK_KHR_swapchain", "VK_KHR_present_id", "VK_KHR_present_wait", "VK_EXT_hdr_metadata", "VK_EXT_full_screen_exclusive", "VK_EXT_swapchain_maintenance1"];
static CTX: OnceLock<Ctx> = OnceLock::new();

/// The chosen device is one the translation's subgroup modes were checked on
/// (`shaders::plain_modes`); set when the device is chosen.
static SUBGROUP_MODES_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the chosen device is a design the translation's subgroup modes were checked on: NVIDIA's
/// before Blackwell (PCI device ids below 0x2B80: the RTX 40 series and older; the RTX 50 series
/// starts at 0x2B80). Their tests ran on an RTX 4090 and an RTX 4070 SUPER.
pub fn subgroup_modes_checked() -> bool {
    SUBGROUP_MODES_CHECKED.load(std::sync::atomic::Ordering::Relaxed)
}

fn modes_checked_on(vendor: u32, device: u32) -> bool {
    // On Linux the subgroup modes were also checked on a Blackwell card (an RTX PRO 6000,
    // 10de:2bb1, driver 615.78): with them and rdna's NaN handling the tutorial and the tunnel
    // render right, while the portable translation drew the 3D scene as scattered coloured
    // specks. So NVIDIA keeps the modes on Linux whatever the design (DS_PLAIN_MODES overrides).
    vendor == 0x10de && (device < 0x2b80 || cfg!(unix))
}

// Subgroup control flow and floating-point preservation are independent policies. Linux
// validates NVIDIA subgroup modes even on Blackwell; that must not disable its NaN guard.
fn nan_preserve_default(vendor: u32, device: u32) -> bool {
    vendor != 0x10de || device >= 0x2b80
}

/// Translated shaders declare maximal reconvergence (`exec::module_code`); set when the device is
/// made.
static MAX_RECONV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The device's pixel interlock is enabled (`pixel_interlock`).
static PIXEL_INTERLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Pixel programs can run as ordered critical sections (VK_EXT_fragment_shader_interlock's
/// pixel interlock, enabled at device creation).
pub fn pixel_interlock() -> bool {
    PIXEL_INTERLOCK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether every translated shader declares maximal reconvergence (`MaximallyReconvergesKHR`,
/// VK_KHR_shader_maximal_reconvergence; `exec::module_code` adds it to each module). The
/// translation assumes that a subgroup's invocations come back together at each structured merge
/// (cross-lane reads after a lane-guarded region, the dispatcher's rounds: RENDERER.md "Wave
/// semantics"), which Vulkan promises only to a shader declaring it; NVIDIA's compiler did so on
/// the RTX 40 series without it. On an RTX 5090 and an RTX 5080 (driver 621.24) players saw the
/// tunnel at the game's start black with what looked like exploding geometry, in 0.1.1 too, with
/// every compute program in the portable translation (issue #4, 2026-11-24): on the designs the
/// subgroup modes were not checked on (`subgroup_modes_checked`) shaders declare it since then.
/// `DS_MAX_RECONV=1` / `0` forces it on or off where the device offers it.
pub fn max_reconvergence() -> bool {
    MAX_RECONV.load(std::sync::atomic::Ordering::Relaxed)
}

/// Translated shaders declare SignedZeroInfNanPreserve (`exec::module_code`); set when the device
/// is made, with the widths the device allows (bit 0: 16, bit 1: 32, bit 2: 64).
static NAN_PRESERVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The widths the device lets a module declare SignedZeroInfNanPreserve for, whether or not the
/// translated shaders declare it (the NaN rules check runs both ways: `reconv::nan_check`).
static NAN_OFFERED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The widths the device offers for SignedZeroInfNanPreserve (bit 0: 16, bit 1: 32, bit 2: 64).
pub fn nan_preserve_offered() -> u32 {
    NAN_OFFERED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether every translated shader declares `SignedZeroInfNanPreserve` (SPV_KHR_float_controls).
/// Without it Vulkan lets a compiler assume that no value is a NaN or an infinity and ignore the
/// sign of zero, so it may fold an `OpIsNan` or `OpIsInf` to false. The translation tests NaNs
/// where the console's hardware does: a vertex whose position has a NaN or infinite component is
/// moved outside the clip volume so that its primitive is dropped, as the console's clipper drops
/// it (the title's instancing gives unused instance slots NaN positions; `translate::mem`'s
/// position export), v_cmp_class tests classes, v_cmp_u / v_cmp_o and v_med3 test their inputs;
/// since 2026-11-26 those tests read the bits (`alu::nan_bits`), which no driver can fold, and the
/// declaration still keeps the arithmetic's NaNs (`reconv::nan_check` logs both ways). On the RTX 40 series the
/// tests held without the declaration; before that guard the RTX 4090 drew those primitives as
/// streaks across the tutorial's opening tunnel, and on the RTX 50 series (driver 621.24 and
/// 621.35) players see that tunnel black with "vertex explosions" (issues #4 and #6, 2026-11-24):
/// on Blackwell, AMD and Intel (`nan_preserve_default`) shaders declare it
/// since then, for the widths the device allows (the RTX 4090 and 5090 report all three).
/// `DS_NAN_PRESERVE=1` / `0` forces it on or off where the device allows it.
pub fn nan_preserve() -> bool {
    NAN_PRESERVE.load(std::sync::atomic::Ordering::Relaxed) & 2 != 0
}

/// The widths `nan_preserve` declares (bit 0: 16, bit 1: 32, bit 2: 64).
pub fn nan_preserve_widths() -> u32 {
    NAN_PRESERVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `DS_MAX_RECONV`: Some(on) when set to 1 or 0.
fn max_reconv_forced() -> Option<bool> {
    match std::env::var("DS_MAX_RECONV").ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

thread_local! {
    /// What this thread is creating (`creating`), for the validation
    /// layer's messages.
    static CREATING: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Notes what this thread creates until the guard drops, for the validation
/// layer's messages (only under it).
pub fn creating(what: impl FnOnce() -> String) -> Option<CreatingGuard> {
    try_ctx().filter(|c| c.validation)?;
    CREATING.with(|c| *c.borrow_mut() = what());
    Some(CreatingGuard)
}

pub struct CreatingGuard;

impl Drop for CreatingGuard {
    fn drop(&mut self) {
        CREATING.with(|c| c.borrow_mut().clear());
    }
}

/// Names an object for the validation layer's messages (only under it).
pub fn name_object<H: vk::Handle>(handle: H, name: &str) {
    if let Some(n) = ctx().names.as_ref() {
        if let Ok(name) = std::ffi::CString::new(name) {
            let _ = unsafe { n.set_debug_utils_object_name(&vk::DebugUtilsObjectNameInfoEXT::default().object_handle(handle).object_name(&name)) };
        }
    }
}

/// The device takes the mirror-once sampler address mode (`samplerMirrorClampToEdge`, enabled).
static MIRROR_CLAMP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The device waits for presents (`DS_PRESENT_STATS=1`: VK_KHR_present_id and present_wait).
pub static PRESENT_WAIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static FILTER_MINMAX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether samplers may give the least or greatest texel under their filter (`Images::sampler`).
pub fn filter_minmax() -> bool {
    FILTER_MINMAX.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether samplers may use `MIRROR_CLAMP_TO_EDGE` (`Images::sampler`).
pub fn mirror_clamp() -> bool {
    MIRROR_CLAMP.load(std::sync::atomic::Ordering::Relaxed)
}

/// The device makes sparse 2D images whose unbound memory reads as zero and drops writes
/// (`sparseResidencyImage2D`, `residencyNonResidentStrict`, on the main queue's family) and views
/// with a least level of detail (VK_EXT_image_view_min_lod): a small card's textures without their
/// top level (`images::top_out`, issue #27).
static SPARSE_IMAGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPARSE_ZEROS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a sparse buffer's pages without memory read as 0 (`residencyNonResidentStrict`; without
/// it their contents are undefined, `Exec::fe2_place_behind`).
pub fn sparse_zeros() -> bool {
    SPARSE_ZEROS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn sparse_images() -> bool {
    SPARSE_IMAGES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn ctx() -> &'static Ctx {
    CTX.get().expect("Vulkan not initialized")
}

pub fn try_ctx() -> Option<&'static Ctx> {
    CTX.get()
}

unsafe extern "system" fn debug_cb(
    sev: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
    // (The layer reports a module's SPIR-V while creating it, on the
    // creating thread: what that thread is creating, `creating`.)
    let what = CREATING.with(|c| c.borrow().clone());
    let msg = if what.is_empty() { msg.into_owned() } else { format!("{msg} [while creating {what}]") };
    if sev.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        crate::error!("vulkan: {msg}");
    } else {
        crate::warn!("vulkan: {msg}");
    }
    vk::FALSE
}

/// Vulkan initialization step reached (an init watchdog names it: two boots
/// hung before initialization logged anything, the queues waiting for it).
static INIT_STAGE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const INIT_STAGES: [&str; 6] = ["loading the Vulkan loader", "creating the instance", "enumerating devices", "creating the device", "finishing", "done"];

fn init_stage(k: u8) {
    INIT_STAGE.store(k, std::sync::atomic::Ordering::SeqCst);
}

pub fn init() -> Result<(), String> {
    if let Some(n) = std::env::var("DS_WAIT_IDLE").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&n| n > 0) {
        rdna::translate::set_wait_idle(n);
        crate::info!("gpu: waves leave a loop that waits for others after {n} idle passes (DS_WAIT_IDLE)");
    }
    if let Some(n) = std::env::var("DS_LOOP_LIMIT").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&n| n > 0) {
        rdna::translate::set_loop_limit(n);
        crate::info!("gpu: loop watchdog limit {n} blocks per invocation (DS_LOOP_LIMIT)");
    }
    if CTX.get().is_some() {
        return Ok(());
    }
    // Reports a driver call that does not return (every queue waits for init).
    let _ = std::thread::Builder::new().name("vk-init-watchdog".into()).spawn(|| {
        for s in 1..=12 {
            std::thread::sleep(std::time::Duration::from_secs(10));
            let k = INIT_STAGE.load(std::sync::atomic::Ordering::SeqCst) as usize;
            if k >= INIT_STAGES.len() - 1 {
                return;
            }
            crate::warn!("Vulkan initialization still {} after {} s", INIT_STAGES[k], 10 * s);
        }
    });
    let r = init_inner();
    init_stage(INIT_STAGES.len() as u8 - 1);
    r
}

/// The validation layer of a Vulkan SDK copied into the project
/// (local-data/research/vulkan-sdk/<version>/Bin: the LunarG installer's
/// `copy_only=1`, nothing registered with the system), the newest version.
fn local_layer_dir() -> Option<std::path::PathBuf> {
    let data = crate::run_dir()?.parent()?.parent()?.to_path_buf();
    let mut dirs: Vec<_> = std::fs::read_dir(data.join("research").join("vulkan-sdk")).ok()?.flatten().map(|e| e.path().join("Bin")).filter(|p| p.join("VkLayer_khronos_validation.json").is_file()).collect();
    dirs.sort();
    dirs.pop()
}

fn init_inner() -> Result<(), String> {
    unsafe {
        init_stage(0);
        // DS_VK_VALIDATION without a layer path of its own: the project's
        // SDK copy (`local_layer_dir`), for the loader to find (set before it
        // loads; this diagnosis only).
        if validation_requested(std::env::var_os("DS_VK_VALIDATION").as_deref()) && std::env::var_os("VK_ADD_LAYER_PATH").is_none() {
            if let Some(dir) = local_layer_dir() {
                crate::info!("Vulkan validation layer from {}", dir.display());
                std::env::set_var("VK_ADD_LAYER_PATH", &dir);
            }
        }
        let entry = ash::Entry::load().map_err(|e| format!("loading Vulkan: {e}"))?;
        init_stage(1);
        let app_name = c"prism5";
        let app = vk::ApplicationInfo::default()
            .application_name(app_name)
            .engine_name(app_name)
            .api_version(vk::API_VERSION_1_3);
        let layers_avail = entry.enumerate_instance_layer_properties().unwrap_or_default();
        let want_validation = validation_requested(std::env::var_os("DS_VK_VALIDATION").as_deref());
        let validation_name = c"VK_LAYER_KHRONOS_validation";
        let has_validation = layers_avail.iter().any(|l| CStr::from_ptr(l.layer_name.as_ptr()) == validation_name);
        let validation = want_validation && has_validation;
        if want_validation && !has_validation {
            crate::warn!("DS_VK_VALIDATION set but the Khronos validation layer is not installed");
        }
        let layers: Vec<*const c_char> = if validation { vec![validation_name.as_ptr()] } else { vec![] };
        let surface_extensions = window::instance_extensions()?;
        let mut exts: Vec<_> = surface_extensions.iter().map(|s| s.as_ptr()).collect();
        let inst_exts = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
        let inst_has = |n: &CStr| inst_exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
        // Display modes and HDR (`present`): surface queries with chained structures (exclusive
        // fullscreen needs them) and the HDR10 color spaces, where the loader offers them.
        let surface_caps2 = inst_has(ash::khr::get_surface_capabilities2::NAME);
        if surface_caps2 {
            exts.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        let colorspaces = inst_has(ash::ext::swapchain_colorspace::NAME);
        if colorspaces {
            exts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        // Command labels for GPU Trace (DS_GPU_LABELS=1).
        let want_labels = std::env::var("DS_GPU_LABELS").ok().as_deref() == Some("1");
        let has_debug_utils = inst_has(ash::ext::debug_utils::NAME);
        let labels_on = want_labels && has_debug_utils;
        if want_labels && !has_debug_utils {
            crate::warn!("DS_GPU_LABELS=1 but VK_EXT_debug_utils is unavailable");
        }
        if validation || labels_on {
            exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        // The upscalers' instance extensions (`super::upscale`: XeSS's, Streamline's for DLSS).
        let up_inst = crate::gpu::upscale::instance_extensions(&inst_exts);
        for e in &up_inst {
            if !exts.iter().any(|&x| CStr::from_ptr(x) == e.as_c_str()) {
                exts.push(e.as_ptr());
            }
        }
        // Portability drivers (MoltenVK on macOS) are listed only to instances that ask for them.
        let portability = cfg!(target_os = "macos") && inst_has(ash::khr::portability_enumeration::NAME);
        if portability {
            exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
        }
        let ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers).enabled_extension_names(&exts);
        let ici = if portability { ici.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR) } else { ici };
        let instance = entry.create_instance(&ici, None).map_err(|e| format!("vkCreateInstance: {e}"))?;
        init_stage(2);
        if validation {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let mci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL)
                .pfn_user_callback(Some(debug_cb));
            let _ = du.create_debug_utils_messenger(&mci, None);
        }
        // Pick a device the port can use: Vulkan 1.3, a graphics+compute queue and the extensions
        // it always enables; a native driver before a translation layer's device (Microsoft's
        // D3D12 one, installed with Windows' compatibility pack, lists every card again, without
        // push descriptors), then by kind: discrete, integrated, virtual, the CPU's; among
        // equals the last discrete one, else the first (the old rule; a CPU driver such as
        // lavapipe passes every check, the second review of 2026-11-25). (Until 2026-11-25 the
        // last discrete device was taken whatever it offered: a player's RTX 3060 Ti failed with
        // "vkCreateDevice: Extension specified does not exist", likely such a device.) None
        // usable: the old rule, and its error.
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("enumerate devices: {e}"))?;
        let mut chosen: Option<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
        let mut chosen_rank = i32::MIN;
        let mut fallback: Option<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
        let mut seen = Vec::new();
        for &pd in &pdevs {
            let props = instance.get_physical_device_properties(pd);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let mut dp = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dp);
            instance.get_physical_device_properties2(pd, &mut p2);
            let driver = CStr::from_ptr(dp.driver_name.as_ptr()).to_string_lossy().into_owned();
            let layered = matches!(dp.driver_id, vk::DriverId::MESA_DOZEN | vk::DriverId::MESA_VENUS | vk::DriverId::MOLTENVK);
            // (Its buffers lie in the upper half of the address space, by its choice of range.)
            if dp.driver_id == vk::DriverId::MESA_RADV {
                rdna::translate::set_high_addresses(true);
            }
            let qfs = instance.get_physical_device_queue_family_properties(pd);
            let qf = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));
            let exts = instance.enumerate_device_extension_properties(pd).unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            let mut lacks: Vec<String> = Vec::new();
            if vk::api_version_major(props.api_version) == 1 && vk::api_version_minor(props.api_version) < 3 {
                lacks.push(format!("Vulkan 1.3 (it offers 1.{})", vk::api_version_minor(props.api_version)));
            }
            if qf.is_none() {
                lacks.push("a graphics and compute queue".into());
            }
            for n in [ash::khr::swapchain::NAME, ash::khr::push_descriptor::NAME] {
                if !has(n) {
                    lacks.push(n.to_string_lossy().into_owned());
                }
            }
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            seen.push(format!(
                "{name} ({:?}, driver {driver}{}{})",
                props.device_type,
                if layered { ", a translation layer" } else { "" },
                if lacks.is_empty() { String::new() } else { format!("; lacks {}", lacks.join(", ")) }
            ));
            if let Some(qf) = qf {
                if fallback.is_none() || discrete {
                    fallback = Some((pd, qf as u32, props));
                }
                if lacks.is_empty() {
                    let kind = match props.device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                        vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                        _ => 0,
                    };
                    // Preserve Linux's NVIDIA preference among usable native devices.
                    let rank = if layered { 0 } else { 20 } + kind * 2
                        + i32::from(cfg!(unix) && props.vendor_id == 0x10de);
                    if rank > chosen_rank || (rank == chosen_rank && discrete) {
                        chosen_rank = rank;
                        chosen = Some((pd, qf as u32, props));
                    }
                }
            }
        }
        // (Every card Vulkan lists, for a player's report: a laptop with two graphics chips.)
        crate::info!(
            "Vulkan devices: {} (taken: a usable one, a native driver before a translation layer, then discrete, integrated, virtual, the CPU's (Linux prefers NVIDIA within a kind), among equals the last discrete one, else the first; none usable: the last discrete one, else the first)",
            seen.join(", ")
        );
        let (pdev, qf, props) = chosen.or(fallback).ok_or("no Vulkan device with graphics+compute")?;
        OWN_MEMORY.store(props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU, std::sync::atomic::Ordering::Relaxed);
        let device_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        // (The design decides the translation's subgroup modes: `shaders::plain_modes`.)
        let checked = modes_checked_on(props.vendor_id, props.device_id);
        SUBGROUP_MODES_CHECKED.store(checked, std::sync::atomic::Ordering::Relaxed);
        // (The card's adapter id: other programs' video memory is counted on this card only,
        // `hostload`; a PC with an integrated GPU beside it lists both, and their sum read 40-68 GB
        // on a 12 GB card, issue #5 and a Discord report of 2026-11-25.)
        {
            let mut idp = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp);
            instance.get_physical_device_properties2(pdev, &mut p2);
            if idp.device_luid_valid == vk::TRUE {
                crate::hostload::set_adapter_luid(idp.device_luid);
            }
            // (NVIDIA's NVML names the same card by this id: the overlay's GPU figures.)
            crate::perfhud::set_device(props.vendor_id, idp.device_uuid);
        }
        crate::info!(
            "Vulkan device ids: PCI {:04x}:{:04x}; the translation's subgroup modes {} (DS_PLAIN_MODES=1 or 0 overrides)",
            props.vendor_id,
            props.device_id,
            if checked { "on: a design they were checked on" } else { "off: not checked on this design, every compute program in the portable translation" }
        );
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        instance.get_physical_device_properties2(pdev, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut driver));
        crate::gpu::compile::BIG_MEASURED.store(driver.driver_id == vk::DriverId::MESA_RADV || cfg!(windows) && driver.driver_id == vk::DriverId::AMD_PROPRIETARY, std::sync::atomic::Ordering::Relaxed);
        DRIVER_ID.store(driver.driver_id.as_raw(), std::sync::atomic::Ordering::Relaxed);
        // (The driver's version and pipeline cache id: players' logs are compared by them.)
        let driver_desc = {
            let v = props.driver_version;
            let ver = if props.vendor_id == 0x10de { format!("{}.{:02}", v >> 22, (v >> 14) & 0xff) } else { format!("{}.{}.{}", v >> 22, (v >> 12) & 0x3ff, v & 0xfff) };
            let uuid: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
            format!("driver {ver} ({v:#x}), pipeline cache {uuid}")
        };
        let prio = [1.0f32];
        // A transfer-only family for the copy queue (`DS_COPY_QUEUE=0`: none).
        let copy_family = if std::env::var("DS_COPY_QUEUE").ok().as_deref() != Some("0") {
            instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::TRANSFER) && !q.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
                .map(|f| f as u32)
        } else {
            None
        };
        // A compute-only family (ordered async compute).
        let compute_family = if async_compute_boot() || gdeflate::requested() {
            instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .map(|f| f as u32)
        } else {
            None
        };
        // (Two queues of the graphics family when it has them: the second for the hidden
        // present, `Ctx::present_queue`.)
        let prio2 = [1.0f32, 0.5];
        // (With Streamline's queues too, frame generation's: `up_dev` below.)
        let mut prio_all: Vec<f32> = Vec::new();
        // (`DS_PRESENT_QUEUE=0`: one queue, as on a device with one in that family: a test.)
        let gfx_queues = if std::env::var("DS_PRESENT_QUEUE").ok().as_deref() == Some("0") { 1 } else { instance.get_physical_device_queue_family_properties(pdev).get(qf as usize).map_or(1, |q| q.queue_count) };
        let mut qci = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(if gfx_queues >= 2 { &prio2[..] } else { &prio[..] })];
        if let Some(f) = copy_family {
            qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio));
        }
        let compute_prio = [if async_compute_boot() { 1.0f32 } else { 0.25f32 }];
        if let Some(f) = compute_family {
            qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&compute_prio));
        }
        let host_import = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::external_memory_host::NAME);
        let mut dexts = vec![ash::khr::swapchain::NAME.as_ptr(), ash::khr::push_descriptor::NAME.as_ptr()];
        if host_import {
            dexts.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        // The platform's way of importing guest memory, when the host-pointer route is not
        // enough (`hostmem`).
        let hostmem_on = {
            let exts = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            hostmem::device_extensions(&has, &mut dexts)
        };
        // Exclusive fullscreen under the application's control, and borderless windows the
        // driver may not turn into exclusive mode (`present`); HDR metadata for HDR10 output.
        let dev_exts = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
        let dev_has = |n: &CStr| dev_exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
        #[cfg(target_os = "linux")]
        let image_export = image_export::device_extensions(&instance, pdev, props.vendor_id, &dev_has, &mut dexts);
        // (`sysstock::apart`: amdgpu only, the one driver whose lock was measured.)
        #[cfg(target_os = "linux")]
        if crate::gpu::tune::stock_apart() && props.vendor_id == 0x1002 && dev_has(ash::khr::external_memory_fd::NAME) {
            if !dexts.iter().any(|&e| CStr::from_ptr(e) == ash::khr::external_memory_fd::NAME) {
                dexts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            }
            super::sysstock::APART.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // Stencil export for feeding a multisampled stencil from its colour view in one draw
        // (`Exec::feed_stencil`), only with `tune msaa_real`: without it eight draws, one a bit.
        // (Off, the device's extensions and so its pipelines' contract stay as they were.)
        if crate::gpu::tune::msaa_real() && dev_has(ash::ext::shader_stencil_export::NAME) {
            dexts.push(ash::ext::shader_stencil_export::NAME.as_ptr());
            STENCIL_EXPORT.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // (M7a GPU edges: the batch timeline exported, native timelines imported.)
        if external_edges() && dev_has(ash::khr::external_semaphore_fd::NAME) && !dexts.iter().any(|&e| CStr::from_ptr(e) == ash::khr::external_semaphore_fd::NAME) {
            dexts.push(ash::khr::external_semaphore_fd::NAME.as_ptr());
        }
        let has_fse = cfg!(windows) && surface_caps2 && dev_has(ash::ext::full_screen_exclusive::NAME) && std::env::var("DS_NO_FSE").is_err();
        if has_fse {
            dexts.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
        }
        // On-screen frame times (`DS_PRESENT_STATS=1`, diagnosis): each present's id waited for
        // until it is shown (VK_KHR_present_id, VK_KHR_present_wait; `present::stats_line`).
        let has_pw = std::env::var("DS_PRESENT_STATS").ok().as_deref() == Some("1") && dev_has(ash::khr::present_id::NAME) && dev_has(ash::khr::present_wait::NAME) && {
            let mut a = vk::PhysicalDevicePresentIdFeaturesKHR::default();
            let mut b = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut a).push_next(&mut b);
            instance.get_physical_device_features2(pdev, &mut f2);
            a.present_id != 0 && b.present_wait != 0
        };
        if has_pw {
            dexts.push(ash::khr::present_id::NAME.as_ptr());
            dexts.push(ash::khr::present_wait::NAME.as_ptr());
        }
        PRESENT_WAIT.store(has_pw, std::sync::atomic::Ordering::Relaxed);
        if std::env::var("DS_PRESENT_STATS").ok().as_deref() == Some("1") {
            crate::info!("present waits (DS_PRESENT_STATS=1): {}", if has_pw { "on" } else { "the device has no present id or present wait" });
        }
        let mut pid_f = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut pw_f = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
        let has_hdr_meta = colorspaces && dev_has(ash::ext::hdr_metadata::NAME);
        if has_hdr_meta {
            dexts.push(ash::ext::hdr_metadata::NAME.as_ptr());
        }
        // The upscalers' device extensions and features (`super::upscale`).
        let up_dev = crate::gpu::upscale::device_needs(&instance, pdev);
        // Streamline's own queues (frame generation's) after the port's in the graphics family.
        let host_q = qci[0].queue_count;
        let sl_q = up_dev.sl_graphics_queues + up_dev.sl_compute_queues;
        if sl_q > 0 {
            let have = instance.get_physical_device_queue_family_properties(pdev).get(qf as usize).map_or(0, |q| q.queue_count);
            if host_q + sl_q <= have {
                prio_all = (0..host_q + sl_q).map(|i| if i == 0 { 1.0 } else { 0.5 }).collect();
                qci[0] = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio_all);
                crate::gpu::upscale::frame_generation_queues(up_dev.sl_graphics_queues, up_dev.sl_compute_queues);
            } else {
                crate::gpu::upscale::frame_generation_queues_missing(have, host_q + sl_q);
            }
        }
        for e in &up_dev.extensions {
            if !dexts.iter().any(|&x| CStr::from_ptr(x) == e.as_c_str()) {
                dexts.push(e.as_ptr());
            }
        }
        let memory_budget = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::memory_budget::NAME);
        if memory_budget {
            dexts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let calibrated = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::calibrated_timestamps::NAME)
            && ash::ext::calibrated_timestamps::Instance::new(&entry, &instance)
                .get_physical_device_calibrateable_time_domains(pdev)
                .is_ok_and(|d| d.contains(&vk::TimeDomainEXT::DEVICE) && d.contains(&window::time_domain()));
        if calibrated {
            dexts.push(ash::ext::calibrated_timestamps::NAME.as_ptr());
        }
        // Device faults: the faulting addresses and the driver's description
        // after a device loss.
        let has_fault_ext = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::device_fault::NAME);
        let mut fault_supported = vk::PhysicalDeviceFaultFeaturesEXT::default();
        if has_fault_ext {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fault_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let has_fault = has_fault_ext && fault_supported.device_fault != 0;
        let mut fault_f = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true).device_fault_vendor_binary(fault_supported.device_fault_vendor_binary != 0);
        if has_fault {
            dexts.push(ash::ext::device_fault::NAME.as_ptr());
        }
        if dev_has(BVH_INTERSECT_RAY) {
            dexts.push(BVH_INTERSECT_RAY.as_ptr());
            let on = super::tune::rt_hw();
            BVH_HW.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::info!("ray tests: {}", if on { "the card's own instruction (VK_MESAX_shader_bvh_intersect_ray; `DS_RT_HW=0` keeps them in arithmetic)" } else { "in arithmetic (DS_RT_HW=0; the driver offers the card's instruction)" });
        }
        let want_ckpt = std::env::var("DS_GPU_CHECKPOINTS").ok().as_deref() == Some("1");
        let offers = |name: &CStr| want_ckpt && instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name);
        let ckpt_nv = offers(ash::nv::device_diagnostic_checkpoints::NAME);
        let ckpt_amd = !ckpt_nv && offers(ash::amd::buffer_marker::NAME);
        if ckpt_nv {
            dexts.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
        } else if ckpt_amd {
            dexts.push(ash::amd::buffer_marker::NAME.as_ptr());
        } else if want_ckpt {
            crate::warn!("DS_GPU_CHECKPOINTS=1 but neither VK_NV_device_diagnostic_checkpoints nor VK_AMD_buffer_marker is available");
        }
        let has_marker = ckpt_amd
            || instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::amd::buffer_marker::NAME);
        if has_marker && !ckpt_amd {
            dexts.push(ash::amd::buffer_marker::NAME.as_ptr());
        }
        let want_stats = std::env::var("DS_PIPELINE_STATS").ok().as_deref() == Some("1");
        let has_stats = want_stats
            && instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::pipeline_executable_properties::NAME);
        if has_stats {
            dexts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
        } else if want_stats {
            crate::warn!("DS_PIPELINE_STATS=1 but VK_KHR_pipeline_executable_properties is unavailable");
        }
        let mut stats_f = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        // Out-of-range buffer/image accesses must not fault: GCN bounds-checks
        // buffer accesses against the descriptor (loads return 0, stores are
        // dropped), and titles rely on it. robustness2 gives exactly that.
        let has_robust2 = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::robustness2::NAME);
        let mut r2_supported = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        if has_robust2 {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut r2_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(r2_supported.robust_buffer_access2 != 0)
            .robust_image_access2(r2_supported.robust_image_access2 != 0)
            .null_descriptor(r2_supported.null_descriptor != 0);
        if has_robust2 {
            dexts.push(ash::ext::robustness2::NAME.as_ptr());
        }
        // 64-bit image atomics (a visibility buffer's depth-and-id max on R32G32 texels): the
        // translator declares such images R64 and the runtime binds an R64 view
        // (`rdna::translate::image_int64_atomics`); without the feature they act on the low
        // 32 bits. DS_IMAGE_INT64=0 keeps them off.
        let has_img64 = std::env::var("DS_IMAGE_INT64").ok().as_deref() != Some("0")
            && instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::shader_image_atomic_int64::NAME);
        let mut img64_supported = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        if has_img64 {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut img64_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let img64 = has_img64 && img64_supported.shader_image_int64_atomics != 0;
        let mut img64_f = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default().shader_image_int64_atomics(img64);
        if img64 {
            dexts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
        }
        // Multiply-adds that stay one and the median of three halves, on AMD's devices, whose float
        // instructions are the console's (`rdna::translate::set_native_float` needs both).
        let mut fma_features = ShaderFmaFeatures::default();
        let native_float = props.vendor_id == 0x1002 && dev_has(ash::amd::shader_trinary_minmax::NAME) && dev_has(SHADER_FMA) && {
            let mut f2 = vk::PhysicalDeviceFeatures2::default();
            f2.p_next = (&raw mut fma_features).cast();
            instance.get_physical_device_features2(pdev, &mut f2);
            fma_features.float16 != 0 && fma_features.float32 != 0
        };
        if native_float {
            dexts.push(ash::amd::shader_trinary_minmax::NAME.as_ptr());
            dexts.push(SHADER_FMA.as_ptr());
        }
        // The device's clock in shaders (`s_memrealtime`, `rdna::translate::shader_clock_div`), with
        // calibrated timestamps, which put the title's GPU timestamps in the same clock
        // (`cp::gpu_clock`). DS_SHADER_CLOCK=0 keeps it off.
        let has_clock = calibrated
            && std::env::var("DS_SHADER_CLOCK").ok().as_deref() != Some("0")
            && instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::shader_clock::NAME);
        let mut clock_supported = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
        if has_clock {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut clock_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let ticks = 10.0 / instance.get_physical_device_properties(pdev).limits.timestamp_period;
        let clock_on = has_clock && clock_supported.shader_device_clock != 0 && ticks > 0.9 && (ticks - ticks.round()).abs() < 0.05 * ticks;
        let mut clock_f = vk::PhysicalDeviceShaderClockFeaturesKHR::default().shader_device_clock(clock_on);
        if clock_on {
            dexts.push(ash::khr::shader_clock::NAME.as_ptr());
            rdna::translate::set_shader_clock_div(ticks.round() as u32);
        }
        crate::info!("device clock in shaders: {clock_on} ({ticks:.3} ticks per 10 ns)");
        // Mesh stages (NGG primitive shaders that make their own primitives: Nanite's raster).
        let has_mesh = std::env::var("DS_MESH").ok().as_deref() != Some("0")
            && instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::mesh_shader::NAME);
        let mut mesh_supported = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        if has_mesh {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let mesh_on = has_mesh && mesh_supported.mesh_shader != 0;
        let mut mesh_f = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(mesh_on);
        if mesh_on {
            dexts.push(ash::ext::mesh_shader::NAME.as_ptr());
        }
        crate::info!("mesh stages (NGG primitive shaders making their own primitives): {mesh_on}");
        rdna::translate::set_image_int64_atomics(img64);
        crate::info!("64-bit image atomics: {img64}");
        // Without robustBufferAccess2 (MoltenVK: Metal has no buffer robustness) a write past a
        // binding lands in whatever memory follows it, where the hardware drops it; the
        // translator then checks each access itself (`rdna::translate::SOFT_BOUNDS`).
        // (The checks use each resource's bound bytes from its resource info, not
        // OpArrayLength: MoltenVK's buffer sizes behind it were wrong for some bindings.)
        let soft_bounds = match std::env::var("DS_SOFT_BOUNDS").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => r2_supported.robust_buffer_access2 == 0,
        };
        rdna::translate::SOFT_BOUNDS.store(soft_bounds, std::sync::atomic::Ordering::Relaxed);

        rdna::translate::PV_DERIVATIVES.store(std::env::var("DS_PV_DERIVATIVES").ok().as_deref() == Some("1"), std::sync::atomic::Ordering::Relaxed);
        crate::info!("shader buffer accesses checked in software (no robustBufferAccess2): {soft_bounds}");
        // Fragment barycentrics: the title interpolates some attributes itself
        // from each vertex's value (v_interp_mov of P10/P20).
        let has_bary_ext = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::fragment_shader_barycentric::NAME);
        let mut bary_supported = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        if has_bary_ext {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut bary_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        // (macOS: MoltenVK reports fragment barycentrics, but Metal has no per-vertex inputs,
        // which the title's pixel stages need: the tessellation route below instead.)
        let barycentric = has_bary_ext && bary_supported.fragment_shader_barycentric != 0 && gpu_compat() != Some("intel")
            && (!cfg!(target_os = "macos") || std::env::var("DS_PER_VERTEX").ok().as_deref() == Some("1"));
        // The title interpolates packed 16-bit attributes itself from each vertex's value and
        // the barycentric registers: without the extension a geometry shader hands those pixel
        // stages each vertex's values and the barycentrics (`DS_BARY_GS=0`: none, every pixel
        // gets vertex 0's value and surfaces look faceted, FINDINGS.md 2026-11-11).
        let core_f = instance.get_physical_device_features(pdev);
        // Without geometry shaders (Metal) the same stage inputs come from generated
        // tessellation stages: each triangle a three-point patch, tessellated once
        // (`rdna::translate::gs::bary_tess`; opt-in, `DS_BARY_TESS=1`: on MoltenVK the GPU
        // stopped completing work in the first level's arrival scene, 2026-12-07).
        let bary_tess = !barycentric && core_f.geometry_shader == 0 && core_f.tessellation_shader != 0 && std::env::var("DS_BARY_TESS").ok().as_deref() == Some("1") && std::env::var("DS_BARY_GS").ok().as_deref() != Some("0");
        let bary_gs = !barycentric && (core_f.geometry_shader != 0 || bary_tess) && std::env::var("DS_BARY_GS").ok().as_deref() != Some("0");
        if bary_tess {
            crate::info!("Vulkan: no fragment shader barycentrics or geometry shaders: pixel shaders that interpolate their own attributes get each vertex's values from generated tessellation stages");
        }
        // MoltenVK (Metal) has no per-vertex fragment inputs (`rdna::translate::NO_PER_VERTEX`).
        let no_per_vertex = cfg!(target_os = "macos") && !bary_gs && !barycentric && std::env::var("DS_PER_VERTEX").ok().as_deref() != Some("1");
        rdna::translate::NO_PER_VERTEX.store(no_per_vertex, std::sync::atomic::Ordering::Relaxed);
        if bary_gs {
            crate::info!("Vulkan: no fragment shader barycentrics (VK_KHR_fragment_shader_barycentric): pixel shaders that interpolate their own attributes get them from a geometry shader");
        } else if !barycentric {
            crate::warn!("Vulkan: no fragment shader barycentrics (VK_KHR_fragment_shader_barycentric) and no geometry shaders: surfaces whose shaders interpolate their own attributes will look faceted on this device");
        }
        // Partitioned subgroup operations (write marks ORed per map word:
        // `rdna::translate::Spec::marks_part`).
        let partitioned = gpu_compat().is_none()
            && instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
                .iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::nv::shader_subgroup_partitioned::NAME);
        if partitioned {
            dexts.push(ash::nv::shader_subgroup_partitioned::NAME.as_ptr());
        }
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default().fragment_shader_barycentric(true);
        if barycentric {
            dexts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
        }
        // Maximal reconvergence (`max_reconvergence`): on the designs the subgroup modes were not
        // checked on, or as `DS_MAX_RECONV` says, where the device offers it (with the subgroup
        // uniform control flow extension it requires). Not enabled elsewhere: the device the
        // checked designs' stored pipelines were made on stays as it was.
        let mr_wanted = max_reconv_forced().unwrap_or(!checked);
        let mr_offered = {
            let exts = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            if has(ash::khr::shader_maximal_reconvergence::NAME) && has(ash::khr::shader_subgroup_uniform_control_flow::NAME) {
                let mut mr = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
                let mut ucf = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mr).push_next(&mut ucf);
                instance.get_physical_device_features2(pdev, &mut f2);
                mr.shader_maximal_reconvergence != 0 && ucf.shader_subgroup_uniform_control_flow != 0
            } else {
                false
            }
        };
        let max_reconv = mr_wanted && mr_offered;
        if max_reconv {
            dexts.push(ash::khr::shader_subgroup_uniform_control_flow::NAME.as_ptr());
            dexts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        MAX_RECONV.store(max_reconv, std::sync::atomic::Ordering::Relaxed);
        // Pixel interlock (VK_EXT_fragment_shader_interlock): pixel programs with primitive-ordered
        // pixel shading waits run as ordered critical sections (`rdna::translate::Spec::pops_interlock`);
        // without it their waits only pass. `DS_PIXEL_INTERLOCK=0`: not used.
        let pixel_interlock = std::env::var("DS_PIXEL_INTERLOCK").ok().as_deref() != Some("0") && {
            let exts = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::fragment_shader_interlock::NAME) && {
                let mut fi = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fi);
                instance.get_physical_device_features2(pdev, &mut f2);
                // (And demotion: a discarded fragment must still reach the section's end.)
                let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
                instance.get_physical_device_features2(pdev, &mut f2);
                fi.fragment_shader_pixel_interlock != 0 && f13.shader_demote_to_helper_invocation != 0
            }
        };
        if pixel_interlock {
            dexts.push(ash::ext::fragment_shader_interlock::NAME.as_ptr());
        }
        PIXEL_INTERLOCK.store(pixel_interlock, std::sync::atomic::Ordering::Relaxed);
        crate::info!("Vulkan: pixel interlock {} (primitive-ordered pixel shading waits; DS_PIXEL_INTERLOCK=0 turns it off)", if pixel_interlock { "on" } else { "off: such waits only pass" });
        let mut fi_f = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default().fragment_shader_pixel_interlock(true);
        crate::info!("effective translation policy: source={} portable={} maximal_reconvergence={} per_lane={} (DS_PLAIN_MODES={:?}, DS_MAX_RECONV={:?}); pipeline binaries verify SPIR-V plus reconvergence fingerprint",
            rdna::SOURCE_HASH, super::shaders::plain_modes(), max_reconv, super::tune::per_lane(),
            std::env::var("DS_PLAIN_MODES").ok(), std::env::var("DS_MAX_RECONV").ok());
        crate::info!(
            "Vulkan: maximal reconvergence {} (offered {mr_offered}, wanted {mr_wanted}: {}; DS_MAX_RECONV=1 or 0 overrides)",
            if max_reconv { "on: every translated shader declares it" } else { "off" },
            match max_reconv_forced() {
                Some(_) => "DS_MAX_RECONV",
                None if checked => "a design the translation was checked on",
                None => "a design the translation was not checked on",
            }
        );
        let mut mr_f = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        let mut ucf_f = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default().shader_subgroup_uniform_control_flow(true);
        // Subgroups: the translation's cross-lane code (ballots, lane reads, wave halves) is
        // written for subgroups of 32 lanes, NVIDIA's only size. Where the device's default
        // differs (AMD 64, Intel 8 to 32), the stages it lets a pipeline give a size get 32
        // (subgroupSizeControl, Vulkan 1.3); `DS_SUBGROUP32=1` does so on any device (a test
        // of the path), `=0` never.
        let (subgroup_size, subgroup32, wave64_fragment, wave64_compute, compute_subgroups32, sg_note) = {
            let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p13);
            instance.get_physical_device_properties2(pdev, &mut p2);
            let mut f13s = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13s);
            instance.get_physical_device_features2(pdev, &mut f2);
            let control = f13s.subgroup_size_control != 0 && p13.min_subgroup_size <= 32 && p13.max_subgroup_size >= 32;
            let wanted = match std::env::var("DS_SUBGROUP32").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => p11.subgroup_size != 32 || gpu_compat().is_some(),
            };
            // AMD RDNA2 and Intel let compute alone be given a size (RDNA3 and 4 fragment too).
            let allowed = if gpu_compat().is_some() { p13.required_subgroup_size_stages & vk::ShaderStageFlags::COMPUTE } else { p13.required_subgroup_size_stages };
            let stages = if wanted && control { allowed } else { vk::ShaderStageFlags::empty() };
            // (Fragment stages already given a size, so the feature is on.)
            let wave64 = stages.contains(vk::ShaderStageFlags::FRAGMENT) && p13.min_subgroup_size <= 64 && p13.max_subgroup_size >= 64 && std::env::var("DS_WAVE_SUBGROUPS").ok().as_deref() != Some("0");
            // (Compute in subgroups of 64: the lanes a block runs together must be the wave's
            // EXEC, so only with maximal reconvergence; the reductions need arithmetic.)
            let arith = p11.subgroup_supported_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::SHUFFLE)
                && p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE);
            let wave64c = stages.contains(vk::ShaderStageFlags::COMPUTE)
                && p13.min_subgroup_size <= 64
                && p13.max_subgroup_size >= 64
                && max_reconv
                && arith
                && std::env::var("DS_WAVE_SG64").ok().as_deref() != Some("0");
            let note = format!(
                "Vulkan subgroups: default {} lanes (sizes {}-{}; a size can be required for {:?}{}); 32 required for {:?}{}",
                p11.subgroup_size,
                p13.min_subgroup_size,
                p13.max_subgroup_size,
                p13.required_subgroup_size_stages,
                if f13s.subgroup_size_control != 0 { "" } else { ", subgroupSizeControl unsupported" },
                stages,
                if wave64 { "; 64 for wave64 pixel programs reading lanes across the wave" } else { "" }
            ) + if wave64c { "; 64 for single compute waves left out of lockstep (DS_WAVE_SG64=0: never)" } else { "" };
            // (Exactly 32 for compute: required so, or the only size there is.)
            let only32 = p11.subgroup_size == 32 && (f13s.subgroup_size_control == 0 || (p13.min_subgroup_size == 32 && p13.max_subgroup_size == 32));
            let ballots = p11.subgroup_supported_operations.contains(vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::SHUFFLE)
                && p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE);
            let sg32c = ballots && (stages.contains(vk::ShaderStageFlags::COMPUTE) || only32);
            let note = note + if sg32c && !wave64c { "; wave64 compute needing whole masks as pairs of 32-lane subgroups" } else { "" };
            (p11.subgroup_size, stages, wave64, wave64c, sg32c, note)
        };
        crate::info!("{sg_note}");
        // (What the driver lets a module declare about denormals, signed zeros, infinities, NaNs and
        // rounding: translated modules declare only the NaN preservation below, where it is on, so
        // the driver's defaults decide the rest; players' logs say what their design offers.)
        {
            let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
            instance.get_physical_device_properties2(pdev, &mut p2);
            let b = |x: vk::Bool32| u32::from(x != 0);
            let widths = b(p12.shader_signed_zero_inf_nan_preserve_float16) | b(p12.shader_signed_zero_inf_nan_preserve_float32) << 1 | b(p12.shader_signed_zero_inf_nan_preserve_float64) << 2;
            let forced = match std::env::var("DS_NAN_PRESERVE").ok().as_deref() {
                Some("1") => Some(true),
                Some("0") => Some(false),
                _ => None,
            };
            // Float preservation is independent of Linux's validated NVIDIA subgroup modes.
            let preserve_default = nan_preserve_default(props.vendor_id, props.device_id);
            let on = forced.unwrap_or(preserve_default) && widths & 2 != 0;
            NAN_PRESERVE.store(if on { widths } else { 0 }, std::sync::atomic::Ordering::Relaxed);
            NAN_OFFERED.store(widths, std::sync::atomic::Ordering::Relaxed);
            crate::info!(
                "Vulkan: NaN, infinity and signed-zero preservation {} ({}; DS_NAN_PRESERVE=1 or 0 overrides)",
                if on { "declared by every translated shader" } else { "not declared" },
                match forced {
                    Some(_) => "DS_NAN_PRESERVE",
                    None if !preserve_default => "a design whose float behavior was checked",
                    None => "explicit float preservation for this design",
                }
            );
            crate::info!(
                "Vulkan float controls: denormal modes {:?}, rounding modes {:?}; f16/f32/f64: signed zero, inf and NaN preserve {}{}{}, denormal preserve {}{}{}, flush to zero {}{}{}, RTE {}{}{}, RTZ {}{}{}",
                p12.denorm_behavior_independence,
                p12.rounding_mode_independence,
                b(p12.shader_signed_zero_inf_nan_preserve_float16),
                b(p12.shader_signed_zero_inf_nan_preserve_float32),
                b(p12.shader_signed_zero_inf_nan_preserve_float64),
                b(p12.shader_denorm_preserve_float16),
                b(p12.shader_denorm_preserve_float32),
                b(p12.shader_denorm_preserve_float64),
                b(p12.shader_denorm_flush_to_zero_float16),
                b(p12.shader_denorm_flush_to_zero_float32),
                b(p12.shader_denorm_flush_to_zero_float64),
                b(p12.shader_rounding_mode_rte_float16),
                b(p12.shader_rounding_mode_rte_float32),
                b(p12.shader_rounding_mode_rte_float64),
                b(p12.shader_rounding_mode_rtz_float16),
                b(p12.shader_rounding_mode_rtz_float32),
                b(p12.shader_rounding_mode_rtz_float64),
            );
        }
        if subgroup_size != 32 {
            let left = (vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::GEOMETRY | vk::ShaderStageFlags::FRAGMENT) & !subgroup32;
            if !left.is_empty() {
                crate::warn!("Vulkan subgroups: {left:?} programs run in subgroups of the device's choice ({subgroup_size} by default): cross-lane operations written for 32 lanes there approximate the title's (untested off NVIDIA)");
            }
        }
        let first_instance = instance.get_physical_device_features(pdev).draw_indirect_first_instance != 0;
        // Sparse buffers for the residency mirror (`DS_RESIDENT=1`): the
        // device and the main queue's family must support them.
        let sparse_buffers = (super::resident::wanted() || super::fe2::wanted()) && {
            let f = instance.get_physical_device_features(pdev);
            let fam = instance.get_physical_device_queue_family_properties(pdev)[qf as usize].queue_flags;
            f.sparse_binding != 0 && f.sparse_residency_buffer != 0 && fam.contains(vk::QueueFlags::SPARSE_BINDING)
        };
        if (super::resident::wanted() || super::fe2::wanted()) && !sparse_buffers {
            crate::warn!("front end 2 (the default), DS_RESIDENT or DS_RGM wanted but the device or the main queue family has no sparse buffers");
        }
        SPARSE_ZEROS.store(
            sparse_buffers && instance.get_physical_device_properties(pdev).sparse_properties.residency_non_resident_strict != 0,
            std::sync::atomic::Ordering::Relaxed,
        );
        // Sparse 2D images and views with a least level of detail (issue #27; `images::top_out`):
        // on the same queue as the sparse buffers' binds.
        let min_lod_ext = dev_has(ash::ext::image_view_min_lod::NAME);
        let mut min_lod_supported = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
        if min_lod_ext {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut min_lod_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let sparse_images = sparse_buffers && min_lod_ext && min_lod_supported.min_lod != 0 && {
            let f = instance.get_physical_device_features(pdev);
            let sp = instance.get_physical_device_properties(pdev).sparse_properties;
            f.sparse_residency_image2_d != 0 && sp.residency_non_resident_strict != 0
        };
        // (The extension and its feature are enabled once, below, for these and for the views'
        // MIN_LOD clamp alike.)
        SPARSE_IMAGES.store(sparse_images, std::sync::atomic::Ordering::Relaxed);
        // Storage images bound one view per mip level are indexed per
        // invocation (image_store_mip / image_load_mip).
        let core = instance.get_physical_device_features(pdev);
        DEPTH_BOUNDS.store(core.depth_bounds != 0, std::sync::atomic::Ordering::Relaxed);
        FILL_NON_SOLID.store(core.fill_mode_non_solid != 0, std::sync::atomic::Ordering::Relaxed);
        let storage_dyn = core.shader_storage_image_array_dynamic_indexing != 0;
        {
            let missing: Vec<&str> = [
                (core.geometry_shader, "geometryShader"),
                (core.independent_blend, "independentBlend"),
                (core.dual_src_blend, "dualSrcBlend"),
                (core.logic_op, "logicOp"),
                (core.fill_mode_non_solid, "fillModeNonSolid"),
                (core.depth_clamp, "depthClamp"),
                (core.depth_bias_clamp, "depthBiasClamp"),
                (core.sampler_anisotropy, "samplerAnisotropy"),
                (core.texture_compression_bc, "textureCompressionBC"),
                (core.image_cube_array, "imageCubeArray"),
                (core.shader_int64, "shaderInt64"),
                (core.shader_storage_image_write_without_format, "shaderStorageImageWriteWithoutFormat"),
                (core.shader_storage_image_read_without_format, "shaderStorageImageReadWithoutFormat"),
                (core.vertex_pipeline_stores_and_atomics, "vertexPipelineStoresAndAtomics"),
                (core.fragment_stores_and_atomics, "fragmentStoresAndAtomics"),
                (core.multi_draw_indirect, "multiDrawIndirect"),
                (core.sample_rate_shading, "sampleRateShading"),
            ]
            .into_iter()
            .filter(|(v, _)| *v == 0)
            .map(|(_, n)| n)
            .collect();
            if !missing.is_empty() {
                crate::warn!("Vulkan: the device lacks {} (the programs or states that need them fail or draw wrong; untested)", missing.join(", "));
            }
        }
        // f64 VALU operations as Float64 arithmetic (`rdna::translate::float64`; MoltenVK has
        // none). DS_FLOAT64=0 keeps them off (unsupported, as before).
        let float64 = core.shader_float64 != 0 && std::env::var("DS_FLOAT64").ok().as_deref() != Some("0");
        rdna::translate::set_float64(float64);
        crate::info!("f64 arithmetic (shaderFloat64): {float64}");
        // Clip and cull distances that vertices export (`rdna::translate::clip_bits`).
        let distances = core.shader_clip_distance != 0 && core.shader_cull_distance != 0 && std::env::var("DS_CLIP_DISTANCES").ok().as_deref() != Some("0");
        crate::gpu::shaders::CLIP_DISTANCES.store(distances, std::sync::atomic::Ordering::Relaxed);
        // Multisampled targets (`tune msaa_real`): stored by sample where the device can.
        crate::gpu::images::MS_STORAGE.store(core.shader_storage_image_multisample != 0 && core.sample_rate_shading != 0, std::sync::atomic::Ordering::Relaxed);
        // Gathers with offsets declare ImageGatherExtended (the validation
        // layer reported every such module without it).
        let mut features = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_array_dynamic_indexing(storage_dyn)
            .shader_image_gather_extended(core.shader_image_gather_extended != 0)
            .draw_indirect_first_instance(first_instance)
            .robust_buffer_access(true)
            .geometry_shader(core.geometry_shader != 0)
            .tessellation_shader(core.tessellation_shader != 0)
            .independent_blend(core.independent_blend != 0)
            .dual_src_blend(core.dual_src_blend != 0)
            .logic_op(core.logic_op != 0)
            .fill_mode_non_solid(core.fill_mode_non_solid != 0)
            .depth_clamp(core.depth_clamp != 0)
            .depth_bounds(core.depth_bounds != 0)
            .depth_bias_clamp(core.depth_bias_clamp != 0)
            .sampler_anisotropy(core.sampler_anisotropy != 0)
            .texture_compression_bc(core.texture_compression_bc != 0)
            .image_cube_array(core.image_cube_array != 0)
            .shader_int64(core.shader_int64 != 0)
            .shader_storage_image_write_without_format(core.shader_storage_image_write_without_format != 0)
            .shader_storage_image_read_without_format(core.shader_storage_image_read_without_format != 0)
            .vertex_pipeline_stores_and_atomics(core.vertex_pipeline_stores_and_atomics != 0)
            .fragment_stores_and_atomics(core.fragment_stores_and_atomics != 0)
            .multi_draw_indirect(core.multi_draw_indirect != 0)
            .sample_rate_shading(core.sample_rate_shading != 0)
            .shader_storage_image_multisample(core.shader_storage_image_multisample != 0)
            .shader_float64(float64)
            .shader_clip_distance(distances)
            .shader_cull_distance(distances)
            .sparse_binding(sparse_buffers)
            .sparse_residency_buffer(sparse_buffers)
            .sparse_residency_image2_d(sparse_images);
        // Image tables are indexed per invocation (non-uniform indexing).
        let mut f12_supported = vk::PhysicalDeviceVulkan12Features::default();
        let mut f11_supported = vk::PhysicalDeviceVulkan11Features::default();
        {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12_supported).push_next(&mut f11_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let draw_parameters = f11_supported.shader_draw_parameters != 0;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(draw_parameters);
        let nonuniform = f12_supported.shader_sampled_image_array_non_uniform_indexing != 0;
        if !nonuniform {
            crate::warn!("Vulkan: shaderSampledImageArrayNonUniformIndexing unsupported (image tables index uniformly)");
        }
        let storage_nonuniform = f12_supported.shader_storage_image_array_non_uniform_indexing != 0;
        if !storage_nonuniform || !storage_dyn {
            crate::warn!("Vulkan: storage image arrays without non-uniform indexing (programs that select mip levels per lane may fail or write wrong levels)");
        }
        let device_addresses = f12_supported.buffer_device_address != 0;
        #[cfg(target_os = "linux")]
        let mut descriptor_export_features = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        #[cfg(target_os = "linux")]
        let sampled_export_gfx12 = props.vendor_id == 0x1002 && props.device_id == 0x7550;
        #[cfg(target_os = "linux")]
        let (sampled_export_size, storage_export_size) = if image_export && props.vendor_id == 0x1002 && (props.device_id == 0x1586 || sampled_export_gfx12) && device_addresses && dev_has(ash::ext::descriptor_buffer::NAME) {
            instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut descriptor_export_features));
            let mut dp = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
            instance.get_physical_device_properties2(pdev, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut dp));
            if descriptor_export_features.descriptor_buffer != 0 && matches!(dp.sampled_image_descriptor_size, 32 | 64) {
                descriptor_export_features = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
                dexts.push(ash::ext::descriptor_buffer::NAME.as_ptr());
                let storage = if matches!(dp.storage_image_descriptor_size, 32 | 64) { dp.storage_image_descriptor_size } else { 0 };
                (dp.sampled_image_descriptor_size, storage)
            } else { (0, 0) }
        } else { (0, 0) };
        let draw_indirect_count = f12_supported.draw_indirect_count != 0;
        let host_query_reset = f12_supported.host_query_reset != 0;
        // (The title's samplers use the mirror-once address mode; without the feature they take
        // mirrored repeat, `mirror_clamp`. Not enabled before 2026-11-15: the validation layer
        // reported the samplers.)
        let mirror_clamp = f12_supported.sampler_mirror_clamp_to_edge != 0;
        MIRROR_CLAMP.store(mirror_clamp, std::sync::atomic::Ordering::Relaxed);
        let filter_minmax = f12_supported.sampler_filter_minmax != 0;
        FILTER_MINMAX.store(filter_minmax, std::sync::atomic::Ordering::Relaxed);
        // (shaderFloat16, the 8-bit storage features and shaderInt8: no program the port makes
        // uses them, and the upscalers ask for theirs; on where the device has them, as always,
        // and off where it has not: until 2026-12-01 they were asked for on every card, and a
        // GTX 1080 Ti, which has no shaderFloat16, failed vkCreateDevice: issue #34. Under an
        // overlay's Vulkan layer that does not look at vkCreateDevice's result, such a failure
        // was a crash in vulkan-1.dll instead: the user's log of 2026-12-01.)
        let f12 = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(mirror_clamp)
            .buffer_device_address(device_addresses)
            .host_query_reset(host_query_reset)
            .draw_indirect_count(draw_indirect_count)
            .shader_sampled_image_array_non_uniform_indexing(nonuniform)
            .shader_storage_image_array_non_uniform_indexing(storage_nonuniform)
            .timeline_semaphore(true)
            .scalar_block_layout(true)
            .shader_float16(f12_supported.shader_float16 != 0)
            .storage_buffer8_bit_access(f12_supported.storage_buffer8_bit_access != 0)
            .uniform_and_storage_buffer8_bit_access(f12_supported.uniform_and_storage_buffer8_bit_access != 0)
            .shader_int8(f12_supported.shader_int8 != 0);
        // 64-bit buffer atomics (`rdna::translate::buffer_int64_atomics`); DS_BUFFER_INT64=0 keeps
        // them off.
        let buffer64 = f12_supported.shader_buffer_int64_atomics != 0 && std::env::var("DS_BUFFER_INT64").ok().as_deref() != Some("0");
        // (Capture and replay of device addresses is never asked for: programs take the addresses
        // as start values, `crate::gpu::fixedva`.)
        let mut f12 = f12.shader_buffer_int64_atomics(buffer64);
        // Run-time images (`rtimages`, `DS_RUNTIME_IMAGES=1`): a heap of sampled views indexed per
        // lane, partially bound, written while in use. Asked for only then (the features are
        // part of the driver binaries' key).
        let runtime_images = crate::gpu::rtimages::wanted()
            && nonuniform
            && f12_supported.descriptor_binding_partially_bound != 0
            && f12_supported.descriptor_binding_sampled_image_update_after_bind != 0
            && f12_supported.descriptor_binding_update_unused_while_pending != 0;
        if runtime_images {
            f12 = f12.descriptor_binding_partially_bound(true).descriptor_binding_sampled_image_update_after_bind(true).descriptor_binding_update_unused_while_pending(true);
        }
        crate::gpu::rtimages::set_supported(runtime_images);
        rdna::translate::set_buffer_int64_atomics(buffer64);
        crate::info!("64-bit buffer atomics: {buffer64}");
        // 16-bit float results convert on the device (`rdna::translate::set_native_f16`).
        rdna::translate::set_native_f16(f12_supported.shader_float16 != 0);
        // And AMD's float instructions are the console's own (`rdna::translate::set_native_float`).
        rdna::translate::set_native_float(native_float);
        crate::info!("native float instructions: parts {}", rdna::translate::native_float());
        // Private data slots (Vulkan 1.3's privateData) where the device has them: NVIDIA's DLSS
        // library makes one at its start (the validation layer reported the feature missing,
        // 2026-11-11).
        let private_data = {
            let mut f = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            instance.get_physical_device_features2(pdev, &mut f2);
            f.private_data != 0
        };
        // (pipelineCreationCacheControl, required in 1.3: `pcache::pb_check` asks the driver to
        // serve a pipeline from cache data or fail.)
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true).shader_demote_to_helper_invocation(pixel_interlock).maintenance4(true).subgroup_size_control(!subgroup32.is_empty()).private_data(private_data).pipeline_creation_cache_control(true);
        // The features the port cannot do without, checked before the device is made: one the
        // card or its driver lacks is named, and vkCreateDevice is not tried (its failure under
        // some overlays' layers ends the process).
        {
            let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut s13);
            instance.get_physical_device_features2(pdev, &mut f2);
            let need = [
                ("timelineSemaphore", f12_supported.timeline_semaphore),
                ("scalarBlockLayout", f12_supported.scalar_block_layout),
                ("dynamicRendering", s13.dynamic_rendering),
                ("synchronization2", s13.synchronization2),
                ("maintenance4", s13.maintenance4),
                ("pipelineCreationCacheControl", s13.pipeline_creation_cache_control),
                ("subgroupSizeControl", if subgroup32.is_empty() { vk::TRUE } else { s13.subgroup_size_control }),
            ];
            let lacks: Vec<&str> = need.iter().filter(|(_, v)| *v == vk::FALSE).map(|(n, _)| *n).collect();
            if !lacks.is_empty() {
                return Err(format!("the graphics card {device_name} or its driver lacks the Vulkan feature(s) {} that the game needs (a newer graphics driver may add them)", lacks.join(", ")));
            }
        }
        // Pipeline binaries (`pipeline_binaries`): VK_KHR_maintenance5 (for
        // the capture flag) and VK_KHR_pipeline_binary with its feature.
        let has_m5 = instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::maintenance5::NAME);
        // (The store's mode file may turn them off for this card and driver: its driver refused
        // binaries another process made, `pcache::binaries_off_for`.)
        let cache_id: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
        crate::gpu::pcache::set_identity(&device_name, &cache_id);
        let store_off = crate::gpu::pcache::binaries_off_for(&device_name, &cache_id);
        if let Some(why) = &store_off {
            crate::info!("Vulkan pipeline binaries: off for this store's card and driver (binaries-mode.txt: {why}): the store keeps cache data, the driver's own cache on");
        }
        let pbins = pipeline_binaries() && store_off.is_none() && has_m5 && pbin::supported(&instance, pdev);
        if pipeline_binaries() && store_off.is_none() && !pbins {
            crate::warn!("Vulkan: pipeline binaries asked for but not available (maintenance5 {has_m5}): the pipeline store keeps cache data only");
        }
        if pbins {
            dexts.push(ash::khr::maintenance5::NAME.as_ptr());
            dexts.push(pbin::NAME.as_ptr());
        }
        let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut pb_feat = pbin::Features { s_type: pbin::ST_FEATURES, p_next: std::ptr::null_mut(), pipeline_binaries: 1 };
        let mut pb_cache = pbin::CacheControl { s_type: pbin::ST_CACHE_CONTROL, p_next: std::ptr::null(), disable_internal_cache: 1 };
        crate::gpu::upscale::apply_features(&mut features, &mut f11, &mut f12, &mut f13, &up_dev);
        #[cfg(unix)]
        crate::gpu::framegen::apply_features(&core, &mut features);
        crate::info!("Vulkan enabled extensions: {}", dexts.iter().map(|&p| CStr::from_ptr(p).to_string_lossy()).collect::<Vec<_>>().join(", "));
        crate::info!("Vulkan enabled features: synchronization2={} timelineSemaphore={} dynamicRendering={} bufferDeviceAddress={} subgroupSizeControl={}; queues: {}",
            f13.synchronization2, f12.timeline_semaphore, f13.dynamic_rendering, f12.buffer_device_address, f13.subgroup_size_control,
            qci.iter().map(|q| format!("family {} count {}", q.queue_family_index, q.queue_count)).collect::<Vec<_>>().join(", "));
        crate::info!("Vulkan renderer paths: push descriptors; device-local images and FE2 sparse mirror; host imports feed mirror uploads. Descriptor buffer, host image copy and pageable device-local memory are not renderer paths on either platform.");
        let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
        // VK_EXT_depth_clip_enable: depth clamped to the viewport's range with clipping still on,
        // as the console's depth block does (`exec::draw::depth_mode_of`); without it a pipeline
        // clamps only where the title turned z clipping off. `DS_VIEWPORT_CLAMP=0` leaves it
        // off. (Before the compatibility identity: it changes the pipelines made.)
        let depth_clip_control = std::env::var("DS_VIEWPORT_CLAMP").ok().as_deref() != Some("0")
            && core.depth_clamp != 0
            && dev_has(ash::ext::depth_clip_enable::NAME)
            && {
                let mut f = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
                instance.get_physical_device_features2(pdev, &mut f2);
                f.depth_clip_enable != 0
            };
        let mut dce_f = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);
        if depth_clip_control {
            dexts.push(ash::ext::depth_clip_enable::NAME.as_ptr());
        }
        crate::info!("Vulkan depth clamped to the viewport range while clipping (VK_EXT_depth_clip_enable): {depth_clip_control}");
        // Value-only compatibility identity, before push_next links these feature structs.
        // Driver UUID/version alone does not distinguish enabled robustness/subgroup features.
        // Presentation's extensions are left out: nothing a pipeline is made from. (They differ
        // between a session with a display and the shader preparation, offscreen: with them in,
        // every prepared binary was refused in play as `other_device_contract` and made from
        // its code at its first draw, ~24 ms each on RADV, 2026-12-12.)
        let mut binary_extensions: Vec<_> = dexts.iter().map(|&p| CStr::from_ptr(p).to_string_lossy().into_owned())
            .filter(|e| !PRESENTATION_EXTENSIONS.contains(&e.as_str())).collect();
        binary_extensions.sort();
        let binary_features = format!("{features:?}|{f11:?}|{f12:?}|{f13:?}|{}|{:?}|{barycentric}|{max_reconv}|{}|{pbins}|{has_fault}|{has_stats}",
            has_robust2, if has_robust2 { Some(r2) } else { None }, up_dev.mutable_descriptor);
        #[cfg(target_os = "linux")]
        let binary_features = if sampled_export_size != 0 { binary_features + "|descriptor_buffer_export" } else { binary_features };
        let binary_compatibility = format!("contract2|{binary_extensions:?}|{binary_features}");
        crate::info!("Vulkan pipeline compatibility: {binary_compatibility}");
        // Samplers of the least or greatest texel (`filter_minmax`): enabled after the pipelines'
        // compatibility identity on purpose. A sampler's own mode, nothing a pipeline or shader is
        // made from: with it in, every binary stored before was refused.
        f12 = f12.sampler_filter_minmax(filter_minmax);
        // Image views clamped to the T#'s MIN_LOD (`images`): the title's streaming sets it to
        // its finest resident mip, and the mips below stay unmapped (zero-filled here, black).
        // Enabled after the pipelines' compatibility identity on purpose: a view's own clamp,
        // nothing a pipeline or shader is made from (stored pipelines stay valid).
        let view_min_lod = std::env::var("DS_VIEW_MIN_LOD").ok().as_deref() != Some("0")
            && instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter()
                .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::image_view_min_lod::NAME)
            && {
                let mut f = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
                instance.get_physical_device_features2(pdev, &mut f2);
                f.min_lod != 0
            };
        // VK_EXT_image_view_min_lod and its minLod feature, once for both users (sparse images
        // and the views' clamp): each adding its own gave the device a duplicate extension name
        // and a duplicate feature structure (the validation layer's VUID-VkDeviceCreateInfo-
        // sType-unique, 2026-12-10).
        let min_lod_on = view_min_lod || sparse_images;
        let mut vml = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        if min_lod_on {
            dexts.push(ash::ext::image_view_min_lod::NAME.as_ptr());
        }
        crate::info!("Vulkan image views clamped to the T# MIN_LOD: {view_min_lod}");
        // RADV (Mesa 26.3) gives a fragment shader that writes depth, stencil or the sample mask
        // a PS epilog when depth/stencil test enable is dynamic (core in Vulkan 1.3, used here),
        // but creates its epilog cache only when extendedDynamicState (or GPL, shader objects,
        // some EDS3 states) is enabled as a feature: the first such draw called through a null
        // `cache->ops->hash` in `radv_shader_part_cache_get` on the submission thread (the
        // shader-preparation tour, 2026-12-07, RX 9070 XT). Enabling the feature creates the
        // cache; nothing else changes. `DS_EDS_FEATURE=0` leaves it off.
        let eds = cfg!(unix)
            && std::env::var("DS_EDS_FEATURE").ok().as_deref() != Some("0")
            && instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::extended_dynamic_state::NAME)
            && {
                let mut f = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
                instance.get_physical_device_features2(pdev, &mut f2);
                f.extended_dynamic_state != 0
            };
        let mut eds_f = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default().extended_dynamic_state(true);
        if eds {
            dexts.push(ash::ext::extended_dynamic_state::NAME.as_ptr());
        }
        crate::info!("Vulkan extendedDynamicState feature enabled (RADV PS epilog cache): {eds}");
        let conditional = instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::conditional_rendering::NAME) && {
            let mut f = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            instance.get_physical_device_features2(pdev, &mut f2);
            f.conditional_rendering != 0
        };
        let mut cond_f = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        if conditional {
            dexts.push(ash::ext::conditional_rendering::NAME.as_ptr());
        }
        // A portability driver (MoltenVK) must have its subset extension enabled.
        if instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::portability_subset::NAME) {
            dexts.push(ash::khr::portability_subset::NAME.as_ptr());
        }
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dexts)
            .enabled_features(&features)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        #[cfg(target_os = "linux")]
        if sampled_export_size != 0 {
            dci = dci.push_next(&mut descriptor_export_features);
        }
        if native_float {
            dci = dci.push_next(&mut fma_features);
        }
        if up_dev.mutable_descriptor {
            dci = dci.push_next(&mut mutable);
        }
        if has_robust2 {
            dci = dci.push_next(&mut r2);
        }
        if img64 {
            dci = dci.push_next(&mut img64_f);
        }
        if mesh_on {
            dci = dci.push_next(&mut mesh_f);
        }
        if clock_on {
            dci = dci.push_next(&mut clock_f);
        }
        if has_pw {
            dci = dci.push_next(&mut pid_f).push_next(&mut pw_f);
        }
        if barycentric {
            dci = dci.push_next(&mut bary);
        }
        if max_reconv {
            dci = dci.push_next(&mut mr_f).push_next(&mut ucf_f);
        }
        if pixel_interlock {
            dci = dci.push_next(&mut fi_f);
        }
        if has_fault {
            dci = dci.push_next(&mut fault_f);
        }
        if min_lod_on {
            dci = dci.push_next(&mut vml);
        }
        if eds {
            dci = dci.push_next(&mut eds_f);
        }
        if conditional {
            dci = dci.push_next(&mut cond_f);
        }
        if depth_clip_control {
            dci = dci.push_next(&mut dce_f);
        }
        if has_stats {
            dci = dci.push_next(&mut stats_f);
        }
        if pbins {
            dci = dci.push_next(&mut m5);
            pb_feat.p_next = ::platform::guestspace::host(dci.p_next as u64) as *mut std::ffi::c_void;
            dci.p_next = &pb_feat as *const pbin::Features as *const std::ffi::c_void;
            // (The driver's own cache on beside the binaries since 2026-11-21 night: a binary the
            // driver refuses is compiled again, from that cache when it holds the pipeline;
            // `DS_PB_NO_INTERNAL=1` turns it off for this device, as before.)
            if std::env::var("DS_PB_NO_INTERNAL").ok().as_deref() == Some("1") {
                pb_cache.p_next = dci.p_next;
                dci.p_next = &pb_cache as *const pbin::CacheControl as *const std::ffi::c_void;
                crate::info!("Vulkan pipeline binaries: the driver's own cache is off for this device (the store keeps the binaries)");
            } else {
                crate::info!("Vulkan pipeline binaries: the driver's own cache on beside them (a refused binary's compile served from it when it holds the pipeline)");
            }
        }
        init_stage(3);
        // (CUDA's address-space window free for it: NVIDIA's driver starts CUDA here when DLSS's
        // VK_NVX_binary_import is on, `mem::with_cuda_window`.)
        // (On DLSS's trial while its extensions are on: `upscale::device_call`.)
        let device = {
            let _trial = crate::gpu::upscale::device_call();
            crate::mem::with_cuda_window("the game's Vulkan device", || instance.create_device(pdev, &dci, None))
        }
        .map_err(|e| format!("vkCreateDevice: {e}"))?;
        // The upscalers get the device (Streamline's DLSS starts on a thread of its own).
        crate::gpu::upscale::device_created(&instance, pdev, &device, qf, host_q);
        // Its command functions go through deferred recording's (`defer`).
        let device = defer::install(device);
        // (Above it, the pushes and begins that unsettle pushed start values: `pushkeep`.)
        let device = pushkeep::install(device);
        // (Outermost, off by default: whether all that a submitted command buffer names is still there.)
        let device = alive::install(device);
        init_stage(4);
        crate::info!(
            "Vulkan robustness: robustBufferAccess, robustness2 {} (buffer {}, image {}, null descriptors {})",
            has_robust2,
            r2_supported.robust_buffer_access2 != 0,
            r2_supported.robust_image_access2 != 0,
            r2_supported.null_descriptor != 0
        );
        let queue = device.get_device_queue(qf, 0);
        let present_queue = (gfx_queues >= 2).then(|| Mutex::new(device.get_device_queue(qf, 1)));
        let timeline = || {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None).map_err(|e| format!("timeline semaphore: {e}"))
        };
        let compute = match compute_family {
            Some(f) => Some(ComputeQueue { family: f, queue: Mutex::new(device.get_device_queue(f, 0)), batches: timeline()? }),
            None => None,
        };
        let g_progress = if compute.is_some() { timeline()? } else { vk::Semaphore::null() };
        if let Some(c) = &compute {
            crate::info!("Vulkan: compute queue in family {} (ordered async compute: the compute queues' batches beside the main queue)", c.family);
        } else if async_compute_boot() || gdeflate::requested() {
            crate::warn!("Vulkan: no compute-only queue family: async compute and GPU decompression unavailable");
        }
        let mut families = vec![qf];
        for f in [copy_family, compute_family].into_iter().flatten() {
            if !families.contains(&f) {
                families.push(f);
            }
        }
        let copy = copy_family.and_then(|f| {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let copied = device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None).ok()?;
            Some(CopyQueue { family: f, queue: Mutex::new(device.get_device_queue(f, 0)), copied })
        });
        if let Some(c) = &copy {
            crate::info!("Vulkan: copy queue in family {} (batch-start copies beside the main queue)", c.family);
        }
        // Formats the title samples with depth comparison: which support it
        // (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT).
        {
            let mut have = Vec::new();
            for f in [vk::Format::R16_UNORM, vk::Format::R32_SFLOAT, vk::Format::R16_SFLOAT, vk::Format::D16_UNORM, vk::Format::D32_SFLOAT] {
                let mut p3 = vk::FormatProperties3::default();
                let mut p2 = vk::FormatProperties2::default().push_next(&mut p3);
                instance.get_physical_device_format_properties2(pdev, f, &mut p2);
                let opt = p3.optimal_tiling_features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON);
                have.push(format!("{f:?} {opt}"));
            }
            crate::info!("Vulkan depth-comparison sampling support: {}", have.join(", "));
        }
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let max_push = {
            let mut pd = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pd);
            instance.get_physical_device_properties2(pdev, &mut p2);
            pd.max_push_descriptors
        };
        let batches = {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            // (Exportable for the native backend's GPU-side waits, M7a `DS_COMPOSITE_EDGES=gpu`.)
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            let mut ci = vk::SemaphoreCreateInfo::default().push_next(&mut tci);
            if external_edges() {
                ci = ci.push_next(&mut export);
            }
            device.create_semaphore(&ci, None).map_err(|e| format!("batch timeline semaphore: {e}"))?
        };
        let cpu_done = {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None).map_err(|e| format!("effects timeline semaphore: {e}"))?
        };
        let pbin = if pbins { pbin::Fns::load(&instance, pdev, device.handle(), binary_compatibility.as_bytes()) } else { None };
        if pbins {
            match &pbin {
                Some(_) => crate::info!("Vulkan pipeline binaries: on"),
                None => crate::warn!("Vulkan pipeline binaries: the commands are missing (off)"),
            }
        }
        let ctx = Ctx {
            pbin,
            batches,
            cpu_done,
            surface_i: ash::khr::surface::Instance::new(&entry, &instance),
            #[cfg(windows)]
            win32_i: ash::khr::win32_surface::Instance::new(&entry, &instance),
            swapchain_d: ash::khr::swapchain::Device::new(&instance, &device),
            push_desc: ash::khr::push_descriptor::Device::new(&instance, &device),
            max_push,
            ext_host: host_import.then(|| ash::ext::external_memory_host::Device::new(&instance, &device)),
            hostmem: hostmem_on,
            #[cfg(target_os = "linux")]
            ext_fd: (hostmem_on || image_export).then(|| ash::khr::external_memory_fd::Device::new(&instance, &device)),
            #[cfg(target_os = "linux")]
            image_export,
            #[cfg(target_os = "linux")]
            sampled_export_size,
            #[cfg(target_os = "linux")]
            sampled_export_gfx12,
            #[cfg(target_os = "linux")]
            storage_export_size,
            #[cfg(target_os = "linux")]
            gfx11_image_export: sampled_export_size != 0 && props.vendor_id == 0x1002 && props.device_id == 0x1586,
            checkpoints: if ckpt_nv {
                Some(markers::Markers::Nv(ash::nv::device_diagnostic_checkpoints::Device::new(&instance, &device)))
            } else {
                ckpt_amd.then(|| markers::Markers::Amd(ash::amd::buffer_marker::Device::new(&instance, &device), Default::default()))
            },
            marker: has_marker.then(|| ash::amd::buffer_marker::Device::new(&instance, &device)),
            conditional: conditional.then(|| ash::ext::conditional_rendering::Device::new(&instance, &device)),
            exec_props: has_stats.then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device)),
            calibrated: calibrated.then(|| ash::ext::calibrated_timestamps::Device::new(&instance, &device)),
            fault: has_fault.then(|| ash::ext::device_fault::Device::new(&instance, &device)),
            fse: has_fse.then(|| ash::ext::full_screen_exclusive::Device::new(&instance, &device)),
            colorspaces,
            hdr_metadata: has_hdr_meta.then(|| ash::ext::hdr_metadata::Device::new(&instance, &device)),
            labels: labels_on.then(|| ash::ext::debug_utils::Device::new(&instance, &device)),
            names: validation.then(|| ash::ext::debug_utils::Device::new(&instance, &device)),
            device_addresses,
            robust2_null: r2_supported.robust_buffer_access2 != 0 && r2_supported.null_descriptor != 0,
            draw_indirect_count,
            mesh: mesh_on.then(|| ash::ext::mesh_shader::Device::new(&instance, &device)),
            sparse_buffers,
            draw_parameters: draw_parameters && first_instance,
            families,
            copy,
            compute,
            g_progress,
            g_count: AtomicU64::new(0),
            entry,
            instance,
            pdev,
            device,
            queue: Mutex::new(queue),
            queue_family: qf,
            present_queue,
            mem_props,
            limits: props.limits,
            device_name,
            validation,
            view_min_lod,
            host_query_reset,
            barycentric,
            bary_gs,
            bary_tess,
            depth_clip_control,
            partitioned,
            memory_budget,
            subgroup_size,
            subgroup32,
            wave64_fragment,
            wave64_compute,
            compute_subgroups32,
        };
        crate::info!("Vulkan device: {} (queue family {qf}, validation {}; {driver_desc})", ctx.device_name, validation);
        if let Some(v) = gpu_compat() {
            crate::info!("Vulkan: DS_GPU_COMPAT={v}: partitioned subgroups {}, fragment barycentrics {} (geometry shader instead {}), 32-lane subgroups required for {:?}", ctx.partitioned, ctx.barycentric, ctx.bary_gs, ctx.subgroup32);
        }
        {
            let exts = ctx.instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
            ctx.instance.get_physical_device_properties2(pdev, &mut p2);
            crate::info!(
                "Vulkan limits: maxStorageBufferRange {:#x}, minStorageBufferOffsetAlignment {}, external_memory_host {} (import alignment {:#x}), buffer_device_address {}, maxPushDescriptors {}, maxMemoryAllocationCount {}",
                ctx.limits.max_storage_buffer_range,
                ctx.limits.min_storage_buffer_offset_alignment,
                has(ash::ext::external_memory_host::NAME),
                host.min_imported_host_pointer_alignment,
                has(ash::khr::buffer_device_address::NAME),
                ctx.max_push,
                ctx.limits.max_memory_allocation_count
            );
        }
        CTX.set(ctx).ok();
        crate::info!("Vulkan memory heaps: {}", ctx_heaps());
        crate::info!("Vulkan memory types: {}", ctx_types());
        Ok(())
    }
}

impl Ctx {
    /// Whether pipelines give `stage` 32-lane subgroups (`subgroup32`): chain
    /// `subgroup32_info()` into its stage create info.
    pub fn wants_subgroup32(&self, stage: vk::ShaderStageFlags) -> bool {
        self.subgroup32.contains(stage)
    }

    /// vkCmdPushDescriptorSetKHR, into `cmd`'s list when this thread
    /// claimed it (`defer`).
    pub unsafe fn push_descriptors(&self, cmd: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32, writes: &[vk::WriteDescriptorSet]) {
        alive::pushed(cmd, writes);
        if !defer::push_descriptors(cmd, bp, layout, set, writes) {
            defer::direct(cmd);
            unsafe { self.push_desc.cmd_push_descriptor_set(cmd, bp, layout, set, writes) }
        }
    }

    /// Each memory heap: size, flags and (VK_EXT_memory_budget) this
    /// process's usage against its budget, MiB.
    /// The largest device-local heap's use by this process (VK_EXT_memory_budget; None without
    /// it) and its size, bytes: the performance overlay's video memory (`perfhud`).
    pub fn local_heap_use(&self) -> Option<(u64, u64)> {
        if !self.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let props = p2.memory_properties;
        let heaps = props.memory_heap_count as usize;
        let i = (0..heaps).filter(|&i| props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| props.memory_heaps[i].size)?;
        Some((budget.heap_usage[i], props.memory_heaps[i].size))
    }

    pub fn heap_report(&self) -> String {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default();
        if self.memory_budget {
            p2 = p2.push_next(&mut budget);
        }
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let props = p2.memory_properties;
        (0..props.memory_heap_count as usize)
            .map(|i| {
                let h = props.memory_heaps[i];
                let local = if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) { "device-local" } else { "host" };
                if self.memory_budget {
                    format!("heap {i} ({local}) {} MiB: used {} of budget {}", h.size >> 20, budget.heap_usage[i] >> 20, budget.heap_budget[i] >> 20)
                } else {
                    format!("heap {i} ({local}) {} MiB", h.size >> 20)
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

impl Ctx {
    /// A single driver query for heap properties and budget counters.
    fn memory_budget_snapshot(&self) -> Option<(vk::PhysicalDeviceMemoryProperties, vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static>)> {
        if !self.memory_budget { return None; }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let props = p2.memory_properties;
        Some((props, budget))
    }

    /// Driver-reported budget and usage for every heap, in the driver's heap order.
    pub(super) fn backend_budget(&self) -> gpu_backend::MemBudget {
        let Some((props, budget)) = self.memory_budget_snapshot() else { return gpu_backend::MemBudget::default(); };
        let heaps = (0..props.memory_heap_count as usize).map(|i| gpu_backend::HeapBudget {
            budget: budget.heap_budget[i], usage: budget.heap_usage[i],
        }).collect();
        gpu_backend::MemBudget { heaps }
    }

    /// The two heaps' usage by this process and budgets, bytes, as the driver reports them
    /// (VK_EXT_memory_budget): the largest device-local heap (its budget at most `vram_cap`,
    /// `DS_SIM_VRAM_MIB` and the limit, `limit::now`) and the largest other one (`DS_SIM_HOST_MIB`); the heaps' sizes; and
    /// the first one's budget with the limit left out: what the driver grants.
    /// Each reading of the first goes on the account of the video memory limit (`limit`).
    fn heap_budgets(&self) -> Option<(Option<(u64, u64)>, Option<(u64, u64)>, u64, u64)> {
        let before = limit::LEDGER.before_reading();
        let (props, budget) = self.memory_budget_snapshot()?;
        let n = props.memory_heap_count as usize;
        let local = |i: &usize| props.memory_heaps[*i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let d = (0..n).filter(local).max_by_key(|&i| props.memory_heaps[i].size);
        let h = (0..n).filter(|i| !local(i)).max_by_key(|&i| props.memory_heaps[i].size);
        let sizes = d.map_or(0, |i| props.memory_heaps[i].size) + h.map_or(0, |i| props.memory_heaps[i].size);
        if let Some(i) = d {
            let l = limit::settle(gate_clock_ms(), props.memory_heaps[i].size.min(vram_cap()), budget.heap_budget[i].min(vram_cap()), sim_vram_limit());
            free_at_start();
            limit::LEDGER.read(gate_clock_ms(), budget.heap_usage[i], before, l);
        }
        let most = vram_cap().min(sim_vram_limit().unwrap_or(u64::MAX)).min(match limit::now() { 0 => u64::MAX, l => l });
        let dev = d.map(|i| (budget.heap_usage[i], budget.heap_budget[i].min(most)));
        // (Without the limit the two are one: `DS_SIM_VRAM_MIB` is a grant then, else the limit.)
        let granted = d.map_or(0, |i| budget.heap_budget[i].min(if limit::now() == 0 { most } else { vram_cap() }));
        let host = h.map(|i| (budget.heap_usage[i], budget.heap_budget[i].min(sim_host_limit().unwrap_or(u64::MAX))));
        // (Linux: within what the card has free for every process, `kernel_free`.)
        #[cfg(target_os = "linux")]
        let (dev, host, granted) = match kernel_free(d.map_or(0, |i| props.memory_heaps[i].size)) {
            Some((vf, gf)) => (dev.map(|(u, b)| (u, b.min(u + vf))), host.map(|(u, b)| (u, b.min(u + gf))), granted.min(dev.map_or(0, |d| d.0) + vf)),
            None => (dev, host, granted),
        };
        Some((dev, host, sizes, granted))
    }

    /// Linux: each heap's budget at most what the two heaps leave together, less a margin
    /// (`combined_margin`). The kernel moves video memory a process overcommits into the GTT (the
    /// system memory the GPU reaches), and a submission whose memory fits in neither is refused
    /// ("Not enough memory for command submission"), losing the device. Each heap's budget alone
    /// never says so: past the card, the video memory's still looks roomy (what the kernel moved
    /// out no longer counts there) while the GTT's fills with it. A tester's 12 GB RX 6700 XT
    /// (2026-12-12): video memory at 98.8% and the GTT at 99.2% within a minute, then the device
    /// lost. Each heap's budget less its usage is its free room (others' use and what was moved
    /// counted where it is), so the two rooms together are what this process can still place.
    ///
    /// Each heap also keeps a floor of its own (`heap_floor`): the rooms' sum said 2.9 GiB while
    /// the GTT had 1.4 left, and the next 1.3 GiB the kernel moved out of video memory filled it
    /// (the same tester, 2026-12-18, after 19 minutes). Video memory is planned for up to its floor,
    /// so that little is moved out (the floor of what the driver grants: the limit has its own
    /// margins, `planned`); the GTT's is kept by those who place there
    /// (`exec::host_margins`, `system_alloc`, `gtt_short`).
    /// Elsewhere (Windows pages video memory itself; unified memory has one heap) as reported.
    fn combined(&self, dev: Option<(u64, u64)>, host: Option<(u64, u64)>, sizes: u64, granted: u64) -> (Option<(u64, u64)>, Option<(u64, u64)>) {
        if !cfg!(target_os = "linux") || combined_margin(sizes) == 0 {
            return (dev, host);
        }
        let (Some((du, db)), Some((hu, hb))) = (dev, host) else { return (dev, host) };
        let free = db.saturating_sub(du) + hb.saturating_sub(hu);
        let margin = combined_margin(sizes);
        let room = free.saturating_sub(margin);
        note_combined(du, db, hu, hb, free, margin);
        let planned = planned(db, granted);
        (Some((du, planned.min(du + room))), Some((hu, hb.min(hu + room))))
    }

    /// This process's usage of the largest device-local heap and its budget,
    /// bytes (None without VK_EXT_memory_budget). Linux: at most what both heaps leave
    /// (`combined`).
    pub fn device_budget(&self) -> Option<(u64, u64)> {
        let (dev, host, sizes, granted) = self.heap_budgets()?;
        self.combined(dev, host, sizes, granted).0
    }

    /// This process's usage of the largest heap that is not device-local (imported guest memory
    /// and the system-memory fallback are there) and its budget, the budget at most
    /// `DS_SIM_HOST_MIB`, bytes (None without VK_EXT_memory_budget or such a heap). Linux: at
    /// most what both heaps leave (`combined`).
    pub fn host_budget(&self) -> Option<(u64, u64)> {
        let (dev, host, sizes, granted) = self.heap_budgets()?;
        self.combined(dev, host, sizes, granted).1
    }

    /// `DS_SIM_VRAM_MIB` (a test, `sim_vram_limit`): whether an allocation of `size` bytes in
    /// memory type `ty` fails as on a card whose room for this process ends at the limit: the
    /// type's heap is the largest device-local one and this process's usage of it plus the
    /// request would pass the limit. Counted in `SIM_VRAM_FAILS`.
    pub fn sim_alloc_fails(&self, ty: u32, size: u64) -> bool {
        // (With the video memory limit on, that very number is the limit: `limit::settle`.)
        let Some(limit) = sim_vram_limit().filter(|_| !limit::on()) else { return false };
        if !self.memory_budget || ty >= self.mem_props.memory_type_count {
            return false;
        }
        let heap = self.mem_props.memory_types[ty as usize].heap_index as usize;
        let props = &self.mem_props;
        let largest = (0..props.memory_heap_count as usize).filter(|&i| props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| props.memory_heaps[i].size);
        if largest != Some(heap) {
            return false;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        drop(p2);
        let fails = budget.heap_usage[heap].saturating_add(size) > limit;
        if fails {
            SIM_VRAM_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        fails
    }

    /// Whether memory type `ty` is in the largest device-local heap (the one the refusal window
    /// and `DS_SIM_VRAM_MIB` concern).
    fn in_main_heap(&self, ty: u32) -> bool {
        static HEAP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let props = &self.mem_props;
        let main = *HEAP.get_or_init(|| (0..props.memory_heap_count).filter(|&i| props.memory_heaps[i as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| props.memory_heaps[i as usize].size));
        ty < props.memory_type_count && Some(props.memory_types[ty as usize].heap_index) == main
    }

    /// Whether `size` more bytes of video memory would take this process past its budget
    /// (VK_EXT_memory_budget; counted). The mirror's blocks and the image slabs, which have a
    /// fallback (the guest memory's import, system memory), take that as a refusal instead of
    /// overcommitting the card: a driver lets an allocation past the budget succeed and pages the
    /// card's memory out meanwhile. Issue #27's 6 GB card used 6,924 MiB of its 5,994 MiB heap
    /// (budget 5,226): its imports failed, then its device. A refusal here counts as pressure and
    /// opens the budget's refusal window (`gate_refuses`).
    #[track_caller]
    pub fn past_budget(&self, ty: u32, size: u64, class: limit::Class) -> bool {
        let past = self.in_main_heap(ty) && self.over_budget(size, class);
        if past {
            note_budget_refusal(std::panic::Location::caller());
            BUDGET_GATE.open(size);
            super::images::note_refused_alloc();
            super::slab::note_refused(ty, size, class);
        }
        past
    }

    /// `past_budget` asked beforehand: no refusal, so nothing noted and nobody else refused for it.
    pub fn lacks_room(&self, ty: u32, size: u64, class: limit::Class) -> bool {
        self.in_main_heap(ty) && self.over_budget(size, class)
    }

    /// `lacks_room` in the heap images live in.
    pub fn budget_lacks(&self, size: u64, class: limit::Class) -> bool {
        self.over_budget(size, class)
    }

    /// Whether `size` more bytes of video memory would pass this process's budget, by its reading
    /// (asked of the driver at most every `BUDGET_READ_MS`: under pressure every placement over
    /// pages not yet backed asks, 294,202 refusals in a 6 GB room's walk) and what was allocated
    /// since; or the class's line under the limit (`past_limit`).
    fn over_budget(&self, size: u64, class: limit::Class) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let now = gate_clock_ms();
        if now >= BUDGET_READ_AT.load(Relaxed) + BUDGET_READ_MS {
            let Some((_, budget)) = self.device_budget() else { return false };
            BUDGET_READ.store(budget, Relaxed);
            BUDGET_READ_AT.store(now, Relaxed);
        }
        over(limit::LEDGER.held(), BUDGET_READ.load(Relaxed), size) || limit::LEDGER.past(class, size, limit::now())
    }

    /// Whether a block of the mirror, `size` bytes of memory type `ty`, is refused, and why. A
    /// placement without its mirror page reads zeros, where an image past the budget goes to
    /// system memory: so the mirror may use video memory's floor (`floor_holds`), and another
    /// owner's refusal for the budget alone does not refuse it, only the driver's (or
    /// `DS_SIM_VRAM_MIB`'s) own failure. GTA VI on a 16 GB card, 2026-12-19: 210 placements read
    /// as zeros at 14,615 of a budget of 14,624 MiB, the floor's 976 MiB beside it free.
    /// Refused for the budget it stops nobody else and is no pressure on the images: the mirror
    /// gives its own cold pages back sooner (`mirror_short`). Until 2026-12-23 each such refusal,
    /// 18,266 in one race on a 16 GB card, and each block granted from the floor too, shut out
    /// images that had room, and pressure never ended.
    #[track_caller]
    pub fn mirror_refused(&self, ty: u32, size: u64) -> Option<&'static str> {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.in_main_heap(ty) {
            return None;
        }
        if FAILURE_GATE.refuses(size) {
            GATE_STATS[0].fetch_add(1, Relaxed);
            return Some("refused: video memory ran out moments ago, or DS_SIM_VRAM_MIB");
        }
        if self.sim_alloc_fails(ty, size) {
            self.note_alloc_fail(ty, size);
            return Some("refused: DS_SIM_VRAM_MIB");
        }
        if !self.over_budget(size, limit::Class::Mirror) {
            return None;
        }
        // (The heaps read anew: blocks granted since the last reading would not count, and a burst
        // of them pass the heap itself. Without a margin there is no floor to ask for.)
        if COMBINED[5].load(Relaxed) != 0 && !limit::LEDGER.past(limit::Class::Mirror, size, limit::now()) {
            self.device_budget();
            let [du, db, free, margin] = [0, 1, 4, 5].map(|k| COMBINED[k].load(Relaxed));
            if floor_holds(du, db, free, margin, size) {
                MIRROR_IN_FLOOR.fetch_add(1, Relaxed);
                return None;
            }
        }
        note_mirror_short();
        Some("refused: past this process's video memory budget and its floor")
    }

    /// Whether an allocation of `size` bytes in memory type `ty` is refused before any driver
    /// call: inside a refusal window (`gate_refuses`) or as on a card with less room
    /// (`sim_alloc_fails`, noted as a failure). Other heaps' types are never refused here.
    #[track_caller]
    pub fn refuse_alloc(&self, ty: u32, size: u64, class: limit::Class) -> bool {
        self.refuse_alloc_keeping(ty, size, class, false)
    }

    /// `refuse_alloc`; `keeps`: for an image that keeps video memory past this process's budget,
    /// refused by a failure's window only (`windows_refuse`).
    #[track_caller]
    pub fn refuse_alloc_keeping(&self, ty: u32, size: u64, class: limit::Class, keeps: bool) -> bool {
        if !self.in_main_heap(ty) {
            return false;
        }
        let refused = if keeps { windows_refuse(&FAILURE_GATE, &BUDGET_GATE, gate_clock_ms(), size, true, || false) } else { gate_refuses(size, class) };
        if refused {
            if keeps {
                GATE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return true;
        }
        if self.sim_alloc_fails(ty, size) {
            self.note_alloc_fail(ty, size);
            return true;
        }
        false
    }

    /// A failed allocation of `size` bytes in memory type `ty`: in the largest device-local heap
    /// the refusal window begins (inside one, it takes the smaller size) and video memory counts
    /// as under pressure (`images::note_pressure`).
    #[track_caller]
    pub fn note_alloc_fail(&self, ty: u32, size: u64) {
        self.note_alloc_fail_at(std::panic::Location::caller(), ty, size);
    }

    /// `timed_alloc` gave no memory for `size` bytes of type `ty`: the driver's failure
    /// (`note_alloc_fail`), or a refusal for the limit, noted as `past_budget` notes one.
    #[track_caller]
    pub fn note_no_memory(&self, ty: u32, size: u64, e: NoMemory) {
        self.note_no_memory_at(std::panic::Location::caller(), ty, size, e);
    }

    fn note_no_memory_at(&self, at: &'static std::panic::Location<'static>, ty: u32, size: u64, e: NoMemory) {
        match e {
            NoMemory::Driver(_) => self.note_alloc_fail_at(at, ty, size),
            NoMemory::Limit => {
                note_budget_refusal(at);
                BUDGET_GATE.open(size);
                super::images::note_refused_alloc();
            }
        }
    }

    /// `note_alloc_fail` for the caller at `at`.
    fn note_alloc_fail_at(&self, at: &'static std::panic::Location<'static>, ty: u32, size: u64) {
        if !self.in_main_heap(ty) {
            return;
        }
        FAILURE_GATE.open(size);
        DRIVER_FAILED_MS.store(gate_clock_ms(), std::sync::atomic::Ordering::Relaxed);
        GATE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        note_refused_by(at, 0);
        super::images::note_refused_alloc();
    }

    /// The size of the largest device-local heap, bytes (at most
    /// `vram_cap`).
    pub fn device_heap_size(&self) -> u64 {
        let props = unsafe { self.instance.get_physical_device_memory_properties(self.pdev) };
        (0..props.memory_heap_count as usize).filter(|&i| props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|i| props.memory_heaps[i].size).max().unwrap_or(0).min(vram_cap())
    }
}

/// `DS_IMPORT_LOG=1` (diagnosis): a memory allocation logged with its time, to line the
/// driver's submission stalls up with the allocations beside them.
/// Device memory the port allocated, by what it is for (`track_mem`; freed through
/// `FreeTracked::free_tracked`): the census of video memory by owner (`mem_owners_line`). The
/// device-local heap's usage beyond it is the driver's and the libraries' own (pipelines' code,
/// the swapchain, DLSS and frame generation, the sparse mirror's tables): issue #27's session on
/// a 6 GB card used 6,924 MiB of a 5,226 MiB budget with 1.7 GB of it named by nothing in its log.
/// Each allocation: (its tag's file or name, its line or 0, bytes, in a device-local heap).
static TRACKED: parking_lot::Mutex<Option<std::collections::HashMap<u64, (&'static str, u32, u64, bool)>>> = parking_lot::Mutex::new(None);

/// The owner of buffers in system memory past the limit (`Ctx::system_buffer`).
const SYSTEM_BUFFERS: &str = "buffers past the video memory limit";

/// Those buffers: (the place in the code that asked, bytes), by memory.
static SYSTEM_BY: parking_lot::Mutex<std::collections::BTreeMap<u64, (&'static str, u32, u64)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

std::thread_local! {
    /// `AsFull`s alive on this thread.
    static AS_FULL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While it lives, this thread's video-memory buffers are placed as if the card were full (tests).
pub struct AsFull(());

impl AsFull {
    pub fn new() -> Self {
        AS_FULL.with(|n| n.set(n.get() + 1));
        AsFull(())
    }
}

impl Drop for AsFull {
    fn drop(&mut self) {
        AS_FULL.with(|n| n.set(n.get() - 1));
    }
}

/// Whether `mem`, asked for in video memory, is one of them.
pub fn buffer_in_system(mem: vk::DeviceMemory) -> bool {
    SYSTEM_BY.lock().contains_key(&vk::Handle::as_raw(mem))
}

/// The status line's part of them, by who asked: those kept are read over the bus until freed.
fn system_buffers_part() -> String {
    let mut by: std::collections::BTreeMap<(&'static str, u32), (u64, u64)> = Default::default();
    for &(file, line, size) in SYSTEM_BY.lock().values() {
        let e = by.entry((file, line)).or_default();
        *e = (e.0 + 1, e.1 + size);
    }
    let v: Vec<String> = by.iter().map(|((f, l), (n, b))| format!("{}:{l} {n} ({} KiB)", f.rsplit(['/', '\\']).next().unwrap_or(f), b >> 10)).collect();
    format!("; buffers among them now, by who asked: {}", if v.is_empty() { "none".into() } else { v.join(", ") })
}

/// Notes an allocation for the census: `name` for a fixed owner, else the caller's place
/// (`alloc` and the buffer helpers are `#[track_caller]`).
/// `vkAllocateMemory`, video memory on the account of the limit (`limit`): the one way to it. Slow
/// and large calls are logged with `DS_MEM_TIMES=1` (diagnosis).
#[track_caller]
pub unsafe fn timed_alloc(d: &ash::Device, ai: &vk::MemoryAllocateInfo, class: limit::Class) -> Result<vk::DeviceMemory, NoMemory> {
    let t0 = std::time::Instant::now();
    let counts = CTX.get().is_some_and(|c| c.in_main_heap(ai.memory_type_index));
    if counts && !limit::LEDGER.ask(class, ai.allocation_size, limit::now()) {
        return Err(NoMemory::Limit);
    }
    let r = unsafe { d.allocate_memory(ai, None) };
    if counts {
        limit::LEDGER.answered(class, ai.allocation_size, r.is_ok());
    }
    mem_time("alloc", ai.allocation_size, t0);
    if CTX.get().is_some_and(|c| !c.is_local(ai.memory_type_index)) {
        super::sysstock::note_asked(t0.elapsed().as_nanos() as u64);
    }
    note_slow_alloc(ai.allocation_size, ai.memory_type_index, std::panic::Location::caller(), t0);
    r.map_err(NoMemory::Driver)
}

/// Why `timed_alloc` gave no memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoMemory {
    /// It would have passed the video memory limit (`limit`); the driver was not asked.
    Limit,
    Driver(vk::Result),
}

impl std::fmt::Display for NoMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NoMemory::Limit => write!(f, "{SIM_OOM} (refused: past the video memory limit)"),
            NoMemory::Driver(e) => write!(f, "{e}"),
        }
    }
}

/// An allocation the driver took 50 ms or more for (with the card full it moves other memory out
/// first): what holds the video memory at that moment, at most once a second.
fn note_slow_alloc(bytes: u64, ty: u32, at: &std::panic::Location<'_>, t0: std::time::Instant) {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let ms = t0.elapsed().as_millis() as u64;
    let now = gate_clock_ms();
    let last = LAST.load(std::sync::atomic::Ordering::Relaxed);
    if ms < 50 || (last != 0 && now < last + 1000) {
        return;
    }
    LAST.store(now.max(1), std::sync::atomic::Ordering::Relaxed);
    let heap = if CTX.get().is_some_and(|c| c.is_local(ty)) { "video" } else { "system" };
    crate::info!("gpu: allocating {} MiB of {heap} memory (type {ty}, for {}:{}) took {ms} ms; {}", bytes >> 20, at.file().rsplit('/').next().unwrap_or(""), at.line(), mem_owners_line());
    crate::info!("gpu: {}", super::images::video_memory_line().trim());
}

/// `DS_MEM_TIMES=1`.
fn mem_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MEM_TIMES").ok().as_deref() == Some("1"))
}

/// Logs a memory call since `t0` that took 5 ms or was for 16 MiB or more (`DS_MEM_TIMES=1`).
pub fn mem_time(what: &str, bytes: u64, t0: std::time::Instant) {
    if mem_times() {
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if ms >= 5.0 || bytes >= 16 << 20 {
            crate::info!("memtime: {what} {} KiB {ms:.1} ms", bytes >> 10);
        }
    }
}

pub fn track_mem(mem: vk::DeviceMemory, name: Option<&'static str>, at: &'static std::panic::Location<'static>, size: u64, local: bool) {
    let (tag, line) = match name {
        Some(n) => (n, 0),
        None => (at.file(), at.line()),
    };
    TRACKED.lock().get_or_insert_with(std::collections::HashMap::new).insert(vk::Handle::as_raw(mem), (tag, line, size, local));
    if mem_times() && size >= 1 << 20 {
        crate::info!("memtime: made {} KiB, {} for {tag}:{line}", size >> 10, if local { "card" } else { "host" });
    }
}

/// MoltenVK hands Metal every buffer with a device address on each dispatch that uses device
/// addresses, from a device-wide list it copies under its lock and passes on after releasing
/// it, without references: a buffer whose memory another thread frees meanwhile (legal in
/// Vulkan: the command buffer being recorded does not use it) reaches Metal freed, and the
/// process ends in `useResources` or when the command buffer completes. On macOS commands are
/// therefore encoded (`defer::play_list_cut`, MoltenVK encoding as they are recorded:
/// MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS) under this lock's read side and device memory is
/// freed under its write side, never waiting for it: a free that finds commands being encoded
/// is queued (`PENDING_FREES`) and made by the last encoder to finish or the next free (a
/// waiting writer would hold new readers back, and an encoder waiting on another encoder then
/// never finished: the game froze, 2026-12-07); a thread that frees while it encodes queues.
#[cfg(target_os = "macos")]
static ENCODE_LOCK: parking_lot::RwLock<()> = parking_lot::RwLock::new(());
#[cfg(target_os = "macos")]
thread_local! {
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// Device memory whose free waits for no commands being encoded (macOS, `ENCODE_LOCK`).
#[cfg(target_os = "macos")]
static PENDING_FREES: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

/// Frees the queued device memory if no commands are being encoded now (macOS).
#[cfg(target_os = "macos")]
fn drain_pending_frees() {
    if PENDING_FREES.lock().is_empty() {
        return;
    }
    let Some(_g) = ENCODE_LOCK.try_write() else { return };
    let pending = std::mem::take(&mut *PENDING_FREES.lock());
    if let Some(c) = try_ctx() {
        for m in pending {
            unsafe { c.device.free_memory(vk::Handle::from_raw(m), None) };
        }
    }
}

/// The read side of `ENCODE_LOCK` while commands are encoded (nothing elsewhere).
pub struct EncodeGuard {
    #[cfg(target_os = "macos")]
    _g: Option<parking_lot::RwLockReadGuard<'static, ()>>,
}

impl EncodeGuard {
    pub fn enter() -> Self {
        #[cfg(target_os = "macos")]
        {
            let outer = DEPTH.with(|d| {
                let v = d.get();
                d.set(v + 1);
                v == 0
            });
            // (`read_recursive`: never held back by a writer, which never waits.)
            Self { _g: outer.then(|| ENCODE_LOCK.read_recursive()) }
        }
        #[cfg(not(target_os = "macos"))]
        Self {}
    }
}

impl Drop for EncodeGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            let outer = DEPTH.with(|d| {
                let v = d.get() - 1;
                d.set(v);
                v == 0
            });
            if outer {
                self._g.take();
                drain_pending_frees();
            }
        }
    }
}

/// `vkFreeMemory` with the census told (`track_mem`): every free of the port's device memory.
pub trait FreeTracked {
    /// # Safety
    /// As `ash::Device::free_memory`.
    unsafe fn free_tracked(&self, mem: vk::DeviceMemory, cb: Option<&vk::AllocationCallbacks<'_>>);
}

impl FreeTracked for ash::Device {
    unsafe fn free_tracked(&self, mem: vk::DeviceMemory, cb: Option<&vk::AllocationCallbacks<'_>>) {
        // (A dma-buf chunk other import windows still use: `dmabuf::release_shared`.)
        if mem != vk::DeviceMemory::null() && hostmem::release_shared(mem) {
            return;
        }
        if mem != vk::DeviceMemory::null() {
            let was = TRACKED.lock().as_mut().and_then(|m| m.remove(&vk::Handle::as_raw(mem)));
            if let Some((_, _, size, true)) = was {
                limit::LEDGER.freed(size);
            }
            if let Some((SYSTEM_BUFFERS, _, size, _)) = was {
                SYSTEM_BY.lock().remove(&vk::Handle::as_raw(mem));
                SYSTEM_STATS[0].fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
                SYSTEM_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        #[cfg(target_os = "macos")]
        {
            let g = if DEPTH.with(|d| d.get()) == 0 { ENCODE_LOCK.try_write() } else { None };
            if g.is_none() {
                PENDING_FREES.lock().push(vk::Handle::as_raw(mem));
                return;
            }
            let t0 = std::time::Instant::now();
            unsafe { self.free_memory(mem, cb) };
            mem_time("free", 0, t0);
            drop(g);
            drain_pending_frees();
            return;
        }
        #[allow(unreachable_code)]
        let t0 = std::time::Instant::now();
        unsafe { self.free_memory(mem, cb) };
        mem_time("free", 0, t0);
    }
}

/// Video memory by owner: the device-local heap's use, the port's allocations in it by owner
/// (the largest eight; a place in the code `file:line` where no name is given), and the rest
/// (the driver's and the libraries' own); system memory the port allocated beside it.
pub fn mem_owners_line() -> String {
    let mut by: std::collections::HashMap<(&'static str, u32), (u64, u64)> = std::collections::HashMap::new();
    let mut by_host: std::collections::HashMap<(&'static str, u32), (u64, u64)> = std::collections::HashMap::new();
    let (mut local, mut host, mut n) = (0u64, 0u64, 0u64);
    if let Some(m) = TRACKED.lock().as_ref() {
        for &(tag, line, size, dl) in m.values() {
            n += 1;
            if dl {
                local += size;
                let e = by.entry((tag, line)).or_default();
                e.0 += size;
                e.1 += 1;
            } else {
                host += size;
                let e = by_host.entry((tag, line)).or_default();
                e.0 += size;
                e.1 += 1;
            }
        }
    }
    // (System-memory objects by owner: imported ones are in every submission's buffer list on
    // RADV, whose length sets the kernel's cost of each submission.)
    let mut vh: Vec<((&'static str, u32), (u64, u64))> = by_host.into_iter().collect();
    vh.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    let host_parts: Vec<String> = vh
        .iter()
        .take(8)
        .map(|((tag, line), (bytes, count))| {
            let name = if *line == 0 { tag.to_string() } else { format!("{}:{line}", tag.rsplit(['/', '\\']).next().unwrap_or(tag)) };
            format!("{name} {count} ({} MiB)", bytes >> 20)
        })
        .collect();
    #[cfg(target_os = "linux")]
    let chunks = {
        let (c, w, b) = hostmem::dmabuf::chunk_census();
        let st: Vec<u64> = hostmem::dmabuf::CHUNK_STATS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let gb = crate::sections::GIVEN_BACK.each_ref().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) >> 20);
        let wait = crate::sections::giving_back();
        let sp: Vec<u64> = hostmem::dmabuf::SPARSE_STATS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
        format!("; dma-buf chunks live {c} ({} MiB, {w} windows in them); made {}, freed {}, windows bound into chunks {}, imported alone {}; released guest memory given back {} MiB direct ({} of it never mapped: pages imports made), {} anonymous, {} waiting for its age, {} for its imports (longest step {} us){}; sparse windows over chunks {} ({} binds, {} live, {} refused)", b >> 20, st[0], st[1], st[2], st[3], gb[0], crate::sections::UNTOUCHED_BACK.load(std::sync::atomic::Ordering::Relaxed) >> 20, gb[1], wait[0] >> 20, wait[1] >> 20, hostmem::dmabuf::GIVE_BACK_LONGEST_US.load(std::sync::atomic::Ordering::Relaxed), if crate::sections::want_back() { "" } else { ", kept: memory to spare" }, sp[0], sp[1], sp[3], sp[2]) + &crate::sections::ahead::again_status()
    };
    #[cfg(not(target_os = "linux"))]
    let chunks = String::new();
    let host_objs = format!("; system memory objects by owner, most first: {}{chunks}", host_parts.join(", "));
    let mut v: Vec<((&'static str, u32), (u64, u64))> = by.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let parts: Vec<String> = v
        .iter()
        .take(8)
        .map(|((tag, line), (bytes, count))| {
            let name = if *line == 0 { tag.to_string() } else { format!("{}:{line}", tag.rsplit(['/', '\\']).next().unwrap_or(tag)) };
            format!("{name} {} MiB ({count})", bytes >> 20)
        })
        .collect();
    let used = CTX.get().and_then(|c| c.device_budget());
    let (heap, rest) = match used {
        Some((u, b)) => (format!("{} of {} MiB", u >> 20, b >> 20), format!("{} MiB", u.saturating_sub(local) >> 20)),
        None => ("?".to_string(), "?".to_string()),
    };
    format!(
        "video memory by owner: the device-local heap {heap} used; the port's {} MiB in {n} allocations ({}), the driver's and libraries' own (pipelines' code, the swapchain, DLSS, the mirror's tables) {rest}; the port's system memory for the GPU {} MiB; mirror blocks and image slabs past the budget {} (mirror blocks granted from its floor {}){host_objs}",
        local >> 20,
        parts.join(", "),
        host >> 20,
        PAST_BUDGET.load(std::sync::atomic::Ordering::Relaxed),
        MIRROR_IN_FLOOR.load(std::sync::atomic::Ordering::Relaxed)
    )
}

pub fn note_alloc(what: &str, size: u64, t0: std::time::Instant) {
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG.get_or_init(|| std::env::var("DS_IMPORT_LOG").ok().as_deref() == Some("1")) {
        crate::info!("gpu: allocated {what} ({} KiB) in {} us", size >> 10, t0.elapsed().as_micros());
    }
}

/// A main-queue call that took 2 ms or more (the queue's lock from `t0` to `t1`, the call after
/// it) as a hitch cause, with the pipeline creations running meanwhile (diagnosis: submissions
/// stalled while the driver compiles).
pub fn note_submit(what: &'static str, t0: std::time::Instant, t1: std::time::Instant) {
    let all = t0.elapsed();
    let lock = t1 - t0;
    if super::timeline::on() {
        super::timeline::split_back(&format!("Vulkan / {}", crate::log::thread_name()), lock, all.saturating_sub(lock), what);
    }
    if all.as_micros() < 2000 {
        return;
    }
    // (`DS_IMPORT_LOG=1`: each such call logged, to line up with the imports logged beside it.)
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG.get_or_init(|| std::env::var("DS_IMPORT_LOG").ok().as_deref() == Some("1")) {
        crate::info!("gpu: {what} took {} us (queue lock {} us)", all.as_micros(), lock.as_micros());
    }
    crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::GpuWait, t0, || {
        format!(
            "{what} held up: queue lock {:.1} ms, call {:.1} ms; pipeline creations running {}",
            lock.as_secs_f64() * 1e3,
            (all - lock).as_secs_f64() * 1e3,
            crate::gpu::pcache::CREATING.load(Ordering::Relaxed)
        )
    });
}

/// `DS_GPU_COMPAT=amd|intel` (boot; a test of the fallbacks for other GPUs on this machine): the
/// device is used with the feature set current AMD (RDNA2) or Intel (Arc A-series) Windows
/// drivers have where NVIDIA can reproduce it (vulkan.gpuinfo.org reports of 2025-2026,
/// FINDINGS.md 2026-11-06 night): no partitioned subgroups (neither vendor has them), no
/// fragment barycentrics (Intel Arc A, Meteor Lake, Arrow Lake), 32-lane subgroups required in
/// compute alone. Their own subgroup widths (AMD's 64 in graphics stages) are not reproducible.
pub fn gpu_compat() -> Option<&'static str> {
    static C: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *C.get_or_init(|| match std::env::var("DS_GPU_COMPAT").ok().as_deref() {
        Some("amd") => Some("amd"),
        Some("intel") => Some("intel"),
        Some(v) => {
            crate::warn!("DS_GPU_COMPAT={v}: amd or intel; ignored");
            None
        }
        None => None,
    })
}

/// The room kept free across video memory and the GTT together (Linux, `Ctx::combined`), bytes:
/// `DS_GPU_ROOM_MARGIN_MIB` (0: off), else 5% of the two heaps, 1-2 GiB. What a submission's
/// memory and the desktop's need beside this process's.
fn combined_margin(sizes: u64) -> u64 {
    static ENV: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    match *ENV.get_or_init(|| std::env::var("DS_GPU_ROOM_MARGIN_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok())) {
        Some(mib) => mib << 20,
        None => (sizes / 20).clamp(1 << 30, 2 << 30),
    }
}

/// What video memory of `budget` bytes keeps free for itself (`Ctx::combined`): a sixteenth,
/// 256 MiB to 1 GiB.
fn heap_floor(budget: u64) -> u64 {
    (budget / 16).clamp(256 << 20, 1 << 30)
}

/// How far video memory is planned for (`Ctx::combined`): to its budget `budget`, and to the floor
/// under what the driver grants, `granted`. Under the video memory limit the budget is the limit,
/// which lies under the grant by a margin of its own and keeps a reserve besides (`limit::marks`):
/// the floor taken off it once more left 0.9 GiB of a 16 GiB card empty while textures went.
fn planned(budget: u64, granted: u64) -> u64 {
    budget.min(granted.saturating_sub(heap_floor(granted)))
}

/// The floor comes off the grant, once.
#[test]
fn video_memory_is_planned_up_to_the_limit_or_the_floor_under_the_grant() {
    let m = |n: u64| n << 20;
    // Without a limit: the budget is the grant.
    assert_eq!(planned(m(16000), m(16000)), m(15000));
    // The limit of a 16 GiB card, 15,547 MiB granted: the floor's line, which is the lower one.
    assert_eq!(planned(m(14732), m(15547)), m(15547) - heap_floor(m(15547)));
    assert!(planned(m(14732), m(15547)) > m(14732) - heap_floor(m(14732)) + m(700));
    // A chosen limit far under the grant holds as it is; one above the grant changes nothing.
    assert_eq!(planned(m(8192), m(15547)), m(8192));
    assert_eq!(planned(m(9000), m(8000)), m(7500));
}

/// The GTT's floor: twice `heap_floor`, for what the kernel moves there out of video memory comes
/// on top of this process's own.
fn gtt_floor(budget: u64) -> u64 {
    2 * heap_floor(budget)
}

/// Whether the GTT alone was under its floor at the last reading (`Ctx::combined`; Linux), and by
/// how many bytes: nothing more is placed there, textures there are given back.
pub fn gtt_short() -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    let [hu, hb, margin] = [2, 3, 5].map(|k| COMBINED[k].load(Relaxed));
    let free = hb.saturating_sub(hu);
    (margin != 0 && free < gtt_floor(hb)).then(|| gtt_floor(hb) - free)
}

/// Whether `size` bytes still fit in video memory itself at the last reading, its floor
/// (`Ctx::combined`) taken: for an image that system memory refused, which would not be made. As
/// the mirror's blocks there, 256 MiB stay free, and of both heaps' room the margin: with the GTT
/// full too it is what keeps the device.
pub fn fits_in_floor(size: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let [du, db, free, margin] = [0, 1, 4, 5].map(|k| COMBINED[k].load(Relaxed));
    floor_holds(du, db, free, margin, size)
}

/// Whether `size` bytes fit under the video memory limit in what is kept for a frame's needs: for
/// an image that system memory refused, which would not be made.
pub fn fits_the_limit(size: u64) -> bool {
    limit::now() != 0 && !limit::LEDGER.past(limit::Class::Frame, size, limit::now())
}

/// What of video memory's floor the mirror and images leave free.
const FLOOR_KEEPS: u64 = 256 << 20;

/// Whether the mirror, or an image, may take `size` bytes more out of video memory's floor, by the two heaps'
/// reading (`COMBINED`): `FLOOR_KEEPS` of the heap's `db` stays free past its use `du`, and of
/// both heaps' `free` room the `margin`. Never without a margin (not Linux: there is no floor).
fn floor_holds(du: u64, db: u64, free: u64, margin: u64, size: u64) -> bool {
    margin != 0 && du + size + FLOOR_KEEPS <= db && free >= margin + size
}

/// The two heaps' room as `Ctx::combined` last saw it, and a warning when it is short (at most
/// every 10 s): the line a report of a lost device needs.
static COMBINED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
pub static COMBINED_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_combined(du: u64, db: u64, hu: u64, hb: u64, free: u64, margin: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    for (k, v) in [du, db, hu, hb, free, margin].into_iter().enumerate() {
        COMBINED[k].store(v, Relaxed);
    }
    if free >= margin && gtt_short().is_none() {
        return;
    }
    COMBINED_SHORT.fetch_add(1, Relaxed);
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = gate_clock_ms();
    if now >= LAST.load(Relaxed) + 10_000 || LAST.load(Relaxed) == 0 {
        LAST.store(now.max(1), Relaxed);
        crate::warn!(
            "gpu: GPU memory nearly full: {} MiB free across video memory and the GTT (kept free: {} MiB, {} MiB of it in the GTT); this process uses {} of {} MiB of video memory and {} of {} MiB of the GTT; textures and imports are given back, new allocations refused",
            free >> 20, margin >> 20, gtt_floor(hb) >> 20, du >> 20, db >> 20, hu >> 20, hb >> 20
        );
        // (Who holds the two heaps then: a lost device's report needs it.)
        crate::info!("gpu: {}; {}", mem_owners_line(), crate::gpu::hal::memory_status_lines()[2]);
    }
}

/// Whether the two heaps' room was short at its last reading (`Ctx::combined`; Linux): less free
/// across video memory and the GTT than the margin kept for the desktop and submissions. Past the
/// budget then, a render target goes to system memory too (`images::past_budget_to_system`):
/// the driver lets the allocation succeed and evicts others' memory for it, and STAR WARS Galactic
/// Racer's track load (2026-12-14, 16,439 of 16,304 MiB used) took the compositor's framebuffer
/// ("Failed to pin framebuffer: -ENOMEM"): the desktop session restarted and the game with it.
pub fn combined_room_short() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let margin = COMBINED[5].load(Relaxed);
    margin != 0 && COMBINED[4].load(Relaxed) < margin
}

/// The combined room's last reading (`Ctx::combined`; Linux), for status lines.
pub fn combined_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let v: Vec<u64> = COMBINED.iter().map(|a| a.load(Relaxed) >> 20).collect();
    (v[5] != 0).then(|| format!(
        "GPU memory (video + GTT): {} MiB free, {} kept free; video {}/{} MiB, GTT {}/{} MiB; short {} times",
        v[4], v[5], v[0], v[1], v[2], v[3], COMBINED_SHORT.load(Relaxed)
    ))
}

/// `DS_VRAM_CAP_MIB=<MiB>` (boot; simulation of a smaller GPU): the
/// device-local budget our decisions see (`Ctx::device_budget`: texture
/// eviction, and sizes derived from it) is at most this; allocations are
/// not limited by it.
/// `DS_SIM_VRAM_MIB=<n>` (a test of a card with less video memory, on this PC): this process's
/// room in the largest device-local heap ends at n MiB, as on a smaller card with other programs'
/// memory taken out: its allocations there fail past it (`Ctx::sim_alloc_fails`) and the budget
/// the port sees is n MiB (`device_budget`). Until 2026-11-21 night tests capped only that budget
/// (`DS_VRAM_CAP_MIB`): on a 24 GB card no allocation ever failed, so the failures a 12 GB card
/// met in the preparation (allocations refused, a lock held while one blocked) could not happen
/// here.
pub fn sim_vram_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("DS_SIM_VRAM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&m| m >= 512).map(|m| m << 20))
}

/// The card's video memory as the choices made by its size see it (image slabs, the mirror's
/// backing granule): the largest device-local heap (at most `vram_cap`), under `DS_SIM_VRAM_MIB`
/// the smaller card it stands for. Until 2026-11-22 the simulation kept this 24 GB card's slabs
/// and its 1 MiB backing granules, which a card under 16 GB never uses (~30% more mirror).
pub fn card_size() -> u64 {
    CTX.get().map_or(0, |c| c.device_heap_size()).min(sim_vram_limit().unwrap_or(u64::MAX))
}

/// The room this process has on the card, for the choices that follow what the game can use
/// (the small-card rules, `images::big_on_small_card`; the live pipelines' share): the card's
/// size (`card_size`), or this process's budget when that is smaller, taken once at its first
/// ask after the device is made. A 6 GB card reports a 5,994 MiB heap and gives a game ~5.2 GB
/// (issue #27's RTX 3060 Laptop: a budget of 5,226 MiB): by its heap it missed `SMALL_CARD`
/// (5,632 MiB) and kept its large images in video memory, while the simulation of it
/// (`DS_SIM_VRAM_MIB=5226`, which lowers the card's size itself) took the small card's rules.
/// The heaps under which the budget at start makes a card's room (`card_room`).
const ROOM_BY_BUDGET_BELOW: u64 = 6656 << 20;

pub fn card_room() -> u64 {
    static ROOM: OnceLock<u64> = OnceLock::new();
    let card = card_size();
    if card == 0 {
        return 0;
    }
    *ROOM.get_or_init(|| {
        // (As the driver reports it, not `combined`'s, which leaves a floor.)
        let budget = CTX.get().and_then(|c| c.heap_budgets()?.0).map_or(0, |(_, b)| b);
        // (Only a card whose heap is near the small cards' line: a 6 GB card's heap is past it,
        // its budget is not, issue #27. An 8 GB card whose budget was low at this first moment,
        // other programs holding memory then, took the small cards' rules for the whole session:
        // the review of 2026-12-02.)
        let room = if budget > 0 && card < ROOM_BY_BUDGET_BELOW { card.min(budget) } else { card };
        if room < card {
            crate::info!("gpu: the room on the card taken as this process's budget, {} MiB (the card's heap {} MiB)", room >> 20, card >> 20);
        }
        room
    })
}

/// Linux, amdgpu: (video memory, GTT) bytes free on the card for every process, from the
/// kernel's counts (`mem_info_{vram,gtt}_{total,used}` of the card whose video memory is
/// `vram_heap` bytes, the closest), read at most every 100 ms. RADV's budget for the GTT heap
/// leaves out what other processes hold there: with 6 GiB of GTT held by another process the
/// heap's budget still read 15,791 MiB of 15,791 (2026-12-13, RX 9070 XT), so this process could
/// not see the GTT run out, and a submission found none ("Not enough memory for command
/// submission", the device lost; the desktop, Steam and gamescope hold GTT too).
#[cfg(target_os = "linux")]
fn kernel_free(vram_heap: u64) -> Option<(u64, u64)> {
    use std::sync::{Mutex, OnceLock};
    static CARD: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static LAST: Mutex<Option<(std::time::Instant, Option<(u64, u64)>)>> = Mutex::new(None);
    let num = |p: &std::path::Path, f: &str| std::fs::read_to_string(p.join(f)).ok()?.trim().parse::<u64>().ok();
    let card = CARD
        .get_or_init(|| {
            let dir = std::fs::read_dir("/sys/class/drm").ok()?;
            dir.filter_map(|e| e.ok().map(|e| e.path().join("device")))
                .filter_map(|d| Some((num(&d, "mem_info_vram_total")?.abs_diff(vram_heap), d)))
                .filter(|(_, d)| num(d, "mem_info_gtt_total").is_some())
                .min_by_key(|(diff, _)| *diff)
                .map(|(_, d)| d)
        })
        .as_ref()?;
    let mut last = LAST.lock().unwrap();
    if let Some((t, v)) = *last {
        if t.elapsed() < std::time::Duration::from_millis(100) {
            return v;
        }
    }
    let v = (|| {
        let vram = num(card, "mem_info_vram_total")?.saturating_sub(num(card, "mem_info_vram_used")?);
        let gtt = num(card, "mem_info_gtt_total")?.saturating_sub(num(card, "mem_info_gtt_used")?);
        Some((vram, gtt))
    })();
    *last = Some((std::time::Instant::now(), v));
    v
}

/// `DS_SIM_HOST_MIB=<n>` (a test of a PC with less memory, 2026-11-22): the budget of the heap
/// that imported guest memory and the system-memory fallback use is at most n MiB, as on a PC
/// whose graphics share of memory (Windows gives about half the installed memory) is that small:
/// an import or a fallback allocation that would pass it fails (`sim_host_fails`), as the
/// driver's did on this PC when that heap reached its budget. A 16 GB PC: about 7600.
pub fn sim_host_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("DS_SIM_HOST_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&m| m >= 1024).map(|m| m << 20))
}

/// Imports and fallback allocations failed by `DS_SIM_HOST_MIB` (with `DS_SIM_HOST_COUNT=1`: that
/// would have failed), and the most bytes one would have passed its budget by.
pub static SIM_HOST_FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SIM_HOST_OVER_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `DS_SIM_HOST_COUNT=1` with `DS_SIM_HOST_MIB` (2026-11-22): what would pass the simulated budget
/// is counted, not failed (`sim_host_fails`): a smaller PC's shortfall measured without failing
/// imports, which hung and reset the GPU here (GPU writes into ranges without imports never reach
/// guest memory, labels among them).
pub fn sim_host_count_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SIM_HOST_COUNT").ok().as_deref() == Some("1"))
}

/// Requests refused for passing this process's budget: the images' (`past_budget`) and the
/// mirror's blocks (`mirror_refused`).
pub static PAST_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Device-local allocations failed by `DS_SIM_VRAM_MIB`.
pub static SIM_VRAM_FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The error an allocation failed by `DS_SIM_VRAM_MIB` returns (the driver's own words for it).
pub const SIM_OOM: vk::Result = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;

/// The refusal window after a video-memory allocation failed: for `GATE_MS` requests of at least
/// the smallest size that failed in it are refused with no driver call (`Ctx::refuse_alloc`),
/// and every path that allocates video memory notes its failures (`Ctx::note_alloc_fail`).
/// Without it a card out of room met the same failing allocation from every command and draw:
/// 12.8 million refusals in one 280 s session of a test with 7 GB of room (2026-11-21 night),
/// each a driver call, where a real failing vkAllocateMemory takes milliseconds while the system
/// pages; that session ran at 4 frames a second until its device was lost.
const GATE_MS: u64 = 250;

/// A refusal window: when it began (`gate_clock_ms`; 0: never) and the smallest size refused in it.
struct Gate {
    at: std::sync::atomic::AtomicU64,
    size: std::sync::atomic::AtomicU64,
}

impl Gate {
    const fn new() -> Gate {
        Gate { at: std::sync::atomic::AtomicU64::new(0), size: std::sync::atomic::AtomicU64::new(u64::MAX) }
    }

    fn open(&self, size: u64) {
        self.open_at(gate_clock_ms(), size);
    }

    fn open_at(&self, now: u64, size: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let at = self.at.load(Relaxed);
        if at == 0 || now >= at + GATE_MS {
            self.size.store(size, Relaxed);
            self.at.store(now, Relaxed);
        } else {
            self.size.fetch_min(size, Relaxed);
        }
    }

    fn refuses(&self, size: u64) -> bool {
        self.refuses_at(gate_clock_ms(), size)
    }

    fn refuses_at(&self, now: u64, size: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let at = self.at.load(Relaxed);
        at != 0 && now < at + GATE_MS && size >= self.size.load(Relaxed)
    }
}

/// The window after a failure, the driver's or `DS_SIM_VRAM_MIB`'s: refuses every such request.
static FAILURE_GATE: Gate = Gate::new();
/// When the driver itself last failed a request (`gate_clock_ms`; 0: never).
static DRIVER_FAILED_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the driver had no video memory in the last 10 s though the limit let the request
/// through: other programs hold it, and the images give more back than the limit's marks say.
pub fn driver_failed_lately() -> bool {
    let at = DRIVER_FAILED_MS.load(std::sync::atomic::Ordering::Relaxed);
    at != 0 && gate_clock_ms() < at + 10_000
}

/// The window after an image was refused for this process's budget (`Ctx::past_budget`): refuses
/// what would pass the budget itself, never what fits.
static BUDGET_GATE: Gate = Gate::new();

/// How often the driver is asked for the budget (`Ctx::over_budget`), ms.
const BUDGET_READ_MS: u64 = 20;
/// Its last reading: when (`gate_clock_ms`), and the budget (what is used: `limit::LEDGER`).
static BUDGET_READ_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BUDGET_READ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `size` bytes beside the `held` ones pass the budget (0: none known, nothing passes it).
fn over(held: u64, budget: u64, size: u64) -> bool {
    budget > 0 && held.saturating_add(size) > budget
}

/// When a mirror block was last refused for the budget (`gate_clock_ms`; 0: never).
static MIRROR_SHORT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// How long the mirror gives its cold pages back sooner after that, as pressure holds.
const MIRROR_SHORT_HOLD_MS: u64 = 10_000;

/// The mirror was refused a block for the budget or the limit.
#[track_caller]
pub fn note_mirror_short() {
    note_budget_refusal(std::panic::Location::caller());
    MIRROR_SHORT_MS.store(gate_clock_ms(), std::sync::atomic::Ordering::Relaxed);
}

/// Whether the mirror was refused a block for the budget in the last `MIRROR_SHORT_HOLD_MS`.
pub fn mirror_short() -> bool {
    let at = MIRROR_SHORT_MS.load(std::sync::atomic::Ordering::Relaxed);
    at != 0 && gate_clock_ms() < at + MIRROR_SHORT_HOLD_MS
}

/// The mirror's blocks granted out of video memory's floor (`Ctx::mirror_refused`).
static MIRROR_IN_FLOOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// [requests the windows refused, failures noted (the driver's or `DS_SIM_VRAM_MIB`'s)].
pub static GATE_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Per place that asked for video memory: [failures, refusals for the budget].
static REFUSED_BY: parking_lot::Mutex<std::collections::BTreeMap<(&'static str, u32), [u64; 2]>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

fn note_refused_by(at: &'static std::panic::Location<'static>, kind: usize) {
    REFUSED_BY.lock().entry((at.file(), at.line())).or_default()[kind] += 1;
}

fn note_budget_refusal(at: &'static std::panic::Location<'static>) {
    PAST_BUDGET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    note_refused_by(at, 1);
}

/// The three places refused most, for the status line.
fn refused_by_line(by: &std::collections::BTreeMap<(&'static str, u32), [u64; 2]>) -> String {
    let mut v: Vec<_> = by.iter().collect();
    v.sort_by_key(|(_, n)| std::cmp::Reverse(n[0] + n[1]));
    v.iter().take(3).map(|((f, l), n)| format!("{}:{l} {} failed, {} for the budget", f.rsplit(['/', '\\']).next().unwrap_or(f), n[0], n[1])).collect::<Vec<_>>().join("; ")
}

fn gate_clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Whether a refusal window refuses a video-memory request of `size` bytes now (counted): the one
/// after a failure, or the budget's for a request that would pass the budget too.
pub fn gate_refuses(size: u64, class: limit::Class) -> bool {
    let now = gate_clock_ms();
    let refused = windows_refuse(&FAILURE_GATE, &BUDGET_GATE, now, size, false, || CTX.get().is_some_and(|c| c.over_budget(size, class)));
    if refused {
        GATE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    refused
}

/// The refusal windows' rule for a request of `size` at `now`: a failure's window refuses it; the
/// budget's only what would pass the budget itself (`over`), and never a request that `keeps` video
/// memory past the budget (an image `images::past_budget_to_system` keeps there: the window its own
/// `Ctx::past_budget` had just opened refused every one, and it went to system memory for good).
fn windows_refuse(failure: &Gate, budget: &Gate, now: u64, size: u64, keeps: bool, over: impl FnOnce() -> bool) -> bool {
    failure.refuses_at(now, size) || (!keeps && budget.refuses_at(now, size) && over())
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    /// A request past the budget opens the budget's window with its own size: an image that keeps
    /// video memory past the budget is not refused by it, others that pass the budget are; a
    /// failure's window refuses both (from 2e2d4c97d).
    #[test]
    fn an_image_that_keeps_video_memory_is_not_refused_for_the_budget() {
        let (failure, budget) = (Gate::new(), Gate::new());
        let (size, now) = (32u64 << 20, 1000);
        budget.open_at(now, size);
        assert!(windows_refuse(&failure, &budget, now, size, false, || true));
        assert!(!windows_refuse(&failure, &budget, now, size, true, || panic!("not asked for one that keeps")));
        assert!(!windows_refuse(&failure, &budget, now, size, false, || false), "it fits");
        failure.open_at(now, size);
        assert!(windows_refuse(&failure, &budget, now, size, true, || true));
        assert!(!windows_refuse(&failure, &budget, now + GATE_MS, size, true, || true), "over");
    }

    /// A request that fits is not refused for one that did not: a 64 MiB block past the budget
    /// (18,266 of them in one race on a 16 GB card, 2026-12-23) left 4K images of 32 MiB without
    /// video memory that was free.
    #[test]
    fn what_fits_the_budget_is_not_over_it() {
        let m = |v: u64| v << 20;
        assert!(over(m(14_030), m(14_082), m(64)));
        assert!(!over(m(14_030), m(14_082), m(32)));
        assert!(!over(m(14_030), 0, m(64)), "no budget known");
    }

    #[test]
    fn a_window_refuses_its_least_size_and_up_until_it_ends() {
        let g = Gate::new();
        assert!(!g.refuses_at(1, u64::MAX), "never opened");
        g.open_at(1000, 64);
        assert!(g.refuses_at(1000, 64) && g.refuses_at(1000 + GATE_MS - 1, 65));
        assert!(!g.refuses_at(1000, 63));
        g.open_at(1100, 32);
        assert!(g.refuses_at(1100, 32), "a smaller failure inside it");
        assert!(!g.refuses_at(1000 + GATE_MS, 64), "over: it is not drawn out");
        g.open_at(1000 + GATE_MS, 128);
        assert!(!g.refuses_at(1000 + GATE_MS, 64), "a new one takes its own size");
    }

    #[test]
    fn the_places_refused_most_are_named() {
        let by = std::collections::BTreeMap::from([(("a/b/slab.rs", 1), [1, 0]), (("a\\resident.rs", 2), [0, 9]), (("x.rs", 3), [3, 1]), (("y.rs", 4), [0, 0])]);
        assert_eq!(refused_by_line(&by), "resident.rs:2 0 failed, 9 for the budget; x.rs:3 3 failed, 1 for the budget; slab.rs:1 1 failed, 0 for the budget");
    }
}

/// The status line of failed and refused video-memory requests ("" with none).
pub fn gate_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let (refused, failed) = (GATE_STATS[0].load(Relaxed), GATE_STATS[1].load(Relaxed));
    let host = SIM_HOST_FAILS.load(Relaxed);
    let past = PAST_BUDGET.load(Relaxed);
    if failed == 0 && host == 0 && past == 0 {
        return String::new();
    }
    let host = match host {
        0 => String::new(),
        n if sim_host_count_only() => format!("; imports and fallback allocations that would have failed under DS_SIM_HOST_MIB {n} (counted only; by at most {} MiB)", SIM_HOST_OVER_MAX.load(Relaxed) >> 20),
        n => format!("; imports and fallback allocations failed by DS_SIM_HOST_MIB {n} (by at most {} MiB)", SIM_HOST_OVER_MAX.load(Relaxed) >> 20),
    };
    format!("    video-memory allocations failed {failed} times ({} of them by DS_SIM_VRAM_MIB), refused for this process's budget {past} times (no driver call); {refused} more requests refused in the {GATE_MS} ms after either; most: {}{host}\n", SIM_VRAM_FAILS.load(Relaxed), refused_by_line(&REFUSED_BY.lock()))
}

pub fn vram_cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("DS_VRAM_CAP_MIB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| m >= 1024).map_or(u64::MAX, |m| m << 20))
}

/// A share of the device-local budget seen at the first call (`1/div` of
/// it, at most `max`; `max` without VK_EXT_memory_budget): fixed pools
/// (the shared copy cache, video-memory homes) sized for the GPU at hand.
pub fn budget_share(div: u64, max: u64) -> u64 {
    static BUDGET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let b = *BUDGET.get_or_init(|| ctx().device_budget().map(|(_, b)| b));
    b.map_or(max, |b| (b / div).min(max))
}

/// `Ctx::heap_report` of the initialized context ("" before).
pub fn ctx_heaps() -> String {
    CTX.get().map(|c| c.heap_report()).unwrap_or_default()
}

/// Each memory type: its heap and property flags.
pub fn ctx_types() -> String {
    let Some(c) = CTX.get() else { return String::new() };
    let p = &c.mem_props;
    (0..p.memory_type_count as usize).map(|i| format!("{i}: heap {} {:?}", p.memory_types[i].heap_index, p.memory_types[i].property_flags)).collect::<Vec<_>>().join("; ")
}

/// The system-memory fallback (2026-11-22): when video memory is full, an image or a block of the
/// mirror's pages goes to a memory type outside the device-local heaps, system memory the GPU
/// reaches across the bus (slower to draw from, the picture right), instead of being left out or
/// bound as zeros. The 8-level tour in a 7 GB room had bound 55.5 million mirror placements as
/// zeros and failed 1.04 million image creations (the shadow atlas's depth targets among them),
/// its pictures wrong for good from the first failure. NVIDIA's sparse buffers take video memory
/// only (the mirror's type bits 0x2), so the mirror cannot use it: textures go to system memory
/// first while video memory is under pressure or over its mark (`images::create_texture`),
/// leaving video memory to the mirror, and come back once it has room (`images::maybe_evict`).
/// [images' and buffers' bytes there now, how many were placed there in all, refusals for want of room or a failed
/// allocation, textures moved back to video memory].
pub static SYSTEM_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// The most images held there at once, bytes (the preparation's health line).
pub static SYSTEM_PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The fallback's allocations live now (one per image, `slab::system`). At most a quarter of the
/// driver's limit on allocations (`system_count_limit`): AMD's Windows driver allows 4,096 in all,
/// a boot's images, slabs and buffers among them (the pre-release review of 2026-11-22).
pub static SYSTEM_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn system_count_limit() -> u64 {
    CTX.get().map_or(1024, |c| (c.limits.max_memory_allocation_count as u64 / 4).max(64))
}

/// Whether the fallback could take a texture of `size` bytes now: on, a type for images (or not
/// known yet), its room and its count not spent, not refusing that size. Textures in video memory
/// are evicted sooner under pressure only then (`images::Images::evict`): otherwise they would
/// come back in video memory, an upload for nothing (the pre-release review of 2026-11-22).
pub fn system_can_take(size: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    system_fallback()
        && !images_lack_system_type()
        && SYSTEM_STATS[0].load(Relaxed) + size + (256 << 20) <= SYSTEM_CAP
        && SYSTEM_COUNT.load(Relaxed) < system_count_limit()
        && gtt_short().is_none()
        && !system_refusing(size)
}
/// The fallback's room: at most this much in all, and its heap's budget left with the larger of
/// `SYSTEM_SPARE` and an eighth of it free (`Ctx::system_alloc`): the title's imported memory is
/// in that heap too and grows at arrivals. 4 GiB and three quarters of the budget until the
/// 4-6 GB cards of 2026-11-22: in a 4 GB room textures and render targets need more there, and
/// the imports alone held 9.3 of this PC's 15.5 GB budget, which left the old rule ~2 GB.
const SYSTEM_CAP: u64 = 8 << 30;
const SYSTEM_SPARE: u64 = 2 << 30;

/// What a heap of `budget` bytes keeps free of the fallback's memory: `SYSTEM_SPARE` or an eighth,
/// the larger; for a page of the mirror `reserve` less (`tune mirror_reserve`), but never under
/// 1.5 GiB. (Not further: with 790 MiB left a submission failed and the card was lost, 2026-12-13;
/// with 1.4 GiB left what the kernel moved out of video memory filled the rest, 2026-12-18.)
fn system_spare(budget: u64, reserve: Option<u64>) -> u64 {
    const LEAST: u64 = 1536 << 20;
    let spare = SYSTEM_SPARE.max(budget / 8);
    reserve.map_or(spare, |r| spare.saturating_sub(r).max(LEAST))
}

/// Whether the mirror may take of the reserve now: only while video memory (`dev`: used, budget)
/// keeps its own floor under what the driver grants (`heap_floor`). Past it the kernel may move
/// video memory out into the same heap, 1.3 GiB within 15 s on a 12 GB card, 2026-12-18.
fn reserve_open(dev: Option<(u64, u64)>, granted: u64) -> bool {
    dev.is_some_and(|(used, _)| used.saturating_add(heap_floor(granted)) <= granted)
}

/// Requests that would have fitted into the reserve while `reserve_open` said no (status).
pub static MIRROR_RESERVE_SHUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Blocks the mirror got from that reserve, where an image would have been refused (status).
pub static MIRROR_FROM_RESERVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
mod system_spare_tests {
    #[test]
    fn a_page_of_the_mirror_takes_a_bounded_part_of_the_spare() {
        use super::system_spare;
        let mib = 1u64 << 20;
        // (As before without it, whatever the heap.)
        assert_eq!([8192, 13600, 24576].map(|b| system_spare(b * mib, None)), [2048 * mib, 2048 * mib, 3072 * mib]);
        assert_eq!(system_spare(13600 * mib, Some(0)), 2048 * mib);
        // (GTA VI's refusal: 11,974 of 13,600 MiB used, 8 asked.)
        let fits = |used: u64, reserve| (used + 8) * mib + system_spare(13600 * mib, reserve) <= 13600 * mib;
        assert!(!fits(11974, None) && fits(11974, Some(512 * mib)));
        // (Never under 1.5 GiB, however much is asked for.)
        assert!(fits(12056, Some(512 * mib)) && !fits(12057, Some(512 * mib)) && !fits(12057, Some(4096 * mib)));
        assert_eq!(system_spare(24576 * mib, Some(512 * mib)), 2560 * mib);
    }

    #[test]
    fn the_reserve_is_shut_while_video_memory_is_past_its_floor() {
        use super::reserve_open;
        let mib = 1u64 << 20;
        // (GTA VI on a 16 GB card: granted 15,682 MiB, a sixteenth of it kept, 980.)
        let open = |used: u64| reserve_open(Some((used * mib, 14656 * mib)), 15682 * mib);
        assert!(open(14609) && open(14701) && !open(14702) && !open(15682));
        assert!(!reserve_open(None, 15682 * mib), "not known: shut");
    }

    #[test]
    fn a_block_made_ahead_that_is_refused_does_not_stop_one_a_page_waits_for() {
        use super::{system_refused, system_refusing_of};
        let huge = 1u64 << 60; // (No other test asks for such a size.)
        system_refused(huge, 1);
        assert!(system_refusing_of(huge, 1) && !system_refusing_of(huge, 2));
    }
}

/// The PC's memory free when first asked, before the title has taken its own (0: not known).
fn free_at_start() -> u64 {
    static FREE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FREE.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
            let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
            m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { m.ullAvailPhys } else { 0 }
        }
        #[cfg(not(windows))]
        {
            let kb = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok()));
            kb.unwrap_or(0) << 10
        }
    })
}

/// When the limit on the PC's memory last refused an image (`gate_clock_ms`; 0: never).
static SYSTEM_FULL_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Textures to drop from the PC's memory, bytes: 256 MiB a look while its limit refused an image
/// in the last 2 s (`images::age_out`, the longest unused first).
pub fn system_full() -> Option<u64> {
    let at = SYSTEM_FULL_MS.load(std::sync::atomic::Ordering::Relaxed);
    (at != 0 && gate_clock_ms() < at + 2000).then_some(256 << 20)
}
/// When the fallback last refused for want of room or a failed allocation (`gate_clock_ms`; 0:
/// never) and the smallest size refused since: for `GATE_MS` after it requests of at least that
/// size are refused with no driver call (`system_refusing`), smaller ones still tried. [Images and
/// buffers, the mirror's blocks, those of them a page waits for while it may take of the reserve
/// (`system_alloc_needed`)]: a texture refused for its own, earlier line says nothing about them.
static SYSTEM_REFUSED_AT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
static SYSTEM_REFUSED_SIZE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(u64::MAX) }; 3];
/// Whether images have a memory type for the fallback (`note_image_bits`): 0 not known yet, 1 yes,
/// 2 none seen (a card whose heaps are all device-local: the refusal window's pre-check for images
/// stays as before the fallback, `images::create_inner`).
static IMAGE_SYSTEM_TYPE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `DS_SYSTEM_FALLBACK=0`: no system-memory fallback (as before 2026-11-22). On a card with room
/// the driver keeps the fallback's type-0 allocations in its free video memory (the 7 GB tours
/// of 2026-11-22 on the 24 GB card: heap 0's usage held them), so this card cannot show what
/// reading them across the bus costs; NVIDIA's optimal images take types 0 and 1 only (type bits
/// 0x3), none the driver must keep in system memory.
pub fn system_fallback() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SYSTEM_FALLBACK").ok().as_deref() != Some("0"))
}

/// Whether the fallback refuses an image or buffer of `size` bytes now: it is off, or it refused
/// one of that size or less in the last `GATE_MS` (`SYSTEM_REFUSED_SIZE`).
pub fn system_refusing(size: u64) -> bool {
    system_refusing_of(size, 0)
}

/// Why the PC's memory was last refused to a page of the mirror, which a shader then reads as
/// zeros (`resident::back_in`): named in that report.
static SYSTEM_NO: parking_lot::Mutex<String> = parking_lot::Mutex::new(String::new());

fn note_system_no(mirror: bool, which: &str, used: u64, of: u64, size: u64) {
    if mirror {
        *SYSTEM_NO.lock() = system_no_text(which, used, of, size, gate_clock_ms());
    }
}

fn system_no_text(which: &str, used: u64, of: u64, size: u64, at: u64) -> String {
    format!("the PC's memory said no for {which}: {} of {} MiB, {} asked, at {at} ms", used >> 20, of >> 20, size >> 20)
}

/// The last such refusal, and how long ago it was asked (within `GATE_MS` nobody asks again).
pub fn system_no() -> String {
    format!("{}; now {} ms", SYSTEM_NO.lock(), gate_clock_ms())
}

/// The same, of those asked for at `gate` (`SYSTEM_REFUSED_AT`).
fn system_refusing_of(size: u64, gate: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let at = SYSTEM_REFUSED_AT[gate].load(Relaxed);
    !system_fallback() || (at != 0 && size >= SYSTEM_REFUSED_SIZE[gate].load(Relaxed) && gate_clock_ms() < at + GATE_MS)
}

fn system_refused(size: u64, gate: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let (refused_at, refused_size) = (&SYSTEM_REFUSED_AT[gate], &SYSTEM_REFUSED_SIZE[gate]);
    SYSTEM_STATS[2].fetch_add(1, Relaxed);
    let (now, at) = (gate_clock_ms(), refused_at.load(Relaxed));
    if at == 0 || now >= at + GATE_MS {
        refused_size.store(size, Relaxed);
        refused_at.store(now, Relaxed);
    } else {
        refused_size.fetch_min(size, Relaxed);
    }
}

/// Whether images are known to have no memory type for the fallback (`IMAGE_SYSTEM_TYPE`).
pub fn images_lack_system_type() -> bool {
    IMAGE_SYSTEM_TYPE.load(std::sync::atomic::Ordering::Relaxed) == 2
}

/// The fallback's status line ("" when it was never needed).
pub fn system_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let s: Vec<u64> = SYSTEM_STATS.iter().map(|c| c.load(Relaxed)).collect();
    if s[1] == 0 && s[2] == 0 {
        return String::new();
    }
    format!(
        "    system memory for want of video memory: images and buffers {} MiB now ({} placed there in all, at most {} MiB at once, {} textures moved back; up to {} MiB for textures, {} for the rest); refused {} times for want of room or a failed allocation (each refusing that size and more for {GATE_MS} ms){}\n",
        s[0] >> 20,
        s[1],
        SYSTEM_PEAK.load(Relaxed) >> 20,
        s[3],
        limit::system_cap(free_at_start(), SYSTEM_CAP, limit::Class::Texture) >> 20,
        SYSTEM_CAP >> 20,
        s[2],
        system_buffers_part()
    )
}

/// Checkpoint marker kinds (high byte of the marker value).
pub mod mark {
    pub const DISPATCH: u64 = 1;
    pub const DRAW: u64 = 2;
    pub const SHADOW_IN: u64 = 3;
    pub const SHADOW_OUT: u64 = 4;
    pub const UPLOAD: u64 = 5;
    pub const BATCH: u64 = 6;
    /// A GPU-resolved draw run's multi-draw, by its number (`exec::draw`'s run log).
    pub const RUN: u64 = 7;
    /// Where a command buffer begins (value 0) and ends (1).
    pub const EDGE: u64 = 8;
}

/// The device offers partitioned subgroup operations
/// (VK_NV_shader_subgroup_partitioned, enabled when offered): write marks are
/// then ORed per map word (`rdna::translate::Spec::marks_part`; the 19
/// hottest compute programs' code -12.8%, GPU busy -6.2% at the vista and
/// -2.8% at Doran, frames +1.1-1.2%: FINDINGS.md 2026-11-06).
pub fn subgroup_partitioned() -> bool {
    try_ctx().is_some_and(|c| c.partitioned)
}

/// Compute pipelines can be given subgroups of 64 lanes with maximal reconvergence
/// (`Ctx::wave64_compute`).
pub fn wave64_compute() -> bool {
    try_ctx().is_some_and(|c| c.wave64_compute)
}

/// Whether compute subgroups are exactly 32 lanes (`Ctx::compute_subgroups32`).
pub fn compute_subgroups32() -> bool {
    try_ctx().is_some_and(|c| c.compute_subgroups32)
}

/// RADV's experimental extension that gives shaders the hardware's ray-node test
/// (`drivers/radv-bvh`): enabled wherever the driver has it, and used unless `DS_RT_HW=0`.
const BVH_INTERSECT_RAY: &CStr = c"VK_MESAX_shader_bvh_intersect_ray";
static BVH_HW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the device offers it (`Translation::bvh_intersect_ray`).
pub fn bvh_intersect_ray() -> bool {
    BVH_HW.load(std::sync::atomic::Ordering::Relaxed)
}

/// Command labels are recorded (DS_GPU_LABELS=1, `Exec::label`).
pub fn labels_on() -> bool {
    try_ctx().is_some_and(|c| c.labels.is_some())
}

/// Begins a named label range in `cmd` (DS_GPU_LABELS=1).
pub fn label_begin(cmd: vk::CommandBuffer, name: &str) {
    if let Some(l) = try_ctx().and_then(|c| c.labels.as_ref()) {
        if defer::label_begin(cmd, name) {
            return;
        }
        defer::direct(cmd);
        let s = std::ffi::CString::new(name).unwrap_or_default();
        unsafe { l.cmd_begin_debug_utils_label(cmd, &vk::DebugUtilsLabelEXT::default().label_name(&s)) };
    }
}

/// Ends the innermost label range begun in `cmd`.
pub fn label_end(cmd: vk::CommandBuffer) {
    if let Some(l) = try_ctx().and_then(|c| c.labels.as_ref()) {
        if defer::label_end(cmd) {
            return;
        }
        defer::direct(cmd);
        unsafe { l.cmd_end_debug_utils_label(cmd) };
    }
}

/// Records a diagnostic checkpoint (DS_GPU_CHECKPOINTS=1): `kind` and a
/// 56-bit value (shader or guest address, sequence number).
/// Diagnostic checkpoints are recorded (`markers`).
pub fn checkpoints_on() -> bool {
    try_ctx().is_some_and(|c| c.checkpoints.is_some())
}

pub fn checkpoint(cmd: vk::CommandBuffer, kind: u64, value: u64) {
    if let Some(c) = try_ctx() {
        if let Some(cp) = &c.checkpoints {
            let marker = (kind << 56) | (value & ((1 << 56) - 1));
            if defer::checkpoint(cmd, marker) {
                return;
            }
            defer::direct(cmd);
            unsafe { cp.record(cmd, marker) };
        }
    }
}

/// GPU address ranges of guest imports and video-memory homes, for device
/// fault reports: live ones, dropped ones (no new work uses them) and the
/// last freed ones.
struct GpuRange {
    buf: u64,
    va: u64,
    size: u64,
    what: String,
    dropped_ms: Option<f64>,
    freed_ms: Option<f64>,
}

static GPU_RANGES: Mutex<Vec<GpuRange>> = Mutex::new(Vec::new());

/// Remembers buffer `buf`'s GPU address range (`va` 0: none) as `what`.
pub fn note_gpu_range(buf: vk::Buffer, va: u64, size: u64, what: impl FnOnce() -> String) {
    use ash::vk::Handle;
    if va == 0 {
        return;
    }
    GPU_RANGES.lock().push(GpuRange { buf: buf.as_raw(), va, size, what: what(), dropped_ms: None, freed_ms: None });
}

/// Buffer `buf` is no longer used for new work (freed once its batches end).
pub fn note_gpu_dropped(buf: vk::Buffer) {
    use ash::vk::Handle;
    let t = crate::log::elapsed_ms();
    if let Some(r) = GPU_RANGES.lock().iter_mut().rev().find(|r| r.buf == buf.as_raw() && r.freed_ms.is_none()) {
        r.dropped_ms.get_or_insert(t);
    }
}

/// Buffer `buf` was destroyed (its range is kept among the last freed).
pub fn note_gpu_freed(buf: vk::Buffer) {
    use ash::vk::Handle;
    let t = crate::log::elapsed_ms();
    let mut g = GPU_RANGES.lock();
    if let Some(r) = g.iter_mut().rev().find(|r| r.buf == buf.as_raw() && r.freed_ms.is_none()) {
        r.freed_ms = Some(t);
    }
    let freed = g.iter().filter(|r| r.freed_ms.is_some()).count();
    if freed > 4096 {
        let mut drop_n = freed - 4096;
        g.retain(|r| {
            if drop_n > 0 && r.freed_ms.is_some() {
                drop_n -= 1;
                false
            } else {
                true
            }
        });
    }
}

/// Where a GPU address lies among the noted ranges.
fn describe_address(a: u64) -> String {
    let g = GPU_RANGES.lock();
    let now = crate::log::elapsed_ms();
    // (The owners of the address, newest first: the driver gives freed addresses out again, and
    // the last owner is the one a stale address most likely came from. Two faults of 2026-12-26
    // listed twelve owners each, oldest first, the newest freed 4 s before the report.)
    let mut owners: Vec<(u8, f64, String)> = g
        .iter()
        .filter(|r| r.va <= a && a < r.va + r.size)
        .map(|r| {
            let (rank, age, state) = match (r.dropped_ms, r.freed_ms) {
                (_, Some(f)) => (2, now - f, format!("FREED {:.0} ms before the report", now - f)),
                (Some(d), None) => (1, now - d, format!("dropped {:.0} ms before the report, not freed", now - d)),
                (None, None) => (0, 0.0, "live".into()),
            };
            (rank, age, format!("{} +{:#x} ({state})", r.what, a - r.va))
        })
        .collect();
    owners.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)));
    let many = owners.len() > 1;
    let mut hits: Vec<String> = owners.into_iter().enumerate().map(|(i, (_, _, s))| if i == 0 && many { format!("the newest: {s}") } else { s }).collect();
    // Front end 2's mirror (a sparse buffer over the guest span; GPU-resolved reads go there at
    // guest offsets): the guest address it stands for. Behind it the zero page, the table, the
    // slots and the guard band, each named (`block::place_of`), also an address past them all
    // (within 64 GiB: a table offset that ran past the table).
    let m = crate::gpu::resident::mirror_address();
    if m != 0 && m <= a && a < m + rdna::translate::block_zero() {
        hits.push(format!("in front end 2's mirror at guest {:#x}", crate::gpu::resident::guest_at(a - m)));
    } else if m != 0 && m <= a && a - m < crate::gpu::block::bytes() + crate::gpu::block::GUARD + (64 << 30) {
        hits.push(crate::gpu::resident::block_place(a - m).map_or_else(|| "behind the mirror".into(), |p| format!("behind the mirror (block +{:#x}): {p}", a - m)));
    }
    if hits.is_empty() {
        // The nearest noted ranges below and above.
        let below = g.iter().filter(|r| r.va + r.size <= a).max_by_key(|r| r.va + r.size).map(|r| format!("{:#x} past the end of {}", a - (r.va + r.size), r.what));
        let above = g.iter().filter(|r| r.va > a).min_by_key(|r| r.va).map(|r| format!("{:#x} before {}", r.va - a, r.what));
        hits.push(format!("in no noted range ({} ranges noted; {})", g.len(), [below, above].into_iter().flatten().collect::<Vec<_>>().join("; ")));
    }
    hits.join(" | ")
}

/// The device's account of a loss (VK_EXT_device_fault): description,
/// faulting addresses with the noted ranges they fall in, vendor codes; the
/// vendor binary goes to `gpu-fault.bin` in the run directory. Computed once.
pub fn fault_report() -> String {
    static REPORT: OnceLock<String> = OnceLock::new();
    REPORT
        .get_or_init(|| {
            let Some(c) = try_ctx() else { return String::new() };
            let Some(f) = &c.fault else { return "(no VK_EXT_device_fault)".into() };
            unsafe {
                let mut counts = vk::DeviceFaultCountsEXT::default();
                let r = (f.fp().get_device_fault_info_ext)(c.device.handle(), &mut counts, std::ptr::null_mut());
                if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                    return format!("vkGetDeviceFaultInfoEXT: {r}");
                }
                let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
                let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
                let mut bin = vec![0u8; counts.vendor_binary_size as usize];
                let mut info = vk::DeviceFaultInfoEXT::default();
                info.p_address_infos = if addrs.is_empty() { std::ptr::null_mut() } else { addrs.as_mut_ptr() };
                info.p_vendor_infos = if vendors.is_empty() { std::ptr::null_mut() } else { vendors.as_mut_ptr() };
                info.p_vendor_binary_data = if bin.is_empty() { std::ptr::null_mut() } else { bin.as_mut_ptr().cast() };
                let r = (f.fp().get_device_fault_info_ext)(c.device.handle(), &mut counts, &mut info);
                if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                    return format!("vkGetDeviceFaultInfoEXT: {r}");
                }
                let desc = CStr::from_ptr(info.description.as_ptr()).to_string_lossy().into_owned();
                let mut out = vec![format!("device fault: '{desc}'")];
                for a in addrs.iter().take(counts.address_info_count as usize) {
                    out.push(format!("{:?} at {:#x} (precision {:#x}): {}", a.address_type, a.reported_address, a.address_precision, describe_address(a.reported_address)));
                }
                for v in vendors.iter().take(counts.vendor_info_count as usize) {
                    let d = CStr::from_ptr(v.description.as_ptr()).to_string_lossy().into_owned();
                    out.push(format!("vendor '{d}' code {:#x} data {:#x}", v.vendor_fault_code, v.vendor_fault_data));
                }
                // (The vendor's binary in development checkouts only: a player's log folder is
                // what they attach to a public report.)
                if !bin.is_empty()
                    && let Some(dir) = crate::run_dir()
                    && crate::paths().layout == dsconfig::paths::Layout::Dev
                {
                    let p = dir.join("gpu-fault.bin");
                    if std::fs::write(&p, &bin).is_ok() {
                        out.push(format!("vendor binary ({} bytes): {}", bin.len(), p.display()));
                    }
                }
                out.join("; ")
            }
        })
        .clone()
}

/// The queue's last checkpoints per pipeline stage, after a device loss
/// (and the device's fault report).
pub fn checkpoint_report() -> String {
    let fault = fault_report();
    let Some(c) = try_ctx() else { return String::new() };
    let Some(cp) = &c.checkpoints else { return format!("(DS_GPU_CHECKPOINTS=1 names the failing command); {fault}") };
    let q = c.queue.lock();
    cp.read(*q)
        .into_iter()
        .map(|(at, m)| {
            let kind = match m >> 56 {
                mark::DISPATCH => "dispatch cs",
                mark::DRAW => "draw ps",
                mark::SHADOW_IN => "shadow copy in",
                mark::SHADOW_OUT => "shadow copy out",
                mark::UPLOAD => "image upload",
                mark::BATCH => "batch",
                mark::RUN => "GPU-resolved run #",
                mark::EDGE => "command buffer's start",
                _ => "?",
            };
            format!("{at}: {kind} {:#x}", m & ((1 << 56) - 1))
        })
        .chain(std::iter::once(fault))
        .collect::<Vec<_>>()
        .join("; ")
}

impl Ctx {
    /// What bounds a large buffer here, in words: the driver's version, the largest buffer it
    /// names, and the video memory the CPU can reach (256 MiB: no Resizable BAR).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn buffer_limits(&self) -> String {
        let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
        let v = unsafe {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m4);
            self.instance.get_physical_device_properties2(self.pdev, &mut p2);
            p2.properties.driver_version
        };
        let both = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let p = &self.mem_props;
        let seen = p.memory_types_as_slice().iter().filter(|t| t.property_flags.contains(both)).map(|t| p.memory_heaps[t.heap_index as usize].size).max().unwrap_or(0);
        format!("driver {}.{}.{} ({v:#x}), largest buffer {} MiB, video memory the CPU can reach {} MiB", v >> 22, (v >> 12) & 0x3ff, v & 0xfff, m4.max_buffer_size >> 20, seen >> 20)
    }

    pub fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(want))
    }

    /// A memory type for `bits` in a heap that is not device-local (`SYSTEM_STATS`): one the CPU
    /// cannot map first (NVIDIA's type 0), else any. None when the fallback is off or every heap
    /// is device-local (integrated GPUs, whose memory is system memory already).
    pub fn system_type(&self, bits: u32) -> Option<u32> {
        if !system_fallback() {
            return None;
        }
        let p = &self.mem_props;
        let ok = |i: u32| bits & (1 << i) != 0 && !p.memory_heaps[p.memory_types[i as usize].heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        (0..p.memory_type_count)
            .find(|&i| ok(i) && !p.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
            .or_else(|| (0..p.memory_type_count).find(|&i| ok(i)))
    }

    /// `DS_SIM_HOST_MIB`: whether `size` more bytes in memory type `ty` would pass the simulated
    /// budget of its heap (a heap that is not device-local only), counted in `SIM_HOST_FAILS`.
    pub fn sim_host_fails(&self, ty: u32, size: u64) -> bool {
        let Some(limit) = sim_host_limit() else { return false };
        if !self.memory_budget || ty >= self.mem_props.memory_type_count {
            return false;
        }
        let heap = self.mem_props.memory_types[ty as usize].heap_index as usize;
        if self.mem_props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            return false;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        drop(p2);
        let need = budget.heap_usage[heap].saturating_add(size);
        let fails = need > limit;
        if fails {
            let n = SIM_HOST_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            SIM_HOST_OVER_MAX.fetch_max(need - limit, std::sync::atomic::Ordering::Relaxed);
            if n < 8 || n % 1000 == 0 {
                crate::info!(
                    "gpu: DS_SIM_HOST_MIB: {} MiB more would pass the simulated budget ({} MiB used of {}){} ({} so far)",
                    size >> 20,
                    budget.heap_usage[heap] >> 20,
                    limit >> 20,
                    if sim_host_count_only() { ", counted only" } else { "" },
                    n + 1
                );
            }
        }
        fails && !sim_host_count_only()
    }

    /// An image's memory type bits seen (`images::create_inner`): whether images have a type for
    /// the fallback (`IMAGE_SYSTEM_TYPE`; one that has wins over one that has not).
    pub fn note_image_bits(&self, bits: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        if IMAGE_SYSTEM_TYPE.load(Relaxed) == 1 || !system_fallback() {
            return;
        }
        IMAGE_SYSTEM_TYPE.store(if self.system_type(bits).is_some() { 1 } else { 2 }, Relaxed);
        super::sysstock::prepare(bits);
    }

    /// Memory of `size` bytes from the system-memory fallback for requirements' type bits `bits`
    /// (device addresses with `addressed`): None when it has no type for them, or no room
    /// (`SYSTEM_CAP`, its heap's spare room `SYSTEM_SPARE`) or the allocation failed, these two
    /// counted and refusing that size and more for `GATE_MS` (`system_refusing`, no driver call
    /// then). A request with no type refuses nothing else (in the fallback's first form the
    /// mirror, which has none on NVIDIA, kept images from it so for 250 ms at each failure). The
    /// caller counts what it placed (`SYSTEM_STATS`).
    pub fn system_alloc(&self, bits: u32, size: u64, addressed: bool) -> Option<(vk::DeviceMemory, u32)> {
        let class = if super::images::making_texture() { limit::Class::Texture } else { limit::Class::Frame };
        self.system_alloc_for(class, bits, size, addressed)
    }

    /// `system_alloc` for `class`: the mirror's blocks go on where images stop (`limit::system_takes`).
    pub fn system_alloc_for(&self, class: limit::Class, bits: u32, size: u64, addressed: bool) -> Option<(vk::DeviceMemory, u32)> {
        self.system_alloc_from(class, None, bits, size, addressed)
    }

    /// A block of the mirror that a page waits for now: it may take of the reserve too
    /// (`tune mirror_reserve`). One made ahead of need (`sysstock`) may not.
    pub fn system_alloc_needed(&self, bits: u32, size: u64) -> Option<(vk::DeviceMemory, u32)> {
        let reserve = Some(super::tune::mirror_reserve()).filter(|&r| r != 0);
        self.system_alloc_from(limit::Class::Mirror, reserve, bits, size, true)
    }

    fn system_alloc_from(&self, class: limit::Class, reserve: Option<u64>, bits: u32, size: u64, addressed: bool) -> Option<(vk::DeviceMemory, u32)> {
        use std::sync::atomic::Ordering::Relaxed;
        let mirror = class == limit::Class::Mirror;
        let gate = if reserve.is_some() { 2 } else { mirror as usize };
        let ty = self.system_type(bits)?;
        if system_refusing_of(size, gate) {
            return None;
        }
        if SYSTEM_COUNT.load(Relaxed) >= system_count_limit() {
            SYSTEM_STATS[2].fetch_add(1, Relaxed);
            note_system_no(mirror, "the number of allocations", 0, 0, size);
            return None;
        }
        let held = SYSTEM_STATS[0].load(Relaxed);
        let mut room = held + size <= SYSTEM_CAP;
        let mut from_reserve = false;
        if limit::now() != 0 && !limit::system_takes(class, held, size, free_at_start(), SYSTEM_CAP, super::exec::commit_left().map(|c| c.0)) {
            room = false;
            SYSTEM_FULL_MS.store(gate_clock_ms(), Relaxed);
            note_system_no(mirror, "the fallback's own cap", held, SYSTEM_CAP, size);
        }
        // (`heap_budgets`: on Linux with what other processes hold of the GTT, which the driver's
        // budget leaves out. The spare is asked of the heap itself; of `combined`'s rest only that
        // the allocation fits, which has a margin of its own: both taken off, an 8 GB card with
        // 8 GB of GTT got no fallback past 4 GB of GTT in use, and Demon's Souls no HUD for 70 s.)
        if let Some((dev, host, sizes, granted)) = if room { self.heap_budgets() } else { None } {
            if let Some((used, budget)) = host {
                let fits = |reserve| used + size + system_spare(budget, reserve) <= budget;
                from_reserve = !fits(None) && reserve.is_some() && fits(reserve);
                if from_reserve && !reserve_open(dev, granted) {
                    from_reserve = false;
                    MIRROR_RESERVE_SHUT.fetch_add(1, Relaxed);
                }
                room = fits(None) || from_reserve;
                if !room {
                    note_system_no(mirror, "the host heap's spare", used, budget, size);
                }
            }
            if let Some((used, rest)) = self.combined(dev, host, sizes, granted).1 {
                if room && used + size > rest {
                    room = false;
                    note_system_no(mirror, "both heaps' margin", used, rest, size);
                }
            }
        }
        if !room {
            system_refused(size, gate);
            return None;
        }
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
        let ai = if addressed && self.device_addresses { ai.push_next(&mut fl) } else { ai };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let ai = if super::sysstock::marks() { ai.push_next(&mut export) } else { ai };
        let t0 = std::time::Instant::now();
        let r = unsafe { timed_alloc(&self.device, &ai, limit::Class::Frame) };
        note_alloc("system memory for want of video memory", size, t0);
        match r {
            Ok(m) => {
                track_mem(m, Some("system memory for want of video memory"), std::panic::Location::caller(), size, self.is_local(ty));
                if from_reserve && MIRROR_FROM_RESERVE.fetch_add(1, Relaxed) == 0 {
                    crate::info!("resident: the mirror's first block from the reserve of the PC's memory (tune mirror_reserve)");
                }
                Some((m, ty))
            }
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("gpu: system memory for want of video memory failed ({size} bytes, memory type {ty}): {e}"));
                system_refused(size, gate);
                note_system_no(mirror, "the driver", 0, 0, size);
                None
            }
        }
    }

    /// Whether memory type `ty` is in a device-local heap (the census, `track_mem`).
    pub fn is_local(&self, ty: u32) -> bool {
        self.mem_props.memory_types.get(ty as usize).is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
    }

    #[track_caller]
    pub fn alloc(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory, String> {
        self.alloc_as(req, want, limit::Class::Frame)
    }

    /// `alloc` for a request of `class` (`limit`).
    #[track_caller]
    pub fn alloc_as(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags, class: limit::Class) -> Result<vk::DeviceMemory, String> {
        self.alloc_as_keeping(req, want, class, false)
    }

    /// `alloc_as`; `keeps`: an image that keeps video memory past this process's budget, refused
    /// only within a failure's window (`Ctx::refuse_alloc_keeping`).
    #[track_caller]
    pub fn alloc_as_keeping(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags, class: limit::Class, keeps: bool) -> Result<vk::DeviceMemory, String> {
        let ty = self.memory_type(req.memory_type_bits, want).ok_or("no suitable memory type")?;
        if self.refuse_alloc_keeping(ty, req.size, class, keeps) {
            return Err(format!("vkAllocateMemory({}): {SIM_OOM} (refused: video memory ran out in the last {GATE_MS} ms, or DS_SIM_VRAM_MIB)", req.size));
        }
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        let t0 = std::time::Instant::now();
        let at = std::panic::Location::caller();
        let r = unsafe { timed_alloc(&self.device, &ai, class) }.map_err(|e| {
            self.note_no_memory_at(at, ty, req.size, e);
            format!("vkAllocateMemory({}): {e}", req.size)
        });
        note_alloc("memory", req.size, t0);
        if let Ok(m) = r {
            track_mem(m, None, std::panic::Location::caller(), req.size, self.is_local(ty));
        }
        r
    }

    /// `alloc` for buffer memory: with bufferDeviceAddress the buffers bound
    /// to it may be addressed by shaders (`buffer_address`).
    #[track_caller]
    pub fn alloc_buffer_mem(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory, String> {
        if !self.device_addresses {
            return self.alloc(req, want);
        }
        let ty = self.memory_type(req.memory_type_bits, want).ok_or("no suitable memory type")?;
        let at = std::panic::Location::caller();
        if AS_FULL.with(|n| n.get()) > 0 || self.refuse_alloc(ty, req.size, limit::Class::Frame) || self.limit_refuses(ty, req.size) {
            // (Slower to read, but the frame has its buffer: `limit`.)
            if let Some(m) = self.system_buffer(req, want, at) {
                return Ok(m);
            }
            return Err(format!("vkAllocateMemory({}): {SIM_OOM} (refused: video memory ran out in the last {GATE_MS} ms, DS_SIM_VRAM_MIB, or past the video memory limit)", req.size));
        }
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut fl);
        let t0 = std::time::Instant::now();
        let r = unsafe { timed_alloc(&self.device, &ai, limit::Class::Frame) };
        note_alloc("buffer memory", req.size, t0);
        match r {
            Ok(m) => {
                track_mem(m, None, at, req.size, self.is_local(ty));
                Ok(m)
            }
            Err(e) => {
                self.note_no_memory_at(at, ty, req.size, e);
                self.system_buffer(req, want, at).ok_or_else(|| format!("vkAllocateMemory({}): {e}", req.size))
            }
        }
    }

    /// Whether the limit refuses `size` bytes of type `ty` for a frame's needs now.
    fn limit_refuses(&self, ty: u32, size: u64) -> bool {
        self.in_main_heap(ty) && limit::LEDGER.past(limit::Class::Frame, size, limit::now())
    }

    /// System memory for a buffer the video memory limit refused: only for one asked in video
    /// memory alone (the CPU does not write it), and only with the limit on. Counted with the
    /// images there, and taken off again where it is freed (`free_tracked`, `SYSTEM_BUFFERS`).
    fn system_buffer(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags, at: &'static std::panic::Location<'static>) -> Option<vk::DeviceMemory> {
        use std::sync::atomic::Ordering::Relaxed;
        if limit::now() == 0 || want.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return None;
        }
        let (m, ty) = self.system_alloc(req.memory_type_bits, req.size, true)?;
        track_mem(m, Some(SYSTEM_BUFFERS), at, req.size, self.is_local(ty));
        SYSTEM_BY.lock().insert(vk::Handle::as_raw(m), (at.file(), at.line(), req.size));
        SYSTEM_STATS[1].fetch_add(1, Relaxed);
        SYSTEM_COUNT.fetch_add(1, Relaxed);
        SYSTEM_PEAK.fetch_max(SYSTEM_STATS[0].fetch_add(req.size, Relaxed) + req.size, Relaxed);
        Some(m)
    }

    /// Usage flags for a buffer that shaders may address (`Spec::addresses`).
    pub fn addressable(&self, usage: vk::BufferUsageFlags) -> vk::BufferUsageFlags {
        if self.device_addresses { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage }
    }

    /// The device address of `buf` (0 without bufferDeviceAddress). Every
    /// buffer our helpers create is addressable.
    #[inline]
    pub fn buffer_address(&self, buf: vk::Buffer) -> u64 {
        if !self.device_addresses {
            return 0;
        }
        unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) }
    }

    /// Device-local buffer with a GPU address (0 without bufferDeviceAddress):
    /// video-memory homes, named in device fault reports.
    #[track_caller]
    pub fn device_buffer_addressed(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        if !self.device_addresses {
            let (b, m) = self.device_buffer(size, usage)?;
            return Ok((b, m, 0));
        }
        unsafe {
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS));
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let mem = match self.alloc_buffer_mem(req, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(e);
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buf, mem, 0) {
                self.device.destroy_buffer(buf, None);
                self.device.free_tracked(mem, None);
                return Err(format!("bind buffer: {e}"));
            }
            let va = self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok((buf, mem, va))
        }
    }

    /// `bi` with the buffer shared by the families of the main, copy and
    /// compute queues (concurrent; exclusive with the main queue's alone).
    fn shared<'a>(&'a self, bi: vk::BufferCreateInfo<'a>) -> vk::BufferCreateInfo<'a> {
        if self.families.len() > 1 {
            bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.families)
        } else {
            bi.sharing_mode(vk::SharingMode::EXCLUSIVE)
        }
    }

    /// Device-local buffer (not host-visible).
    #[track_caller]
    pub fn device_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        unsafe {
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(self.addressable(usage)));
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            // (The buffer destroyed when its memory fails: a refused allocation retried by every
            // batch had left one buffer behind each time.)
            let mem = match self.alloc_buffer_mem(req, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(e);
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buf, mem, 0) {
                self.device.destroy_buffer(buf, None);
                self.device.free_tracked(mem, None);
                return Err(format!("bind buffer: {e}"));
            }
            Ok((buf, mem))
        }
    }

    /// Imports existing host memory [ptr, ptr+size) (page aligned) as a GPU
    /// buffer (VK_EXT_external_memory_host): the GPU reads and writes it in place.
    /// The third value is the buffer's GPU address (0 without bufferDeviceAddress).
    pub fn import_host(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        let usage = if self.device_addresses { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
        hostmem::import(self, ptr, size, usage)
    }

    /// `import_host` through VK_EXT_external_memory_host (`usage` complete).
    #[track_caller]
    pub(crate) fn import_host_pointer(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        let ext = self.ext_host.as_ref().ok_or("VK_EXT_external_memory_host not available")?;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        unsafe {
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            let r = (ext.fp().get_memory_host_pointer_properties_ext)(self.device.handle(), ht, ::platform::guestspace::host(ptr as u64) as *const std::ffi::c_void, &mut props);
            if r != vk::Result::SUCCESS {
                return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {r}"));
            }
            let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(usage)).push_next(&mut ebi);
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let bits = req.memory_type_bits & props.memory_type_bits;
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = self
                .memory_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|| self.memory_type(bits, hv))
                .or_else(|| self.memory_type(bits, vk::MemoryPropertyFlags::empty()));
            let Some(ty) = ty else {
                self.device.destroy_buffer(buf, None);
                return Err(format!("no memory type for imported host memory (bits {bits:#x})"));
            };
            if self.sim_host_fails(ty, size) {
                self.device.destroy_buffer(buf, None);
                return Err(format!("vkAllocateMemory(import {size:#x}): {} (DS_SIM_HOST_MIB)", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
            }
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(::platform::guestspace::host(ptr as u64) as *mut std::ffi::c_void);
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp);
            let ai = if self.device_addresses { ai.push_next(&mut fl) } else { ai };
            let mem = match timed_alloc(&self.device, &ai, limit::Class::Frame) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(format!("vkAllocateMemory(import {size:#x}): {e}"));
                }
            };
            track_mem(mem, Some("guest memory imports"), std::panic::Location::caller(), size, self.is_local(ty));
            if let Err(e) = self.device.bind_buffer_memory(buf, mem, 0) {
                self.device.destroy_buffer(buf, None);
                self.device.free_tracked(mem, None);
                return Err(format!("bind imported buffer: {e}"));
            }
            hostmem::note_bound(buf, mem, 0, size, ht, usage);
            let va = if self.device_addresses { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
            Ok((buf, mem, va))
        }
    }

    /// Device-local buffer the CPU writes through its mapping (the PCIe BAR
    /// window; writes are write-combined, reads by the CPU are very slow).
    /// GPU reads stay in video memory, unlike `host_buffer`.
    #[track_caller]
    pub fn bar_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        unsafe {
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(self.addressable(usage)));
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem = match self.alloc_buffer_mem(req, want) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(e);
                }
            };
            self.bind_map(buf, mem, size)
        }
    }

    /// `mem` bound to `buf` and mapped, both freed when either fails (`bar_buffer`, `host_buffer`,
    /// `upload_buffer`: such a failure had left them behind; on cards whose system memory is
    /// their video memory the refusal window can refuse these too, at a storm's rate; the review
    /// of 2026-11-21 night).
    unsafe fn bind_map(&self, buf: vk::Buffer, mem: vk::DeviceMemory, size: u64) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        let r = unsafe { self.device.bind_buffer_memory(buf, mem, 0) }.map_err(|e| format!("bind buffer: {e}")).and_then(|_| unsafe { self.device.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("map: {e}")));
        match r {
            Ok(p) => Ok((buf, mem, ::platform::guestspace::host(p as u64) as *mut u8)),
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_tracked(mem, None);
                }
                Err(e)
            }
        }
    }

    /// Host-visible, coherent buffer (staging / per-draw data).
    #[track_caller]
    pub fn host_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        unsafe {
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(self.addressable(usage)));
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            // Prefer cached host memory: results are read back by the CPU
            // (buffer write-back), which is very slow from write-combined memory.
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem = match self.alloc_buffer_mem(req, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|_| self.alloc_buffer_mem(req, hv)) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(e);
                }
            };
            self.bind_map(buf, mem, size)
        }
    }

    /// `n` buffers as `host_buffer` makes them, all in one allocation that stays for good: its memory
    /// is not given out, so no owner of one can free the others'.
    pub fn host_buffers(&self, n: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<Vec<(vk::Buffer, *mut u8)>, String> {
        unsafe {
            let (first, mem, ptr) = self.host_buffer(n * size, usage)?;
            // (The large one only chose the memory and mapped it.)
            self.device.destroy_buffer(first, None);
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(self.addressable(usage)));
            let mut out = Vec::new();
            for at in (0..n).map(|i| i * size) {
                let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
                let req = self.device.get_buffer_memory_requirements(buf);
                if req.size > size || at % req.alignment != 0 {
                    self.device.destroy_buffer(buf, None);
                    return Err(format!("a buffer of {size} bytes needs {} at multiples of {}", req.size, req.alignment));
                }
                self.device.bind_buffer_memory(buf, mem, at).map_err(|e| format!("bind buffer: {e}"))?;
                out.push((buf, ptr.add(at as usize)));
            }
            Ok(out)
        }
    }

    /// Buffer in system memory (never the PCIe BAR window's video memory)
    /// that the CPU fills and the GPU reads across PCIe: write-combined
    /// where the driver offers it, else cached.
    #[track_caller]
    pub fn upload_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        unsafe {
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(self.addressable(usage)));
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let pick = |not: vk::MemoryPropertyFlags| {
                (0..self.mem_props.memory_type_count).find(|&i| {
                    let f = self.mem_props.memory_types[i as usize].property_flags;
                    req.memory_type_bits & (1 << i) != 0 && f.contains(hv) && !f.intersects(not)
                })
            };
            let Some(ty) = pick(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| pick(vk::MemoryPropertyFlags::DEVICE_LOCAL)) else {
                self.device.destroy_buffer(buf, None);
                return Err("no host-visible system memory type".into());
            };
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            if self.device_addresses {
                ai = ai.push_next(&mut fl);
            }
            let t0 = std::time::Instant::now();
            let mem = match timed_alloc(&self.device, &ai, limit::Class::Frame) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(format!("vkAllocateMemory({}): {e}", req.size));
                }
            };
            track_mem(mem, None, std::panic::Location::caller(), req.size, self.is_local(ty));
            note_alloc("upload memory", req.size, t0);
            self.bind_map(buf, mem, size)
        }
    }

    /// What this process may still allocate (its budget less its usage,
    /// VK_EXT_memory_budget) in the heap of the CPU-visible video memory
    /// `bar_buffer` takes (the PCIe BAR window: ~214 MiB on this machine,
    /// shared with the driver and every other process). None without the
    /// extension or without such memory.
    pub fn bar_room(&self) -> Option<u64> {
        if !self.memory_budget {
            return None;
        }
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = (0..self.mem_props.memory_type_count).find(|&i| self.mem_props.memory_types[i as usize].property_flags.contains(want))?;
        let heap = self.mem_props.memory_types[ty as usize].heap_index as usize;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        drop(p2);
        Some(budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap]))
    }

    /// A GPU timestamp and the performance counter read together (None
    /// without VK_EXT_calibrated_timestamps).
    pub fn calibrate(&self) -> Option<(u64, i64)> {
        let cal = self.calibrated.as_ref()?;
        let info = [vk::CalibratedTimestampInfoEXT::default().time_domain(vk::TimeDomainEXT::DEVICE), vk::CalibratedTimestampInfoEXT::default().time_domain(window::time_domain())];
        let (t, _) = unsafe { cal.get_calibrated_timestamps(&info) }.ok()?;
        Some((t[0], t[1] as i64))
    }

    pub fn submit(&self, cmd: vk::CommandBuffer, wait: &[(vk::Semaphore, vk::PipelineStageFlags)], signal: &[vk::Semaphore], fence: vk::Fence) -> Result<(), String> {
        self.submit_cmds(&[cmd], wait, signal, fence)
    }

    /// Submits command buffers to the main queue, or the copy queue, with
    /// timeline semaphore waits (semaphore, value, stages that wait) and
    /// signals (semaphore, value).
    pub fn submit_timeline(&self, on_copy: bool, cmds: &[vk::CommandBuffer], waits: &[(vk::Semaphore, u64, vk::PipelineStageFlags2)], signals: &[(vk::Semaphore, u64)], fence: vk::Fence) -> Result<(), String> {
        self.submit_timeline_on(on_copy, false, cmds, waits, signals, fence)
    }

    /// `submit_timeline`, on the compute family's queue when `on_compute`
    /// (ordered async compute).
    pub fn submit_timeline_on(&self, on_copy: bool, on_compute: bool, cmds: &[vk::CommandBuffer], waits: &[(vk::Semaphore, u64, vk::PipelineStageFlags2)], signals: &[(vk::Semaphore, u64)], fence: vk::Fence) -> Result<(), String> {
        let cbs: Vec<vk::CommandBufferSubmitInfo> = cmds.iter().map(|&c| vk::CommandBufferSubmitInfo::default().command_buffer(c)).collect();
        let ws: Vec<vk::SemaphoreSubmitInfo> = waits.iter().map(|&(s, v, st)| vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(st)).collect();
        let mut ss: Vec<vk::SemaphoreSubmitInfo> = signals.iter().map(|&(s, v)| vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        if on_copy {
            let t0 = std::time::Instant::now();
            let q = self.copy.as_ref().ok_or("no copy queue")?.queue.lock();
            let t1 = std::time::Instant::now();
            let si = vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&ws).signal_semaphore_infos(&ss);
            let r = unsafe { self.device.queue_submit2(*q, &[si], fence) }.map_err(|e| format!("vkQueueSubmit2: {e}"));
            if r.is_ok() { defer::digest::submitted(2, cmds, !waits.is_empty() || !signals.is_empty()); }
            drop(q);
            note_submit("vkQueueSubmit2 (copy queue)", t0, t1);
            return r;
        }
        if on_compute {
            let t0 = std::time::Instant::now();
            let q = self.compute.as_ref().ok_or("no compute queue")?.queue.lock();
            let t1 = std::time::Instant::now();
            let si = vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&ws).signal_semaphore_infos(&ss);
            let r = unsafe { self.device.queue_submit2(*q, &[si], fence) }.map_err(|e| format!("vkQueueSubmit2 (compute queue): {e}"));
            if r.is_ok() { defer::digest::submitted(1, cmds, !waits.is_empty() || !signals.is_empty()); }
            drop(q);
            note_submit("vkQueueSubmit2 (compute queue)", t0, t1);
            return r;
        }
        // (`DS_IMPORT_LOG=1`, diagnosis: the waits not yet signalled when
        // the submission is made, logged with a slow one: a wait before its
        // signal may hold the driver's submission up.)
        static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let log = *LOG.get_or_init(|| std::env::var("DS_IMPORT_LOG").ok().as_deref() == Some("1"));
        let unsignalled: Vec<String> = if log {
            waits
                .iter()
                .filter_map(|&(s, v, _)| {
                    let now = unsafe { self.device.get_semaphore_counter_value(s) }.unwrap_or(u64::MAX);
                    let name = if s == self.cpu_done { "cpu effects" } else if s == self.batches { "main batches" } else if self.compute.as_ref().is_some_and(|c| c.batches == s) { "compute queue" } else { "other" };
                    (now < v).then(|| format!("{name} {v} (at {now})"))
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut ws = ws;
        ws.extend(self.external_waits());
        let t0 = std::time::Instant::now();
        let q = self.queue.lock();
        let t1 = std::time::Instant::now();
        ss.extend(self.progress_signal());
        let (px, psig) = self.probe_parts();
        ss.extend(psig);
        let si = vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&ws).signal_semaphore_infos(&ss);
        let infos: Vec<vk::SubmitInfo2> = px.iter().map(|(c, s)| vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(c)).signal_semaphore_infos(std::slice::from_ref(s))).chain([si]).collect();
        let r = unsafe { self.device.queue_submit2(*q, &infos, fence) }.map_err(|e| format!("vkQueueSubmit2: {e}"));
        if r.is_ok() { defer::digest::submitted(0, cmds, !waits.is_empty() || !signals.is_empty() || !px.is_empty()); }
        drop(q);
        note_submit("vkQueueSubmit2", t0, t1);
        if log && t0.elapsed().as_micros() >= 2000 {
            crate::info!("gpu: the slow submission had {} command buffers, {} waits ({} not signalled when made: {})", cmds.len(), waits.len(), unsignalled.len(), unsignalled.join(", "));
        }
        r
    }

    /// With the compute family's queue: the main queue's progress signal
    /// for a submission to it, made under its lock (values in submission
    /// order).
    fn progress_signal(&self) -> Option<vk::SemaphoreSubmitInfo<'static>> {
        self.compute.as_ref()?;
        let v = self.g_count.fetch_add(1, Ordering::AcqRel) + 1;
        Some(vk::SemaphoreSubmitInfo::default().semaphore(self.g_progress).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS))
    }

    /// The main queue's progress value of its latest submission (a batch
    /// on the compute family's queue waits for it).
    pub fn g_progress_value(&self) -> u64 {
        self.g_count.load(Ordering::Acquire)
    }

    /// Submits batches to the main queue in one call, in order: each its
    /// command buffers, an optional wait for the copy queue's timeline value,
    /// an optional wait for the compute family's queue's timeline value
    /// (ordered async compute: the compute batch it depends on), and a
    /// signal of `batches` with its sequence; `fence` on the call (the last
    /// batch's).
    pub fn submit_batches(&self, batches: &[(&[vk::CommandBuffer], u64, u64, u64)], fence: vk::Fence) -> Result<(), String> {
        let cbs: Vec<Vec<vk::CommandBufferSubmitInfo>> = batches.iter().map(|b| b.0.iter().map(|&c| vk::CommandBufferSubmitInfo::default().command_buffer(c)).collect()).collect();
        let copied = self.copy.as_ref().map(|q| q.copied);
        let cq = self.compute.as_ref().map(|q| q.batches);
        let ws: Vec<Vec<vk::SemaphoreSubmitInfo>> = batches
            .iter()
            .map(|b| {
                let mut w = Vec::new();
                if let (Some(s), true) = (copied, b.1 > 0) {
                    w.push(vk::SemaphoreSubmitInfo::default().semaphore(s).value(b.1).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
                }
                if let (Some(s), true) = (cq, b.3 > 0) {
                    w.push(vk::SemaphoreSubmitInfo::default().semaphore(s).value(b.3).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
                }
                w.extend(self.external_waits());
                w
            })
            .collect();
        let t0 = std::time::Instant::now();
        let q = self.queue.lock();
        let t1 = std::time::Instant::now();
        let ss: Vec<Vec<vk::SemaphoreSubmitInfo>> = (0..batches.len())
            .map(|k| {
                let mut v = vec![vk::SemaphoreSubmitInfo::default().semaphore(self.batches).value(batches[k].2).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                // (The progress signal on the last: its scope holds all
                // earlier submissions.)
                if k + 1 == batches.len() {
                    v.extend(self.progress_signal());
                }
                v
            })
            .collect();
        let (px, psig) = self.probe_parts();
        let mut ss = ss;
        if let Some(l) = ss.last_mut() {
            l.extend(psig);
        }
        let infos: Vec<vk::SubmitInfo2> = px
            .iter()
            .map(|(c, s)| vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(c)).signal_semaphore_infos(std::slice::from_ref(s)))
            .chain((0..batches.len()).map(|k| vk::SubmitInfo2::default().command_buffer_infos(&cbs[k]).wait_semaphore_infos(&ws[k]).signal_semaphore_infos(&ss[k])))
            .collect();
        let r = unsafe { self.device.queue_submit2(*q, &infos, fence) }.map_err(|e| format!("vkQueueSubmit2 ({} batches): {e}", batches.len()));
        if r.is_ok() {
            for batch in batches {
                defer::digest::submitted(0, batch.0, true);
            }
        }
        drop(q);
        note_submit("vkQueueSubmit2 (batches)", t0, t1);
        r
    }

    /// Waits until the main queue's batch `seq` completed (`batches`);
    /// false on a timeout or error.
    /// The batch timeline's value now: the highest batch sequence the main
    /// queue has completed (every earlier one of its batches too).
    pub fn batch_value(&self) -> u64 {
        unsafe { self.device.get_semaphore_counter_value(self.batches) }.unwrap_or(0)
    }

    pub fn wait_batch(&self, seq: u64, timeout_ns: u64) -> bool {
        self.wait_batch_result(seq, timeout_ns).is_ok()
    }

    /// `wait_batch` telling a timeout (`vk::Result::TIMEOUT`) from an error.
    pub fn wait_batch_result(&self, seq: u64, timeout_ns: u64) -> Result<(), vk::Result> {
        let s = [self.batches];
        let v = [seq];
        unsafe { self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), timeout_ns) }
    }

    /// The compute family's queue's batch timeline now (the highest batch
    /// sequence it completed, every earlier one of its batches too).
    pub fn batch_value_c(&self) -> u64 {
        self.compute.as_ref().map_or(0, |q| unsafe { self.device.get_semaphore_counter_value(q.batches) }.unwrap_or(0))
    }

    /// `wait_batch` for a batch on the compute family's queue.
    pub fn wait_batch_c(&self, seq: u64, timeout_ns: u64) -> bool {
        self.wait_batch_c_result(seq, timeout_ns).is_ok()
    }

    /// `wait_batch_c` telling a timeout (`vk::Result::TIMEOUT`) from an error.
    pub fn wait_batch_c_result(&self, seq: u64, timeout_ns: u64) -> Result<(), vk::Result> {
        let Some(q) = self.compute.as_ref() else { return Err(vk::Result::ERROR_UNKNOWN) };
        let s = [q.batches];
        let v = [seq];
        unsafe { self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), timeout_ns) }
    }

    /// Submits command buffers that execute in order (binary semaphores).
    pub fn submit_cmds(&self, cmds: &[vk::CommandBuffer], wait: &[(vk::Semaphore, vk::PipelineStageFlags)], signal: &[vk::Semaphore], fence: vk::Fence) -> Result<(), String> {
        let cbs: Vec<vk::CommandBufferSubmitInfo> = cmds.iter().map(|&c| vk::CommandBufferSubmitInfo::default().command_buffer(c)).collect();
        let mut ws: Vec<vk::SemaphoreSubmitInfo> = wait.iter().map(|&(s, st)| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::from_raw(st.as_raw() as u64))).collect();
        ws.extend(self.external_waits());
        let mut ss: Vec<vk::SemaphoreSubmitInfo> = signal.iter().map(|&s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        let q = self.queue.lock();
        ss.extend(self.progress_signal());
        let si = vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&ws).signal_semaphore_infos(&ss);
        let result = unsafe { self.device.queue_submit2(*q, &[si], fence) }.map_err(|e| format!("vkQueueSubmit2: {e}"));
        if result.is_ok() { defer::digest::submitted(0, cmds, !wait.is_empty() || !signal.is_empty()); }
        result
    }
}

/// Whether cross-backend edges wait on the GPU (M7a, `DS_COMPOSITE_EDGES=gpu`): the batch
/// timeline is exported and other APIs' timelines are waited for by main-queue submissions.
pub fn external_edges() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_COMPOSITE_EDGES").as_deref() == Ok("gpu"))
}

/// Other APIs' timeline points every main-queue submission waits for until they are signalled
/// (one entry per timeline, its highest point).
static EXTERNAL_WAITS: Mutex<Vec<(vk::Semaphore, u64)>> = Mutex::new(Vec::new());

impl Ctx {
    /// The main queue's batch timeline as an opaque fd (`external_edges` only; the caller owns it).
    #[cfg(target_os = "linux")]
    pub fn export_batches_fd(&self) -> Result<std::os::fd::OwnedFd, String> {
        use std::os::fd::FromRawFd;
        if !external_edges() {
            return Err("the batch timeline is not exportable (DS_COMPOSITE_EDGES=gpu)".into());
        }
        let ext = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
        let fd = unsafe { ext.get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(self.batches).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)) }.map_err(|e| format!("batch timeline fd: {e}"))?;
        Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
    }

    /// Imports another API's timeline (an opaque fd, consumed) as a timeline semaphore.
    #[cfg(target_os = "linux")]
    pub fn import_timeline(&self, fd: std::os::fd::OwnedFd) -> Result<vk::Semaphore, String> {
        use std::os::fd::{AsRawFd, IntoRawFd};
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let sem = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.map_err(|e| format!("imported timeline: {e}"))?;
        let ext = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
        let import = vk::ImportSemaphoreFdInfoKHR::default().semaphore(sem).handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD).fd(fd.as_raw_fd());
        if let Err(e) = unsafe { ext.import_semaphore_fd(&import) } {
            unsafe { self.device.destroy_semaphore(sem, None) };
            return Err(format!("imported timeline: {e}"));
        }
        // (The driver owns the fd now.)
        let _ = fd.into_raw_fd();
        Ok(sem)
    }

    /// Main-queue work submitted from now on starts after `sem` reaches `value`.
    pub fn wait_before_next(&self, sem: vk::Semaphore, value: u64) {
        let mut w = EXTERNAL_WAITS.lock();
        match w.iter_mut().find(|e| e.0 == sem) {
            Some(e) => e.1 = e.1.max(value),
            None => w.push((sem, value)),
        }
    }

    /// The external waits a main-queue submission needs (those signalled already dropped).
    fn external_waits(&self) -> Vec<vk::SemaphoreSubmitInfo<'static>> {
        // (Only Composite's GPU edges add waits: no lock on the default path.)
        if !external_edges() {
            return Vec::new();
        }
        let mut w = EXTERNAL_WAITS.lock();
        if w.is_empty() {
            return Vec::new();
        }
        w.retain(|&(s, v)| unsafe { self.device.get_semaphore_counter_value(s) }.map_or(true, |now| now < v));
        w.iter().map(|&(s, v)| vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect()
    }
}

/// Diagnosis (`DS_VK_PROBE=kind,k`; off by default): extra work at each
/// main-queue submission, to measure what a batch boundary costs on the GPU
/// and in the driver. kind 1: k extra submissions of an empty command buffer
/// signalling a timeline of their own; 2: the same with a full memory barrier
/// in it; 3: k extra timeline signals on the real submission (no extra
/// submission).
struct Probe {
    kind: u32,
    k: u32,
    sems: Vec<vk::Semaphore>,
    n: AtomicU64,
    cmd: vk::CommandBuffer,
}

static PROBE: OnceLock<Option<Probe>> = OnceLock::new();

impl Ctx {
    fn probe(&self) -> Option<&'static Probe> {
        PROBE
            .get_or_init(|| {
                let v = std::env::var("DS_VK_PROBE").ok()?;
                let mut it = v.split(',').map(|x| x.trim().parse::<u32>().ok());
                let kind = it.next().flatten()?;
                let k = it.next().flatten().unwrap_or(1).clamp(1, 8);
                if !(1..=3).contains(&kind) {
                    return None;
                }
                let d = &self.device;
                let nsem = if kind == 3 { k } else { 1 };
                let mut sems = Vec::new();
                for _ in 0..nsem {
                    let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                    sems.push(unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None) }.ok()?);
                }
                let pool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family), None) }.ok()?;
                let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)) }.ok()?[0];
                unsafe {
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)).ok()?;
                    if kind == 2 {
                        let mb = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                    }
                    d.end_command_buffer(cmd).ok()?;
                }
                crate::info!("gpu: DS_VK_PROBE kind {kind}, {k} a main-queue submission (diagnosis)");
                Some(Probe { kind, k, sems, n: AtomicU64::new(0), cmd })
            })
            .as_ref()
    }

    /// The probe's extra submissions (kinds 1, 2) or signals (kind 3) for
    /// one main-queue submission; called with the queue's lock held (the
    /// timeline values in submission order).
    fn probe_parts(&self) -> (Vec<(vk::CommandBufferSubmitInfo<'static>, vk::SemaphoreSubmitInfo<'static>)>, Vec<vk::SemaphoreSubmitInfo<'static>>) {
        let Some(p) = self.probe() else { return (Vec::new(), Vec::new()) };
        if p.kind == 3 {
            let v = p.n.fetch_add(1, Ordering::Relaxed) + 1;
            return (Vec::new(), p.sems.iter().map(|&s| vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect());
        }
        let extra = (0..p.k)
            .map(|_| {
                let v = p.n.fetch_add(1, Ordering::Relaxed) + 1;
                (vk::CommandBufferSubmitInfo::default().command_buffer(p.cmd), vk::SemaphoreSubmitInfo::default().semaphore(p.sems[0]).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS))
            })
            .collect();
        (extra, Vec::new())
    }
}

#[cfg(test)]
mod validation_switch_tests {
    /// The mirror goes into video memory's floor down to `FLOOR_KEEPS`, within both heaps' room
    /// (the figures of GTA VI's prologue, 2026-12-19, first).
    #[test]
    fn the_mirror_may_use_the_floor() {
        let m = |v: u64| v << 20;
        assert!(super::floor_holds(m(14_773), m(15_600), m(5_300), m(1_607), m(64)));
        assert!(!super::floor_holds(m(15_290), m(15_600), m(5_300), m(1_607), m(64)));
        assert!(!super::floor_holds(m(14_773), m(15_600), m(1_650), m(1_607), m(64)));
        assert!(!super::floor_holds(m(1_000), m(15_600), m(5_300), 0, m(64)));
    }

    /// The last of video memory, by GTA VI's black world (2026-12-19) and its neighbours.
    #[test]
    fn the_floor_holds_a_texture() {
        let m = |v: u64| v << 20;
        assert!(super::floor_holds(m(14_831), m(15_591), m(2_900), m(1_607), 768));
        assert!(!super::floor_holds(m(15_340), m(15_591), m(2_900), m(1_607), m(1)));
        assert!(!super::floor_holds(m(14_831), m(15_591), m(1_607), m(1_607), 768), "the margin of both heaps");
        assert!(!super::floor_holds(m(1_000), m(15_591), m(9_000), 0, 768), "no floor there");
    }

    #[test]
    fn subgroup_policy_includes_blackwell_boundary() {
        assert!(super::modes_checked_on(0x10de, 0x2684));
        assert!(super::modes_checked_on(0x10de, 0x2b7f));
        assert_eq!(super::modes_checked_on(0x10de, 0x2b80), cfg!(unix));
        assert_eq!(super::modes_checked_on(0x10de, 0x2bb1), cfg!(unix));
        assert!(!super::modes_checked_on(0x1002, 0x744c));
        assert!(!super::modes_checked_on(0x8086, 0x56a0));
        // Linux NVIDIA subgroup support must not opt Blackwell out of float preservation.
        assert!(!super::nan_preserve_default(0x10de, 0x2684));
        assert!(super::nan_preserve_default(0x10de, 0x2b80));
        assert!(super::nan_preserve_default(0x10de, 0x2bb1));
        assert!(super::nan_preserve_default(0x1002, 0x744c));
        assert!(super::nan_preserve_default(0x8086, 0x56a0));
    }

    #[test]
    fn explicit_zero_disables_validation() {
        use std::ffi::OsStr;
        assert!(!super::validation_requested(None));
        assert!(!super::validation_requested(Some(OsStr::new("0"))));
        assert!(super::validation_requested(Some(OsStr::new("1"))));
        assert!(super::validation_requested(Some(OsStr::new(""))));
    }
}

/// The device has the depth bounds test (enabled when it has).
pub static DEPTH_BOUNDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether the device has fillModeNonSolid (line and point polygon modes; enabled when present).
pub static FILL_NON_SOLID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The device writes a fragment's stencil value (VK_EXT_shader_stencil_export, enabled with `tune msaa_real`).
pub static STENCIL_EXPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the device taken has video memory of its own (a discrete card): the mirror's slots
/// are on by default there alone (`resident::slots_wanted`).
static OWN_MEMORY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn own_memory() -> bool {
    OWN_MEMORY.load(std::sync::atomic::Ordering::Relaxed)
}
