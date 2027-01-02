//! Vendor upscalers (DLSS, FSR, XeSS) in place of the title's TAA: none with the Vulkan backend, the
//! title's own TAA draws. Windows had them until 2027-01; no setting offered them any more. Metal has
//! its own (`hal/metal/upscale.rs`), and the code both backends share asks here: always "off".
use ash::vk;
use crate::gpu::hal;
use std::ffi::CString;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Off = 0,
    Xess = 1,
    Dlss = 2,
    Fsr = 3,
}

pub struct Tex {
    pub image: hal::Image,
    pub view: hal::ImageView,
    pub range: vk::ImageSubresourceRange,
    pub format: vk::Format,
    /// The image's own size (the render size may be a part of it).
    pub size: (u32, u32),
    pub usage: vk::ImageUsageFlags,
    /// Its layout while the upscaler runs.
    pub layout: vk::ImageLayout,
}

/// The inputs of one replacement: the scene colour, depth and motion vectors
/// sampled (at the render size), the output written (at the output size:
/// the same in the native anti-aliasing modes).
pub struct Inputs {
    pub color: Tex,
    pub depth: Tex,
    pub velocity: Tex,
    pub output: Tex,
    /// The render size (the inputs').
    pub in_width: u32,
    pub in_height: u32,
    /// The output size.
    pub width: u32,
    pub height: u32,
    /// The colour is tone-mapped (sRGB-encoded) rather than the HDR scene.
    pub ldr: bool,
    /// The frame's jitter, in pixels of the render size (the title's, `crate::jitter`).
    pub jitter_x: f32,
    pub jitter_y: f32,
    /// The title's frame.
    pub frame: Option<u64>,
}


#[derive(Default)]
pub struct DeviceNeeds { pub extensions: Vec<CString>, pub mutable_descriptor: bool, pub features: Vec<String>, pub sl_graphics_queues: u32, pub sl_compute_queues: u32 }
pub fn choice() -> Kind { Kind::Off }
pub fn set_choice(_v: &str) {}
pub fn active() -> bool { false }
pub fn last_eval_ok() -> bool { false }
pub fn pin_taa(_why: &'static str) {}
pub fn note_sl_present() {}
pub fn offered(_name: &str) -> bool { false }
pub fn choices() -> Vec<(String, String)> { Vec::new() }
pub fn render_scale() -> f32 { 1.0 }
pub fn mip_bias() -> f32 { 0.0 }
pub fn mip_bias16() -> i32 { 0 }
pub fn instance_extensions(_avail: &[vk::ExtensionProperties]) -> Vec<CString> { Vec::new() }
pub fn device_needs(_instance: &ash::Instance, _pdev: vk::PhysicalDevice) -> DeviceNeeds { DeviceNeeds::default() }
pub fn apply_features(_f10: &mut vk::PhysicalDeviceFeatures, _f11: &mut vk::PhysicalDeviceVulkan11Features<'_>, _f12: &mut vk::PhysicalDeviceVulkan12Features<'_>, _f13: &mut vk::PhysicalDeviceVulkan13Features<'_>, _n: &DeviceNeeds) {}
pub fn device_created(_instance: &ash::Instance, _pdev: vk::PhysicalDevice, _device: &ash::Device, _qf: u32, _queues: u32) {}
pub fn present_hook() -> Option<vk::PFN_vkQueuePresentKHR> { None }
pub fn record(_cmd: hal::CmdBuffer, _inp: &Inputs) -> bool { false }
pub fn set_jitter_scale(_x: f32, _y: f32) {}

#[path = "upscale_view.rs"]
mod view;
pub use view::main_view;
#[cfg(gpu_vulkan)]
pub use view::SMALL_VIEWS;

// (Linux's own frame generation is FSR3's: `gpu::framegen`, platform/unix/framegen.rs.)
use std::sync::atomic::AtomicBool;

/// Set in a helper process (shader preparation, checks; `mirror_probe::step`).
pub static HELPER: AtomicBool = AtomicBool::new(false);
pub fn device_call() -> impl Drop { Nothing }
pub fn sl_present_call() -> impl Drop { Nothing }
pub struct Nothing;
impl Drop for Nothing { fn drop(&mut self) {} }
pub fn frame_generation_queues(_graphics: u32, _compute: u32) {}
pub fn frame_generation_queues_missing(_have: u32, _want: u32) {}
pub fn free_retired() {}
pub fn note_sizes(_render: (u32, u32), _out: (u32, u32)) {}
pub fn streamline_loaded() -> bool { false }
pub fn streamline_settled(_why: &str) {}
pub fn streamline_trial_end() {}

/// Frame generation through the swapchain's proxy: none (see above).
pub mod framegen {
    use crate::gpu::hal;
    use super::Tex;
    use ash::vk;

    /// A proxy's swapchain functions (never given).
    #[derive(Clone, Copy)]
    pub struct SwapFns {
        pub create: vk::PFN_vkCreateSwapchainKHR,
        pub destroy: vk::PFN_vkDestroySwapchainKHR,
        pub images: vk::PFN_vkGetSwapchainImagesKHR,
        pub acquire: vk::PFN_vkAcquireNextImageKHR,
        /// (The window's surface is made through it too; `vk/present.rs` on Windows.)
        #[cfg(windows)]
        pub create_surface: vk::PFN_vkCreateWin32SurfaceKHR,
        pub destroy_surface: vk::PFN_vkDestroySurfaceKHR,
    }
    pub fn active() -> bool { false }
    pub fn enabled() -> bool { false }
    pub fn ready() -> bool { false }
    pub fn wants_proxy() -> bool { false }
    pub fn swap_fns() -> Option<SwapFns> { None }
    pub fn leave_out(_why: &str) {}
    pub fn note_proxied(_on: bool) {}
    pub fn note_camera(_frame: u64, _vc: u64) {}
    pub fn set_player_choice(_n: u32) {}
    pub fn set_test_choice(_n: u32) {}
    pub fn scene(_cmd: hal::CmdBuffer, _frame: u64, _depth: Tex, _mvec: Tex, _extent: (u32, u32), _jitter: (f32, f32)) {}
    pub fn scene_frame() -> Option<u64> { None }
    pub fn frame_of(_buffer: u64) -> Option<u64> { None }
    pub fn output(_buffer: u64) {}
    pub fn swapchain_changing() {}
    pub fn present_begin(_buffer: Option<u64>) -> Option<u64> { None }
    pub fn present_end(_frame: Option<u64>) {}
    pub fn present_ui(_cmd: vk::CommandBuffer, _frame: u64, _bw: u32, _bh: u32, _format: vk::Format, _rect: (u32, u32, u32, u32), _ui: &[(u32, u32, u32, u32)]) -> bool { false }
    pub fn shot(_name: &str) {}
    /// The output pass's targets (never made).
    pub struct OutputTargets {
        pub hudless_image: hal::Image,
        pub hudless_view: hal::ImageView,
        pub empty_view: hal::ImageView,
    }
    pub fn output_targets(_cmd: hal::CmdBuffer, _frame: u64, _format: vk::Format, _w: u32, _h: u32) -> Option<OutputTargets> { None }
    pub fn capture_alpha(_cmd: hal::CmdBuffer, _t: &OutputTargets, _layer: hal::ImageView, _bound: hal::ImageBinding) {}
    pub fn finish_shot(_fence: vk::Fence) {}
}
