//! Vendor upscalers (DLSS, FSR, XeSS) in place of the title's TAA: none with the Vulkan backend, the
//! title's own TAA draws. Windows had them until 2027-01; no setting offered them any more. Metal has
//! its own (`hal/metal/upscale.rs`), and the code both backends share asks here: always "off".
use ash::vk;
use crate::gpu::hal;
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


pub fn choice() -> Kind { Kind::Off }
pub fn set_choice(_v: &str) {}
pub fn active() -> bool { false }
pub fn last_eval_ok() -> bool { false }
pub fn pin_taa(_why: &'static str) {}
pub fn offered(_name: &str) -> bool { false }
pub fn choices() -> Vec<(String, String)> { Vec::new() }
pub fn render_scale() -> f32 { 1.0 }
pub fn mip_bias() -> f32 { 0.0 }
pub fn mip_bias16() -> i32 { 0 }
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
pub fn free_retired() {}
pub fn note_sizes(_render: (u32, u32), _out: (u32, u32)) {}
pub fn streamline_loaded() -> bool { false }
