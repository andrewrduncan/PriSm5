//! Menu & HUD Size (`gpu::uiscale`) without the Vulkan backend: not available yet, so the
//! interface layer is never replaced and the title draws its own.
use crate::gpu::hal;

pub const COMPOSITE_PS: u64 = crate::gpu::title_va(0x100888d100);

#[derive(Clone, Copy)]
pub struct Job {
    pub view: hal::ImageView,
}

pub fn prepare(_layer: hal::Image, _format: ash::vk::Format, _w: u32, _h: u32, _s: f32) -> Option<Job> {
    None
}

pub fn record(_cb: hal::CmdBuffer, _j: Job) {}

/// The scale now (1.0: the original's).
pub fn scale() -> f32 {
    crate::pcsettings::ui_size()
}
