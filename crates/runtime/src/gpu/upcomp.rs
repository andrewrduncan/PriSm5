//! Real upscaling's stage B with the Vulkan backend, which has no upscaler (`gpu::upscale`): never
//! wanted, so the output pass reads the title's composite. Metal's is in `hal/metal/upcomp.rs`.
use crate::gpu::hal;
use std::sync::atomic::AtomicU64;

pub const SCENE_COMPOSITE_PS: u64 = crate::gpu::title_va(0x1008890d00);

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub taa_base: u64,
    pub r: (u32, u32),
    pub o: (u32, u32),
    pub up_view: hal::ImageView,
}

pub fn note_plan(_p: Plan) {}
pub fn take_plan() -> Option<Plan> {
    None
}
pub fn size_for(_r: (u32, u32)) -> Option<(u32, u32)> {
    None
}
pub fn wanted(_r: (u32, u32)) -> Option<(u32, u32)> {
    None
}

#[derive(Clone, Copy, Debug)]
pub struct Done {
    pub base: u64,
    pub view: hal::ImageView,
    pub r: (u32, u32),
    pub o: (u32, u32),
}

pub fn note_done(_d: Done) {}
pub fn take_done() -> Option<Done> {
    None
}
pub fn fail(_why: &str) {}

pub fn composite_image(_format: ash::vk::Format, _w: u32, _h: u32) -> Result<(hal::Image, hal::ImageView), String> {
    Err("not available on this backend".into())
}
pub fn tile_image(_format: ash::vk::Format, _w: u32, _h: u32) -> Result<(hal::Image, hal::ImageView), String> {
    Err("not available on this backend".into())
}
pub fn status_line() -> String {
    String::new()
}

pub static MADE: AtomicU64 = AtomicU64::new(0);
pub static DRAWN: AtomicU64 = AtomicU64::new(0);
pub static READ: AtomicU64 = AtomicU64::new(0);
