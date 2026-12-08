//! Frame generation (`gpu::framegen`, FSR3 interpolation on Linux) without the Vulkan backend:
//! never enabled, so nothing is captured and every frame is the title's own.
use crate::gpu::{hal, upscale::Tex};

/// The title's frame constants (`read_constants`), never read here.
pub struct FrameConstants;

pub fn enabled() -> bool {
    false
}
pub fn adaptive_mode() -> bool {
    false
}
pub fn presenting() -> bool {
    false
}
pub fn bypass_present_hook() -> bool {
    false
}
pub fn composite(_addr: u64) -> bool {
    false
}
pub fn note(_stage: &'static str, _detail: impl std::fmt::Display) {}
pub fn request_dump() {}
pub fn read_constants(_user: u64, _size: (u32, u32)) -> Result<FrameConstants, String> {
    Err("frame generation is not available on this backend".into())
}
pub fn reject_taa(_reason: &str) {}
pub fn capture_taa(_cmd: hal::CmdBuffer, _depth: Tex, _motion: Tex, _constants: FrameConstants) {}
pub fn capture_hudless(_cmd: hal::CmdBuffer, _target: crate::gpu::images::Target) {}
pub fn transparent_ui(_cmd: hal::CmdBuffer) -> Result<hal::ImageView, String> {
    Err("frame generation is not available on this backend".into())
}
pub fn apply_features(_supported: &ash::vk::PhysicalDeviceFeatures, _enabled: &mut ash::vk::PhysicalDeviceFeatures) {}
pub fn adaptive_present(_src: &crate::gpu::vk::present::Source) -> Option<bool> {
    None
}
pub fn present_pair(_src: &crate::gpu::vk::present::Source) -> bool {
    false
}
/// (generated, age, compute) of the frame presented now.
pub fn timing() -> (bool, f64, f64) {
    (false, 0.0, 0.0)
}
pub fn wanted(_value: u32) -> bool {
    false
}
pub fn set_choice(_value: u32) {}
pub fn stop_presenter() {}
pub fn adaptive_counters() -> [u64; 7] {
    [0; 7]
}
pub fn telemetry() -> [u64; 7] {
    [0; 7]
}
