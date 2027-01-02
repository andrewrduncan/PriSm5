//! The upscaler's output images with the Vulkan backend, which has no upscaler (`gpu::upscale`):
//! nothing is ever made or recorded. Metal's are in `hal/metal/upmerge.rs`.
use crate::gpu::hal;

pub static IMAGES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub fn status_line() -> String {
    String::new()
}
pub fn target(_w: u32, _h: u32) -> Result<super::upscale::Tex, String> {
    Err("not available on this backend".into())
}
pub fn current_view(_w: u32, _h: u32) -> Option<hal::ImageView> {
    None
}
pub fn begin(_cb: hal::CmdBuffer, _image: hal::Image) {}
pub fn record(_cb: hal::CmdBuffer, _src_view: hal::ImageView, _sw: u32, _sh: u32, _out_view: hal::ImageView, _w: u32, _h: u32, _exposure: hal::BufferRange) {}
pub fn record_up(_cb: hal::CmdBuffer, _io_view: hal::ImageView, _ow: u32, _oh: u32, _taa_view: hal::ImageView, _rw: u32, _rh: u32, _exposure: hal::BufferRange) {}
