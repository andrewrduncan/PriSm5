//! Presenting a frame, as the core sees it: the backend's presenter shows a rendered image (or
//! pixels) in the game window, fitted to it.

use super::hal;
use std::sync::atomic::Ordering::Relaxed;

/// Whether the GPU device is open (frames can be presented, images exist).
pub fn ready() -> bool {
    hal::ready()
}

/// Opens the presenter on the game window (`title`: the window's).
pub fn init(title: &str) -> Result<(), String> {
    #[cfg(gpu_vulkan)]
    return super::vk::present::init(title);
    #[cfg(gpu_metal)]
    return super::present_metal::init(title);
}

/// A window shows the frames (`init` succeeded).
pub fn active() -> bool {
    #[cfg(gpu_vulkan)]
    return super::vk::present::active();
    #[cfg(gpu_metal)]
    return super::present_metal::active();
}

/// Shows `image` (`format`, `width`x`height`, in the layout shaders use), the display buffer at
/// guest `buffer`; `hdr`: PQ-encoded BT.2020.
pub fn image(image: hal::Image, format: hal::Format, width: u32, height: u32, hdr: bool, buffer: u64) {
    #[cfg(gpu_vulkan)]
    super::vk::present::present(super::vk::present::Source::Image { image, format: hal::vulkan::format(format), layout: ash::vk::ImageLayout::GENERAL, width, height, hdr, buffer });
    #[cfg(gpu_metal)]
    super::present_metal::image(image, format, width, height, hdr, buffer);
}

/// Shows 8-bit `data` (`width`x`height`; BGRA).
pub fn pixels(data: Vec<u8>, width: u32, height: u32) {
    #[cfg(gpu_vulkan)]
    super::vk::present::present(super::vk::present::Source::Pixels { data, width, height });
    #[cfg(gpu_metal)]
    super::present_metal::pixels(data, width, height);
}

/// Where a `sw`x`sh` frame goes in a `dw`x`dh` target: (x, y, width, height), as large as fits
/// with its aspect kept, centred; the whole target when the aspects differ by under 1%.
pub fn fit(sw: u32, sh: u32, dw: u32, dh: u32) -> (u32, u32, u32, u32) {
    let (a, b) = (sw as u64 * dh as u64, dw as u64 * sh as u64);
    if sw == 0 || sh == 0 || a.abs_diff(b) * 100 < a.max(b) {
        return (0, 0, dw, dh);
    }
    if a > b {
        // Wider than the window: bars above and below.
        let h = ((dw as u64 * sh as u64 + sw as u64 / 2) / sw as u64).clamp(1, dh as u64) as u32;
        (0, (dh - h) / 2, dw, h)
    } else {
        let w = ((dh as u64 * sw as u64 + sh as u64 / 2) / sh as u64).clamp(1, dw as u64) as u32;
        ((dw - w) / 2, 0, w, dh)
    }
}

/// The window's area the title's frame fills (its output's shape; pixels; None without a window).
pub fn area() -> Option<(u32, u32)> {
    if !active() {
        return None;
    }
    let (w, h) = (super::window::CLIENT_W.load(Relaxed), super::window::CLIENT_H.load(Relaxed));
    if w < 64 || h < 64 {
        return None;
    }
    let (ow, oh) = crate::dispmode::output_size();
    let (_, _, fw, fh) = fit(ow, oh, w, h);
    Some((fw, fh))
}

/// The presenter's status line.
pub fn stats_line() -> String {
    #[cfg(gpu_vulkan)]
    return super::vk::present::stats_line();
    #[cfg(gpu_metal)]
    return super::present_metal::stats_line();
}

pub fn reset_stats() {
    #[cfg(gpu_vulkan)]
    super::vk::present::reset_stats();
    #[cfg(gpu_metal)]
    super::present_metal::reset_stats();
}

/// Status part: presents without a window.
pub fn hidden_line() -> String {
    #[cfg(gpu_vulkan)]
    return super::vk::present::hidden_line();
    #[cfg(gpu_metal)]
    return String::new();
}

/// The next presented frame is saved as a screenshot.
pub fn shot_next() {
    #[cfg(gpu_vulkan)]
    super::vk::present::shot_next();
    #[cfg(gpu_metal)]
    super::present_metal::shot_next();
}

/// A depth-tested draw's viewport, for the frame watch's scene size.
#[inline]
pub fn note_viewport(_w: f32, _h: f32) {
    #[cfg(gpu_vulkan)]
    super::vk::framewatch::note_viewport(_w, _h);
}

/// The frame watch (`vk::framewatch`: the presented frames compared as they go; Vulkan only).
pub fn watch(on: bool) {
    #[cfg(gpu_vulkan)]
    super::vk::framewatch::ON.store(on, Relaxed);
    #[cfg(gpu_metal)]
    let _ = on;
}

/// The guest flip the presented frame shows (the frame watch's).
pub fn shown_flip(n: u64) {
    #[cfg(gpu_vulkan)]
    super::vk::framewatch::SHOWN_FLIP.store(n, Relaxed);
    #[cfg(gpu_metal)]
    let _ = n;
}

pub fn watch_line() -> String {
    #[cfg(gpu_vulkan)]
    return super::vk::framewatch::line();
    #[cfg(gpu_metal)]
    return String::new();
}

/// The presenter's sharpening amount (PC tab Sharpness; 0: off), f32 bits.
pub static SHARPEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
