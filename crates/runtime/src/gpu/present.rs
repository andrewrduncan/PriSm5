//! Presenting a frame, as the core sees it: the backend's presenter shows a rendered image (or
//! pixels) in the game window.

use super::hal;

/// Whether the GPU device is open (frames can be presented, images exist).
pub fn ready() -> bool {
    #[cfg(gpu_vulkan)]
    return super::vk::try_ctx().is_some();
    #[cfg(gpu_metal)]
    return super::present_metal::ready();
}

/// Shows `image` (`format`, `width`x`height`, in the layout shaders use), the display buffer at
/// guest `buffer`; `hdr`: PQ-encoded BT.2020.
pub fn image(image: hal::Image, format: hal::Format, width: u32, height: u32, hdr: bool, buffer: u64) {
    #[cfg(gpu_vulkan)]
    super::vk::present::present(super::vk::present::Source::Image { image, format: hal::vulkan::format(format), layout: ash::vk::ImageLayout::GENERAL, width, height, hdr, buffer });
    #[cfg(gpu_metal)]
    super::present_metal::image(image, format, width, height, hdr, buffer);
}

/// Shows RGBA8 `data` (`width`x`height`).
pub fn pixels(data: Vec<u8>, width: u32, height: u32) {
    #[cfg(gpu_vulkan)]
    super::vk::present::present(super::vk::present::Source::Pixels { data, width, height });
    #[cfg(gpu_metal)]
    super::present_metal::pixels(data, width, height);
}
