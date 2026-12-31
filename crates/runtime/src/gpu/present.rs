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
/// `shown_as`: the format its bits are shown in, where that is another ([`shown_format`]).
pub fn image(image: hal::Image, format: hal::Format, width: u32, height: u32, hdr: bool, buffer: u64, shown_as: Option<hal::Format>) {
    #[cfg(gpu_vulkan)]
    {
        let shown_as = shown_as.map(hal::vulkan::format);
        super::vk::present::present(super::vk::present::Source::Image { image, format: hal::vulkan::format(format), shown_as, layout: ash::vk::ImageLayout::GENERAL, width, height, hdr, buffer });
    }
    #[cfg(gpu_metal)]
    super::present_metal::image(image, format, width, height, hdr, buffer, shown_as.is_some() && swapped_order(format, Some(true)).or(swapped_order(format, Some(false))) == shown_as);
}

/// The format holding the image's bits in the display buffer's channel order, where that differs
/// from the image's own: the display shows red from the high bits (`red_high`, the registered
/// pixel format's ARGB) while the image's format has it in the low ones, or the other way round.
/// Madden 27 registers ARGB 10-bit buffers and writes them through BGRA-ordered T#s of
/// A2B10G10R10 (memory's blue in the low bits): shown as the image's own format, red and blue
/// traded places on the whole frame.
pub fn swapped_order(format: hal::Format, red_high: Option<bool>) -> Option<hal::Format> {
    use hal::Format as F;
    let (image_red_high, other) = match format {
        F::R8G8B8A8_UNORM => (false, F::B8G8R8A8_UNORM),
        F::R8G8B8A8_SRGB => (false, F::B8G8R8A8_SRGB),
        F::A2B10G10R10_UNORM_PACK32 => (false, F::A2R10G10B10_UNORM_PACK32),
        F::B8G8R8A8_UNORM => (true, F::R8G8B8A8_UNORM),
        F::B8G8R8A8_SRGB => (true, F::R8G8B8A8_SRGB),
        F::A2R10G10B10_UNORM_PACK32 => (true, F::A2B10G10R10_UNORM_PACK32),
        _ => return None,
    };
    (red_high? != image_red_high).then_some(other)
}

/// The format a display buffer's bits are shown in, where that is not the image's own `format`:
/// the one the title last drew it in (`drawn`, where another), in the channel order of the
/// `registered` format. The image's own is only that of whatever used the memory first. Seen as
/// integers first, and not drawn in a format that can be shown, the registered format holds
/// (Silent Hill: one of its two display buffers was first bound as 2_10_10_10 UINT, and every other
/// frame was shown through that, `tune show_registered`).
pub fn shown_format(format: hal::Format, drawn: Option<hal::Format>, registered: Option<hal::Format>) -> Option<hal::Format> {
    use hal::Format as F;
    // (Only of 10 bits is the order taken from the registration: `videoout::display_format`.)
    let red_high = match registered {
        Some(F::A2B10G10R10_UNORM_PACK32) => Some(false),
        Some(F::A2R10G10B10_UNORM_PACK32) => Some(true),
        _ => None,
    };
    if !super::tune::show_registered() {
        return swapped_order(format, red_high);
    }
    let integers = |f: hal::Format| matches!(super::images::clear_ones(f, false, false), hal::ClearColor::Uint(_) | hal::ClearColor::Sint(_));
    let used = [drawn, Some(format), registered].into_iter().flatten().find(|&f| !integers(f) && super::images::view_compatible(format, f))?;
    let shown = swapped_order(used, red_high).unwrap_or(used);
    // (The presenter shows the stored values of an sRGB frame by itself.)
    let stored = |f| match f {
        F::R8G8B8A8_SRGB => F::R8G8B8A8_UNORM,
        F::B8G8R8A8_SRGB => F::B8G8R8A8_UNORM,
        f => f,
    };
    (stored(shown) != stored(format)).then_some(shown)
}

/// Shows 8-bit `data` (`width`x`height`; BGRA).
pub fn pixels(data: Vec<u8>, width: u32, height: u32) {
    #[cfg(gpu_vulkan)]
    super::vk::present::present(super::vk::present::Source::Pixels { data, width, height });
    #[cfg(gpu_metal)]
    super::present_metal::pixels(data, width, height);
}

/// Resolves a guest display buffer in the backend, retaining the existing image-selection
/// diagnostics and black fallback. Query the guest registration at the same points as before:
/// the buffer's size before image lookup (or before the fallback), HDR only for a rendered image.
pub fn guest_buffer(buffer: u64, registered_size: impl Fn() -> Option<(u32, u32)>, hdr: impl FnOnce() -> bool, registered: impl FnOnce() -> Option<hal::Format>) {
    if !ready() {
        return;
    }
    if super::exec::enabled() {
        let size = registered_size();
        if let Some(super::images::Rendered { image, format, drawn, width, height }) = super::images::with(|im| im.rendered_at(buffer, size)) {
            let shown_as = shown_format(format, drawn, registered());
            static LAST: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
            let id = hal::AsRaw::as_raw(image);
            let changed = {
                let mut last = LAST.lock();
                match last.iter_mut().find(|(a, _)| *a == buffer) {
                    Some(e) if e.1 == id => false,
                    Some(e) => {
                        e.1 = id;
                        true
                    }
                    None => {
                        last.push((buffer, id));
                        true
                    }
                }
            };
            if changed {
                let all = super::images::with(|im| im.at_base_report(buffer));
                crate::info!("present: buffer {buffer:#x} shows {format:?} {width}x{height}{} (registered {size:?}); images there: {all}", shown_as.map_or(String::new(), |f| format!(" as {f:?}")));
            }
            self::image(image, format, width, height, hdr(), buffer, shown_as);
            return;
        }
    }
    let (w, h) = registered_size()
        .map(|(w, h)| (w.clamp(1, 8192), h.clamp(1, 8192)))
        .unwrap_or((1920, 1080));
    pixels(vec![0u8; (w * h * 4) as usize], w, h);
}

/// Captured display pixels, with the backend format kept private until conversion on the
/// screenshot writer thread.
pub(crate) struct DisplayReadback {
    raw: Vec<u8>,
    format: hal::Format,
    width: u32,
    height: u32,
}

impl DisplayReadback {
    pub(crate) fn rgba8(self, hdr: bool) -> Result<(Vec<u8>, u32, u32), String> {
        let Self { raw, format, width, height } = self;
        // HDR10 as the display shows it; other buffers opaque, since display alpha is not shown.
        let rgba = if hdr { super::images::hdr10_to_srgb8(format, &raw) } else { None }.or_else(|| {
            super::images::to_rgba8(format, &raw).map(|mut v| {
                v.chunks_exact_mut(4).for_each(|p| p[3] = 255);
                v
            })
        });
        rgba.map(|rgba| (rgba, width, height)).ok_or_else(|| format!("no RGBA8 conversion for {format:?}"))
    }
}

pub(crate) fn read_guest_buffer(buffer: u64, registered_size: impl FnOnce() -> Option<(u32, u32)>, registered: Option<hal::Format>) -> Result<DisplayReadback, String> {
    if !ready() || !super::exec::enabled() {
        return Err("GPU execution is off (DS_GPU=1 renders frames)".into());
    }
    super::images::with(|im| {
        let super::images::Rendered { image, format, drawn, width, height } = im.rendered_at(buffer, registered_size()).ok_or("nothing was rendered to the buffer")?;
        let raw = im.read_back(image, format, width, height)?;
        // (Converted as the display shows it, `guest_buffer`.)
        let format = shown_format(format, drawn, registered).unwrap_or(format);
        Ok(DisplayReadback { raw, format, width, height })
    })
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

/// A depth-tested draw's viewport: the size a title with dynamic resolution draws its scene at (its
/// targets keep the largest size, so they do not tell).
#[inline]
pub fn note_viewport(w: f32, h: f32) {
    #[cfg(gpu_vulkan)]
    super::vk::framewatch::note_viewport(w, h);
    if SIZES_ON.load(Relaxed) && is_scene(w, h) {
        *SIZES.lock().entry((w as u32, h.abs() as u32)).or_default() += 1;
    }
}

/// Whether a viewport has a picture's shape (not a shadow map's or a probe's).
pub(super) fn is_scene(w: f32, h: f32) -> bool {
    let h = h.abs();
    w >= 640.0 && h > 0.0 && (w / h - 16.0 / 9.0).abs() < 0.02
}

#[test]
fn only_picture_shaped_viewports_tell_the_scene_size() {
    assert!(is_scene(1280.0, 720.0) && is_scene(2304.0, -1296.0) && is_scene(1534.0, 863.0));
    assert!(!is_scene(2048.0, 2048.0) && !is_scene(320.0, 180.0) && !is_scene(1280.0, 0.0));
}

/// The sizes the scene's draws had while they are counted, with how many draws each.
static SIZES: parking_lot::Mutex<std::collections::BTreeMap<(u32, u32), u64>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());
static SIZES_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Counts the scene's sizes from now on, or no longer; what was counted: the draws' mean pixels
/// and the sizes most of them had. Speeds of a title with dynamic resolution compare only with it.
pub fn scene_sizes(on: bool) -> String {
    SIZES_ON.store(on, Relaxed);
    let sizes = std::mem::take(&mut *SIZES.lock());
    let draws: u64 = sizes.values().sum();
    if draws == 0 {
        return "no scene draws".into();
    }
    let pixels: f64 = sizes.iter().map(|(&(w, h), &n)| w as f64 * h as f64 * n as f64).sum();
    let mut most: Vec<_> = sizes.into_iter().collect();
    most.sort_by_key(|s| std::cmp::Reverse(s.1));
    let most: Vec<String> = most.iter().take(4).map(|((w, h), n)| format!("{w}x{h} {}%", n * 100 / draws)).collect();
    format!("scene {:.2} Mpixel ({})", pixels / draws as f64 / 1e6, most.join(", "))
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

#[cfg(test)]
#[test]
fn a_frame_is_shown_in_the_format_it_was_drawn_in() {
    use hal::Format as F;
    let (argb, abgr, ints) = (F::A2R10G10B10_UNORM_PACK32, F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32);
    // First seen as integers: drawn since, or written by programs only (the registration's).
    assert_eq!(shown_format(ints, Some(argb), Some(argb)), Some(argb));
    assert_eq!(shown_format(ints, None, Some(argb)), Some(argb));
    assert_eq!(shown_format(ints, Some(F::R32_UINT), Some(abgr)), Some(abgr));
    assert_eq!(shown_format(ints, None, Some(F::B8G8R8A8_UNORM)), Some(F::B8G8R8A8_UNORM));
    // Nothing known of it, or of another texel size: as it is.
    assert_eq!(shown_format(ints, None, None), None);
    assert_eq!(shown_format(F::R16G16B16A16_UINT, None, Some(argb)), None);
    // Everything else as before: its own format, the registered order of 10-bit buffers only.
    assert_eq!(shown_format(argb, None, Some(argb)), None);
    assert_eq!(shown_format(abgr, None, Some(argb)), Some(argb));
    assert_eq!(shown_format(F::R16G16B16A16_SFLOAT, None, Some(argb)), None);
    assert_eq!(shown_format(F::R8G8B8A8_UNORM, Some(F::R8G8B8A8_SRGB), Some(F::B8G8R8A8_UNORM)), None);
    assert_eq!(shown_format(F::R8G8B8A8_SRGB, None, Some(argb)), Some(F::B8G8R8A8_SRGB));
}
