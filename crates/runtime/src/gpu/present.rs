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
    capture_upload(&data, width, height);
    #[cfg(gpu_vulkan)]
    super::vk::present::present(super::vk::present::Source::Pixels { data, width, height });
    #[cfg(gpu_metal)]
    super::present_metal::pixels(data, width, height);
}

/// Resolves a guest display buffer in the backend, retaining the existing image-selection
/// diagnostics and black fallback. Query the guest registration at the same points as before:
/// the buffer's size before image lookup (or before the fallback), HDR only for a rendered image.
pub fn guest_buffer(buffer: u64, registered_size: impl Fn() -> Option<(u32, u32)>, hdr: impl FnOnce() -> bool) {
    if !ready() {
        return;
    }
    if super::exec::enabled() {
        let size = registered_size();
        if let Some((image, format, width, height)) = super::images::with(|im| im.rendered_at(buffer, size)) {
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
                crate::info!("present: buffer {buffer:#x} shows {format:?} {width}x{height} (registered {size:?}); images there: {all}");
            }
            self::image(image, format, width, height, hdr(), buffer);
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

// Native present synchronously hands its final BGRA upload to pixels() on the
// vblank thread. Capture just that call, after scaling and display conversion,
// before overlays. No previous frame is retained or guest memory reread.
enum NativeShot {
    Idle,
    Requested,
    Captured(DisplayReadback),
}

thread_local! {
    static NATIVE_SHOT: std::cell::RefCell<NativeShot> = const { std::cell::RefCell::new(NativeShot::Idle) };
}

pub(crate) fn read_native_flip(present: impl FnOnce()) -> Result<DisplayReadback, String> {
    NATIVE_SHOT.set(NativeShot::Requested);
    present();
    match NATIVE_SHOT.replace(NativeShot::Idle) {
        NativeShot::Captured(frame) => Ok(frame),
        _ => Err("no native pixels for this flip".into()),
    }
}

fn capture_upload(data: &[u8], width: u32, height: u32) {
    NATIVE_SHOT.with_borrow_mut(|slot| {
        if matches!(slot, NativeShot::Requested) {
            let bytes = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4));
            if bytes == Some(data.len()) && !data.is_empty() {
                *slot = NativeShot::Captured(DisplayReadback {
                    raw: data.to_vec(), format: hal::Format::B8G8R8A8_SRGB, width, height,
                });
            }
        }
    });
}

#[test]
fn native_shot_is_the_current_upload_only() {
    let mut upload = [9, 40, 230, 0, 66, 55, 44, 7];
    capture_upload(&upload, 2, 1);
    assert!(read_native_flip(|| {}).is_err());
    let frame = read_native_flip(|| capture_upload(&upload, 2, 1)).unwrap();
    upload.fill(0);
    assert_eq!(frame.rgba8(false).unwrap(), (vec![230, 40, 9, 255, 44, 55, 66, 255], 2, 1));
    assert!(read_native_flip(|| {}).is_err());
    assert!(read_native_flip(|| capture_upload(&upload, 2, 2)).is_err());
}

pub(crate) fn read_guest_buffer(buffer: u64, registered_size: impl FnOnce() -> Option<(u32, u32)>) -> Result<DisplayReadback, String> {
    if !ready() || !super::exec::enabled() {
        return Err("GPU execution is off (DS_GPU=1 renders frames)".into());
    }
    super::images::with(|im| {
        let (image, format, width, height) = im.rendered_at(buffer, registered_size()).ok_or("nothing was rendered to the buffer")?;
        let raw = im.read_back(image, format, width, height)?;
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
