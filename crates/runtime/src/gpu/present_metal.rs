//! The Metal backend's presenter, as `gpu::present` calls it: frames into the window's
//! `CAMetalLayer` (`hal::metal::present` does the work and documents it).

use super::hal;
use std::sync::atomic::Ordering::Relaxed;

/// The Metal device is open (frames can be presented, images exist).
pub fn ready() -> bool {
    <hal::B as hal::Backend>::ready()
}

/// Shows `image` (`format`, `width`x`height`), the display buffer at guest `_buffer`; `hdr`:
/// PQ-encoded BT.2020.
pub fn image(image: hal::Image, format: hal::Format, width: u32, height: u32, hdr: bool, _buffer: u64, swap_rb: bool) {
    hal::metal::present::image(image, format, width, height, hdr, swap_rb);
}

/// Shows RGBA8 `data` (`width`x`height`).
pub fn pixels(data: Vec<u8>, width: u32, height: u32) {
    hal::metal::present::pixels(&data, width, height);
}

static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Opens the presenter on the game window (main thread: makes the window and its Metal layer).
pub fn init(_title: &str) -> Result<(), String> {
    super::window::metal_layer()?;
    ACTIVE.store(true, Relaxed);
    Ok(())
}

pub fn active() -> bool {
    ACTIVE.load(Relaxed)
}

pub fn stats_line() -> String {
    let s = &hal::metal::present::STATS;
    format!("    presenter (Metal): {} presented, {} dropped, {} without a layer, {} out of view\n", s[0].load(Relaxed), s[1].load(Relaxed), s[2].load(Relaxed), s[3].load(Relaxed))
}

pub fn reset_stats() {}

pub fn shot_next() {}
