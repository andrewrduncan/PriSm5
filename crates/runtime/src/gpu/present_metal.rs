//! The Metal backend's presenter, as `gpu::present` calls it: frames into the window's
//! `CAMetalLayer` (`hal::metal::present` does the work and documents it).

use super::hal;

/// The Metal device is open (frames can be presented, images exist).
pub fn ready() -> bool {
    <hal::B as hal::Backend>::ready()
}

/// Shows `image` (`format`, `width`x`height`), the display buffer at guest `_buffer`; `hdr`:
/// PQ-encoded BT.2020.
pub fn image(image: hal::Image, format: hal::Format, width: u32, height: u32, hdr: bool, _buffer: u64) {
    hal::metal::present::image(image, format, width, height, hdr);
}

/// Shows RGBA8 `data` (`width`x`height`).
pub fn pixels(data: Vec<u8>, width: u32, height: u32) {
    hal::metal::present::pixels(&data, width, height);
}
