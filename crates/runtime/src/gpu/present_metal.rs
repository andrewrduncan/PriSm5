//! The Metal backend's presenter: frames into a `CAMetalLayer` on the SDL window.
//!
//! In bring-up: no layer yet, so frames are counted and dropped.

use super::hal;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static FRAMES: AtomicU64 = AtomicU64::new(0);

pub fn ready() -> bool {
    false
}

pub fn image(_image: hal::Image, _format: hal::Format, _width: u32, _height: u32, _hdr: bool, _buffer: u64) {
    FRAMES.fetch_add(1, Relaxed);
}

pub fn pixels(_data: Vec<u8>, _width: u32, _height: u32) {
    FRAMES.fetch_add(1, Relaxed);
}
