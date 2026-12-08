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
    format!("    presenter (Metal): {} frames\n", FRAMES.load(Relaxed))
}

pub fn reset_stats() {}

pub fn shot_next() {}
