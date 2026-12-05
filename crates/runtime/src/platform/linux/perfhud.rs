//! The performance overlay (`crate::perfhud` on Windows: its sampler reads Windows' process
//! memory, NVML through its DLL, and draws with GDI) is not on Linux yet: the setting is kept and
//! reported, and no picture is ever drawn, so presentation is unchanged.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::Arc;

/// 0 Off, 1 Frame Rate, 2 Full (the setting as chosen; nothing is drawn on Linux).
pub static MODE: AtomicU8 = AtomicU8::new(0);

/// The overlay's picture (as on Windows; never made on Linux).
pub struct Picture {
    pub generation: u64,
    pub frame: u32,
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}

pub fn set_device(_vendor: u32, _uuid: [u8; 16]) {}

pub fn set_mode(mode: u8) {
    MODE.store(mode.min(2), Relaxed);
}

pub fn note_flip(_us: u64) {}

pub fn picture(_frame_h: u32, _hdr: bool) -> Option<Arc<Picture>> {
    None
}

pub fn status() -> String {
    format!("overlay {} (not drawn on Linux)", MODE.load(Relaxed))
}
