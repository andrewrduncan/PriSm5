//! Monitors and display modes as Windows lists them, and the display choices kept in
//! display.txt (`paths::Paths::display_file`): shared by the runtime (the game panel's Monitor and
//! Refresh Rate, exclusive fullscreen) and PriSm5 OS (its Display page, before a start).
//! display.txt: `monitor=<GDI device name>` (empty: the primary monitor) and `refresh=<Hz>` (0:
//! the desktop's rate). A `resolution=` line an older version wrote is never read: every game runs
//! at the desktop's resolution (the Output resolution setting is gone; whoever chose one could no
//! longer change it back).

use std::path::Path;

/// A monitor as Windows lists it now.
#[derive(Clone, Debug, Default)]
pub struct Monitor {
    /// The GDI device name (`\\.\DISPLAY1`).
    pub device: String,
    /// The monitor's own name (its EDID's), else the device name.
    pub name: String,
    /// Its area on the desktop: left, top, right, bottom.
    pub rect: [i32; 4],
    pub primary: bool,
    /// Windows' HDR (advanced color) supported and turned on for it.
    pub hdr_supported: bool,
    pub hdr_on: bool,
    /// The brightness Windows gives SDR content on it in HDR mode, in nits (80 by default).
    pub sdr_white_nits: f32,
}

/// A display mode (32 bits per pixel, not interlaced).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mode {
    pub w: u32,
    pub h: u32,
    pub hz: u32,
}

#[cfg(windows)]
#[path = "display/windows.rs"]
mod host;
#[cfg(unix)]
#[path = "display/linux.rs"]
mod host;
pub use host::*;

/// The display choices (display.txt).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    /// The monitor's GDI device name (empty: the primary).
    pub monitor: String,
    /// The fullscreen refresh rate in Hz (0: automatic).
    pub hz: u32,
}

/// Reads display.txt (missing or unreadable: the defaults).
pub fn read_choice(path: &Path) -> Choice {
    let mut c = Choice::default();
    for (k, v) in crate::paths::read_kv(path) {
        match k.as_str() {
            "monitor" => c.monitor = v,
            "refresh" => c.hz = v.parse().unwrap_or(0),
            _ => {}
        }
    }
    c
}

/// Writes display.txt.
pub fn write_choice(path: &Path, c: &Choice) -> std::io::Result<()> {
    std::fs::write(path, format!("# Display choices (the Monitor and the screen's Refresh Rate); written by PriSm5\nmonitor={}\nrefresh={}\n", c.monitor, c.hz))
}
