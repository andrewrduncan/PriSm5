//! The display settings PriSm5 OS chooses before a start: what PriSm5 does with the finished
//! picture on this screen (window mode, the screen's refresh rate, frame rate limit, sharpening,
//! texture memory). They are every game's defaults; the game's panel changes the same values while
//! it runs. Kept where the runtime reads them: `Setting_PC_<id> = <n>` lines in pcsettings.txt
//! (`Paths::settings_file`) and the fullscreen display mode in display.txt
//! (`Paths::display_file`, `dsconfig::display`).
//!
//! The keys, option values and defaults are the runtime's catalog's
//! (`crates/runtime/src/pcsettings/mod.rs`: `items`, `graphics_items`, `SHARPNESS`) and must stay
//! in step with it. Both files are global: one set of settings for every game.

use dsconfig::display::Choice;
use dsconfig::paths::Paths;
use std::path::{Path, PathBuf};

/// A setting's key in pcsettings.txt.
pub fn key(id: &str) -> String {
    format!("Setting_PC_{id}")
}

/// A setting's value as written in pcsettings.txt (None: unset, the runtime's default).
pub fn read_value(path: &Path, id: &str) -> Option<u32> {
    let k = key(id);
    dsconfig::paths::read_kv(path).into_iter().find(|(x, _)| *x == k).and_then(|(_, v)| v.parse::<i64>().ok()).map(|v| v as u32)
}

/// Sets settings in pcsettings.txt; its other lines (other settings, comments) are kept as they
/// are.
pub fn set_values(path: &Path, values: &[(&str, u32)]) -> std::io::Result<()> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|_| "# PriSm5 settings (the window's Settings and the setup app); written by the port\n".into());
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for (id, v) in values {
        let k = key(id);
        let line = format!("{k} = {v}");
        match lines.iter().position(|l| !l.trim_start().starts_with('#') && l.split_once('=').is_some_and(|(x, _)| x.trim() == k)) {
            Some(i) => lines[i] = line,
            None => lines.push(line),
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, lines.join("\n") + "\n")
}

// Window Mode (`WindowMode`).
pub const WINDOWED: u32 = 0;
pub const BORDERLESS: u32 = 1;
pub const EXCLUSIVE: u32 = 2;

/// The window modes offered on this system (value, label). The runtime changes the display's
/// mode for exclusive fullscreen on Windows only; elsewhere fullscreen is the desktop's mode.
pub fn window_modes() -> &'static [(u32, &'static str)] {
    if cfg!(windows) {
        &[(WINDOWED, "Windowed"), (BORDERLESS, "Borderless fullscreen"), (EXCLUSIVE, "Fullscreen (sets the display's mode)")]
    } else {
        &[(WINDOWED, "Windowed"), (BORDERLESS, "Fullscreen")]
    }
}

/// The Frame Rate Limit (`FrameRateLimit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCap {
    Fps30 = 0,
    Fps60 = 1,
    Uncapped = 2,
    /// The runtime keeps 60 where the computer holds it and 30 where it does not, for even
    /// frame pacing (the runtime's `framecap`).
    Automatic = 3,
}

impl FrameCap {
    pub const ALL: [FrameCap; 4] = [FrameCap::Fps30, FrameCap::Fps60, FrameCap::Uncapped, FrameCap::Automatic];

    pub fn from_value(v: u32) -> FrameCap {
        match v {
            0 => FrameCap::Fps30,
            2 => FrameCap::Uncapped,
            3 => FrameCap::Automatic,
            _ => FrameCap::Fps60,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FrameCap::Fps30 => "30 fps",
            FrameCap::Fps60 => "60 fps (the game's own)",
            FrameCap::Uncapped => "Uncapped",
            FrameCap::Automatic => "Automatic",
        }
    }
}

/// Sharpening's options (`Sharpness`, the runtime's `SHARPNESS`): off, then 25% to 100%.
pub const SHARPNESS: [&str; 5] = ["Off", "25%", "50%", "75%", "100%"];
/// Texture memory's options (`TextureMemory`, the runtime's `gpu::images::MIP_DROP`).
pub const TEXTURE_MEMORY: [&str; 3] = ["Full", "Reduced", "Low"];

/// The settings this module keeps: what PriSm5 does with the finished picture on this screen,
/// one set for every game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub window_mode: u32,
    pub frame_cap: FrameCap,
    /// Sharpening: an index into `SHARPNESS`.
    pub sharpness: u32,
    /// Texture memory: an index into `TEXTURE_MEMORY`.
    pub texture_memory: u32,
    /// display.txt: the monitor and the screen's refresh rate (exclusive fullscreen, Windows).
    pub display: Choice,
}

impl Default for Settings {
    /// The runtime's defaults.
    fn default() -> Settings {
        Settings { window_mode: WINDOWED, frame_cap: FrameCap::Fps60, sharpness: 0, texture_memory: 0, display: Choice::default() }
    }
}

/// Settings PriSm5 no longer offers (render size, upscaler, the upscaling mode): what an older
/// version kept for them is left in pcsettings.txt, never read (the runtime's store ignores them
/// too), so every game starts at its own render size and anti-aliasing.
pub const RETIRED: [&str; 3] = ["RenderScale", "AntiAliasing", "UpscaleMode"];

impl Settings {
    pub fn load(paths: &Paths) -> Settings {
        let f = paths.settings_file();
        let d = Settings::default();
        Settings {
            window_mode: read_value(&f, "WindowMode").unwrap_or(d.window_mode),
            frame_cap: read_value(&f, "FrameRateLimit").map_or(d.frame_cap, FrameCap::from_value),
            sharpness: read_value(&f, "Sharpness").filter(|v| (*v as usize) < SHARPNESS.len()).unwrap_or(d.sharpness),
            texture_memory: read_value(&f, "TextureMemory").filter(|v| (*v as usize) < TEXTURE_MEMORY.len()).unwrap_or(d.texture_memory),
            display: dsconfig::display::read_choice(&paths.display_file()),
        }
    }

    /// Writes the settings (pcsettings.txt's other lines kept), and display.txt when it changed.
    pub fn save(&self, paths: &Paths) -> std::io::Result<()> {
        set_values(
            &paths.settings_file(),
            &[("WindowMode", self.window_mode), ("FrameRateLimit", self.frame_cap as u32), ("Sharpness", self.sharpness), ("TextureMemory", self.texture_memory)],
        )?;
        if dsconfig::display::read_choice(&paths.display_file()) != self.display {
            dsconfig::display::write_choice(&paths.display_file(), &self.display)?;
        }
        Ok(())
    }
}

/// The files Reset settings sets aside: the PC settings, display choices, key bindings, audio
/// device and advanced settings.
pub fn reset_files(paths: &Paths) -> Vec<PathBuf> {
    vec![paths.settings_file(), paths.display_file(), paths.controls_file(), paths.user.join("audio-device.txt"), paths.advanced_file()]
}

/// Reset settings: each of `reset_files` there is renamed to `<name>.bak` (an older .bak
/// replaced), so the game starts with its defaults; the game folder, saves and shaders stay.
/// Returns the files that could not be set aside, with why.
pub fn reset(paths: &Paths) -> Vec<String> {
    let mut failed = Vec::new();
    for f in reset_files(paths).iter().filter(|f| f.exists()) {
        let mut b = f.clone().into_os_string();
        b.push(".bak");
        if let Err(e) = std::fs::rename(f, PathBuf::from(b)) {
            failed.push(format!("{}: {e}", f.display()));
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsconfig::paths::Layout;

    fn temp_paths(name: &str) -> (Paths, PathBuf) {
        let tmp = std::env::temp_dir().join(format!("setup-core-settings-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        (Paths { layout: Layout::Portable, exe_dir: tmp.clone(), user: tmp.clone(), cache: tmp.clone(), root: None }, tmp)
    }

    #[test]
    fn defaults_without_files() {
        let (p, tmp) = temp_paths("defaults");
        assert_eq!(Settings::load(&p), Settings::default());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn round_trip_keeps_other_lines() {
        let (p, tmp) = temp_paths("roundtrip");
        std::fs::write(p.settings_file(), "# comment\nSetting_PC_Bloom = 0\nSetting_PC_FrameRateLimit = 1\n").unwrap();
        let mut s = Settings::load(&p);
        s.window_mode = BORDERLESS;
        s.frame_cap = FrameCap::Automatic;
        s.sharpness = 2;
        s.texture_memory = 1;
        s.display.hz = 120;
        s.save(&p).unwrap();
        assert_eq!(Settings::load(&p), s);
        let text = std::fs::read_to_string(p.settings_file()).unwrap();
        assert!(text.starts_with("# comment\nSetting_PC_Bloom = 0\nSetting_PC_FrameRateLimit = 3\n"), "{text}");
        assert!(text.contains("Setting_PC_Sharpness = 2\n") && text.contains("Setting_PC_TextureMemory = 1\n") && text.contains("Setting_PC_WindowMode = 1\n"));
        assert_eq!(read_value(&p.settings_file(), "Bloom"), Some(0));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// An older version's render size, upscaler and output resolution: not read, the file's lines
    /// all kept; the screen's refresh rate still read.
    #[test]
    fn retired_settings_are_ignored() {
        let (p, tmp) = temp_paths("retired");
        let old = "# PriSm5 settings\nSetting_PC_RenderScale = 4\nSetting_PC_AntiAliasing = 3\nSetting_PC_UpscaleMode = 3\nSetting_PC_Bloom = 0\nSetting_PC_WindowMode = 2\n";
        std::fs::write(p.settings_file(), old).unwrap();
        std::fs::write(p.display_file(), "monitor=\\\\.\\DISPLAY2\nresolution=1280x720\nrefresh=144\n").unwrap();
        let s = Settings::load(&p);
        assert_eq!((s.window_mode, s.display.hz, s.display.monitor.as_str()), (EXCLUSIVE, 144, "\\\\.\\DISPLAY2"));
        s.save(&p).unwrap();
        let text = std::fs::read_to_string(p.settings_file()).unwrap();
        for line in old.lines() {
            assert!(text.lines().any(|l| l == line || l.split('=').next() == line.split('=').next()), "{line} lost: {text}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reset_sets_files_aside() {
        let (p, tmp) = temp_paths("reset");
        std::fs::write(p.settings_file(), "Setting_PC_WindowMode = 2\n").unwrap();
        std::fs::write(p.display_file(), "resolution=1920x1080\n").unwrap();
        assert!(reset(&p).is_empty());
        assert!(!p.settings_file().exists() && tmp.join("pcsettings.txt.bak").is_file() && tmp.join("display.txt.bak").is_file());
        assert_eq!(Settings::load(&p), Settings::default());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
