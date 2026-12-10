//! The game's settings that the setup app chooses before a start: the "translation variables"
//! (window mode, output and render resolution, anti-aliasing or upscaler, frame rate cap). They
//! are the game's defaults; the game window's Advanced Settings changes the same values while
//! it runs. Kept where the runtime reads them: `Setting_PC_<id> = <n>` lines in pcsettings.txt
//! (`Paths::settings_file`) and the fullscreen display mode in display.txt
//! (`Paths::display_file`, `dsconfig::display`).
//!
//! The keys, option values and defaults are the runtime's catalog's
//! (`crates/runtime/src/pcsettings/mod.rs`: `items`, `RENDER_SCALES`, `UPSCALE_FACTORS`, the
//! `AA_*` codes) and must stay in step with it. Both files are global today: one set of
//! settings for every game.
//!
//! The Win32 launcher's Display page reads and writes the same lines through `read_value` and
//! `set_values`.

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

/// Anti-Aliasing's codes (`AntiAliasing`; the runtime's `AA_*`).
pub const AA_TAA: u32 = 0;
pub const AA_OFF: u32 = 1;
pub const AA_DLSS: u32 = 2;
pub const AA_FSR: u32 = 3;
pub const AA_XESS: u32 = 4;
pub const AA_METALFX: u32 = 5;

/// Whether an Anti-Aliasing code is an upscaler (the render size then follows the Upscaling
/// mode, not the Render Scale).
pub fn is_upscaler(aa: u32) -> bool {
    aa >= AA_DLSS
}

/// The upscalers PriSm5 has on this system (code, name). Windows: DLSS (NVIDIA RTX cards, the
/// player's own nvngx_dlss.dll), FSR and XeSS; macOS: MetalFX; Linux: none yet.
pub fn upscalers() -> &'static [(u32, &'static str)] {
    if cfg!(windows) {
        &[(AA_DLSS, "DLSS"), (AA_FSR, "FSR"), (AA_XESS, "XeSS")]
    } else if cfg!(target_os = "macos") {
        &[(AA_METALFX, "MetalFX")]
    } else {
        &[]
    }
}

/// The Anti-Aliasing / upscaler choices on this system (code, label).
pub fn anti_aliasing() -> Vec<(u32, String)> {
    let mut v = vec![(AA_TAA, "None: the game's own anti-aliasing (TAA)".to_string()), (AA_OFF, "None, and no anti-aliasing".to_string())];
    v.extend(upscalers().iter().map(|(c, n)| (*c, n.to_string())));
    v
}

/// Render Scale's percentages, options 1-9 (option 0: the game's own render size).
pub const RENDER_SCALES: [u32; 9] = [50, 60, 67, 75, 85, 100, 125, 150, 200];
/// Upscaling's modes (option, name, the output's size over the render size per side x100).
pub const UPSCALE_MODES: [(&str, u32); 5] = [("Native AA", 100), ("Quality", 150), ("Balanced", 172), ("Performance", 200), ("Ultra Performance", 300)];

/// The Frame Rate Limit (`FrameRateLimit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCap {
    Fps30 = 0,
    Fps60 = 1,
    Uncapped = 2,
    /// The runtime picks a cap the computer sustains (45 fps measured: capped at 30, for even
    /// frame pacing).
    ///
    /// TODO(frame-cap-automatic): the runtime's FrameRateLimit has options 0-2 and reads 3 as
    /// Uncapped (`pcsettings::apply`'s `.min(2)`) until it learns Automatic: a fourth option
    /// "Automatic" in its catalog and the measurement and cap in `apply`/`gpu::tune`. The value
    /// is stored now so that the choice is kept.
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

    /// Whether the runtime does what this choice says yet (see `Automatic`'s TODO).
    pub fn runtime_supports(self) -> bool {
        self != FrameCap::Automatic
    }
}

/// The settings this module keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub window_mode: u32,
    /// Render Scale: 0 the game's own render size, 1-9 `RENDER_SCALES`.
    pub render_scale: u32,
    /// Anti-Aliasing's code (`AA_*`).
    pub aa: u32,
    /// Upscaling: an index into `UPSCALE_MODES`.
    pub upscale_mode: u32,
    pub frame_cap: FrameCap,
    /// display.txt: the monitor, fullscreen resolution and refresh rate (exclusive fullscreen,
    /// Windows).
    pub display: Choice,
}

impl Default for Settings {
    /// The runtime's defaults.
    fn default() -> Settings {
        Settings { window_mode: WINDOWED, render_scale: 0, aa: AA_TAA, upscale_mode: 1, frame_cap: FrameCap::Fps60, display: Choice::default() }
    }
}

impl Settings {
    pub fn load(paths: &Paths) -> Settings {
        let f = paths.settings_file();
        let d = Settings::default();
        Settings {
            window_mode: read_value(&f, "WindowMode").unwrap_or(d.window_mode),
            render_scale: read_value(&f, "RenderScale").filter(|v| *v as usize <= RENDER_SCALES.len()).unwrap_or(d.render_scale),
            aa: read_value(&f, "AntiAliasing").unwrap_or(d.aa),
            upscale_mode: read_value(&f, "UpscaleMode").filter(|v| (*v as usize) < UPSCALE_MODES.len()).unwrap_or(d.upscale_mode),
            frame_cap: read_value(&f, "FrameRateLimit").map_or(d.frame_cap, FrameCap::from_value),
            display: dsconfig::display::read_choice(&paths.display_file()),
        }
    }

    /// Writes the settings (pcsettings.txt's other lines kept), and display.txt when it changed.
    pub fn save(&self, paths: &Paths) -> std::io::Result<()> {
        set_values(
            &paths.settings_file(),
            &[
                ("WindowMode", self.window_mode),
                ("RenderScale", self.render_scale),
                ("AntiAliasing", self.aa),
                ("UpscaleMode", self.upscale_mode),
                ("FrameRateLimit", self.frame_cap as u32),
            ],
        )?;
        if dsconfig::display::read_choice(&paths.display_file()) != self.display {
            dsconfig::display::write_choice(&paths.display_file(), &self.display)?;
        }
        Ok(())
    }
}

/// The game's own render size when Render Scale leaves it (the title's Visual Mode: Demon's Souls
/// renders 2560x1440 in its Performance mode).
pub const GAME_RENDER: (u32, u32) = (2560, 1440);
/// The largest render size the runtime makes targets for.
pub const MAX_RENDER: (u32, u32) = (3840, 2160);

/// The output size the game draws to on a screen of `screen` pixels: the fullscreen resolution
/// chosen for exclusive fullscreen (Windows), else the screen's (fullscreen) or about it (a
/// window), at most the runtime's 16:9 area.
pub fn output_size(s: &Settings, screen: (u32, u32)) -> (u32, u32) {
    match s.display.res {
        Some(r) if s.window_mode == EXCLUSIVE => r,
        _ => screen,
    }
}

/// `(w, h)`'s 16:9 area (the runtime's render sizes follow it).
fn area_16_9(w: u32, h: u32) -> (u32, u32) {
    if w * 9 >= h * 16 { (h * 16 / 9, h) } else { (w, w * 9 / 16) }
}

/// The render size for the settings at an output of `out` pixels (as `dispmode` makes it, give
/// or take its rounding): an upscaler's mode, else the Render Scale, else the game's own.
pub fn render_size(s: &Settings, out: (u32, u32)) -> (u32, u32) {
    let (w, h) = area_16_9(out.0, out.1);
    if is_upscaler(s.aa) {
        // (The upscaler's output: the screen's area, at most the game's own 3840x2160 output.)
        let h = h.min(MAX_RENDER.1);
        let f = UPSCALE_MODES.get(s.upscale_mode as usize).map_or(150, |m| m.1);
        let rh = ((h * 100).div_ceil(f).div_ceil(4) * 4).max(360);
        return ((rh * 16 / 9 + 2) / 4 * 4, rh);
    }
    match s.render_scale.checked_sub(1).and_then(|i| RENDER_SCALES.get(i as usize)) {
        None => GAME_RENDER,
        Some(p) => {
            let rh = (h * p / 100).min(MAX_RENDER.1);
            ((w * p / 100).min(MAX_RENDER.0) / 8 * 8, rh)
        }
    }
}

/// Settings suggested for this computer and screen, with the reasons in short lines.
#[derive(Clone, Debug)]
pub struct Suggestion {
    pub settings: Settings,
    pub why: Vec<String>,
}

/// Choices for this computer: fullscreen at the screen's own resolution; on a screen with more
/// lines than the game renders (1440), the system's upscaler at Quality (Windows: FSR, which
/// runs on every card; macOS: MetalFX), else the screen's own size with the game's anti-aliasing
/// (100% Render Scale, or the game's 1440 lines on a 1440p screen); the game's 60 fps. `screen`:
/// the display's size in pixels, when known. Settings not suggested keep `current`'s.
pub fn suggest(pc: &crate::pc::Pc, screen: Option<(u32, u32)>, current: &Settings) -> Suggestion {
    let mut s = current.clone();
    let mut why = Vec::new();
    s.window_mode = BORDERLESS;
    s.display.res = None;
    s.display.hz = 0;
    why.push("Fullscreen at the display's own resolution.".into());
    s.frame_cap = FrameCap::Fps60;
    why.push("60 fps, the game's own frame rate.".into());
    let lines = screen.map(|(w, h)| area_16_9(w, h).1);
    let upscaler = upscalers().iter().find(|(c, _)| if cfg!(windows) { *c == AA_FSR } else { true }).copied();
    match (lines, upscaler) {
        (Some(l), Some((code, name))) if l > GAME_RENDER.1 => {
            s.aa = code;
            s.upscale_mode = 1;
            s.render_scale = 0;
            why.push(format!("{name} at Quality: the picture on this display is {l} pixels tall, more than the 1440 the game renders, so {name} fills in the rest."));
            if cfg!(windows) {
                why.push("On an NVIDIA RTX card DLSS looks better than FSR.".into());
            }
        }
        (Some(l), _) if l < GAME_RENDER.1 => {
            s.aa = AA_TAA;
            s.render_scale = 6; // 100%
            why.push(format!("Render at the display's own {l} pixels tall (100%): fewer than the game's 1440, and faster."));
        }
        (Some(_), _) => {
            s.aa = AA_TAA;
            s.render_scale = 0;
            why.push(format!("The game's own render size ({} x {}), which suits this display.", GAME_RENDER.0, GAME_RENDER.1));
        }
        (None, _) => {
            s.aa = AA_TAA;
            s.render_scale = 0;
            why.push("The game's own render size (the display's size is not known).".into());
        }
    }
    if cfg!(target_os = "macos") && !pc.apple_silicon {
        why.push("An Intel Mac has not been tried: lower the render resolution if it runs slowly.".into());
    }
    Suggestion { settings: s, why }
}

/// The files Reset settings sets aside: the PC settings, display choices, key bindings and audio
/// device.
pub fn reset_files(paths: &Paths) -> Vec<PathBuf> {
    vec![paths.settings_file(), paths.display_file(), paths.controls_file(), paths.user.join("audio-device.txt")]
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
        s.aa = AA_FSR;
        s.upscale_mode = 3;
        s.render_scale = 4;
        s.frame_cap = FrameCap::Automatic;
        s.display.res = Some((2560, 1440));
        s.save(&p).unwrap();
        assert_eq!(Settings::load(&p), s);
        let text = std::fs::read_to_string(p.settings_file()).unwrap();
        assert!(text.starts_with("# comment\nSetting_PC_Bloom = 0\nSetting_PC_FrameRateLimit = 3\n"), "{text}");
        assert!(text.contains("Setting_PC_AntiAliasing = 3\n") && text.contains("Setting_PC_WindowMode = 1\n"));
        assert_eq!(read_value(&p.settings_file(), "Bloom"), Some(0));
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

    #[test]
    fn sizes() {
        let mut s = Settings::default();
        assert_eq!(render_size(&s, (3840, 2160)), GAME_RENDER);
        s.render_scale = 6;
        assert_eq!(render_size(&s, (1920, 1080)), (1920, 1080));
        s.render_scale = 4; // 75%
        assert_eq!(render_size(&s, (2560, 1440)), (1920, 1080));
        // (A 16:10 screen: its 16:9 area.)
        assert_eq!(render_size(&s, (2560, 1600)), (1920, 1080));
        s.aa = AA_FSR;
        s.upscale_mode = 1;
        assert_eq!(render_size(&s, (3840, 2160)), (2560, 1440));
        s.upscale_mode = 3;
        assert_eq!(render_size(&s, (3840, 2160)), (1920, 1080));
        // (Past 2160 lines the upscaler's output stays the game's 3840x2160.)
        s.upscale_mode = 1;
        assert_eq!(render_size(&s, (5120, 2880)), (2560, 1440));
        s.window_mode = EXCLUSIVE;
        s.display.res = Some((1920, 1080));
        assert_eq!(output_size(&s, (3840, 2160)), (1920, 1080));
        s.window_mode = BORDERLESS;
        assert_eq!(output_size(&s, (3840, 2160)), (3840, 2160));
    }

    #[test]
    fn suggestions_follow_the_screen() {
        let pc = crate::pc::Pc { memory: 32 << 30, threads: 16, apple_silicon: true, ..Default::default() };
        let cur = Settings::default();
        let s = suggest(&pc, Some((1920, 1080)), &cur).settings;
        assert_eq!((s.aa, s.render_scale, s.window_mode, s.frame_cap), (AA_TAA, 6, BORDERLESS, FrameCap::Fps60));
        let s = suggest(&pc, Some((2560, 1440)), &cur).settings;
        assert_eq!((s.aa, s.render_scale), (AA_TAA, 0));
        let s = suggest(&pc, Some((3840, 2160)), &cur).settings;
        match upscalers().first() {
            Some(_) => assert!(is_upscaler(s.aa) && s.upscale_mode == 1),
            None => assert_eq!((s.aa, s.render_scale), (AA_TAA, 0)),
        }
    }
}
