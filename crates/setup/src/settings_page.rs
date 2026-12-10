//! The Settings page: the defaults the game starts with (window mode, output and render
//! resolution, anti-aliasing or upscaler, frame rate cap), suggestions for this computer, and
//! Reset settings. Read and written through `setup_core::settings` (pcsettings.txt and
//! display.txt, the files the game reads), as soon as a choice changes. While the game runs it
//! owns those files: the page waits, and reads them again when the game ends.

use crate::app::App;
use eframe::egui;
use setup_core::settings::{self as st, FrameCap, Settings};

pub struct SettingsPage {
    pub settings: Settings,
    /// Windows: the monitors and the chosen one's fullscreen resolutions and rates.
    monitors: Vec<dsconfig::display::Monitor>,
    resolutions: Vec<(u32, u32)>,
    rates: Vec<u32>,
    /// Reset settings asked: its confirmation is shown.
    confirm_reset: bool,
}

impl SettingsPage {
    pub fn new(paths: &dsconfig::paths::Paths) -> SettingsPage {
        let mut p = SettingsPage { settings: Settings::load(paths), monitors: Vec::new(), resolutions: Vec::new(), rates: Vec::new(), confirm_reset: false };
        p.read_displays();
        p
    }

    /// Reads the files again (after the game ended, after a reset).
    pub fn reload(&mut self, paths: &dsconfig::paths::Paths) {
        self.settings = Settings::load(paths);
        self.read_displays();
    }

    /// The monitors and the chosen one's modes (Windows; the other systems list none).
    fn read_displays(&mut self) {
        self.monitors = dsconfig::display::monitors();
        self.resolutions.clear();
        self.rates.clear();
        if let Some(m) = self.monitor() {
            for md in dsconfig::display::modes(&m.device) {
                if !self.resolutions.contains(&(md.w, md.h)) {
                    self.resolutions.push((md.w, md.h));
                }
                if !self.rates.contains(&md.hz) {
                    self.rates.push(md.hz);
                }
            }
        }
        self.resolutions.sort_by(|a, b| b.cmp(a));
        self.rates.sort_by(|a, b| b.cmp(a));
    }

    /// The monitor the game shows on (display.txt's, else the primary).
    fn monitor(&self) -> Option<&dsconfig::display::Monitor> {
        let want = &self.settings.display.monitor;
        self.monitors.iter().find(|m| !want.is_empty() && m.device.eq_ignore_ascii_case(want)).or_else(|| self.monitors.iter().find(|m| m.primary)).or(self.monitors.first())
    }
}

/// The display's size in pixels: Windows' own mode for the game's monitor, else the one the
/// window is on as the window system reports it.
fn screen(page: &SettingsPage, ctx: &egui::Context) -> Option<(u32, u32)> {
    if let Some(m) = page.monitor().and_then(|m| dsconfig::display::current_mode(&m.device)) {
        return Some((m.w, m.h));
    }
    ctx.input(|i| {
        let v = i.viewport();
        let size = v.monitor_size?;
        let ppp = v.native_pixels_per_point.unwrap_or(1.0);
        let (w, h) = ((size.x * ppp).round() as u32, (size.y * ppp).round() as u32);
        (w > 0 && h > 0).then_some((w, h))
    })
}

fn size(s: (u32, u32)) -> String {
    format!("{} x {}", s.0, s.1)
}

/// A drop-down of `(value, label)` options; a value not among them (a file written elsewhere)
/// shows as itself. Returns whether the choice changed.
fn choice(ui: &mut egui::Ui, id: &str, value: &mut u32, options: &[(u32, String)], unknown: impl Fn(u32) -> String) -> bool {
    let shown = options.iter().find(|(v, _)| v == value).map_or_else(|| unknown(*value), |(_, l)| l.clone());
    let before = *value;
    egui::ComboBox::from_id_salt(id).width(300.0).selected_text(shown).show_ui(ui, |ui| {
        for (v, l) in options {
            ui.selectable_value(value, *v, l.as_str());
        }
    });
    *value != before
}

fn note(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(egui::RichText::new(text.into()).small().weak());
}

pub fn show(app: &mut App, ui: &mut egui::Ui) {
    ui.heading("Settings");
    ui.add_space(4.0);
    ui.label("How the game starts: these are its defaults. The game window's Advanced Settings changes the same values while you play.");
    note(ui, "One set of settings for every game: they are kept in the settings folder, not per game.");
    ui.add_space(8.0);

    let playing = app.playing();
    if playing {
        ui.label(egui::RichText::new("The game is running and keeps these files open. Change them in its Advanced Settings, or here after it ends.").color(ui.visuals().warn_fg_color));
        ui.add_space(6.0);
    }
    let screen = screen(&app.settings, ui.ctx());
    let mut changed = false;
    ui.add_enabled_ui(!playing, |ui| {
        changed = rows(app, ui, screen);
    });
    if changed {
        let s = app.settings.settings.clone();
        app.status = match s.save(&app.paths) {
            Ok(()) => "Settings saved for the next start.".into(),
            Err(e) => format!("Could not save the settings: {e}"),
        };
    }

    ui.add_space(14.0);
    suggestions(app, ui, screen, playing);

    ui.add_space(14.0);
    ui.horizontal(|ui| {
        if ui.add_enabled(!playing, egui::Button::new("Reset settings...")).on_hover_text("Every setting, the display choices and the key bindings back to their defaults. Saves are not touched.").on_disabled_hover_text("Close the game first.").clicked() {
            app.settings.confirm_reset = true;
        }
        ui.label("Settings folder:");
        ui.monospace(setup_core::short(&app.paths.user, 50));
        if ui.small_button("Open").clicked() {
            let _ = std::fs::create_dir_all(&app.paths.user);
            if let Err(e) = setup_core::open::open(&app.paths.user) {
                app.status = format!("Could not open {} ({e}).", app.paths.user.display());
            }
        }
    });
    if app.settings.confirm_reset {
        confirm_reset(app, ui);
    }
}

/// The settings' rows; true when one changed.
fn rows(app: &mut App, ui: &mut egui::Ui, screen: Option<(u32, u32)>) -> bool {
    let page = &mut app.settings;
    let mut changed = false;
    egui::Grid::new("settings").num_columns(2).spacing([16.0, 10.0]).min_col_width(150.0).show(ui, |ui| {
        let s = &mut page.settings;

        ui.label("Window mode");
        ui.vertical(|ui| {
            let opts: Vec<(u32, String)> = st::window_modes().iter().map(|(v, l)| (*v, l.to_string())).collect();
            changed |= choice(ui, "window", &mut s.window_mode, &opts, |v| format!("Mode {v}"));
            note(ui, if s.window_mode == st::EXCLUSIVE {
                "Sets the display to the output resolution while the game is in front. Alt+Tab gives the desktop its own mode back."
            } else {
                "Alt+Enter switches between the window and fullscreen while you play."
            });
        });
        ui.end_row();

        ui.label("Output resolution");
        ui.vertical(|ui| {
            let desktop = screen.map_or("The display's own".to_string(), |d| format!("The display's own ({})", size(d)));
            if cfg!(windows) && !page.resolutions.is_empty() {
                let exclusive = s.window_mode == st::EXCLUSIVE;
                ui.add_enabled_ui(exclusive, |ui| {
                    let mut i = s.display.res.and_then(|r| page.resolutions.iter().position(|x| *x == r)).map_or(0, |i| i as u32 + 1);
                    let opts: Vec<(u32, String)> = std::iter::once((0, desktop.clone())).chain(page.resolutions.iter().enumerate().map(|(i, r)| (i as u32 + 1, size(*r)))).collect();
                    if choice(ui, "resolution", &mut i, &opts, |_| desktop.clone()) {
                        s.display.res = i.checked_sub(1).and_then(|i| page.resolutions.get(i as usize).copied());
                        changed = true;
                    }
                    let mut hz = s.display.hz;
                    let opts: Vec<(u32, String)> = std::iter::once((0, "Automatic refresh rate".to_string())).chain(page.rates.iter().map(|r| (*r, format!("{r} Hz")))).collect();
                    if choice(ui, "refresh", &mut hz, &opts, |v| format!("{v} Hz")) {
                        s.display.hz = hz;
                        changed = true;
                    }
                });
                if !exclusive {
                    note(ui, "A window and borderless fullscreen use the display's own resolution. Choose Fullscreen to set another.");
                }
            } else {
                ui.label(&desktop);
                note(ui, "The game draws at the window's size, or the display's own resolution in fullscreen.");
            }
        });
        ui.end_row();

        ui.label("Upscaler");
        ui.vertical(|ui| {
            changed |= choice(ui, "aa", &mut s.aa, &st::anti_aliasing(), |v| format!("Not on this system ({v}): the game's anti-aliasing"));
            if st::upscalers().is_empty() {
                note(ui, "No upscaler on this system yet: the game renders at the render resolution.");
            } else if st::is_upscaler(s.aa) && !st::upscalers().iter().any(|(c, _)| *c == s.aa) {
                note(ui, "This upscaler is not on this system: the game uses its own anti-aliasing.");
            } else if s.aa == st::AA_DLSS {
                let dll = app.paths.upscalers().join("nvngx_dlss.dll");
                if !dll.is_file() {
                    ui.label(egui::RichText::new("DLSS needs NVIDIA's nvngx_dlss.dll in the upscalers folder (an NVIDIA RTX card). Until then the game uses its own anti-aliasing.").small().color(ui.visuals().warn_fg_color));
                } else {
                    note(ui, "DLSS runs on NVIDIA RTX cards; on others the game uses its own anti-aliasing.");
                }
            } else if st::is_upscaler(s.aa) {
                note(ui, "The game renders below the output resolution and the upscaler fills in the rest.");
            }
        });
        ui.end_row();

        ui.label("Render resolution");
        ui.vertical(|ui| {
            let out = screen.map(|d| st::output_size(s, d));
            let at = |s: &Settings| out.map(|o| format!(" ({})", size(st::render_size(s, o)))).unwrap_or_default();
            if st::is_upscaler(s.aa) {
                let opts: Vec<(u32, String)> = st::UPSCALE_MODES
                    .iter()
                    .enumerate()
                    .map(|(i, (name, _))| {
                        let t = Settings { upscale_mode: i as u32, ..s.clone() };
                        (i as u32, format!("{name}{}", at(&t)))
                    })
                    .collect();
                changed |= choice(ui, "upscale", &mut s.upscale_mode, &opts, |v| format!("Mode {v}"));
                note(ui, "Quality looks sharper, Performance runs faster.");
            } else {
                let opts: Vec<(u32, String)> = std::iter::once((0, format!("The game's own ({})", size(st::GAME_RENDER))))
                    .chain(st::RENDER_SCALES.iter().enumerate().map(|(i, p)| {
                        let t = Settings { render_scale: i as u32 + 1, ..s.clone() };
                        (i as u32 + 1, format!("{p}% of the output{}", at(&t)))
                    }))
                    .collect();
                changed |= choice(ui, "scale", &mut s.render_scale, &opts, |v| format!("Option {v}"));
                note(ui, "Lower runs faster, higher looks sharper.");
            }
        });
        ui.end_row();

        ui.label("Frame rate cap");
        ui.vertical(|ui| {
            let mut v = s.frame_cap as u32;
            let opts: Vec<(u32, String)> = FrameCap::ALL.iter().map(|c| (*c as u32, c.label().to_string())).collect();
            if choice(ui, "framecap", &mut v, &opts, |_| FrameCap::Fps60.label().to_string()) {
                s.frame_cap = FrameCap::from_value(v);
                changed = true;
            }
            note(ui, match s.frame_cap {
                FrameCap::Fps30 => "Even pacing on a computer that cannot hold 60.",
                FrameCap::Fps60 => "The game's own frame rate.",
                FrameCap::Uncapped => "Frames as soon as they are ready.",
                FrameCap::Automatic => "PriSm5 picks a cap this computer holds (at 45 fps: 30, for even pacing).",
            });
            if !s.frame_cap.runtime_supports() {
                ui.label(egui::RichText::new("This version of the game does not pick a cap yet: until it does, Automatic runs uncapped.").small().color(ui.visuals().warn_fg_color));
            }
        });
        ui.end_row();
    });
    changed
}

/// What this computer suggests, and Use suggested.
fn suggestions(app: &mut App, ui: &mut egui::Ui, screen: Option<(u32, u32)>, playing: bool) {
    let sug = st::suggest(&app.pc, screen, &app.settings.settings);
    ui.label(egui::RichText::new(if cfg!(target_os = "macos") { "Suggested for this Mac" } else { "Suggested for this computer" }).strong());
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        for w in &sug.why {
            ui.label(w);
        }
        ui.add_space(4.0);
        let same = sug.settings == app.settings.settings;
        let b = ui.add_enabled(!playing && !same, egui::Button::new("Use suggested"));
        if same {
            note(ui, "The settings are the suggested ones.");
        }
        if b.clicked() {
            app.settings.settings = sug.settings.clone();
            app.status = match app.settings.settings.save(&app.paths) {
                Ok(()) => "The suggested settings are saved for the next start.".into(),
                Err(e) => format!("Could not save the settings: {e}"),
            };
        }
    });
}

fn confirm_reset(app: &mut App, ui: &mut egui::Ui) {
    let r = egui::Modal::new(egui::Id::unique("reset")).show(ui.ctx(), |ui| {
        ui.set_width(380.0);
        ui.heading("Reset settings?");
        ui.add_space(6.0);
        ui.label("Every setting, the display choices and the key bindings go back to their defaults. The current files are kept as .bak files. Saves, the game folder and shaders are not touched.");
        ui.add_space(10.0);
        let mut answer = None;
        ui.horizontal(|ui| {
            if ui.button("Reset").clicked() {
                answer = Some(true);
            }
            if ui.button("Cancel").clicked() {
                answer = Some(false);
            }
        });
        answer
    });
    let answer = if r.should_close() { Some(false) } else { r.inner };
    let Some(yes) = answer else { return };
    app.settings.confirm_reset = false;
    if !yes {
        return;
    }
    let failed = st::reset(&app.paths);
    app.settings.reload(&app.paths);
    app.status = if failed.is_empty() { "Settings reset. The game starts with its defaults.".into() } else { format!("Some settings could not be reset: {}", failed.join("; ")) };
}
