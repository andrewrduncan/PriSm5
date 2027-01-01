//! The list screens' contents and what their rows do: a game's options (Play, Install as an app,
//! Add to Steam, Prepare shaders, Saves, Convert to .zar, what the player owns), the Install,
//! Shaders and Saves pages; Settings' tabs (Console, Display, Controller, Folders, System,
//! Advanced) and the pages they open; and the questions
//! asked before something is undone or deleted. What was the setup app's pages
//! lives here now, made for a controller; the logic stays `setup_core`'s.

use crate::app::{App, Screen};
use crate::jobs;
use crate::menu::{Kind, Page, Row};
use dsconfig::advanced::{self, Setting};
use dsconfig::panel_button::PanelButton;
use dsconfig::paths::Paths;
use eframe::egui;
use setup_core::install::{self as inst, Format};
use setup_core::saves as sv;
use setup_core::settings::{self as st, FrameCap, Settings};
use setup_core::shaders as sh;
use std::path::PathBuf;

/// What a Mac or another computer is called in the pages.
fn this_computer() -> &'static str {
    if cfg!(target_os = "macos") { "This Mac" } else { "This computer" }
}

fn file_manager() -> &'static str {
    if cfg!(target_os = "macos") {
        "Show in Finder"
    } else if cfg!(windows) {
        "Show in Explorer"
    } else {
        "Show in Files"
    }
}

/// The display's size in pixels as the window system reports it for the window's screen.
/// The Frame rate limit's sentence for the limit chosen.
fn frame_limit_text(c: FrameCap) -> &'static str {
    match c {
        FrameCap::Fps30 => "Steadier picture and less heat if a game can't hold 60. It doesn't make a slow game faster.",
        FrameCap::Fps60 => "The game's own limit.",
        FrameCap::Uncapped => "Some games may run too fast.",
        FrameCap::Automatic => "60 where this computer holds it, else 30, for an even picture.",
    }
}

/// A row of choices for each of `settings` (Automatic first, the one in use chosen; its `arg`, the
/// setting's place in `advanced::here`) with its sentence under it.
fn setting_rows(settings: &[(usize, &Setting)], paths: &Paths) -> Vec<Row> {
    let mut rows = Vec::new();
    for (i, s) in settings {
        let options = s.options();
        let chosen = s.chosen(paths);
        let at = options.iter().position(|(k, _)| *k == chosen).unwrap_or(0);
        rows.push(Row::choice("advanced-setting", s.name, options.into_iter().map(|(_, l)| l).collect(), at).arg(*i));
        rows.push(Row::info(s.about, ""));
    }
    rows
}

/// Where each advanced setting (`dsconfig::advanced`, all in advanced.txt) is shown: HDR on the
/// Console tab, the harmless everyday ones on System, touch mode on Controller. The rest, and
/// any new one in the catalogue, on Advanced.
const CONSOLE_SETTINGS: [&str; 5] = ["hdr", "hdr_range", "hdr_peak", "hdr_full_screen", "hdr_black"];
const SYSTEM_SETTINGS: [&str; 4] = ["shader_progress", "build_shaders_first", "pause_panel", "pause_focus"];
const CONTROLLER_SETTINGS: [&str; 2] = ["touchpad_sticks", "touchpad_auto"];

fn tab_of(id: &str) -> Screen {
    if CONSOLE_SETTINGS.contains(&id) {
        Screen::Console
    } else if SYSTEM_SETTINGS.contains(&id) {
        Screen::Settings
    } else if CONTROLLER_SETTINGS.contains(&id) {
        Screen::Controller
    } else {
        Screen::Advanced
    }
}

/// This system's advanced settings (`advanced::here`) shown on the tab `tab`, with their places
/// in `advanced::here` (a row's `arg`).
fn advanced_for(tab: Screen) -> Vec<(usize, &'static Setting)> {
    advanced::here().enumerate().filter(|(_, s)| tab_of(s.id) == tab).collect()
}

/// Every advanced setting of `settings` back to Automatic; the ones that could not be, with why.
fn reset_advanced(settings: &[(usize, &Setting)], paths: &Paths) -> Vec<String> {
    settings.iter().map(|(_, s)| s).filter(|s| s.chosen(paths).is_some()).filter_map(|s| s.choose(paths, None).err().map(|e| format!("{}: {e}", s.name))).collect()
}

/// The values of a row of choices and the one in use; a value not among them (written elsewhere)
/// is added as itself.
fn options_of(list: &[(u32, String)], value: u32, unknown: impl Fn(u32) -> String) -> (Vec<u32>, Vec<String>, usize) {
    let mut values: Vec<u32> = list.iter().map(|(v, _)| *v).collect();
    let mut labels: Vec<String> = list.iter().map(|(_, l)| l.clone()).collect();
    let at = match values.iter().position(|v| *v == value) {
        Some(i) => i,
        None => {
            values.push(value);
            labels.push(unknown(value));
            values.len() - 1
        }
    };
    (values, labels, at)
}

/// The Display page's monitors and the screen's refresh rates (Windows: exclusive fullscreen's
/// rates at the desktop's resolution on the game's monitor; the other systems list none).
#[derive(Default)]
pub struct Modes {
    pub monitors: Vec<dsconfig::display::Monitor>,
    /// Which of them the game opens on.
    pub monitor: usize,
    pub rates: Vec<u32>,
}

impl Modes {
    pub fn read(s: &Settings) -> Modes {
        let monitors = dsconfig::display::monitors();
        let want = &s.display.monitor;
        let at = monitors.iter().position(|m| !want.is_empty() && m.device.eq_ignore_ascii_case(want)).or_else(|| monitors.iter().position(|m| m.primary)).unwrap_or(0);
        let mut md = Modes { monitor: at, ..Modes::default() };
        if let Some(m) = monitors.get(at) {
            // (Exclusive fullscreen keeps the desktop's resolution: its rates only.)
            let desk = dsconfig::display::current_mode(&m.device);
            for x in dsconfig::display::modes(&m.device).into_iter().filter(|x| desk.is_none_or(|d| (x.w, x.h) == (d.w, d.h))) {
                if !md.rates.contains(&x.hz) {
                    md.rates.push(x.hz);
                }
            }
        }
        md.rates.sort_by(|a, b| b.cmp(a));
        md.monitors = monitors;
        md
    }
}

impl App {
    /// The chosen game's full check: None while it runs.
    pub(crate) fn check_of_sel(&mut self, ctx: &egui::Context) -> Option<setup_core::game::Checked> {
        let path = self.games.get(self.sel)?.e.path.clone();
        let c = ctx.clone();
        self.checks.get(&path, move || c.request_repaint())
    }

    /// The chosen game as checked, when it passed.
    pub(crate) fn game_of_sel(&mut self, ctx: &egui::Context) -> Option<dsconfig::game::Game> {
        self.check_of_sel(ctx).and_then(|c| c.game.ok())
    }

    /// The list screen shown now.
    pub(crate) fn page(&mut self, ctx: &egui::Context) -> Page {
        match self.screen {
            Screen::Options => self.options_page(ctx),
            Screen::Confirm => {
                let title = self.sel_title();
                Page { title, note: Some("PriSm5 runs only games you own. Confirm that you own this game and that this copy was made from it. You are asked once per game.".into()), rows: vec![Row::action("back", "Cancel"), Row::action("confirm-yes", "Yes, I own it. Play")] }
            }
            Screen::Settings => self.settings_page(),
            Screen::Controller => self.controller_page(),
            Screen::GamesFolders | Screen::AddonsFolders | Screen::FolderRemove => self.folders_page(),
            Screen::Display => self.display_page(),
            Screen::Console => self.console_page(),
            Screen::Folders => self.folders_tab_page(),
            Screen::Advanced => self.advanced_page(),
            Screen::QuitConfirm => Page { title: "Quit PriSm5?".into(), note: None, rows: vec![Row::action("back", "Cancel"), Row::action("quit", "Quit PriSm5")] },
            Screen::PerGameConfirm => {
                let dir = self.cfg.saves.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
                Page {
                    title: "Stop using per-game folders?".into(),
                    note: Some(format!("Each game's saves, settings and prepared shaders are in its own folder in {dir}. Games would use PriSm5's shared folders from now on, so they start without those saves. Nothing is copied or deleted: import a game's saves from its folder (its options, Saves), or turn the per-game folders on again here.")),
                    rows: vec![Row::action("back", "Cancel"), Row::action("per-game-off-yes", "Stop using them")],
                }
            }
            Screen::ResetConfirm => {
                let (title, note) = match self.reset_tab {
                    Screen::Console => ("Reset Console?", "TV resolution and the HDR settings go back to their defaults. Nothing else is changed."),
                    _ => ("Reset Display?", "Window mode, monitor, screen refresh rate, frame rate limit, sharpening and texture memory go back to their defaults. Nothing else is changed."),
                };
                Page { title: title.into(), note: Some(note.into()), rows: vec![Row::action("back", "Cancel"), Row::action("reset-yes", "Reset")] }
            }
            Screen::Computer => self.computer_page(),
            Screen::Saves => self.saves_page(),
            Screen::RestoreConfirm => {
                let b = self.saves_view.as_ref().and_then(|v| v.backups.get(self.restore)).cloned();
                let note = b.map(|b| format!("The {} save goes back to {}. The save as it is now is kept as a backup first.", sv::label(&b.save), dsconfig::stamp_text(&b.name)));
                Page { title: "Restore this backup?".into(), note, rows: vec![Row::action("back", "Cancel"), Row::action("restore-yes", "Restore")] }
            }
            Screen::Install => self.install_page(ctx),
            Screen::UninstallConfirm => {
                let note = self.installed.as_ref().map(|(i, _)| format!("This removes {} and its menu entry. Your saves and settings stay, and so do your own game files.", i.target.display()));
                let name = self.installed.as_ref().map(|(i, _)| i.name.clone()).unwrap_or_default();
                Page { title: format!("Uninstall {name}?"), note, rows: vec![Row::action("back", "Cancel"), Row::action("uninstall-yes", "Uninstall")] }
            }
            Screen::Shaders => self.shaders_page(ctx),
            Screen::SteamConfirm => self.steam_confirm_page(),
            Screen::ConvertAsk => self.convert_page(),
            Screen::Updates | Screen::UpdateNotice | Screen::UpdateNotes => self.update_page(),
            Screen::CacheFolder | Screen::CacheConfirm | Screen::CacheMissing | Screen::PrismUninstall | Screen::PrismUninstalled => self.windows_page(),
            _ => Page::default(),
        }
    }

    pub(crate) fn sel_title(&self) -> String {
        self.games.get(self.sel).map(|g| g.e.title.clone()).unwrap_or_default()
    }

    // ---- A game's options ----

    fn options_page(&mut self, ctx: &egui::Context) -> Page {
        let Some(g) = self.games.get(self.sel) else { return Page::default() };
        let (title, problem, owned, addons, has_id, path) = (g.e.title.clone(), g.e.problem.clone(), g.owned, g.addons, !g.e.id.is_empty(), g.e.path.clone());
        let checked = if problem.is_none() { self.check_of_sel(ctx) } else { None };
        let ok = checked.as_ref().is_some_and(|c| c.ok());
        let note = match (&problem, &checked) {
            (Some(p), _) => Some(p.clone()),
            (None, None) => Some("Checking this copy…".to_string()),
            (None, Some(c)) => Some(c.text.clone()),
        };
        let id = checked.as_ref().and_then(|c| c.id()).map(str::to_string);
        let installed = id.as_deref().and_then(|id| inst::installed_game(&self.places, id));
        let mut rows = vec![Row::action("play", "Play").enabled(problem.is_none())];
        if setup_core::launch::HAS_SAFE_MODE {
            // (One start in a window with the default settings and no upscaler: when the game
            // does not start.)
            rows.push(Row::action("play-safe", "Play in safe mode").enabled(problem.is_none()));
        }
        rows.push(Row::action("install", if installed.is_some() { "Installed app" } else { "Install as an app" }).value(if installed.is_some() { "Installed" } else { "" }).enabled(ok));
        rows.extend(self.steam_option_rows(&path, ok, owned));
        let prep = match &self.prepare {
            Some(p) if p.game == path => format!("{:.0}%", p.status().0 * 100.0),
            _ => String::new(),
        };
        rows.push(Row::action("shaders", "Prepare shaders").value(prep).enabled(ok));
        rows.push(Row::action("saves", "Saves").enabled(has_id));
        // (Greyed out once there is nothing left to convert; a .zar game with add-ons still packages
        // or folders converts only those.)
        let (game_left, addons_left) = (self.game_convertible(), !self.convertible_addons().is_empty());
        let optimize = match (game_left, addons_left) {
            (true, _) => "Convert to .zar",
            (false, true) => "Add-ons to .zar",
            (false, false) => "Already .zar",
        };
        if has_id || game_left {
            rows.push(Row::action("convert", "Optimize").value(optimize).enabled(game_left || addons_left));
        }
        rows.push(Row::toggle("owned", "I own this game", owned).enabled(has_id));
        rows.push(Row::toggle("addons", "I own its add-on content (DLC, Deluxe Edition)", addons).enabled(has_id && owned));
        rows.extend(self.addon_rows());
        rows.push(Row::action("back", "Back"));
        Page { title, note, rows }
    }

    /// The chosen game's add-ons found in the add-ons folders (`dsconfig::addons`): name, label
    /// and size, or why one cannot be read.
    fn addon_rows(&self) -> Vec<Row> {
        let Some(g) = self.games.get(self.sel).filter(|g| !g.e.id.is_empty()) else { return Vec::new() };
        let Some(found) = &self.addons_found else { return vec![Row::info("Add-ons", "Looking…")] };
        let mine: Vec<&dsconfig::addons::Addon> = found.of(&g.e.id).filter(|a| a.title_id.is_some() || a.problem.is_some()).collect();
        if mine.is_empty() {
            return vec![Row::info("Add-ons", "None found (Settings, Add-ons folders)")];
        }
        let mut rows = vec![Row::heading(format!("Add-ons found: {}", mine.len()))];
        for a in mine {
            let size = a.size.map(|b| format!("  ·  {}", crate::library::size_text(b))).unwrap_or_default();
            let value = match &a.problem {
                Some(p) => format!("{}  ·  {p}", a.label),
                None => format!("{}{size}", a.label),
            };
            rows.push(Row::info(a.name.clone().unwrap_or_else(|| a.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()), value));
        }
        rows
    }

    // ---- Install as an app ----

    fn install_page(&mut self, ctx: &egui::Context) -> Page {
        let title = format!("Install {}", self.sel_title());
        let Some(g) = self.game_of_sel(ctx) else {
            return Page { title, note: Some("Checking this copy…".into()), rows: vec![Row::action("back", "Back")] };
        };
        if let Some((i, bytes)) = self.installed.clone().filter(|(i, _)| i.id == g.id) {
            let how = match i.format {
                Format::Compact => "compact (.zar archive)",
                Format::Folder => "a folder copy",
            };
            let note = format!("{} is installed in {}: {}, {how}. It starts from its own icon; settings and saves are shared with PriSm5.", i.name, i.target.display(), setup_core::gb(bytes));
            let mut rows = vec![Row::action("reveal-install", file_manager())];
            rows.push(Row::action("uninstall", "Uninstall…").enabled(self.install.is_none()));
            rows.push(Row::action("back", "Back"));
            return Page { title: format!("{} is installed", i.name), note: Some(note), rows };
        }
        let path = self.games.get(self.sel).map(|x| x.e.path.clone()).unwrap_or_default();
        if self.draft.as_ref().is_none_or(|d| d.game != path) {
            let fmt = Format::Compact;
            self.draft = Some(jobs::Draft::new(&path, &self.places, fmt, false));
        }
        let c = ctx.clone();
        let runtime_bytes = self.runtime.as_ref().map_or(0, |r| inst::bytes_of(r));
        let d = self.draft.as_mut().unwrap();
        if g.source.is_archive() {
            d.format = Format::Compact;
        }
        let measured = d.measure(&g, move || c.request_repaint());
        let (parent, format) = (d.parent.clone(), d.format);
        let mut rows = vec![Row::action("install-where", "Location").value(setup_core::short(&parent, 48))];
        if parent != self.places.recommended {
            rows.push(Row::action("install-recommended", "Use the recommended place"));
        }
        if g.source.is_archive() {
            rows.push(Row::info("Format", if g.source.is_pkg() { "Compact (.zar made from the package)" } else { "Compact (.zar, copied as it is)" }));
        } else {
            rows.push(Row::choice("install-format", "Format", vec!["Compact (.zar, about two thirds the size)".into(), "Folder copy".into()], (format == Format::Folder) as usize));
        }
        rows.extend(self.steam_install_rows());
        let mut problem = None;
        if !parent.is_absolute() {
            problem = Some("Choose a full folder path for the install.".to_string());
        } else if let Err(e) = &self.runtime {
            problem = Some(e.clone());
        }
        let plan = measured.map(|b| inst::plan(&g, &parent, format, b, runtime_bytes));
        match &plan {
            None => rows.push(Row::info("Measuring the game…", "")),
            Some(p) => {
                rows.push(Row::info("Installs as", setup_core::short(&p.target, 48)));
                let about = if p.format == Format::Compact && (!p.source_is_archive || p.source_is_pkg) { "about " } else { "" };
                rows.push(Row::info("Room needed", format!("{about}{}   ·   free there: {}", setup_core::gb(p.needed), p.free.map_or("unknown".into(), setup_core::gb))));
                if problem.is_none() {
                    problem = p.problem();
                }
            }
        }
        let owned = self.games.get(self.sel).is_some_and(|x| x.owned);
        if !owned && problem.is_none() {
            problem = Some("Say in the game's options that you own it first.".into());
        }
        rows.push(Row::action("install-go", "Install").enabled(plan.is_some() && problem.is_none() && self.install.is_none()));
        rows.push(Row::action("back", "Back"));
        let place = if cfg!(target_os = "macos") {
            "It shows in Launchpad and Applications; dragging it to the Trash removes it."
        } else if cfg!(windows) {
            "It gets a Start menu entry under PriSm5."
        } else {
            "It shows in your desktop's app menu."
        };
        let mut note = format!("Makes the game an app of this {} with its own icon. Your game files are only read; the install is a copy. {place}", if cfg!(target_os = "macos") { "Mac" } else { "computer" });
        if let Some(p) = problem {
            note.push_str(&format!("\n\n{p}"));
        }
        Page { title, note: Some(note), rows }
    }

    /// The installed copy of the chosen game, read again (its size walks the install).
    pub(crate) fn read_installed(&mut self, ctx: &egui::Context) {
        self.installed = self.game_of_sel(ctx).and_then(|g| inst::installed_game(&self.places, &g.id)).map(|i| {
            let s = i.size();
            (i, s)
        });
    }

    pub(crate) fn start_install(&mut self, ctx: &egui::Context) {
        let Some(g) = self.game_of_sel(ctx) else { return };
        let Some(d) = &self.draft else { return };
        let Some(bytes) = d.measured else { return };
        let Ok(runtime) = self.runtime.clone() else { return };
        let plan = inst::plan(&g, &d.parent, d.format, bytes, inst::bytes_of(&runtime));
        if let Some(p) = plan.problem() {
            self.toast(p);
            return;
        }
        let c = ctx.clone();
        self.install = Some(jobs::Install::start(inst::game_name(&g), d.game.clone(), plan, runtime, self.places.clone(), d.steam, move || c.request_repaint()));
        self.screen = Screen::Installing;
    }

    /// An install's end: said; the Install page shows the installed copy.
    pub(crate) fn poll_install(&mut self, ctx: &egui::Context) {
        let Some(r) = self.install.as_ref().and_then(|j| j.take()) else { return };
        let job = self.install.take().unwrap();
        match r {
            Ok(i) => {
                self.toast(format!("{} is installed in {}.", i.name, i.target.display()));
                if job.steam {
                    self.add_to_steam_installed(&i, &job.game);
                }
            }
            Err(e) if e.contains("cancelled") => self.toast("The install was cancelled; nothing of it was kept."),
            Err(e) => self.toast(format!("The install did not finish: {e}. Nothing of it was kept.")),
        }
        self.read_installed(ctx);
        if self.screen == Screen::Installing {
            self.screen = Screen::Install;
            self.row = 0;
        }
    }

    // ---- Prepare shaders ----

    fn shaders_page(&mut self, ctx: &egui::Context) -> Page {
        let title = format!("Prepare shaders: {}", self.sel_title());
        let Some(g) = self.game_of_sel(ctx) else {
            return Page { title, note: Some("Checking this copy…".into()), rows: vec![Row::action("back", "Back")] };
        };
        let path = self.games.get(self.sel).map(|x| x.e.path.clone()).unwrap_or_default();
        let mut rows = Vec::new();
        let running = self.prepare.is_some();
        match &self.prepare {
            Some(p) if p.game == path => {
                let (frac, text) = p.status();
                rows.push(Row::progress(format!("{} so far", sh::duration_text(p.job.started.elapsed().as_secs_f64())), frac, text));
                let stopping = p.job.stopping();
                rows.push(Row::action("prepare-stop", if stopping { "Stopping…" } else { "Stop" }).enabled(!stopping));
            }
            Some(p) => {
                rows.push(Row::info(format!("Preparing shaders for {} now.", p.title), ""));
                rows.push(Row::action("prepare-stop", "Stop that one").enabled(!p.job.stopping()));
            }
            None => {
                let resume = self.last_prepare.as_ref().is_some_and(|l| l.result == sh::Result_::Stopped);
                rows.push(Row::action("prepare-go", if resume { "Resume preparing" } else { "Prepare shaders" }));
            }
        }
        let cpus = self.pc.threads.max(1);
        let n = self.sh_options.threads_for(cpus);
        let default = sh::default_threads(cpus);
        let opts: Vec<String> = (1..=sh::max_threads(cpus)).map(|i| if i == default { format!("{i} (default)") } else { i.to_string() }).collect();
        rows.push(Row::choice("prepare-threads", "Compiler threads", opts, n - 1).enabled(!running));
        if sh::tour_offered(&g) {
            rows.push(Row::toggle("prepare-tour", "Extra: the level tour (an hour or more)", self.sh_options.tour).enabled(!running));
        }
        rows.push(Row::toggle("prepare-after-update", "Prepare automatically after an update", self.sh_options.after_update));
        rows.push(Row::action("back", "Back"));
        let mut note = "Compiles the game's shaders ahead, so it does not stutter the first time a place or effect shows. What is already prepared is skipped, so a stopped preparation goes on where it was. Games cannot be played while it runs.".to_string();
        if let Some(l) = &self.last_prepare {
            note.push_str(&format!("\n\n{}", l.text()));
        }
        Page { title, note: Some(note), rows }
    }

    pub(crate) fn start_prepare(&mut self, ctx: &egui::Context, why: &str) {
        if self.prepare.is_some() || self.running.is_some() {
            return;
        }
        if self.cache_moving() {
            self.toast("Prepared shaders and logs are being moved. Prepare shaders once it is done.");
            return;
        }
        let Some(g) = self.game_of_sel(ctx) else { return };
        if !self.cfg.program_for(&self.paths).is_file() {
            self.toast(format!("PriSm5 was not found at {}. Choose it in Settings.", self.cfg.program_for(&self.paths).display()));
            return;
        }
        let (title, path) = self.games.get(self.sel).map(|x| (x.e.title.clone(), x.e.path.clone())).unwrap_or_default();
        let c = ctx.clone();
        let (paths, request) = match self.cfg.preparation(&self.paths, &path, &g, &self.sh_options) {
            Ok(r) => r,
            Err(e) => { self.toast(e); return; }
        };
        match jobs::Prepare::start(paths, title.clone(), path, request, move || c.request_repaint()) {
            Ok(p) => {
                self.prepare = Some(p);
                self.toast(format!("Preparing shaders for {title}{why}."));
            }
            Err(e) => self.toast(format!("Could not start preparing shaders: {e}")),
        }
    }

    /// The preparation's progress and end.
    pub(crate) fn poll_prepare(&mut self, ctx: &egui::Context) {
        let Some(p) = self.prepare.as_mut() else { return };
        if let Some((code, stderr)) = p.poll() {
            let run = p.job.finish(&p.paths, code, &stderr);
            let _ = run.save(&self.paths, &p.build_stamp);
            let title = p.title.clone();
            self.toast(match &run.result {
                sh::Result_::Prepared => format!("The shaders of {title} are prepared."),
                sh::Result_::Stopped => format!("Preparing {title}'s shaders stopped; Prepare shaders goes on from there."),
                sh::Result_::Failed(e) => format!("Preparing {title}'s shaders failed: {e}"),
            });
            self.last_prepare = Some(run);
            self.prepare = None;
            return;
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(500));
    }

    /// "Prepare automatically after an update": once, when the games are read, the game played
    /// last is prepared when PriSm5's program changed since the last completed preparation.
    pub(crate) fn prepare_after_update(&mut self, ctx: &egui::Context) {
        // (Not into the default folder while the recorded cache folder is missing: asked first.)
        if self.update_checked || self.scanning() || self.games.is_empty() || self.cache_missing()
            || self.conversion.is_some() || self.install.is_some() || self.running.is_some() || self.prepare.is_some() {
            return;
        }
        if !sh::update_wants_preparing(&self.paths, &self.sh_options, &self.cfg.program_for(&self.paths)) {
            self.update_checked = true;
            return;
        }
        let Some(i) = self.cfg.recent.first().and_then(|f| self.games.iter().position(|g| g.e.file == *f && g.e.problem.is_none() && g.owned)) else {
            self.update_checked = true;
            return;
        };
        let keep = self.sel;
        self.sel = i;
        // (Its check runs on a thread: asked again each frame until it is known.)
        match self.check_of_sel(ctx) {
            None => {}
            Some(_) => {
                self.update_checked = true;
                self.start_prepare(ctx, " (PriSm5 was updated)");
            }
        }
        self.sel = keep;
    }

    // ---- Saves ----

    /// The folders a game's saves and settings are in: PriSm5's own, or the game's own folder when
    /// os.txt still names per-game folders (`saves`, before 0.3).
    pub(crate) fn game_paths(&self, stem: &str) -> dsconfig::paths::Paths {
        self.cfg.game_paths(&self.paths, stem)
    }

    /// The chosen game's saves and backups, read again.
    pub(crate) fn read_saves(&mut self) {
        let Some(g) = self.games.get(self.sel) else { return };
        let (id, stem) = (g.e.id.clone(), g.e.stem().to_string());
        let folder = sv::save_folder(&self.game_paths(&stem));
        let saves = sv::list(&folder).into_iter().filter(|s| s.title == id).collect();
        let backups = sv::backups(&folder).into_iter().filter(|b| b.title == id).collect();
        self.saves_view = Some(SavesView { folder, saves, backups });
    }

    fn saves_page(&mut self) -> Page {
        let title = format!("Saves: {}", self.sel_title());
        let Some(v) = &self.saves_view else { return Page { title, note: None, rows: vec![Row::action("back", "Back")] } };
        let mut rows = vec![Row::heading("Saves")];
        if v.saves.is_empty() {
            rows.push(Row::info("No saves yet. The game makes them when you play, or import saves made elsewhere.", ""));
        }
        for s in &v.saves {
            rows.push(Row::info(sv::label(&s.name), s.changed.as_deref().map(dsconfig::stamp_text).unwrap_or_default()));
        }
        rows.push(Row::heading("Backups"));
        if v.backups.is_empty() {
            rows.push(Row::info("No backups yet. They are made before a session first changes a save, and before an import or a restore.", ""));
        }
        for (i, b) in v.backups.iter().enumerate() {
            rows.push(Row::action("restore", format!("Restore {}", sv::label(&b.save))).value(format!("{}   ·   {}", dsconfig::stamp_text(&b.name), sv::why(&b.name))).arg(i));
        }
        rows.push(Row::heading("More"));
        rows.push(Row::action("import", "Import saves…"));
        rows.push(Row::action("open-saves", "Open the save folder"));
        rows.push(Row::action("open-backups", "Open the backups folder"));
        rows.push(Row::action("open-ps5-saves", "Open the PS5 Saves folder"));
        rows.push(Row::action("back", "Back"));
        let note = format!("Kept in {}. Import takes saves made elsewhere, such as a decrypted PS5 save; the saves they replace are kept as backups first.", setup_core::short(&v.folder, 70));
        Page { title, note: Some(note), rows }
    }

    fn import_saves(&mut self) {
        let Some(g) = self.games.get(self.sel) else { return };
        let (id, stem) = (g.e.id.clone(), g.e.stem().to_string());
        let Some(from) = self.pick_folder("Choose the folder that holds the saves", None) else { return };
        let folder = sv::save_folder(&self.game_paths(&stem));
        let r = dsconfig::saves::import(&from, &folder, &id, &dsconfig::utc_stamp());
        let names: Vec<String> = r.imported.iter().map(|(n, _, _)| sv::label(n)).collect();
        let text = if names.is_empty() {
            format!("No saves were found in {}. Choose the folder that holds them (SAVEDATA… folders).", setup_core::short(&from, 70))
        } else {
            let mut t = format!("Imported: {}.", names.join(", "));
            if !r.kept.is_empty() {
                t.push_str(" The saves they replaced are kept as backups.");
            }
            if !r.notes.is_empty() {
                t.push_str(&format!(" Some could not be imported: {}", r.notes.join("; ")));
            }
            t
        };
        self.toast(text);
        self.read_saves();
    }

    // ---- Settings ----

    /// The System tab: everyday settings, this computer, updates, Steam, logs and Quit.
    fn settings_page(&mut self) -> Page {
        let steam = self.steam_own_row();
        let mut rows = setting_rows(&advanced_for(Screen::Settings), &self.paths);
        rows.push(Row::action("computer", this_computer()));
        rows.push(self.updates_row());
        rows.extend(steam);
        rows.push(Row::action("rescan", "Look for games again"));
        rows.push(Row::action("open-logs", "Open logs"));
        rows.push(Row::action("open-settings", "Open the settings folder"));
        rows.extend(self.windows_system_rows());
        rows.push(Row::action("quit", "Quit PriSm5"));
        Page { title: "System".into(), note: Some(format!("PriSm5 {}. Not affiliated with Sony Interactive Entertainment.", crate::VERSION)), rows }
    }

    /// The Folders tab: games, add-ons, saves (and the shader cache on Windows).
    fn folders_tab_page(&mut self) -> Page {
        let dir = |d: Option<&PathBuf>, none: &str| d.map(|d| setup_core::short(d, 56)).unwrap_or_else(|| none.to_string());
        let mut rows = self.folders_rows();
        if self.cfg.saves.is_some() {
            // (os.txt's per-game folders, before 0.3: each game's saves and shaders in its own
            // folder. Kept working; the shared saves folder replaces them. Settings are shared.)
            rows.push(Row::info("Each game's own folder", dir(self.cfg.saves.as_ref(), "")));
            rows.push(Row::action("per-game-off", "Stop using per-game folders"));
        } else {
            rows.push(Row::action("saves-folder", "Saves folder").value(dir(self.paths.chosen_saves().as_ref(), "PriSm5's own folder")));
            if self.paths.chosen_saves().is_some() {
                rows.push(Row::action("saves-default", "Use PriSm5's own saves folder"));
            }
            if self.cfg.saves_before.is_some() {
                rows.push(Row::action("per-game-on", "Use per-game folders again").value(dir(self.cfg.saves_before.as_ref(), "")));
            }
        }
        rows.extend(self.windows_folder_rows());
        Page { title: "Folders".into(), note: Some("Where PriSm5 finds your games and add-ons, and keeps your saves.".into()), rows }
    }

    /// The Advanced tab: settings that can stop games from working, here in case one helps a
    /// game run; the PriSm5 program; Reset all.
    fn advanced_page(&mut self) -> Page {
        let settings = advanced_for(Screen::Advanced);
        let mut rows = setting_rows(&settings, &self.paths);
        rows.push(Row::action("program", "PriSm5 program").value(setup_core::short(&self.cfg.program_for(&self.paths), 56)));
        rows.push(Row::info("The program that starts games. Change it only to try another PriSm5 build.", ""));
        let any = self.cfg.program.is_some() || settings.iter().any(|(_, s)| s.chosen(&self.paths).is_some());
        rows.push(Row::action("advanced-reset", "Reset all to Automatic").enabled(any));
        let note = format!("Change these only if a game has problems. A wrong choice can stop games from working. {}", advanced::TAKES_EFFECT);
        Page { title: "Advanced".into(), note: Some(note), rows }
    }

    /// The Console tab: what PriSm5 tells games about the console and TV (`console`), and the
    /// HDR settings (advanced.txt).
    fn console_page(&mut self) -> Page {
        let c = self.console;
        let mut rows = Vec::new();
        let at = crate::console::TV_RESOLUTIONS.iter().position(|(l, _)| *l == c.tv_lines).unwrap_or(0);
        rows.push(Row::choice("tv-resolution", "TV resolution", crate::console::TV_RESOLUTIONS.iter().map(|(_, l)| l.to_string()).collect(), at));
        rows.push(Row::info("Only some games ask for this. At 1080p some of them may draw less and run faster; others look the same or softer.", ""));
        if crate::console::SHOW_PRESET {
            let at = crate::console::Preset::ALL.iter().position(|p| *p == c.preset).unwrap_or(0);
            rows.push(Row::choice("game-preset", "Game preset", crate::console::Preset::ALL.iter().map(|p| p.label().to_string()).collect(), at));
            rows.push(Row::info("Used by some games to choose their starting mode. You can change it, and find more modes, in the game's own menu.", ""));
        }
        if crate::console::SHOW_TV_HZ {
            let at = crate::console::TV_RATES.iter().position(|(h, _)| *h == c.tv_hz).unwrap_or(0);
            rows.push(Row::choice("tv-refresh", "TV refresh rate", crate::console::TV_RATES.iter().map(|(_, l)| l.to_string()).collect(), at));
        }
        let hdr = advanced_for(Screen::Console);
        if !hdr.is_empty() {
            rows.push(Row::heading("HDR"));
            // (The brightness rows only while HDR is not Off.)
            let (on, rest): (Vec<_>, Vec<_>) = hdr.into_iter().partition(|(_, s)| s.id == dsconfig::hdr::HDR.id);
            rows.extend(setting_rows(&on, &self.paths));
            if dsconfig::hdr::HDR.chosen(&self.paths) != Some("off") {
                rows.push(Row::info("Find these values with Calibrate HDR in the in-game menu.", ""));
                rows.extend(setting_rows(&rest, &self.paths));
            }
        }
        rows.push(Row::action("reset", "Reset"));
        let note = "What PriSm5 tells games about your console and TV. Each game decides what to do with it. Changes take effect the next time a game starts.";
        Page { title: "Console".into(), note: Some(note.into()), rows }
    }

    fn save_console(&mut self) {
        if let Err(e) = self.console.save(&self.paths) {
            self.toast(format!("Could not save the settings: {e}"));
        }
    }

    /// Display: what PriSm5 does with the finished picture on this screen, one set for every game.
    fn display_page(&mut self) -> Page {
        let Some(s) = self.display.clone() else { return Page::default() };
        let mut rows = Vec::new();
        let modes: Vec<(u32, String)> = st::window_modes().iter().map(|(v, l)| (*v, l.to_string())).collect();
        let (_, labels, at) = options_of(&modes, s.window_mode, |v| format!("Mode {v}"));
        rows.push(Row::choice("window-mode", "Window mode", labels, at));
        if self.modes.monitors.len() > 1 {
            let labels = self.modes.monitors.iter().enumerate().map(|(i, m)| format!("{}: {}{}", i + 1, m.name, if m.primary { " (primary)" } else { "" })).collect();
            rows.push(Row::choice("monitor", "Monitor", labels, self.modes.monitor));
        }
        if cfg!(windows) && !self.modes.rates.is_empty() && s.window_mode == st::EXCLUSIVE {
            let mut labels = vec!["Automatic".to_string()];
            labels.extend(self.modes.rates.iter().map(|r| format!("{r} Hz")));
            let at = self.modes.rates.iter().position(|r| *r == s.display.hz).map_or(0, |i| i + 1);
            rows.push(Row::choice("refresh", "Screen refresh rate", labels, at));
            rows.push(Row::info("Your screen's own rate in fullscreen. Games are not told about it.", ""));
        }
        let limits: Vec<String> = FrameCap::ALL.iter().map(|c| c.label().to_string()).collect();
        let at = FrameCap::ALL.iter().position(|c| *c == s.frame_cap).unwrap_or(0);
        rows.push(Row::choice("frame-cap", "Frame rate limit", limits, at));
        rows.push(Row::info(frame_limit_text(s.frame_cap), ""));
        rows.push(Row::choice("sharpness", "Sharpening", st::SHARPNESS.iter().map(|l| l.to_string()).collect(), s.sharpness as usize));
        rows.push(Row::info("Changes the finished picture only.", ""));
        rows.push(Row::choice("texture-memory", "Texture memory", st::TEXTURE_MEMORY.iter().map(|l| l.to_string()).collect(), s.texture_memory as usize));
        rows.push(Row::info("Smaller textures, less video memory.", ""));
        rows.push(Row::action("reset", "Reset"));
        Page { title: "Display".into(), note: Some("How games are shown on this screen.".into()), rows }
    }

    fn save_display(&mut self) {
        let Some(s) = &self.display else { return };
        if let Err(e) = s.save(&self.paths) {
            self.toast(format!("Could not save the settings: {e}"));
        }
    }

    fn computer_page(&self) -> Page {
        let pc = &self.pc;
        let mut rows = Vec::new();
        rows.push(Row::info("Processor", match &pc.cpu {
            Some(c) => format!("{c}, {} threads", pc.threads),
            None => format!("{} threads", pc.threads),
        }));
        rows.push(Row::info("Memory", setup_core::gb(pc.memory)));
        if pc.rosetta == Some(true) {
            rows.push(Row::info("Rosetta 2", "Installed (the game's code runs translated)"));
        }
        let advice = setup_core::pc::advice(pc);
        if !advice.is_empty() {
            rows.push(Row::heading("Advice"));
            for a in advice {
                rows.push(Row::info(a, ""));
            }
        }
        rows.push(Row::action("back", "Back"));
        Page { title: this_computer().into(), note: None, rows }
    }

    fn open(&mut self, dir: &std::path::Path) {
        let _ = std::fs::create_dir_all(dir);
        if let Err(e) = setup_core::open::open(dir) {
            self.toast(format!("Could not open {} ({e}).", dir.display()));
        }
    }

    fn open_logs(&mut self) {
        let r = match setup_core::logs::newest(&self.paths) {
            Some(d) => setup_core::open::reveal(&d),
            None => {
                let _ = std::fs::create_dir_all(self.paths.logs());
                setup_core::open::open(self.paths.logs())
            }
        };
        if let Err(e) = r {
            self.toast(format!("Could not open the logs ({e})."));
        }
    }

    fn choose_saves(&mut self, to: Option<&std::path::Path>) {
        let t = match sv::choose_location(&self.paths, to) {
            Ok(m) => {
                let mut t = format!("Saves are kept in {} now.", m.saves.display());
                if !m.copied.is_empty() {
                    t.push_str(&format!(" Copied there with their backups: {}.", m.copied.join(", ")));
                }
                if !m.kept.is_empty() {
                    t.push_str(&format!(" It already had saves of {}: those are used.", m.kept.join(", ")));
                }
                t
            }
            Err(e) => format!("The save folder is unchanged: {e}."),
        };
        self.toast(t);
    }

    // ---- What a row does ----

    /// Cross on a row.
    pub(crate) fn activate(&mut self, row: &Row, ctx: &egui::Context) {
        match &row.kind {
            Kind::Choice(opts, at) => return self.choose(row, (at + 1) % opts.len().max(1), ctx),
            Kind::Toggle(on) => return self.toggle(row.id, !on, ctx),
            _ => {}
        }
        match row.id {
            "back" => self.back(),
            "play" => {
                self.screen = Screen::Home;
                self.play(false);
            }
            "play-safe" => {
                self.screen = Screen::Home;
                self.play(true);
            }
            "confirm-yes" => {
                self.screen = Screen::Home;
                self.set_owned(true);
                let safe = self.safe_asked;
                self.play(safe);
            }
            "install" => {
                self.read_installed(ctx);
                self.go(Screen::Install);
            }
            "install-where" => {
                let cur = self.draft.as_ref().map(|d| d.parent.clone());
                let mut dlg = rfd::FileDialog::new().set_title("Where to install the game");
                if let Some(c) = cur.filter(|c| c.is_dir()) {
                    dlg = dlg.set_directory(c);
                }
                let picked = dlg.pick_folder();
                self.drop_presses();
                if let (Some(p), Some(d)) = (picked, self.draft.as_mut()) {
                    d.parent = p;
                }
            }
            "install-recommended" => {
                let rec = self.places.recommended.clone();
                if let Some(d) = self.draft.as_mut() {
                    d.parent = rec;
                }
            }
            "install-go" => self.start_install(ctx),
            "reveal-install" => {
                if let Some((i, _)) = &self.installed {
                    if let Err(e) = setup_core::open::reveal(&i.target) {
                        let t = format!("Could not show {} ({e}).", i.target.display());
                        self.toast(t);
                    }
                }
            }
            "uninstall" => self.go(Screen::UninstallConfirm),
            "uninstall-yes" => {
                if let Some((i, _)) = self.installed.clone() {
                    match inst::uninstall(&i, &self.places, &setup_core::uninstall::chosen_save_folders(&self.paths, &self.per_game_saves())) {
                        Ok(()) => {
                            self.toast(format!("{} is uninstalled.", i.name));
                            self.remove_installed_from_steam(&i);
                        }
                        Err(e) => self.toast(format!("Could not uninstall: {e}")),
                    }
                }
                self.read_installed(ctx);
                self.screen = Screen::Install;
                self.row = 0;
            }
            "shaders" => self.go(Screen::Shaders),
            "prepare-go" => self.start_prepare(ctx, ""),
            "prepare-stop" => {
                if let Some(p) = self.prepare.as_mut() {
                    p.job.stop(&p.paths);
                }
            }
            "saves" => {
                self.read_saves();
                self.go(Screen::Saves);
            }
            "restore" => {
                self.restore = row.arg;
                self.go(Screen::RestoreConfirm);
            }
            "restore-yes" => {
                if let Some(b) = self.saves_view.as_ref().and_then(|v| v.backups.get(self.restore)).cloned() {
                    let (save, when) = (sv::label(&b.save), dsconfig::stamp_text(&b.name));
                    let t = match sv::restore(&b, &dsconfig::utc_stamp()) {
                        Ok(()) => format!("The {save} save from {when} is restored."),
                        Err(e) => format!("The save could not be restored: {e}. The backups are unchanged."),
                    };
                    self.toast(t);
                }
                self.read_saves();
                self.screen = Screen::Saves;
            }
            "import" => self.import_saves(),
            "open-saves" | "open-backups" => {
                if let Some(v) = &self.saves_view {
                    let d = if row.id == "open-saves" { v.folder.clone() } else { sv::backups_root(&v.folder) };
                    self.open(&d);
                }
            }
            "open-ps5-saves" => {
                let d = sv::import_dir(&self.paths);
                self.open(&d);
            }
            "convert" => self.open_optimize(),
            "convert-go" => self.start_convert(ctx),
            "saves-folder" => {
                if let Some(d) = self.pick_folder("Where to keep your games' saves", self.paths.chosen_saves().as_ref()) {
                    if let Some(g) = self.cfg.readonly_holding(&d).or_else(|| self.cfg.readonly_holding(&d.join("saves"))) {
                        self.toast(format!("Games cannot write inside {}, a games or add-ons folder. Choose a saves folder outside it.", g.display()));
                        return;
                    }
                    self.choose_saves(Some(&d));
                }
            }
            "saves-default" => self.choose_saves(None),
            "per-game-off" => self.go(Screen::PerGameConfirm),
            "per-game-off-yes" => {
                self.cfg.saves_before = self.cfg.saves.take();
                self.save_cfg();
                self.toast("Games use PriSm5's own folders now. The per-game folders were left as they are.");
                self.open_tab(Screen::Folders);
            }
            "per-game-on" => {
                if self.cfg.saves_before.as_ref().is_some_and(|s| self.cfg.readonly_holding(s).is_some()) {
                    self.toast("That folder is inside a games or add-ons folder, which games cannot write to.");
                    return;
                }
                self.cfg.saves = self.cfg.saves_before.take();
                self.save_cfg();
                self.toast("Each game uses its own folder again.");
            }
            "program" => {
                let mut dlg = rfd::FileDialog::new().set_title("Choose the PriSm5 program");
                if let Some(d) = self.cfg.program_for(&self.paths).parent() {
                    dlg = dlg.set_directory(d);
                }
                let picked = dlg.pick_file();
                self.drop_presses();
                if let Some(f) = picked {
                    self.cfg.program = Some(f);
                    self.save_cfg();
                }
            }
            "reset" => {
                self.reset_tab = self.screen;
                self.go(Screen::ResetConfirm);
            }
            "reset-yes" => {
                let tab = self.reset_tab;
                let failed = match tab {
                    Screen::Console => {
                        self.console = crate::console::Console::default();
                        let mut failed: Vec<String> = self.console.save(&self.paths).err().map(|e| e.to_string()).into_iter().collect();
                        failed.extend(reset_advanced(&advanced_for(Screen::Console), &self.paths));
                        failed
                    }
                    _ => st::reset_display(&self.paths).err().map(|e| e.to_string()).into_iter().collect(),
                };
                self.toast(if failed.is_empty() { format!("{} is back to its defaults.", tab.tab_name()) } else { format!("Some settings could not be reset: {}", failed.join("; ")) });
                self.open_tab(tab);
            }
            "open-settings" => {
                let d = self.paths.user.clone();
                self.open(&d);
            }
            "computer" => self.go(Screen::Computer),
            "open-logs" => self.open_logs(),
            "advanced-reset" => {
                if self.cfg.program.take().is_some() {
                    self.save_cfg();
                }
                let failed = reset_advanced(&advanced_for(Screen::Advanced), &self.paths);
                self.toast(if failed.is_empty() { format!("Advanced settings are Automatic again. {}", advanced::TAKES_EFFECT) } else { format!("Could not reset: {}", failed.join("; ")) });
            }
            "rescan" => {
                self.rescan(ctx);
                self.screen = Screen::Home;
            }
            "quit" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            id => {
                if !self.folders_activate(row, ctx) && !self.controller_activate(id) && !self.update_activate(id, ctx) && !self.windows_activate(id, ctx) {
                    self.steam_activate(id, ctx);
                }
            }
        }
    }

    /// Left or Right (or Cross) on a row of choices: `at` chosen.
    pub(crate) fn choose(&mut self, row: &Row, at: usize, ctx: &egui::Context) {
        if self.controller_choose(row.id, at) {
            return;
        }
        match row.id {
            "update-channel" => self.update_choose_channel(at, ctx),
            // (Steam's overlay and Xbox Game Bar may also take the PS / Guide button: View + Menu
            // only keeps the game's panel off it.)
            // (The row's `arg`: its setting's place in `advanced::here`, as `setting_rows` made it.)
            "advanced-setting" => {
                let Some(s) = advanced::here().nth(row.arg) else { return };
                let Some((key, _)) = s.options().get(at).cloned() else { return };
                if let Err(e) = s.choose(&self.paths, key) {
                    self.toast(format!("Could not keep the choice for {}: {e}", s.name));
                }
                // (The HDR full-screen brightness is never above the peak: brought down to it.)
                if [dsconfig::hdr::RANGE.id, dsconfig::hdr::PEAK.id, dsconfig::hdr::FULL_SCREEN.id].contains(&s.id) && dsconfig::hdr::tidy(&self.paths.advanced_file()).unwrap_or(false) {
                    self.toast("HDR full-screen brightness lowered to the peak brightness.".to_string());
                }
            }
            "panel-button" => {
                self.cfg.panel_button = PanelButton::ALL[at.min(PanelButton::ALL.len() - 1)];
                self.save_cfg();
            }
            "install-format" => {
                if let Some(d) = self.draft.as_mut() {
                    d.format = if at == 1 { Format::Folder } else { Format::Compact };
                }
            }
            "prepare-threads" => {
                let cpus = self.pc.threads.max(1);
                let n = at + 1;
                self.sh_options.threads = (n != sh::default_threads(cpus)).then_some(n);
                if let Err(e) = self.sh_options.save(&self.paths) {
                    self.toast(format!("Could not keep the choice ({e})."));
                }
            }
            "tv-resolution" => {
                self.console.tv_lines = crate::console::TV_RESOLUTIONS[at.min(crate::console::TV_RESOLUTIONS.len() - 1)].0;
                self.save_console();
            }
            "game-preset" => {
                self.console.preset = crate::console::Preset::ALL[at.min(crate::console::Preset::ALL.len() - 1)];
                self.save_console();
            }
            "tv-refresh" => {
                self.console.tv_hz = crate::console::TV_RATES[at.min(crate::console::TV_RATES.len() - 1)].0;
                self.save_console();
            }
            id => {
                let Some(s) = self.display.as_mut() else { return };
                match id {
                    "window-mode" => {
                        let modes: Vec<(u32, String)> = st::window_modes().iter().map(|(v, l)| (*v, l.to_string())).collect();
                        let (values, _, _) = options_of(&modes, s.window_mode, |_| String::new());
                        s.window_mode = values[at.min(values.len() - 1)];
                    }
                    // (Its own resolutions and rates: the display's and automatic first. The
                    // primary one is kept as "none chosen", so it stays that when they change.)
                    "monitor" => {
                        let Some(m) = self.modes.monitors.get(at) else { return };
                        s.display.monitor = if m.primary { String::new() } else { m.device.clone() };
                        s.display.hz = 0;
                        self.modes = Modes::read(s);
                    }
                    "refresh" => s.display.hz = at.checked_sub(1).and_then(|i| self.modes.rates.get(i).copied()).unwrap_or(0),
                    "frame-cap" => s.frame_cap = FrameCap::ALL[at.min(FrameCap::ALL.len() - 1)],
                    "sharpness" => s.sharpness = at.min(st::SHARPNESS.len() - 1) as u32,
                    "texture-memory" => s.texture_memory = at.min(st::TEXTURE_MEMORY.len() - 1) as u32,
                    _ => return,
                }
                self.save_display();
            }
        }
    }

    fn toggle(&mut self, id: &str, on: bool, ctx: &egui::Context) {
        if self.optimize_toggle(id, on) {
            return;
        }
        match id {
            "owned" => self.set_owned(on),
            "addons" => self.set_addons(on),
            "update-auto" => self.update_toggle_auto(on),
            "prepare-tour" | "prepare-after-update" => {
                if id == "prepare-tour" {
                    self.sh_options.tour = on;
                } else {
                    self.sh_options.after_update = on;
                }
                if let Err(e) = self.sh_options.save(&self.paths) {
                    self.toast(format!("Could not keep the choice ({e})."));
                }
            }
            id => {
                if !self.windows_toggle(id, on) {
                    self.steam_toggle(id, on, ctx);
                }
            }
        }
    }

    /// A page shown from the one shown now (its first row chosen).
    pub(crate) fn go(&mut self, s: Screen) {
        self.screen = s;
        self.row = usize::MAX;
        self.list_top = 0;
    }

    /// Settings' tab `tab` shown, what it shows read anew.
    pub(crate) fn open_tab(&mut self, tab: Screen) {
        match tab {
            Screen::Display => {
                let s = Settings::load(&self.paths);
                self.modes = Modes::read(&s);
                self.display = Some(s);
            }
            Screen::Console => self.console = crate::console::Console::load(&self.paths),
            _ => {}
        }
        self.last_tab = tab;
        self.go(tab);
    }

    /// os.txt's old "Start games fullscreen", moved to Window mode once (on: the player's own
    /// fullscreen kind, else borderless; off: a window) and then left out of os.txt.
    pub(crate) fn move_start_fullscreen(&mut self) {
        let Some(on) = self.cfg.start_fullscreen else { return };
        let mut s = Settings::load(&self.paths);
        s.window_mode = st::window_mode_for_start_fullscreen(on, s.window_mode);
        if let Err(e) = s.save(&self.paths) {
            self.toast(format!("Could not keep the window mode: {e}"));
            return;
        }
        self.cfg.start_fullscreen = None;
        self.save_cfg();
    }

    /// Back: the page this one was opened from.
    pub(crate) fn back(&mut self) {
        // (Settings' tabs go back to the games; with no games folder chosen there is nothing to
        // go back to.)
        if self.screen.tab().is_some() {
            if !self.cfg.no_games_folder() {
                self.go(Screen::Home);
            }
            return;
        }
        let to = match self.windows_back() {
            Some(Some(to)) => to,
            Some(None) => return,
            None if self.controller_back().is_some() => self.controller_back().unwrap_or(Screen::Settings),
            None if self.folders_back().is_some() => self.folders_back().unwrap_or(Screen::Settings),
            None => match self.screen {
                Screen::Computer | Screen::Updates => Screen::Settings,
                Screen::PerGameConfirm => Screen::Folders,
                Screen::UpdateNotes => self.upd.notes_from,
                Screen::ResetConfirm => self.reset_tab,
                Screen::SteamConfirm if self.steam.from_settings => Screen::Settings,
                Screen::Saves | Screen::Install | Screen::Shaders | Screen::ConvertAsk | Screen::SteamConfirm => Screen::Options,
                Screen::RestoreConfirm => Screen::Saves,
                Screen::UninstallConfirm => Screen::Install,
                _ => Screen::Home,
            },
        };
        // (Back to a list chooses the row the page was opened from.)
        let from = self.screen;
        self.go(to);
        self.return_row = Some(from);
    }
}

/// The chosen game's saves page: its save folder, its saves and backups.
pub struct SavesView {
    pub folder: PathBuf,
    pub saves: Vec<sv::Save>,
    pub backups: Vec<sv::Backup>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsconfig::advanced::Choice;
    use dsconfig::paths::Layout;

    static FIRST: Setting = Setting {
        id: "first_test",
        name: "First",
        about: "The first.",
        choices: &[Choice { key: "a", label: "A" }, Choice { key: "b", label: "B" }],
        automatic: "a",
        systems: &["windows", "linux", "macos"],
    };
    static SECOND: Setting = Setting { id: "second_test", name: "Second", about: "The second.", choices: &[Choice { key: "x", label: "X" }], automatic: "x", systems: &["windows", "linux", "macos"] };

    fn folders(name: &str) -> (Paths, PathBuf) {
        let dir = std::env::temp_dir().join(format!("prism5-os-advanced-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        (Paths { layout: Layout::Portable, exe_dir: dir.clone(), user: dir.join("user"), cache: dir.join("cache"), root: None }, dir)
    }

    fn chosen_at(r: &Row) -> (&str, Vec<String>, usize) {
        match &r.kind {
            Kind::Choice(o, at) => (r.label.as_str(), o.clone(), *at),
            k => panic!("{k:?}"),
        }
    }

    /// Every setting given, Automatic first and in use until one is chosen, its sentence under
    /// it; Reset all brings them back.
    #[test]
    fn setting_rows_follow_the_list() {
        let (p, dir) = folders("rows");
        let list = [(0, &FIRST), (1, &SECOND)];
        let rows = setting_rows(&list, &p);
        let settings: Vec<&Row> = rows.iter().filter(|r| r.id == "advanced-setting").collect();
        assert_eq!(settings.iter().map(|r| r.arg).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(chosen_at(settings[0]), ("First", vec!["Automatic (A)".into(), "A".into(), "B".into()], 0));
        assert!(rows.iter().any(|r| r.label == "The second."));
        FIRST.choose(&p, Some("b")).unwrap();
        let rows = setting_rows(&list, &p);
        assert_eq!(chosen_at(rows.iter().find(|r| r.id == "advanced-setting").unwrap()).2, 2);
        assert!(reset_advanced(&list, &p).is_empty());
        assert_eq!(FIRST.chosen(&p), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Each advanced setting is on one tab: HDR on Console, the harmless ones on System, touch
    /// mode on Controller, the rest on Advanced; each keeps its place in `advanced::here`.
    #[test]
    fn advanced_settings_are_on_their_tabs() {
        let ids = |t| advanced_for(t).iter().map(|(_, s)| s.id).collect::<Vec<_>>();
        assert_eq!(ids(Screen::Console), ["hdr", "hdr_range", "hdr_peak", "hdr_full_screen", "hdr_black"]);
        assert!(ids(Screen::Settings).iter().all(|id| SYSTEM_SETTINGS.contains(id)));
        assert!(ids(Screen::Settings).contains(&"build_shaders_first"));
        assert!(ids(Screen::Controller).iter().all(|id| CONTROLLER_SETTINGS.contains(id)));
        let adv = ids(Screen::Advanced);
        assert!(adv.iter().all(|id| !CONSOLE_SETTINGS.contains(id) && !SYSTEM_SETTINGS.contains(id) && !CONTROLLER_SETTINGS.contains(id)));
        let total: usize = crate::app::TABS.iter().map(|t| advanced_for(*t).len()).sum();
        assert_eq!(total, advanced::here().count(), "every setting on exactly one tab");
        for t in crate::app::TABS {
            for (i, s) in advanced_for(t) {
                assert_eq!(advanced::here().nth(i).map(|x| x.id), Some(s.id));
            }
        }
    }
}
