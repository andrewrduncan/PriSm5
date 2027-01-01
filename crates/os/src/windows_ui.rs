//! What PriSm5 OS does on Windows only (the former launcher's features):
//!
//! - NVIDIA's DLSS file (`setup_core::dlss`): Display settings offers to download it from NVIDIA's
//!   DLSS SDK once the player accepts NVIDIA's license, and shows the download's progress.
//! - The shader cache folder (`setup_core::cachemove`, installed copies only): Settings shows the
//!   folder and moves it to another drive, or back to the default one; at the start, a recorded
//!   folder that is not there is said, with Try again or the default folder from then on.
//! - Uninstall PriSm5 (`setup_core::uninstall`): the program files, prepared shaders, logs and
//!   settings, the saves only when asked; the folder of the running program is shown to delete
//!   once PriSm5 OS has closed.
//!
//! The rows appear only where `setup_core` offers each (Windows); the code builds everywhere.

use crate::app::{App, Screen};
use crate::menu::{Page, Row};
use dsconfig::paths::Paths;
use eframe::egui;
use setup_core::{cachemove, dlss, uninstall};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Slot<T> = Arc<Mutex<Option<T>>>;

/// A download of NVIDIA's files under way.
struct DlssJob {
    done: Arc<AtomicU64>,
    total: u64,
    result: Slot<Result<(), String>>,
}

/// A move of the cache folder under way.
struct CacheJob {
    from: PathBuf,
    to: PathBuf,
    progress: Arc<Mutex<(cachemove::Phase, u64, u64)>>,
    cancel: Arc<AtomicBool>,
    result: Slot<Result<cachemove::Moved, String>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
pub struct WinState {
    dlss: Option<DlssJob>,
    /// The cache folder's size and its drive's free bytes (measured on a thread).
    cache_size: Option<Slot<(u64, Option<u64>)>>,
    /// A picked folder's plan, asked about before it is carried out.
    cache_plan: Option<cachemove::Plan>,
    cache: Option<CacheJob>,
    /// At the start: why the recorded cache folder cannot be used.
    cache_problem: Option<String>,
    /// What Uninstall removes besides the programs (measured on a thread), whether there are
    /// saves, and the player's choice about them.
    data_size: Option<Slot<u64>>,
    saves_found: bool,
    delete_saves: bool,
    /// Uninstall's outcome (its last page).
    uninstalled: Option<uninstall::Outcome>,
}

fn peek<T: Clone>(s: &Option<Slot<T>>) -> Option<T> {
    s.as_ref().and_then(|s| s.lock().unwrap().clone())
}

fn measure<T: Send + 'static>(ctx: &egui::Context, f: impl FnOnce() -> T + Send + 'static) -> Slot<T> {
    let slot = Arc::new(Mutex::new(None));
    let (s2, c2) = (slot.clone(), ctx.clone());
    std::thread::spawn(move || {
        let v = f();
        *s2.lock().unwrap() = Some(v);
        c2.request_repaint();
    });
    slot
}

impl App {
    /// Why the cache folder cannot move, or PriSm5 be uninstalled, now.
    fn win_busy(&self) -> Option<&'static str> {
        if self.running.is_some() {
            return Some("Close the game first.");
        }
        if self.prepare.is_some() {
            return Some("Shaders are being prepared. Stop preparing them first (the game's options, Prepare shaders).");
        }
        if self.conversion.is_some() {
            return Some("A game is being converted. Wait until it is done.");
        }
        if self.install.is_some() {
            return Some("A game is being installed. Wait until it is done.");
        }
        if self.win.cache.is_some() {
            return Some("Prepared shaders and logs are being moved. Wait until it is done.");
        }
        if self.steam_working() {
            return Some("Steam's library is being changed. Wait until it is done.");
        }
        if self.win.dlss.is_some() {
            return Some("NVIDIA's DLSS file is being downloaded. Wait until it is done.");
        }
        None
    }

    /// Whether the cache folder is being moved (games and shader preparations wait for it).
    pub(crate) fn cache_moving(&self) -> bool {
        self.win.cache.is_some()
    }

    /// Whether the recorded cache folder was missing at the start and the player has not answered.
    pub(crate) fn cache_missing(&self) -> bool {
        self.win.cache_problem.is_some()
    }

    /// The folders of each game's own saves (os.txt's, also after "Stop using per-game folders").
    pub(crate) fn per_game_saves(&self) -> Vec<PathBuf> {
        self.cfg.saves.iter().chain(self.cfg.saves_before.iter()).cloned().collect()
    }

    /// The games and add-ons folders, the games installed as apps and the saves the player chose a place for:
    /// never moved into or removed, wherever they are.
    fn game_folders(&self) -> Vec<PathBuf> {
        let installed = setup_core::install::installed(&self.places).into_iter().map(|i| i.target);
        self.cfg.games_dirs().into_iter().chain(self.cfg.games.iter().cloned()).chain(self.cfg.addons_dirs()).chain(uninstall::chosen_save_folders(&self.paths, &self.per_game_saves())).chain(installed).collect()
    }

    /// At the start (Windows' installed layout): a recorded cache folder that is not there is
    /// said before anything else.
    pub(crate) fn windows_startup(&mut self) {
        if let Some(why) = cachemove::problem(&self.paths) {
            self.win.cache_problem = Some(why);
            self.go(Screen::CacheMissing);
        }
    }

    fn leave_startup(&mut self) {
        self.win.cache_problem = None;
        self.last_prepare = setup_core::shaders::LastRun::load(&self.paths);
        self.go(if self.cfg.no_games_folder() { Screen::Settings } else { Screen::Home });
    }

    // ---- Rows on the shared pages ----

    /// Settings' rows: the shader cache folder, Uninstall PriSm5.
    pub(crate) fn windows_settings_rows(&self) -> Vec<Row> {
        let mut rows = Vec::new();
        if cachemove::offered(&self.paths) {
            rows.push(Row::action("cache", "Shader cache folder").value(setup_core::short(&self.paths.cache, 56)));
        }
        if uninstall::offered(&self.paths) {
            rows.push(Row::action("uninstall-prism5", "Uninstall PriSm5…"));
        }
        rows
    }

    /// Display settings' rows: NVIDIA's DLSS file.
    pub(crate) fn dlss_rows(&self) -> Vec<Row> {
        if !dlss::offered() {
            return Vec::new();
        }
        let mut rows = vec![Row::heading("NVIDIA DLSS")];
        match &self.win.dlss {
            Some(j) => {
                let d = j.done.load(Relaxed).min(j.total);
                let frac = d as f32 / j.total.max(1) as f32;
                rows.push(Row::action("dlss-get", "Download NVIDIA's DLSS file").value(format!("{:.0}%", frac * 100.0)).enabled(false));
                rows.push(Row::progress("Downloading from NVIDIA's DLSS SDK", frac, format!("{} of {} MB", dlss::mb(d), dlss::mb(j.total))));
            }
            None => {
                let missing = !dlss::missing(&self.paths.upscalers()).is_empty();
                rows.push(Row::action("dlss-get", "Download NVIDIA's DLSS file").value(if missing { "Missing" } else { "In place" }).enabled(missing));
            }
        }
        rows.push(Row::action("dlss-license", "NVIDIA's license"));
        rows
    }

    // ---- Pages ----

    pub(crate) fn windows_page(&self) -> Page {
        match self.screen {
            Screen::DlssConfirm => self.dlss_confirm_page(),
            Screen::CacheFolder => self.cache_page(),
            Screen::CacheConfirm => self.cache_confirm_page(),
            Screen::CacheMissing => {
                let why = self.win.cache_problem.clone().unwrap_or_default();
                let note = format!("{why}\n\nChoose Try again once it is back, or keep prepared shaders and logs in {} from now on.", Paths::default_cache().display());
                Page {
                    title: "The shader cache folder is missing".into(),
                    note: Some(note),
                    rows: vec![Row::action("cache-retry", "Try again"), Row::action("cache-use-default", "Use the default folder from now on")],
                }
            }
            Screen::PrismUninstall => self.uninstall_page(),
            Screen::PrismUninstallSaves => Page {
                title: "Delete your saves too?".into(),
                note: Some("The saves PriSm5 keeps for your games, and their backups, are deleted with it. They cannot be brought back. Saves in a folder you chose yourself stay.".into()),
                rows: vec![Row::action("back", "Cancel"), Row::action("uninstall-prism5-saves", "Uninstall and delete my saves")],
            },
            Screen::PrismUninstalled => self.uninstalled_page(),
            _ => Page::default(),
        }
    }

    fn dlss_confirm_page(&self) -> Page {
        let dir = self.paths.upscalers();
        let miss = dlss::missing(&dir);
        let names = miss.iter().map(|f| f.name).collect::<Vec<_>>().join(" and ");
        let one = miss.len() <= 1;
        let (noun, it) = if one { ("file", "it") } else { ("files", "them") };
        let note = format!(
            "{names} ({} MB) comes from NVIDIA's DLSS SDK on GitHub. It is NVIDIA's software, not part of PriSm5. By downloading {it} you accept NVIDIA's license: {}\n\nPriSm5 checks the {noun} (size and SHA-256) and puts {it} in the upscalers folder, {}. You can copy your own {names} there instead.",
            dlss::mb(dlss::total(&miss)),
            dlss::LICENSE,
            setup_core::short(&dir, 70)
        );
        Page {
            title: format!("Download NVIDIA's DLSS {noun}?"),
            note: Some(note),
            rows: vec![Row::action("back", "Cancel"), Row::action("dlss-accept", "Accept and download"), Row::action("dlss-license", "Read NVIDIA's license")],
        }
    }

    fn cache_page(&self) -> Page {
        let mut rows = vec![Row::info("Folder", setup_core::short(&self.paths.cache, 70))];
        let (size, free) = match peek(&self.win.cache_size) {
            Some((b, f)) => (setup_core::gb(b), f.map_or("Unknown".to_string(), setup_core::gb)),
            None => ("Measuring…".to_string(), "Measuring…".to_string()),
        };
        rows.push(Row::info("Size", size));
        rows.push(Row::info("Free on its drive", free));
        rows.push(Row::action("cache-move", "Move to another drive…"));
        if cachemove::moved(&self.paths) {
            rows.push(Row::action("cache-default", "Use the default folder").value(setup_core::short(&Paths::default_cache(), 56)));
        }
        rows.push(Row::action("cache-open", "Open the folder"));
        rows.push(Row::action("back", "Back"));
        let mut note = "Prepared shaders, logs and the games' working folders. Prepared shaders can grow to 5 GB: when this drive is full, keep them on another one. Games, shader preparations, conversions and installs wait while they move.".to_string();
        if let Some(why) = self.win_busy() {
            note.push_str(&format!("\n\n{why}"));
        }
        Page { title: "Shader cache folder".into(), note: Some(note), rows }
    }

    fn cache_confirm_page(&self) -> Page {
        let Some(plan) = &self.win.cache_plan else { return Page { title: "Shader cache folder".into(), note: None, rows: vec![Row::action("back", "Back")] } };
        let (title, go) = match plan {
            cachemove::Plan::UseAsIs { .. } => ("Use this folder?", "Use it"),
            cachemove::Plan::Move { .. } => ("Move prepared shaders and logs?", "Move"),
        };
        Page { title: title.into(), note: Some(plan.question()), rows: vec![Row::action("back", "Cancel"), Row::action("cache-go", go)] }
    }

    fn uninstall_page(&self) -> Page {
        let data = peek(&self.win.data_size).map_or("measuring…".to_string(), setup_core::gb);
        let mut note = format!(
            "This removes PriSm5's program files, its prepared shaders, logs and settings ({data}). Your game files, add-ons, games installed as apps and your own DLSS file are not touched."
        );
        note.push_str(if self.win.saves_found { " Your saves stay unless you choose to delete them too; deleted saves are gone for good." } else { " No saves were found." });
        if let Some(why) = self.win_busy() {
            note.push_str(&format!("\n\n{why}"));
        }
        Page {
            title: "Uninstall PriSm5?".into(),
            note: Some(note),
            rows: vec![
                Row::action("back", "Cancel"),
                Row::toggle("uninstall-saves", "Also delete my saves", self.win.delete_saves).enabled(self.win.saves_found),
                Row::action("uninstall-prism5-yes", "Uninstall"),
            ],
        }
    }

    fn uninstalled_page(&self) -> Page {
        let Some(o) = &self.win.uninstalled else { return Page::default() };
        let mut rows = Vec::new();
        if !o.failed.is_empty() {
            rows.push(Row::heading("Could not be removed"));
            rows.extend(o.failed.iter().map(|f| Row::info(f.clone(), "")));
        }
        if !o.kept.is_empty() {
            rows.push(Row::heading("Kept"));
            rows.extend(o.kept.iter().map(|k| Row::info(k.clone(), "")));
        }
        rows.push(Row::action("uninstalled-close", "Show the folder and close PriSm5"));
        let what = match &o.left {
            Some(f) => format!("{} cannot delete its own program while it runs: once it has closed, delete {} (and the folder {}, when nothing of yours is in it).", crate::TITLE, f.display(), o.folder.display()),
            None => format!("Once {} has closed, delete the folder {} when nothing of yours is in it.", crate::TITLE, o.folder.display()),
        };
        let head = if o.failed.is_empty() { "PriSm5 was removed." } else { "PriSm5 was removed, except for some files." };
        Page { title: "PriSm5 is uninstalled".into(), note: Some(format!("{head} {what}")), rows }
    }

    // ---- What the rows do ----

    /// Cross on one of this module's rows: false when the row is not one of them.
    pub(crate) fn windows_activate(&mut self, id: &str, ctx: &egui::Context) -> bool {
        match id {
            "dlss-get" => {
                if self.win.dlss.is_none() && !dlss::missing(&self.paths.upscalers()).is_empty() {
                    self.go(Screen::DlssConfirm);
                }
            }
            "dlss-license" => {
                if let Err(e) = setup_core::open::open(dlss::LICENSE) {
                    self.toast(format!("Could not open {} ({e}).", dlss::LICENSE));
                }
            }
            "dlss-accept" => {
                self.start_dlss(ctx);
                self.back();
            }
            "cache" => {
                self.measure_cache(ctx);
                self.go(Screen::CacheFolder);
            }
            "cache-move" | "cache-default" => {
                if let Some(why) = self.win_busy() {
                    self.toast(why);
                    return true;
                }
                let picked = if id == "cache-move" {
                    let Some(p) = self.pick_folder("Choose where to keep prepared shaders and logs", None) else { return true };
                    p
                } else {
                    let d = Paths::default_cache();
                    d.parent().map(PathBuf::from).unwrap_or(d)
                };
                match cachemove::plan(&self.paths, &picked, &self.game_folders()) {
                    Ok(p) => {
                        self.win.cache_plan = Some(p);
                        self.go(Screen::CacheConfirm);
                    }
                    Err(e) => self.toast(e),
                }
            }
            "cache-go" => self.start_cache_move(ctx),
            "cache-open" => {
                if let Err(e) = setup_core::open::open(&self.paths.cache) {
                    let t = format!("Could not open {} ({e}).", self.paths.cache.display());
                    self.toast(t);
                }
            }
            "cache-retry" => {
                let p = Paths::current();
                match cachemove::problem(&p) {
                    Some(why) => {
                        self.win.cache_problem = Some(why);
                        self.toast("The folder is still not there.");
                    }
                    None => {
                        self.paths = p;
                        self.leave_startup();
                    }
                }
            }
            "cache-use-default" => match cachemove::use_default(&self.paths) {
                Ok(p) => {
                    self.paths = p;
                    let t = format!("Prepared shaders and logs are kept in {} from now on.", self.paths.cache.display());
                    self.toast(t);
                    self.leave_startup();
                }
                Err(e) => self.toast(e),
            },
            "uninstall-prism5" => {
                let p = self.paths.clone();
                self.win.data_size = Some(measure(ctx, move || uninstall::data_size(&p)));
                self.win.saves_found = uninstall::saves_found(&self.paths);
                self.win.delete_saves = false;
                self.go(Screen::PrismUninstall);
            }
            "uninstall-prism5-yes" | "uninstall-prism5-saves" => {
                if let Some(why) = self.win_busy() {
                    self.toast(why);
                    return true;
                }
                let saves = self.win.delete_saves && self.win.saves_found;
                if saves && id == "uninstall-prism5-yes" {
                    self.go(Screen::PrismUninstallSaves);
                    return true;
                }
                // (Read before its record goes.)
                let chosen = self.paths.chosen_saves();
                match uninstall::uninstall(&self.paths, saves, &self.game_folders()) {
                    Ok(mut o) => {
                        if let Some(d) = chosen.filter(|d| d.is_dir()) {
                            o.kept.push(format!("The saves in the folder you chose, {}, are kept.", d.display()));
                        }
                        for d in self.per_game_saves().iter().filter(|d| d.is_dir()) {
                            o.kept.push(format!("The games' own save folders in {} are kept.", d.display()));
                        }
                        self.win.uninstalled = Some(o);
                        self.go(Screen::PrismUninstalled);
                    }
                    Err(why) => self.toast(why),
                }
            }
            "uninstalled-close" => {
                if let Some(o) = &self.win.uninstalled {
                    let _ = match &o.left {
                        Some(f) => setup_core::open::reveal(f),
                        None => setup_core::open::open(&o.folder),
                    };
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            _ => return false,
        }
        true
    }

    /// A toggle of this module's: false when it is not one of them.
    pub(crate) fn windows_toggle(&mut self, id: &str, on: bool) -> bool {
        if id != "uninstall-saves" {
            return false;
        }
        self.win.delete_saves = on;
        true
    }

    /// Back from this module's pages: the page shown then (None: Back does nothing here).
    pub(crate) fn windows_back(&self) -> Option<Option<Screen>> {
        Some(match self.screen {
            Screen::DlssConfirm => Some(Screen::Display),
            Screen::CacheFolder | Screen::PrismUninstall => Some(Screen::Settings),
            Screen::CacheConfirm => Some(Screen::CacheFolder),
            Screen::PrismUninstallSaves => Some(Screen::PrismUninstall),
            // (Answered before anything else; and nothing is left to go back to.)
            Screen::CacheMissing | Screen::PrismUninstalled | Screen::CacheMoving => None,
            _ => return None,
        })
    }

    fn measure_cache(&mut self, ctx: &egui::Context) {
        let dir = self.paths.cache.clone();
        self.win.cache_size = Some(measure(ctx, move || (cachemove::tree_size(&dir), setup_core::install::free_space(&dir))));
    }

    fn start_dlss(&mut self, ctx: &egui::Context) {
        let dir = self.paths.upscalers();
        let miss = dlss::missing(&dir);
        if self.win.dlss.is_some() || miss.is_empty() {
            return;
        }
        let total = dlss::total(&miss);
        let done = Arc::new(AtomicU64::new(0));
        let result = Arc::new(Mutex::new(None));
        let (d, r, c) = (done.clone(), result.clone(), ctx.clone());
        std::thread::spawn(move || {
            let out = dlss::fetch(&dir, &d);
            *r.lock().unwrap() = Some(out);
            c.request_repaint();
        });
        self.win.dlss = Some(DlssJob { done, total, result });
    }

    fn start_cache_move(&mut self, ctx: &egui::Context) {
        if let Some(why) = self.win_busy() {
            self.toast(why);
            return;
        }
        let Some(plan) = self.win.cache_plan.take() else { return };
        let total = match &plan {
            cachemove::Plan::Move { total, .. } => *total,
            _ => 0,
        };
        let progress = Arc::new(Mutex::new((cachemove::Phase::Copying, 0, total)));
        let cancel = Arc::new(AtomicBool::new(false));
        let result = Arc::new(Mutex::new(None));
        let (p2, x2, r2, c2, user, plan2) = (progress.clone(), cancel.clone(), result.clone(), ctx.clone(), self.paths.user.clone(), plan.clone());
        let thread = std::thread::spawn(move || {
            let r = cachemove::carry_out(
                &plan2,
                &user,
                &|phase, done, total| {
                    *p2.lock().unwrap() = (phase, done, total);
                    c2.request_repaint_after(Duration::from_millis(100));
                },
                &x2,
            );
            *r2.lock().unwrap() = Some(r);
            c2.request_repaint();
        });
        self.win.cache = Some(CacheJob { from: self.paths.cache.clone(), to: plan.to().to_path_buf(), progress, cancel, result, thread: Some(thread) });
        self.screen = Screen::CacheMoving;
    }

    /// Stop (Back, or the card's button): the copy stops before its next file. The old folder's
    /// removal, once begun, goes to its end.
    pub(crate) fn cache_stop(&mut self) {
        if let Some(j) = &self.win.cache
            && j.progress.lock().unwrap().0 == cachemove::Phase::Copying
        {
            j.cancel.store(true, Relaxed);
        }
    }

    /// The move's progress card.
    pub(crate) fn draw_cache_moving(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: egui::Rect, s: f32) {
        let Some(j) = &self.win.cache else { return };
        let (phase, done, total) = *j.progress.lock().unwrap();
        let stopping = j.cancel.load(Relaxed);
        let removing = phase == cachemove::Phase::Removing;
        let what = if stopping {
            "Stopping…".to_string()
        } else if removing {
            format!("Removing the old folder {}…", setup_core::short(&j.from, 50))
        } else {
            format!("To {}…", setup_core::short(&j.to, 60))
        };
        if crate::app::progress_card(ui, p, r, s, "Moving prepared shaders and logs", &what, done, total, "Stop", stopping || removing) {
            j.cancel.store(true, Relaxed);
        }
    }

    /// The download's and the move's ends (every frame).
    pub(crate) fn poll_windows(&mut self, ctx: &egui::Context) {
        if let Some(j) = &self.win.dlss {
            let r = j.result.lock().unwrap().take();
            match r {
                None => ctx.request_repaint_after(Duration::from_millis(250)),
                Some(r) => {
                    self.win.dlss = None;
                    let t = match r {
                        Ok(()) if self.running.is_some() => "NVIDIA's DLSS file is ready from the game's next start. Choose DLSS as the Upscaler in Display settings.".to_string(),
                        Ok(()) => "NVIDIA's DLSS file is ready. Choose DLSS as the Upscaler in Display settings.".to_string(),
                        Err(e) => format!("NVIDIA's DLSS file could not be downloaded: {e}. You can copy your own {} into the upscalers folder instead.", dlss::FILE),
                    };
                    self.toast(t);
                }
            }
        }
        let Some(j) = self.win.cache.as_mut() else { return };
        let Some(r) = j.result.lock().unwrap().take() else { return };
        if let Some(t) = j.thread.take() {
            let _ = t.join();
        }
        let (from, to) = (j.from.clone(), j.to.clone());
        self.win.cache = None;
        let t = match r {
            Ok(m) => {
                // (The new folder from now on: for the games started next, `cachemove::hand_over`.)
                self.paths.cache = m.to.clone();
                self.last_prepare = setup_core::shaders::LastRun::load(&self.paths);
                let mut t = format!("Prepared shaders and logs are now kept in {}.", m.to.display());
                if !m.left.is_empty() {
                    t.push_str(&format!(" Some files of the old folder could not be removed; you can delete {} yourself.", from.display()));
                }
                t
            }
            Err(e) if e == "stopped" => format!("The move was stopped. Prepared shaders and logs stay in {}.", from.display()),
            Err(e) => format!("The move to {} did not finish: {e}. Prepared shaders and logs stay in {}.", to.display(), from.display()),
        };
        self.toast(t);
        if self.screen == Screen::CacheMoving {
            self.measure_cache(ctx);
            self.go(Screen::CacheFolder);
            self.return_row = Some(Screen::CacheConfirm);
        }
    }

    /// PriSm5 OS closing: a move is stopped (or its old folder's removal finished) and waited for;
    /// a download stops with the program (it goes on from its part file next time).
    pub(crate) fn windows_exit(&mut self) {
        if let Some(j) = self.win.cache.as_mut() {
            j.cancel.store(true, Relaxed);
            if let Some(t) = j.thread.take() {
                let _ = t.join();
            }
        }
    }
}
