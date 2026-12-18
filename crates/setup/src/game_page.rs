//! The Game page: the game folder, its `.zar` archive or a `.pkg` package, checked on a thread of
//! its own when chosen (`setup_core::game::check`, which reads the executable) and kept in
//! game.txt once it passes; Convert to .zar for a folder or package (`dsconfig::convert`, on a
//! thread, with its progress and Stop); what the player says they own of it; what this computer
//! brings; safe mode for the next start (Windows).

use crate::app::App;
use dsconfig::owned::Owned;
use dsconfig::paths::Paths;
use eframe::egui;
use dsconfig::convert::Phase;
use setup_core::game::Checked;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A conversion into a `.zar` under way: its thread converts, the page shows its progress.
struct Convert {
    out: PathBuf,
    progress: Arc<Mutex<(Phase, u64, u64)>>,
    stop: Arc<AtomicBool>,
    result: Arc<Mutex<Option<std::io::Result<dsconfig::zar::Written>>>>,
}

pub struct GamePage {
    pub ctx: egui::Context,
    /// The folder or archive as typed or picked.
    field: String,
    checked: Option<Checked>,
    /// A check under way: its result once done, and whether to keep the folder then.
    job: Option<(Arc<Mutex<Option<Checked>>>, bool)>,
    /// Safe mode for the next start only (Windows).
    pub safe_mode: bool,
    /// What the player says they own of the checked game.
    owned: Owned,
    convert: Option<Convert>,
    /// The last conversion's outcome: whether it worked, what to say, the `.zar` made.
    converted: Option<(bool, String, Option<PathBuf>)>,
}

impl GamePage {
    pub fn new(paths: &Paths, ctx: &egui::Context) -> GamePage {
        let mut p = GamePage { ctx: ctx.clone(), field: String::new(), checked: None, job: None, safe_mode: dsconfig::paths::Launch::load(paths).safe_mode, owned: Owned::default(), convert: None, converted: None };
        if let Some(d) = paths.chosen_game().filter(|d| d.exists()) {
            p.field = d.display().to_string();
            p.start_check(false);
        }
        p
    }

    pub fn ok(&self) -> bool {
        self.checked.as_ref().is_some_and(Checked::ok)
    }

    /// The player said they own the checked game.
    pub fn owned(&self) -> bool {
        self.owned.game
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    pub fn checked(&self) -> Option<&Checked> {
        self.checked.as_ref()
    }

    /// Checks the field's folder (`keep`: kept in game.txt when it passes).
    fn start_check(&mut self, keep: bool) {
        let dir = PathBuf::from(self.field.trim().trim_matches('"'));
        if dir.as_os_str().is_empty() {
            self.checked = None;
            return;
        }
        let slot = Arc::new(Mutex::new(None));
        let (s2, ctx) = (slot.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            *s2.lock().unwrap() = Some(setup_core::game::check(&dir));
            ctx.request_repaint();
        });
        self.job = Some((slot, keep));
    }

    /// A finished check: taken, and kept when asked. Returns a status line when there is one.
    pub fn poll(&mut self) -> Option<String> {
        let (slot, keep) = self.job.as_ref()?;
        let c = slot.lock().unwrap().take()?;
        let keep = *keep;
        self.job = None;
        let mut status = None;
        if keep {
            if let Ok(g) = &c.game {
                let paths = Paths::current();
                status = Some(match paths.set_game(&g.app) {
                    Ok(()) => "The game folder is kept for the next start.".to_string(),
                    Err(e) => format!("Could not save the game folder: {e}"),
                });
            }
        }
        self.owned = c.id().map(|id| Owned::load(&Paths::current(), id)).unwrap_or_default();
        self.checked = Some(c);
        status
    }

    /// Convert to .zar: asks where (beside the game, named after it, by default), then converts
    /// on a thread of its own. The original is kept; the player removes it if they want.
    fn start_convert(&mut self) {
        let Some(src) = self.checked.as_ref().and_then(Checked::convertible).cloned() else { return };
        let beside = dsconfig::convert::zar_beside(src.path());
        let mut d = rfd::FileDialog::new().set_title("Save the game as a .zar archive").add_filter(".zar archives", &["zar"]);
        if let Some(dir) = beside.parent() {
            d = d.set_directory(dir);
        }
        if let Some(name) = beside.file_name() {
            d = d.set_file_name(name.to_string_lossy());
        }
        let Some(mut out) = d.save_file() else { return };
        if out.extension().is_none() {
            out.set_extension("zar");
        }
        let job = Convert { out: out.clone(), progress: Arc::new(Mutex::new((Phase::Writing, 0, 0))), stop: Arc::new(AtomicBool::new(false)), result: Arc::new(Mutex::new(None)) };
        let (progress, stop, result, ctx) = (job.progress.clone(), job.stop.clone(), job.result.clone(), self.ctx.clone());
        self.converted = None;
        std::thread::spawn(move || {
            let r = dsconfig::convert::convert(&src, &out, dsconfig::convert::default_threads(), &|phase, done, total| {
                *progress.lock().unwrap() = (phase, done, total);
                ctx.request_repaint();
                !stop.load(Ordering::Relaxed)
            });
            *result.lock().unwrap() = Some(r);
            ctx.request_repaint();
        });
        self.convert = Some(job);
    }

    /// A finished conversion: its outcome taken. Returns a status line.
    pub fn poll_convert(&mut self) -> Option<String> {
        let r = self.convert.as_ref()?.result.lock().unwrap().take()?;
        let job = self.convert.take()?;
        Some(match r {
            Ok(w) => {
                let name = job.out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.converted = Some((true, format!("{name} is ready: {} files, {}, checked byte for byte against the original. The original was kept; delete it yourself if you no longer want it.", w.files, setup_core::gb(w.bytes_out)), Some(job.out)));
                format!("{name} is ready.")
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                self.converted = Some((false, "The conversion was stopped; nothing of it was kept.".into(), None));
                "The conversion was stopped.".into()
            }
            Err(e) => {
                self.converted = Some((false, format!("The conversion did not finish ({e}); nothing of it was kept."), None));
                "The conversion did not finish.".into()
            }
        })
    }

    fn pick(&mut self, archive: bool) {
        let start = Path::new(self.field.trim()).parent().filter(|p| p.is_dir()).map(Path::to_path_buf);
        let mut d = rfd::FileDialog::new();
        if let Some(s) = start {
            d = d.set_directory(s);
        }
        let picked = if archive {
            d.set_title("A PS5 game as a .zar archive or a .pkg package").add_filter(".zar archives and .pkg packages", &["zar", "pkg"]).pick_file()
        } else {
            d.set_title("A PS5 game's folder (it holds eboot.bin and sce_sys)").pick_folder()
        };
        if let Some(p) = picked {
            self.field = p.display().to_string();
            self.start_check(true);
        }
    }
}

pub fn show(app: &mut App, ui: &mut egui::Ui) {
    crate::pages::heading(ui, "Game");
    let page = &mut app.game;
    ui.horizontal(|ui| {
        ui.label("Game:");
        let field = ui.add_sized([ui.available_width() - 260.0, 24.0], egui::TextEdit::singleline(&mut page.field).hint_text("the folder with eboot.bin and sce_sys, a .zar archive or a .pkg package"));
        let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let busy = page.busy();
        if ui.add_enabled(!busy, egui::Button::new("Folder...")).clicked() {
            page.pick(false);
        }
        if ui.add_enabled(!busy, egui::Button::new(".zar or .pkg file...")).clicked() {
            page.pick(true);
        }
        if ui.add_enabled(!busy, egui::Button::new("Check")).clicked() || (enter && !busy) {
            page.start_check(true);
        }
    });
    ui.add_space(8.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if page.busy() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Checking the game...");
            });
        } else {
            match &page.checked {
                None => {
                    ui.label(setup_core::game::PROMPT);
                }
                Some(c) => {
                    let color = if !c.ok() {
                        ui.visuals().error_fg_color
                    } else if c.warning {
                        ui.visuals().warn_fg_color
                    } else {
                        egui::Color32::from_rgb(120, 200, 120)
                    };
                    ui.label(egui::RichText::new(&c.text).color(color));
                }
            }
        }
    });

    convert_box(app, ui);

    if let Some(id) = app.game.checked().filter(|c| c.ok()).and_then(|c| c.id()).map(str::to_string) {
        ui.add_space(8.0);
        ownership(app, ui, &id);
    }

    // The installed copy, when there is one.
    if let Some((i, size)) = app.game.checked().and_then(|c| c.id()).and_then(|id| app.install.of(id)).cloned() {
        ui.add_space(10.0);
        crate::install_page::installed_box(app, ui, &i, size);
    }

    ui.add_space(14.0);
    ui.label(egui::RichText::new(if cfg!(target_os = "macos") { "This Mac" } else { "This computer" }).strong());
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let pc = &app.pc;
        if let Some(cpu) = &pc.cpu {
            ui.label(format!("Processor: {cpu}, {} threads.", pc.threads));
        } else {
            ui.label(format!("Processor: {} threads.", pc.threads));
        }
        ui.label(format!("Memory: {}.", setup_core::gb(pc.memory)));
        if pc.rosetta == Some(true) {
            ui.label("Rosetta 2 is installed (the game's code runs translated).");
        }
        for line in setup_core::pc::advice(pc) {
            ui.label(egui::RichText::new(line).color(ui.visuals().warn_fg_color));
        }
    });

    if setup_core::launch::HAS_SAFE_MODE {
        ui.add_space(10.0);
        let page = &mut app.game;
        if ui.checkbox(&mut page.safe_mode, "Start in safe mode once: default settings for that session, in a window, without an upscaler. Use it when the game does not start.").changed() {
            let mut l = dsconfig::paths::Launch::load(&app.paths);
            l.safe_mode = page.safe_mode;
            if let Err(e) = l.save(&app.paths) {
                app.status = format!("Could not save the launch options: {e}");
            }
        }
    }
}

/// Convert to .zar, for a checked folder or package: the button, the conversion's progress and
/// Stop, its outcome (with "Use the .zar", which checks it and keeps it as the game).
fn convert_box(app: &mut App, ui: &mut egui::Ui) {
    let page = &mut app.game;
    let source = page.checked.as_ref().filter(|_| !page.busy()).and_then(Checked::convertible).cloned();
    if source.is_none() && page.convert.is_none() && page.converted.is_none() {
        return;
    }
    ui.add_space(8.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some(job) = &page.convert {
            let (phase, done, total) = *job.progress.lock().unwrap();
            ui.label(format!("{}: {}...", phase.text(), job.out.display()));
            let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
            ui.add(egui::ProgressBar::new(frac.min(1.0)).text(format!("{} of {}", setup_core::gb(done), setup_core::gb(total))));
            let stopping = job.stop.load(Ordering::Relaxed);
            if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping..." } else { "Stop" })).clicked() {
                job.stop.store(true, Ordering::Relaxed);
            }
            return;
        }
        if let Some(src) = &source {
            let what = if src.is_pkg() { "This game is a .pkg package." } else { "This game is a folder." };
            ui.label(format!("{what} As a .zar archive it is one file that every part of PriSm5 reads in place, and faster than a package. The new archive is checked byte for byte against the original, which is kept."));
            if ui.button("Convert to .zar...").clicked() {
                page.start_convert();
            }
        }
        let mut use_it = None;
        if let Some((ok, text, out)) = &page.converted {
            let color = if *ok { egui::Color32::from_rgb(120, 200, 120) } else { ui.visuals().warn_fg_color };
            ui.label(egui::RichText::new(text).color(color));
            if let Some(o) = out {
                if ui.button("Use the .zar").on_hover_text("Check the new archive and keep it as the game").clicked() {
                    use_it = Some(o.clone());
                }
            }
        }
        if let Some(o) = use_it {
            page.field = o.display().to_string();
            page.converted = None;
            page.start_check(true);
        }
    });
}

/// What the player says they own of the checked game: the game, without which it is neither
/// played nor installed from here, and its add-on content. Asked once a game and kept.
fn ownership(app: &mut App, ui: &mut egui::Ui, id: &str) {
    let owned = &mut app.game.owned;
    let game = ui.checkbox(&mut owned.game, "I own this game, and this copy was made from it. (Needed before you can play or install it.)");
    let addons = ui.add_enabled(owned.game, egui::Checkbox::new(&mut owned.all_addons, "I also own its add-on content (DLC, Deluxe or Complete Edition). Some games need this to start."));
    if !game.changed() && !addons.changed() {
        return;
    }
    owned.all_addons &= owned.game;
    if let Err(e) = owned.save(&app.paths, id) {
        app.status = format!("Could not save what you own: {e}");
    }
}
