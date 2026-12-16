//! The Game page: the game folder or its `.zar` archive, checked on a thread of its own when
//! chosen (`setup_core::game::check`, which reads the executable) and kept in game.txt once it
//! passes; what the player says they own of it; what this computer brings; safe mode for the next start (Windows).

use crate::app::App;
use dsconfig::owned::Owned;
use dsconfig::paths::Paths;
use eframe::egui;
use setup_core::game::Checked;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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
}

impl GamePage {
    pub fn new(paths: &Paths, ctx: &egui::Context) -> GamePage {
        let mut p = GamePage { ctx: ctx.clone(), field: String::new(), checked: None, job: None, safe_mode: dsconfig::paths::Launch::load(paths).safe_mode, owned: Owned::default() };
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

    fn pick(&mut self, archive: bool) {
        let start = Path::new(self.field.trim()).parent().filter(|p| p.is_dir()).map(Path::to_path_buf);
        let mut d = rfd::FileDialog::new();
        if let Some(s) = start {
            d = d.set_directory(s);
        }
        let picked = if archive {
            d.set_title("A PS5 game as a .zar archive").add_filter(".zar archives", &["zar"]).pick_file()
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
        let field = ui.add_sized([ui.available_width() - 260.0, 24.0], egui::TextEdit::singleline(&mut page.field).hint_text("the folder with eboot.bin and sce_sys, or a .zar archive"));
        let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let busy = page.busy();
        if ui.add_enabled(!busy, egui::Button::new("Folder...")).clicked() {
            page.pick(false);
        }
        if ui.add_enabled(!busy, egui::Button::new(".zar file...")).clicked() {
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
