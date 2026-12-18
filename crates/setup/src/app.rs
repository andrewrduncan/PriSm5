//! The window: the pages on the left, the chosen page, and the bar with Open logs and Play.

use crate::game_page::GamePage;
use dsconfig::paths::Paths;
use eframe::egui;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Game,
    Install,
    Settings,
    Shaders,
    Saves,
}

impl Page {
    const ALL: [Page; 5] = [Page::Game, Page::Install, Page::Settings, Page::Shaders, Page::Saves];

    /// `--page <name>`: the page shown first.
    pub fn from_name(name: &str) -> Option<Page> {
        Page::ALL.into_iter().find(|p| p.name().eq_ignore_ascii_case(name))
    }

    fn name(self) -> &'static str {
        match self {
            Page::Game => "Game",
            Page::Install => "Install",
            Page::Settings => "Settings",
            Page::Shaders => "Shaders",
            Page::Saves => "Saves",
        }
    }
}

/// The game started from here: its exit code once it has ended.
struct Running {
    exit: Arc<Mutex<Option<i32>>>,
}

pub struct App {
    pub paths: Paths,
    page: Page,
    pub game: GamePage,
    pub settings: crate::settings_page::SettingsPage,
    pub saves: crate::saves_page::SavesPage,
    pub install: crate::install_page::InstallPage,
    pub shaders: crate::shaders_page::ShadersPage,
    pub pc: setup_core::pc::Pc,
    /// One line under the page: what just happened.
    pub status: String,
    running: Option<Running>,
    /// `--shot <file>`: the window written there after a few frames, then closed; not before
    /// `--shot-after` from the start.
    shot: Option<(PathBuf, std::time::Duration)>,
    started: std::time::Instant,
    frames: u32,
}

/// Why a checked game cannot be played or installed yet.
pub const NOT_OWNED: &str = "Say on the Game page that you own this game first.";

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, shot: Option<(PathBuf, std::time::Duration)>, page: Page) -> App {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let paths = Paths::current();
        let pc = setup_core::pc::read();
        let game = GamePage::new(&paths, &cc.egui_ctx);
        let settings = crate::settings_page::SettingsPage::new(&paths);
        let saves = crate::saves_page::SavesPage::new(&paths);
        let install = crate::install_page::InstallPage::new(&paths);
        let shaders = crate::shaders_page::ShadersPage::new(&paths);
        App { paths, page, game, settings, saves, install, shaders, pc, status: String::new(), running: None, shot, started: std::time::Instant::now(), frames: 0 }
    }

    /// The game started from here is running (it owns the settings and saves then).
    pub fn playing(&self) -> bool {
        self.running.is_some()
    }

    /// Play: the checked game from where it is, with the program beside this app.
    fn play(&mut self) {
        let Some(app_dir) = self.game.checked().and_then(|c| c.app()) else { return };
        let exe = setup_core::launch::game_program(&self.paths);
        if !exe.is_file() {
            self.status = format!("{} was not found next to the setup app.", dsconfig::paths::GAME_EXE);
            return;
        }
        let safe = self.game.safe_mode;
        let cmd = setup_core::launch::command(&self.paths, &app_dir, safe);
        if self.play_command(cmd, if safe { "The game (safe mode)" } else { "The game" }) && safe {
            self.game.safe_mode = false;
        }
    }

    /// Starts the game with `cmd` and follows it until it ends; false when it did not start.
    pub fn play_command(&mut self, mut cmd: std::process::Command, what: &str) -> bool {
        setup_core::launch::raise_open_files();
        match cmd.spawn() {
            Ok(mut child) => {
                let exit = Arc::new(Mutex::new(None));
                let (e2, ctx) = (exit.clone(), self.game.ctx.clone());
                std::thread::spawn(move || {
                    let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);
                    *e2.lock().unwrap() = Some(code);
                    ctx.request_repaint();
                });
                self.running = Some(Running { exit });
                self.status = format!("{what} runs.");
                true
            }
            Err(e) => {
                self.status = format!("Could not start {}: {e}", cmd.get_program().to_string_lossy());
                false
            }
        }
    }

    /// The game's end: what its log's last errors say when it stopped with one.
    fn poll_game(&mut self) {
        let Some(code) = self.running.as_ref().and_then(|r| *r.exit.lock().unwrap()) else { return };
        self.running = None;
        let _ = std::fs::remove_file(self.paths.running_marker());
        // (The game may have changed its settings while it ran.)
        self.settings.reload(&self.paths);
        self.saves.reload(&self.paths);
        self.status = if code == 0 {
            String::new()
        } else {
            let errs = setup_core::logs::newest(&self.paths).map(|d| setup_core::logs::last_errors(&d)).unwrap_or_default();
            if errs.is_empty() { format!("The game stopped with an error ({code}). Open logs shows its log.") } else { format!("The game stopped: {}", errs.join(" / ")) }
        };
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
            self.status = format!("Could not open the logs ({e}).");
        }
    }

    fn take_shot(&mut self, ctx: &egui::Context) {
        // (A few frames after the game's check: the first ones lay the page out.)
        if self.game.busy() || self.install.measuring() || self.shot.as_ref().is_some_and(|(_, after)| self.started.elapsed() < *after) {
            return;
        }
        self.frames += 1;
        if self.frames != 5 {
            return;
        }
        let Some((file, _)) = self.shot.clone() else { return };
        let ctx2 = ctx.clone();
        ctx.request_screenshot(move |img| {
            let [w, h] = img.resolution();
            let rgb: Vec<u8> = img.pixels().iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
            if let Err(e) = std::fs::write(&file, setup_core::png::rgb(w as u32, h as u32, &rgb)) {
                eprintln!("{}: {e}", file.display());
            }
            ctx2.send_viewport_cmd(egui::ViewportCommand::Close);
        });
    }
}

impl eframe::App for App {
    /// A preparation still running is stopped where it is (Prepare shaders goes on from there).
    fn on_exit(&mut self) {
        self.stop_shaders_on_exit();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let Some(s) = self.game.poll() {
            self.status = s;
        }
        if let Some(s) = self.game.poll_convert() {
            self.status = s;
        }
        if let Some(s) = self.install.poll() {
            self.status = s;
        }
        self.poll_game();
        self.poll_shaders(&ctx);
        if self.shot.is_some() {
            self.take_shot(&ctx);
            ctx.request_repaint();
        }

        egui::Panel::left("pages").resizable(false).exact_size(140.0).show(ui, |ui| {
            ui.add_space(12.0);
            ui.heading("PriSm5");
            ui.label(egui::RichText::new(format!("version {}", crate::VERSION)).small().weak());
            ui.label(egui::RichText::new("Not affiliated with Sony Interactive Entertainment.").small().weak())
                .on_hover_text("PriSm5 is not affiliated with, endorsed or sponsored by Sony Interactive Entertainment or any game's rights holders. It contains no game data: you supply your own copy.");
            ui.add_space(16.0);
            for p in Page::ALL {
                // (The Game page marked while no game passed its check.)
                let mark = if p == Page::Game && !self.game.ok() && !self.game.busy() { "  (to do)" } else { "" };
                if ui.selectable_label(self.page == p, format!("{}{mark}", p.name())).clicked() {
                    self.page = p;
                    // (Saves and backups change while the app is open: read again on showing.)
                    if p == Page::Saves {
                        self.saves.reload(&self.paths);
                    }
                }
            }
        });

        egui::Panel::bottom("bar").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let playing = self.running.is_some();
                // (The game's program ships beside this app: missing in a build of the app alone.)
                let program = setup_core::launch::game_program(&self.paths).is_file();
                let preparing = self.shaders.running();
                let can_play = program && self.game.ok() && self.game.owned() && !self.game.busy() && !playing && !preparing;
                let mut play = ui.add_enabled(can_play, egui::Button::new(egui::RichText::new(if playing { "Playing..." } else { "Play" }).strong()).min_size(egui::vec2(96.0, 30.0)));
                let why = if playing {
                    "The game is running.".to_string()
                } else if preparing {
                    "Shaders are being prepared (Stop is on the Shaders page).".to_string()
                } else if self.game.busy() {
                    "The game is being checked.".to_string()
                } else if !self.game.ok() {
                    "Choose a game that passes its check on the Game page first.".to_string()
                } else if !self.game.owned() {
                    NOT_OWNED.to_string()
                } else if !program {
                    format!("The game's program ({}) is not beside the setup app.", dsconfig::paths::GAME_EXE)
                } else {
                    String::new()
                };
                if !can_play {
                    play = play.on_disabled_hover_text(why);
                }
                if play.clicked() {
                    self.play();
                }
                let can_install = self.game.ok() && self.game.owned() && !self.game.busy();
                let why = if self.game.ok() && !self.game.owned() { NOT_OWNED } else { "Choose a game that passes its check on the Game page first." };
                if ui.add_enabled(can_install, egui::Button::new("Install...").min_size(egui::vec2(96.0, 30.0))).on_hover_text("Make the game an app of this system, with its own icon").on_disabled_hover_text(why).clicked() {
                    self.page = Page::Install;
                }
                if ui.button("Open logs").clicked() {
                    self.open_logs();
                }
                ui.label(&self.status);
            });
            ui.add_space(6.0);
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.page {
                Page::Game => crate::game_page::show(self, ui),
                Page::Install => crate::install_page::show(self, ui),
                Page::Settings => crate::settings_page::show(self, ui),
                Page::Shaders => crate::shaders_page::show(self, ui),
                Page::Saves => crate::saves_page::show(self, ui),
            });
        });
    }
}
