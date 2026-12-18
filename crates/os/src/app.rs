//! The home screen: the games as a row of tiles over the chosen game's own background, its title,
//! Play and its options; Settings; the screen shown while a game runs. Drawn at any size from a
//! 1920x1080 layout (`s`: the window's height over 1080).

use crate::config::Config;
use crate::library::{self, Entry};
use crate::pad::{self, Action};
use dsconfig::owned::Owned;
use dsconfig::paths::Paths;
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, TextureHandle};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a background takes to fade into the next.
const FADE: f32 = 0.35;
const WHITE: Color32 = Color32::WHITE;
const DIM: Color32 = Color32::from_rgb(170, 176, 190);
const ACCENT: Color32 = Color32::from_rgb(0, 112, 209);

struct Game {
    e: Entry,
    icon: Option<TextureHandle>,
    background: Option<TextureHandle>,
    owned: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Screen {
    Home,
    /// The chosen game's options (Triangle).
    Options,
    /// "Do you own this game?" before its first start.
    Confirm,
    Settings,
    Playing,
}

impl Screen {
    pub fn from_name(n: &str) -> Option<Screen> {
        Some(match n {
            "home" => Screen::Home,
            "options" => Screen::Options,
            "confirm" => Screen::Confirm,
            "settings" => Screen::Settings,
            "playing" => Screen::Playing,
            _ => return None,
        })
    }
}

struct Running {
    exit: Arc<Mutex<Option<i32>>>,
    title: String,
    log: PathBuf,
}

/// `--shot`: the window written to a PNG once the games are read and `after` has passed.
pub struct Shot {
    pub file: PathBuf,
    pub after: Duration,
    pub select: usize,
    pub screen: Screen,
}

pub struct App {
    paths: Paths,
    cfg: Config,
    games: Vec<Game>,
    scan: Option<mpsc::Receiver<Option<Entry>>>,
    sel: usize,
    screen: Screen,
    /// The row chosen in a list screen (Options, Confirm, Settings).
    row: usize,
    /// The background shown before the current one, while it fades out.
    fade_from: Option<usize>,
    fade_since: Instant,
    pad: pad::Pad,
    running: Option<Running>,
    toast: Option<(String, Instant)>,
    shot: Option<Shot>,
    started: Instant,
    /// When the games folder was read through (`--shot` waits for the row to settle after it).
    scanned: Option<Instant>,
    /// The first tile in view: the row scrolls only once it is fuller than the window.
    first: usize,
    /// A later start asked this one to come to the front (`single`).
    front: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, games_override: Option<PathBuf>, shot: Option<Shot>, single: Option<std::net::TcpListener>) -> App {
        let ctx = cc.egui_ctx.clone();
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::BLACK;
        ctx.set_visuals(visuals);
        let paths = Paths::current();
        let mut cfg = Config::load(&paths);
        if let Some(g) = games_override {
            cfg.games = Some(g);
        }
        let c2 = ctx.clone();
        let pad = pad::start(move || c2.request_repaint());
        let mut app = App { paths, cfg, games: Vec::new(), scan: None, sel: 0, screen: Screen::Home, row: 0, fade_from: None, fade_since: Instant::now(), pad, running: None, toast: None, shot, started: Instant::now(), first: 0, scanned: None, front: Default::default() };
        if let Some(l) = single {
            let c3 = ctx.clone();
            crate::single::listen(l, app.front.clone(), move || c3.request_repaint());
        }
        app.rescan(&ctx);
        if app.cfg.games.is_none() {
            app.screen = Screen::Settings;
        }
        app
    }

    fn rescan(&mut self, ctx: &egui::Context) {
        self.games.clear();
        self.sel = 0;
        self.fade_from = None;
        self.scan = self.cfg.games.clone().map(|d| {
            let c = ctx.clone();
            library::scan(d, move || c.request_repaint())
        });
    }

    /// Takes in the games read so far (their pictures made textures), in recent-play order.
    fn poll_scan(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.scan.take() else { return };
        let mut done = false;
        while let Ok(m) = rx.try_recv() {
            let Some(e) = m else {
                done = true;
                break;
            };
            let tex = |img: &Option<setup_core::icon::Rgba>, name: String| {
                img.as_ref().map(|i| ctx.load_texture(name, egui::ColorImage::from_rgba_unmultiplied([i.w as usize, i.h as usize], &i.px), egui::TextureOptions::LINEAR))
            };
            let icon = tex(&e.icon, format!("icon {}", e.file));
            let background = tex(&e.background, format!("bg {}", e.file));
            let owned = !e.id.is_empty() && Owned::load(&self.paths, &e.id).game;
            let chosen = self.games.get(self.sel).map(|g| g.e.file.clone());
            self.games.push(Game { e: Entry { icon: None, background: None, ..e }, icon, background, owned });
            self.sort(chosen.as_deref());
        }
        if !done {
            self.scan = Some(rx);
        } else {
            self.scanned = Some(Instant::now());
            if let Some(s) = &self.shot {
                self.sel = s.select.min(self.games.len().saturating_sub(1));
                self.screen = s.screen;
            }
        }
    }

    /// Recently played first (as `recent` lists them), then by title; `keep` stays chosen.
    fn sort(&mut self, keep: Option<&str>) {
        let rank = |g: &Game| self.cfg.recent.iter().position(|r| *r == g.e.file).unwrap_or(usize::MAX);
        let mut v = std::mem::take(&mut self.games);
        v.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.e.title.to_lowercase().cmp(&b.e.title.to_lowercase())));
        self.games = v;
        if let Some(k) = keep {
            self.sel = self.games.iter().position(|g| g.e.file == k).unwrap_or(0);
        }
    }

    fn select(&mut self, i: usize) {
        if i != self.sel && i < self.games.len() {
            self.fade_from = Some(self.sel);
            self.fade_since = Instant::now();
            self.sel = i;
        }
    }

    fn toast(&mut self, t: impl Into<String>) {
        self.toast = Some((t.into(), Instant::now()));
    }

    fn save_cfg(&mut self) {
        if let Err(e) = self.cfg.save(&self.paths) {
            self.toast(format!("Settings could not be saved: {e}"));
        }
    }

    /// Play: asks once whether the player owns the game, then starts it.
    fn play(&mut self) {
        let Some(g) = self.games.get(self.sel) else { return };
        if let Some(p) = &g.e.problem {
            self.toast(format!("{} cannot be started: {p}", g.e.title));
            return;
        }
        if !g.owned {
            self.screen = Screen::Confirm;
            self.row = 0;
            return;
        }
        match crate::launch::start(&self.cfg, &self.paths, &g.e) {
            Ok(mut child) => {
                let exit = Arc::new(Mutex::new(None));
                let e2 = exit.clone();
                std::thread::spawn(move || {
                    let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);
                    *e2.lock().unwrap() = Some(code);
                });
                self.pad.pause(true);
                let file = g.e.file.clone();
                self.running = Some(Running { exit, title: g.e.title.clone(), log: crate::launch::log_file(&self.paths, &g.e) });
                self.screen = Screen::Playing;
                self.cfg.played(&file);
                self.save_cfg();
            }
            Err(e) => self.toast(e),
        }
    }

    /// The game's end: back to the home screen, the game first in the row.
    fn poll_running(&mut self, ctx: &egui::Context) {
        let Some(code) = self.running.as_ref().and_then(|r| *r.exit.lock().unwrap()) else {
            if self.running.is_some() {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
            return;
        };
        let r = self.running.take().unwrap();
        self.pad.pause(false);
        // (Presses made during the game are not answered here.)
        while self.pad.rx.try_recv().is_ok() {}
        self.screen = Screen::Home;
        let chosen = self.games.get(self.sel).map(|g| g.e.file.clone());
        self.sort(chosen.as_deref());
        self.fade_from = None;
        if code != 0 {
            self.toast(format!("{} ended with an error (exit code {code}). Its log: {}", r.title, r.log.display()));
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
    }

    fn settings_rows(&self) -> Vec<(&'static str, String)> {
        let dir = |d: &Option<PathBuf>, none: &str| d.as_ref().map(|d| setup_core::short(d, 56)).unwrap_or_else(|| none.to_string());
        let mut v = vec![
            ("Games folder", dir(&self.cfg.games, "Not chosen")),
            ("Saves folder", dir(&self.cfg.saves, "PriSm5's own folder (shared)")),
        ];
        if self.cfg.saves.is_some() {
            v.push(("Use PriSm5's own saves folder", String::new()));
        }
        v.push(("PriSm5 program", setup_core::short(&self.cfg.program_for(&self.paths), 56)));
        v.push(("Start games fullscreen", if self.cfg.fullscreen { "On".into() } else { "Off".into() }));
        v.push(("Look for games again", String::new()));
        v.push(("Quit PriSm5 OS", String::new()));
        v
    }

    fn settings_choose(&mut self, ctx: &egui::Context) {
        let rows = self.settings_rows();
        let Some((name, _)) = rows.get(self.row) else { return };
        match *name {
            "Games folder" => {
                if let Some(d) = pick_folder("Choose the folder with your games", self.cfg.games.as_ref()) {
                    self.cfg.games = Some(d);
                    self.save_cfg();
                    self.rescan(ctx);
                }
            }
            "Saves folder" => {
                if let Some(d) = pick_folder("Choose a folder for your games' saves", self.cfg.saves.as_ref()) {
                    self.cfg.saves = Some(d);
                    self.save_cfg();
                }
            }
            "Use PriSm5's own saves folder" => {
                self.cfg.saves = None;
                self.row = 1;
                self.save_cfg();
            }
            "PriSm5 program" => {
                let mut dlg = rfd::FileDialog::new().set_title("Choose the PriSm5 program");
                if let Some(d) = self.cfg.program_for(&self.paths).parent() {
                    dlg = dlg.set_directory(d);
                }
                if let Some(f) = dlg.pick_file() {
                    self.cfg.program = Some(f);
                    self.save_cfg();
                }
            }
            "Start games fullscreen" => {
                self.cfg.fullscreen = !self.cfg.fullscreen;
                self.save_cfg();
            }
            "Look for games again" => {
                self.rescan(ctx);
                self.screen = Screen::Home;
            }
            "Quit PriSm5 OS" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            _ => {}
        }
    }

    fn options_rows(&self) -> Vec<String> {
        let owned = self.games.get(self.sel).is_some_and(|g| g.owned);
        vec!["Play".into(), format!("I own this game: {}", if owned { "Yes" } else { "No" }), "Back".into()]
    }

    fn set_owned(&mut self, on: bool) {
        let Some(g) = self.games.get_mut(self.sel) else { return };
        if g.e.id.is_empty() {
            return;
        }
        let mut o = Owned::load(&self.paths, &g.e.id);
        o.game = on;
        o.all_addons &= on;
        g.owned = on;
        if let Err(e) = o.save(&self.paths, &g.e.id) {
            self.toast(format!("Could not keep that: {e}"));
        }
    }

    /// One move from the controller or the keyboard.
    fn act(&mut self, a: Action, ctx: &egui::Context) {
        let n = self.games.len();
        match self.screen {
            Screen::Playing => {}
            Screen::Home => match a {
                Action::Left if self.sel > 0 => self.select(self.sel - 1),
                Action::Right if self.sel + 1 < n => self.select(self.sel + 1),
                Action::Accept => self.play(),
                Action::Options if n > 0 => {
                    self.screen = Screen::Options;
                    self.row = 0;
                }
                Action::Menu | Action::Up => {
                    self.screen = Screen::Settings;
                    self.row = 0;
                }
                _ => {}
            },
            Screen::Options | Screen::Confirm | Screen::Settings => {
                let rows = match self.screen {
                    Screen::Options => self.options_rows().len(),
                    Screen::Confirm => 2,
                    _ => self.settings_rows().len(),
                };
                match a {
                    Action::Up => self.row = (self.row + rows - 1) % rows,
                    Action::Down => self.row = (self.row + 1) % rows,
                    Action::Back | Action::Options | Action::Menu => {
                        if self.screen != Screen::Settings || self.cfg.games.is_some() {
                            self.screen = Screen::Home;
                        }
                    }
                    Action::Accept => match self.screen {
                        Screen::Options => match self.row {
                            0 => {
                                self.screen = Screen::Home;
                                self.play();
                            }
                            1 => {
                                let on = !self.games.get(self.sel).is_some_and(|g| g.owned);
                                self.set_owned(on);
                            }
                            _ => self.screen = Screen::Home,
                        },
                        Screen::Confirm => {
                            self.screen = Screen::Home;
                            if self.row == 0 {
                                self.set_owned(true);
                                self.play();
                            }
                        }
                        _ => self.settings_choose(ctx),
                    },
                    _ => {}
                }
            }
        }
    }

    fn keyboard(&self, ctx: &egui::Context) -> Vec<Action> {
        use egui::Key::*;
        ctx.input(|i| {
            [(ArrowLeft, Action::Left), (ArrowRight, Action::Right), (ArrowUp, Action::Up), (ArrowDown, Action::Down), (Enter, Action::Accept), (Space, Action::Accept), (Escape, Action::Back), (Backspace, Action::Back), (Tab, Action::Options), (F1, Action::Menu)]
                .into_iter()
                .filter(|(k, _)| i.key_pressed(*k))
                .map(|(_, a)| a)
                .collect()
        })
    }

    fn take_shot(&mut self, ctx: &egui::Context) {
        // (After the games are read, the row's moves end before the picture: half a second.)
        let settled = self.cfg.games.is_none() || self.scanned.is_some_and(|t| t.elapsed() >= Duration::from_millis(500));
        let ready = self.scan.is_none() && settled && self.shot.as_ref().is_some_and(|s| self.started.elapsed() >= s.after);
        if !ready {
            ctx.request_repaint();
            return;
        }
        let Some(s) = self.shot.take() else { return };
        let c2 = ctx.clone();
        ctx.request_screenshot(move |img| {
            let [w, h] = img.resolution();
            let rgb: Vec<u8> = img.pixels().iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
            if let Err(e) = std::fs::write(&s.file, setup_core::png::rgb(w as u32, h as u32, &rgb)) {
                eprintln!("{}: {e}", s.file.display());
            }
            c2.send_viewport_cmd(egui::ViewportCommand::Close);
        });
    }
}

fn pick_folder(title: &str, at: Option<&PathBuf>) -> Option<PathBuf> {
    let mut d = rfd::FileDialog::new().set_title(title);
    if let Some(a) = at {
        d = d.set_directory(a);
    }
    d.pick_folder()
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_scan(&ctx);
        self.poll_running(&ctx);
        // (A later start: this window to the front, unless a game is being played over it.)
        if self.front.swap(false, std::sync::atomic::Ordering::SeqCst) && self.screen != Screen::Playing {
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        let mut actions: Vec<Action> = self.pad.rx.try_iter().collect();
        actions.extend(self.keyboard(&ctx));
        for a in actions {
            self.act(a, &ctx);
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(ui, |ui| {
            let rect = ui.max_rect();
            self.draw(ui, rect);
        });
        if self.shot.is_some() {
            self.take_shot(&ctx);
        }
        // (The clock, fades and the scroll keep moving.)
        ctx.request_repaint_after(Duration::from_millis(if self.fade_from.is_some() { 16 } else { 1000 }));
    }
}

// ---- Drawing ----

impl App {
    fn draw(&mut self, ui: &mut egui::Ui, r: Rect) {
        let s = (r.height() / 1080.0).min(r.width() / 1920.0 * 1.25).max(0.3);
        let ctx = ui.ctx().clone();
        let p = ui.painter().clone();
        self.draw_background(&p, r, s);
        self.draw_top_bar(&p, r, s);
        if self.screen == Screen::Playing {
            let title = self.running.as_ref().map(|x| x.title.clone()).unwrap_or_default();
            p.rect_filled(r, 0.0, Color32::from_black_alpha(170));
            p.text(r.center() - vec2(0.0, 30.0 * s), Align2::CENTER_CENTER, format!("Playing {title}"), FontId::proportional(52.0 * s), WHITE);
            p.text(r.center() + vec2(0.0, 40.0 * s), Align2::CENTER_CENTER, "PriSm5 OS comes back when the game ends.", FontId::proportional(26.0 * s), DIM);
            return;
        }
        if self.games.is_empty() {
            let msg = if self.scan.is_some() {
                "Looking for games…".to_string()
            } else if self.cfg.games.is_none() {
                "Choose the folder with your games in Settings.".to_string()
            } else {
                format!("No games were found in {}. PriSm5 OS lists .zar archives and game folders there.", self.cfg.games.as_ref().unwrap().display())
            };
            p.text(r.center(), Align2::CENTER_CENTER, msg, FontId::proportional(30.0 * s), DIM);
        } else {
            self.draw_tiles(ui, &p, r, s);
            self.draw_details(ui, &p, r, s);
        }
        self.draw_hints(&p, r, s);
        match self.screen {
            Screen::Options => {
                let rows: Vec<(String, String)> = self.options_rows().into_iter().map(|t| (t, String::new())).collect();
                let title = self.games.get(self.sel).map(|g| g.e.title.clone()).unwrap_or_default();
                if let Some(i) = self.draw_list(ui, &p, r, s, &title, None, &rows) {
                    self.row = i;
                    self.act(Action::Accept, &ctx);
                }
            }
            Screen::Confirm => {
                let title = self.games.get(self.sel).map(|g| g.e.title.clone()).unwrap_or_default();
                let note = "PriSm5 runs only games you own. Confirm that you own this game and that this copy was made from it. You are asked once per game.";
                let rows = vec![("Yes, I own it. Play".to_string(), String::new()), ("Cancel".to_string(), String::new())];
                if let Some(i) = self.draw_list(ui, &p, r, s, &title, Some(note), &rows) {
                    self.row = i;
                    self.act(Action::Accept, &ctx);
                }
            }
            Screen::Settings => {
                let rows: Vec<(String, String)> = self.settings_rows().into_iter().map(|(a, b)| (a.to_string(), b)).collect();
                let note = format!("PriSm5 OS {}. Not affiliated with Sony Interactive Entertainment.", crate::VERSION);
                if let Some(i) = self.draw_list(ui, &p, r, s, "Settings", Some(&note), &rows) {
                    self.row = i;
                    self.act(Action::Accept, &ctx);
                }
            }
            _ => {}
        }
        if let Some((t, at)) = &self.toast {
            if at.elapsed() < Duration::from_secs(8) {
                let g = p.layout(t.clone(), FontId::proportional(22.0 * s), WHITE, r.width() * 0.6);
                let box_ = Rect::from_center_size(pos2(r.center().x, r.bottom() - 150.0 * s), g.size() + vec2(48.0, 28.0) * s);
                p.rect_filled(box_, 12.0 * s, Color32::from_rgba_unmultiplied(30, 34, 44, 240));
                p.galley(box_.min + vec2(24.0, 14.0) * s, g, WHITE);
                ui.ctx().request_repaint_after(Duration::from_millis(500));
            } else {
                self.toast = None;
            }
        }
    }

    fn draw_background(&mut self, p: &egui::Painter, r: Rect, s: f32) {
        let t = (self.fade_since.elapsed().as_secs_f32() / FADE).min(1.0);
        if t >= 1.0 {
            self.fade_from = None;
        }
        let paint = |i: usize, alpha: f32| {
            let Some(g) = self.games.get(i) else { return };
            let tint = Color32::from_white_alpha((alpha * 255.0) as u8);
            match &g.background {
                Some(tex) => {
                    // (Cover: the picture fills the screen, cut at its long side.)
                    let [w, h] = tex.resolution().map(|x| x as f32);
                    let (sr, ir) = (r.width() / r.height(), w / h);
                    let uv = if ir > sr { let u = sr / ir; Rect::from_min_max(pos2((1.0 - u) / 2.0, 0.0), pos2((1.0 + u) / 2.0, 1.0)) } else { let v = ir / sr; Rect::from_min_max(pos2(0.0, (1.0 - v) / 2.0), pos2(1.0, (1.0 + v) / 2.0)) };
                    p.image(tex.id(), r, uv, tint);
                }
                None => {
                    let c = hue(&g.e.file);
                    gradient(p, r, c.gamma_multiply(alpha), Color32::from_black_alpha((alpha * 255.0) as u8), true);
                }
            }
        };
        if let Some(f) = self.fade_from {
            paint(f, 1.0);
        }
        paint(self.sel, if self.fade_from.is_some() { t } else { 1.0 });
        // (Darkened at the top and the left for the row and the text, as the PS5's home does.)
        gradient(p, Rect::from_min_max(r.min, pos2(r.right(), r.top() + 420.0 * s)), Color32::from_black_alpha(200), Color32::TRANSPARENT, true);
        gradient(p, Rect::from_min_max(r.min, pos2(r.left() + 1100.0 * s, r.bottom())), Color32::from_black_alpha(190), Color32::TRANSPARENT, false);
        gradient(p, Rect::from_min_max(pos2(r.left(), r.bottom() - 260.0 * s), r.max), Color32::TRANSPARENT, Color32::from_black_alpha(210), true);
    }

    fn draw_top_bar(&self, p: &egui::Painter, r: Rect, s: f32) {
        let y = r.top() + 52.0 * s;
        let x = r.left() + 90.0 * s;
        let g = p.text(pos2(x, y), Align2::LEFT_CENTER, "Games", FontId::proportional(30.0 * s), WHITE);
        p.line_segment([pos2(x, y + 24.0 * s), pos2(g.right(), y + 24.0 * s)], Stroke::new(3.0 * s, WHITE));
        // (Games is the only tab until there is a second, such as media: no label that looks like
        // one to move to.)
        let right = r.right() - 90.0 * s;
        let clock = p.text(pos2(right, y), Align2::RIGHT_CENTER, clock(), FontId::proportional(30.0 * s), WHITE);
        let pads = self.pad.connected.load(std::sync::atomic::Ordering::Relaxed);
        if pads > 0 {
            let c = pos2(clock.left() - 50.0 * s, y);
            controller_icon(p, c, s);
            if pads > 1 {
                p.text(c + vec2(22.0 * s, 10.0 * s), Align2::LEFT_CENTER, pads.to_string(), FontId::proportional(16.0 * s), WHITE);
            }
        }
    }

    fn draw_tiles(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let (small, big, gap) = (136.0 * s, 184.0 * s, 18.0 * s);
        let step = small + gap;
        let (left, top) = (r.left() + 90.0 * s, r.top() + 112.0 * s);
        let n = self.games.len();
        // The tiles that fit whole (the chosen one is the bigger): the row stays put until there
        // are more, then moves just enough to keep the chosen one in view.
        let room = (r.right() - 90.0 * s - left).max(big);
        let fit = (((room - big) / step).floor() as usize + 1).max(1);
        if self.sel < self.first {
            self.first = self.sel;
        } else if self.sel >= self.first + fit {
            self.first = self.sel + 1 - fit;
        }
        self.first = self.first.min(n.saturating_sub(fit));
        let scroll = ui.ctx().animate_value_with_time(egui::Id::unique("scroll"), self.first as f32, 0.18);
        let chosen = ui.ctx().animate_value_with_time(egui::Id::unique("chosen"), self.sel as f32, 0.12);
        let mut clicked = None;
        for (i, g) in self.games.iter().enumerate() {
            let pos = i as f32 - scroll;
            // (Out of view: tiles before the first and past the last that fits, faded while moving.)
            let fade = if pos < 0.0 { (1.0 + pos).clamp(0.0, 1.0) } else { (fit as f32 - pos).clamp(0.0, 1.0) };
            if fade <= 0.0 {
                continue;
            }
            let near = (1.0 - (i as f32 - chosen).abs()).clamp(0.0, 1.0);
            let size = small + (big - small) * near;
            let after = (i as f32 - chosen).clamp(0.0, 1.0);
            let x = left + pos * step + (big - small) * after;
            let tile = Rect::from_min_size(pos2(x, top), vec2(size, size));
            let alpha = |a: f32| ((a * fade) * 255.0) as u8;
            let grey = g.e.problem.is_some();
            match &g.icon {
                Some(t) => {
                    let tint = if grey { Color32::from_gray(90) } else { Color32::from_white_alpha(alpha(1.0)) };
                    p.image(t.id(), tile, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint.gamma_multiply(fade));
                }
                None => {
                    p.rect_filled(tile, 10.0 * s, hue(&g.e.file).gamma_multiply(fade));
                    let galley = p.layout(g.e.title.clone(), FontId::proportional(18.0 * s), Color32::from_white_alpha(alpha(1.0)), size - 20.0 * s);
                    p.galley(tile.min + vec2(10.0, 10.0) * s, galley, WHITE);
                }
            }
            if i == self.sel {
                p.rect_stroke(tile.expand(5.0 * s), 12.0 * s, Stroke::new(3.0 * s, WHITE), egui::StrokeKind::Outside);
            }
            if self.screen == Screen::Home && fade >= 1.0 && ui.interact(tile, egui::Id::unique(("tile", i)), Sense::click()).clicked() {
                clicked = Some(i);
            }
        }
        // More games either side: an arrow at that end of the row, and where the chosen one is.
        let mid = top + small / 2.0;
        let arrow = |x: f32, right: bool| {
            let (w, h) = (12.0 * s, 22.0 * s);
            let pts = if right { vec![pos2(x, mid - h), pos2(x + w, mid), pos2(x, mid + h)] } else { vec![pos2(x + w, mid - h), pos2(x, mid), pos2(x + w, mid + h)] };
            p.add(egui::Shape::line(pts, Stroke::new(3.0 * s, WHITE)));
        };
        if self.first > 0 {
            arrow(left - 46.0 * s, false);
        }
        if self.first + fit < n {
            arrow(left + (fit - 1) as f32 * step + big + 26.0 * s, true);
        }
        if n > fit {
            p.text(pos2(left, top + big + 18.0 * s), Align2::LEFT_TOP, format!("{} / {n}", self.sel + 1), FontId::proportional(20.0 * s), DIM);
        }
        if let Some(i) = clicked {
            if i == self.sel { self.play() } else { self.select(i) }
        }
    }

    fn draw_details(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let Some(g) = self.games.get(self.sel) else { return };
        let x = r.left() + 90.0 * s;
        let mut y = r.top() + 360.0 * s;
        let title = p.layout(g.e.title.clone(), FontId::proportional(58.0 * s), WHITE, 1100.0 * s);
        let th = title.size().y;
        p.galley(pos2(x, y), title, WHITE);
        y += th + 18.0 * s;
        let mut meta = Vec::new();
        if !g.e.version.is_empty() {
            meta.push(format!("Version {}", g.e.version.trim_start_matches('0')));
        }
        if let Some(b) = g.e.size {
            meta.push(library::size_text(b));
        }
        meta.push(if g.e.profile.is_some() { "Made for PriSm5".into() } else { "PriSm5's general support".into() });
        p.text(pos2(x, y), Align2::LEFT_TOP, meta.join("   ·   "), FontId::proportional(24.0 * s), DIM);
        y += 70.0 * s;
        if let Some(prob) = &g.e.problem {
            let gl = p.layout(prob.clone(), FontId::proportional(22.0 * s), Color32::from_rgb(255, 170, 150), 1000.0 * s);
            p.galley(pos2(x, y), gl, WHITE);
            return;
        }
        let play = Rect::from_min_size(pos2(x, y), vec2(260.0, 72.0) * s);
        p.rect_filled(play, 36.0 * s, WHITE);
        p.text(play.center(), Align2::CENTER_CENTER, "Play", FontId::proportional(30.0 * s), Color32::BLACK);
        let more = Rect::from_center_size(pos2(play.right() + 30.0 * s + 36.0 * s, play.center().y), vec2(72.0, 72.0) * s);
        p.circle_filled(more.center(), 36.0 * s, Color32::from_white_alpha(40));
        for dx in [-14.0, 0.0, 14.0] {
            p.circle_filled(more.center() + vec2(dx * s, 0.0), 4.0 * s, WHITE);
        }
        if self.screen == Screen::Home {
            if ui.interact(play, egui::Id::unique("play"), Sense::click()).clicked() {
                self.play();
            }
            if ui.interact(more, egui::Id::unique("more"), Sense::click()).clicked() {
                self.screen = Screen::Options;
                self.row = 0;
            }
        }
    }

    fn draw_hints(&self, p: &egui::Painter, r: Rect, s: f32) {
        let hints: &[(Glyph, &str)] = match self.screen {
            Screen::Home => &[(Glyph::Cross, "Play"), (Glyph::Triangle, "Options"), (Glyph::Menu, "Settings")],
            _ => &[(Glyph::Cross, "Choose"), (Glyph::Circle, "Back")],
        };
        let mut x = r.right() - 90.0 * s;
        let y = r.bottom() - 56.0 * s;
        for (g, t) in hints.iter().rev() {
            let txt = p.text(pos2(x, y), Align2::RIGHT_CENTER, *t, FontId::proportional(22.0 * s), WHITE);
            glyph(p, pos2(txt.left() - 24.0 * s, y), 15.0 * s, *g);
            x = txt.left() - 70.0 * s;
        }
    }

    /// A list over the home screen (options, the ownership question, Settings); the row clicked.
    fn draw_list(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32, title: &str, note: Option<&str>, rows: &[(String, String)]) -> Option<usize> {
        p.rect_filled(r, 0.0, Color32::from_black_alpha(150));
        let w = 1000.0 * s;
        let row_h = 64.0 * s;
        let note_g = note.map(|n| p.layout(n.to_string(), FontId::proportional(21.0 * s), DIM, w - 80.0 * s));
        let note_h = note_g.as_ref().map_or(0.0, |g| g.size().y + 24.0 * s);
        let h = 110.0 * s + note_h + rows.len() as f32 * row_h + 30.0 * s;
        let card = Rect::from_center_size(r.center(), vec2(w, h));
        p.rect_filled(card, 18.0 * s, Color32::from_rgb(22, 26, 34));
        p.text(card.min + vec2(40.0, 52.0) * s, Align2::LEFT_CENTER, title, FontId::proportional(34.0 * s), WHITE);
        let mut y = card.top() + 96.0 * s;
        if let Some(g) = note_g {
            p.galley(pos2(card.left() + 40.0 * s, y), g, DIM);
            y += note_h;
        }
        let mut clicked = None;
        for (i, (a, b)) in rows.iter().enumerate() {
            let row = Rect::from_min_size(pos2(card.left() + 20.0 * s, y), vec2(w - 40.0 * s, row_h - 6.0 * s));
            if i == self.row {
                p.rect_filled(row, 10.0 * s, ACCENT);
            }
            p.text(pos2(row.left() + 20.0 * s, row.center().y), Align2::LEFT_CENTER, a, FontId::proportional(25.0 * s), WHITE);
            if !b.is_empty() {
                p.text(pos2(row.right() - 20.0 * s, row.center().y), Align2::RIGHT_CENTER, b, FontId::proportional(21.0 * s), if i == self.row { WHITE } else { DIM });
            }
            if ui.interact(row, egui::Id::unique(("row", i)), Sense::click()).clicked() {
                clicked = Some(i);
            }
            y += row_h;
        }
        clicked
    }
}

#[derive(Clone, Copy)]
enum Glyph {
    Cross,
    Circle,
    Triangle,
    Menu,
}

/// A controller button's symbol, drawn (no font of Sony's: the shapes alone).
fn glyph(p: &egui::Painter, c: Pos2, rad: f32, g: Glyph) {
    let st = Stroke::new(rad * 0.14, WHITE);
    p.circle_stroke(c, rad, st);
    let k = rad * 0.42;
    match g {
        Glyph::Cross => {
            p.line_segment([c + vec2(-k, -k), c + vec2(k, k)], st);
            p.line_segment([c + vec2(-k, k), c + vec2(k, -k)], st);
        }
        Glyph::Circle => {
            p.circle_stroke(c, k, st);
        }
        Glyph::Triangle => {
            let pts = [c + vec2(0.0, -k * 1.05), c + vec2(k * 1.05, k * 0.75), c + vec2(-k * 1.05, k * 0.75)];
            for i in 0..3 {
                p.line_segment([pts[i], pts[(i + 1) % 3]], st);
            }
        }
        Glyph::Menu => {
            for dy in [-k * 0.7, 0.0, k * 0.7] {
                p.line_segment([c + vec2(-k, dy), c + vec2(k, dy)], st);
            }
        }
    }
}

fn controller_icon(p: &egui::Painter, c: Pos2, s: f32) {
    let st = Stroke::new(2.5 * s, WHITE);
    let body = Rect::from_center_size(c, vec2(34.0, 20.0) * s);
    p.rect_stroke(body, 9.0 * s, st, egui::StrokeKind::Middle);
    p.circle_filled(c + vec2(-8.0, 0.0) * s, 2.5 * s, WHITE);
    p.circle_filled(c + vec2(8.0, 0.0) * s, 2.5 * s, WHITE);
}

/// A vertical (top to bottom) or horizontal (left to right) gradient from `a` to `b`.
fn gradient(p: &egui::Painter, r: Rect, a: Color32, b: Color32, vertical: bool) {
    let mut m = egui::Mesh::default();
    let (c0, c1, c2, c3) = if vertical { (a, a, b, b) } else { (a, b, b, a) };
    m.colored_vertex(r.left_top(), c0);
    m.colored_vertex(r.right_top(), c1);
    m.colored_vertex(r.right_bottom(), c2);
    m.colored_vertex(r.left_bottom(), c3);
    m.add_triangle(0, 1, 2);
    m.add_triangle(0, 2, 3);
    p.add(egui::Shape::mesh(m));
}

/// A colour of its own for a game without pictures (from its file name).
fn hue(name: &str) -> Color32 {
    let h = name.bytes().fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    let c = |k: u32| 40 + ((h >> k) & 0x5f) as u8;
    Color32::from_rgb(c(0), c(8), c(16))
}

/// The local time, "21:07".
fn clock() -> String {
    #[cfg(unix)]
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if !libc::localtime_r(&t, &mut tm).is_null() {
            return format!("{:02}:{:02}", tm.tm_hour, tm.tm_min);
        }
    }
    String::new()
}
