//! The home screen: the games as a row of tiles over the chosen game's own background, its title,
//! Play and its options (Convert to .zar among them, for a folder or `.pkg` game); Settings; the
//! screen shown while a game runs. Drawn at any size from a 1920x1080 layout (`s`: the window's
//! height over 1080).

use crate::config::Config;
use crate::library::{self, Entry};
use crate::pad::{self, Action};
use dsconfig::convert::Phase;
use dsconfig::owned::Owned;
use dsconfig::paths::Paths;
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, TextureHandle};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a background takes to fade into the next.
const FADE: f32 = 0.35;
pub(crate) const WHITE: Color32 = Color32::WHITE;
pub(crate) const DIM: Color32 = Color32::from_rgb(170, 176, 190);
pub(crate) const ACCENT: Color32 = Color32::from_rgb(0, 112, 209);

pub(crate) struct Game {
    pub(crate) e: Entry,
    icon: Option<TextureHandle>,
    pub(crate) owned: bool,
    /// The player owns its add-on content too.
    pub(crate) addons: bool,
}

/// How long the card asks, at a preparation's two minutes before Play, before it plays
/// (`App::prepare_then_play`).
const ASK_FOR: Duration = Duration::from_secs(15);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Screen {
    Home,
    /// The chosen game's options (Triangle).
    Options,
    /// "Do you own this game?" before its first start.
    Confirm,
    Settings,
    /// Settings' Display settings: the defaults games start with.
    Display,
    /// "Stop using per-game folders?"
    PerGameConfirm,
    /// "Reset settings?"
    ResetConfirm,
    /// Settings' This computer / This Mac.
    Computer,
    /// A game's saves and backups.
    Saves,
    /// "Restore this backup?"
    RestoreConfirm,
    /// Install as an app (or the installed app, once it is).
    Install,
    /// An install under way: its progress; Back cancels it.
    Installing,
    /// "Uninstall?"
    UninstallConfirm,
    /// Prepare shaders.
    Shaders,
    /// Add to Steam while Steam is open: "Steam closes and opens again".
    SteamConfirm,
    Playing,
    /// Before a start: the shaders the last sessions met being prepared (count, Skip).
    PreparingToPlay,
    /// Convert to .zar asked for: what it does, Convert or Cancel.
    ConvertAsk,
    /// A conversion under way: its progress; Back stops it.
    Converting,
    /// A conversion done: keep the original or delete it.
    Converted,
    /// "Delete the original?" once more, Cancel first.
    DeleteConfirm,
    /// Windows (`windows_ui`): NVIDIA's license before the DLSS file's download.
    DlssConfirm,
    /// Windows: the shader cache folder, its move asked about, the move under way (its progress;
    /// Back stops it), and at the start a recorded folder that is not there.
    CacheFolder,
    CacheConfirm,
    CacheMoving,
    CacheMissing,
    /// Windows: "Uninstall PriSm5?", then what was removed and what is left.
    PrismUninstall,
    /// The saves too: "Delete your saves?" once more.
    PrismUninstallSaves,
    PrismUninstalled,
    /// Settings' Updates: the channel, Check now, the build offered.
    Updates,
    /// The home screen's update notice opened: Install and restart, What's new, Later.
    UpdateNotice,
    /// The offered build's notes.
    UpdateNotes,
}

impl Screen {
    pub fn from_name(n: &str) -> Option<Screen> {
        Some(match n {
            "home" => Screen::Home,
            "options" => Screen::Options,
            "confirm" => Screen::Confirm,
            "settings" => Screen::Settings,
            "display" => Screen::Display,
            "computer" => Screen::Computer,
            "saves" => Screen::Saves,
            "install" => Screen::Install,
            "shaders" => Screen::Shaders,
            "playing" => Screen::Playing,
            "preparing" => Screen::PreparingToPlay,
            "convert" => Screen::ConvertAsk,
            "dlss" => Screen::DlssConfirm,
            "cache" => Screen::CacheFolder,
            "cache-missing" => Screen::CacheMissing,
            "uninstall-prism5" => Screen::PrismUninstall,
            "updates" => Screen::Updates,
            "update" => Screen::UpdateNotice,
            "update-notes" => Screen::UpdateNotes,
            _ => return None,
        })
    }

    /// A list screen (rows from `App::page`).
    fn is_list(self) -> bool {
        !matches!(self, Screen::Home | Screen::Playing | Screen::PreparingToPlay | Screen::Converting | Screen::Installing | Screen::CacheMoving)
    }

    /// The row of the page it was opened from that opens it (chosen again on Back).
    fn opened_by(self) -> &'static str {
        match self {
            Screen::Install => "install",
            Screen::Shaders => "shaders",
            Screen::Saves => "saves",
            Screen::Display => "display",
            Screen::Computer => "computer",
            Screen::ConvertAsk => "convert",
            Screen::SteamConfirm => "steam-add",
            Screen::PerGameConfirm => "per-game-off",
            Screen::ResetConfirm => "reset",
            Screen::UninstallConfirm => "uninstall",
            Screen::DlssConfirm => "dlss-get",
            Screen::CacheFolder => "cache",
            Screen::CacheConfirm => "cache-move",
            Screen::PrismUninstall => "uninstall-prism5",
            Screen::Updates => "updates",
            Screen::UpdateNotes => "update-notes",
            _ => "",
        }
    }
}

pub(crate) struct Running {
    exit: Arc<Mutex<Option<i32>>>,
    title: String,
    log: PathBuf,
    /// The game's start progress file (`launch::progress_file`).
    progress: PathBuf,
    /// When it was started (for the time shown while it starts).
    began: std::time::Instant,
}

/// A game being converted into a `.zar` (`dsconfig::convert`) on a thread of its own, or one
/// converted whose original the player has not decided about yet.
pub(crate) struct Conversion {
    pub(crate) title: String,
    /// The game's file name in the games folder (its place among the recent ones).
    file: String,
    /// What the games folder lists: the package, or the game's folder.
    entry: PathBuf,
    /// The `.zar` made beside it.
    out: PathBuf,
    progress: Arc<Mutex<(Phase, u64, u64)>>,
    stop: Arc<AtomicBool>,
    /// The outcome, with the game's files that were converted (what Delete removes).
    result: Arc<Mutex<Option<std::io::Result<PathBuf>>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Done: the converted files (the package, or the application folder).
    source: Option<PathBuf>,
    deleting: bool,
}

/// `--shot`: the window written to a PNG once the games are read and `after` has passed.
pub struct Shot {
    pub file: PathBuf,
    pub after: Duration,
    pub select: usize,
    pub screen: Screen,
}

pub struct App {
    pub(crate) paths: Paths,
    pub(crate) cfg: Config,
    pub(crate) games: Vec<Game>,
    scan: Option<mpsc::Receiver<Option<Entry>>>,
    /// A small cache of decoded backgrounds, including games with no usable artwork.
    backgrounds: VecDeque<(PathBuf, Option<TextureHandle>)>,
    background_load: Option<(PathBuf, mpsc::Receiver<Option<setup_core::icon::Rgba>>)>,
    pub(crate) sel: usize,
    pub(crate) screen: Screen,
    /// The row chosen in a list screen (`usize::MAX`: the page's first, once its rows are known).
    pub(crate) row: usize,
    /// The first row in view in a list longer than the screen.
    pub(crate) list_top: usize,
    /// Back from this page: its row is chosen in the page shown again.
    pub(crate) return_row: Option<Screen>,
    /// The background shown before the current one, while it fades out.
    fade_from: Option<usize>,
    fade_since: Instant,
    pad: pad::Pad,
    pub(crate) running: Option<Running>,
    toast: Option<(String, Instant)>,
    shot: Option<Shot>,
    started: Instant,
    /// When the games folder was read through (`--shot` waits for the row to settle after it).
    scanned: Option<Instant>,
    /// The first tile in view: the row scrolls only once it is fuller than the window.
    first: usize,
    /// A later start asked this one to come to the front (`single`).
    front: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) conversion: Option<Conversion>,
    /// The window had the focus since it last came forward: from then on the controller counts
    /// only while it has it. (Before, it counts anyway: some sessions never tell.)
    focused: bool,
    /// The game to choose once the games folder is read again (a `.zar` just made).
    want: Option<String>,
    /// The games' full checks (Install and Prepare shaders need the checked game).
    pub(crate) checks: crate::jobs::Checks,
    /// Where installs go, and the game program they bundle.
    pub(crate) places: setup_core::install::Places,
    pub(crate) runtime: Result<Vec<PathBuf>, String>,
    /// The Install page's choices, and an install under way.
    pub(crate) draft: Option<crate::jobs::Draft>,
    pub(crate) install: Option<crate::jobs::Install>,
    /// The chosen game's installed copy and its size (read on opening the Install page).
    pub(crate) installed: Option<(setup_core::install::Installed, u64)>,
    /// A preparation of shaders under way, its choices, and the last one's outcome.
    pub(crate) prepare: Option<crate::jobs::Prepare>,
    /// The preparation running is one before a start (`start_prepare`'s `for_play`).
    pub(crate) prepare_for_play: bool,
    /// A start waiting for that preparation (`safe`), and one that has had its check.
    pub(crate) play_after_prepare: Option<(bool, Instant)>,
    /// The two minutes of a preparation before Play passed with programs left (MAIN 2026-12-22,
    /// Wolverine's first preparation stopped at 80%): since when the card asks whether to keep
    /// preparing; with no answer it plays, as the cap did. `prepare_keep`: the player chose to
    /// wait for all of them.
    pub(crate) prepare_asked: Option<Instant>,
    pub(crate) prepare_keep: bool,
    pub(crate) play_checked: bool,
    pub(crate) sh_options: setup_core::shaders::Options,
    pub(crate) last_prepare: Option<setup_core::shaders::LastRun>,
    /// Whether "Prepare automatically after an update" was looked at.
    pub(crate) update_checked: bool,
    /// What this computer brings.
    pub(crate) pc: setup_core::pc::Pc,
    /// Display settings while that page is shown, and the display's modes (Windows).
    pub(crate) display: Option<setup_core::settings::Settings>,
    pub(crate) modes: crate::pages::Modes,
    /// The chosen game's saves page, and the backup asked to be restored.
    pub(crate) saves_view: Option<crate::pages::SavesView>,
    pub(crate) restore: usize,
    /// Steam: what Add to Steam asked while Steam was open.
    pub(crate) steam: crate::steam_ui::SteamState,
    /// The start "Do you own this game?" was asked for is in the game's safe mode.
    pub(crate) safe_asked: bool,
    /// Windows only: NVIDIA's DLSS file, the shader cache folder's move, Uninstall PriSm5.
    pub(crate) win: crate::windows_ui::WinState,
    /// Updates of PriSm5 itself.
    pub(crate) upd: crate::update_ui::UpdState,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, games_override: Option<PathBuf>, shot: Option<Shot>, single: Option<std::net::TcpListener>, upd: crate::update_ui::Start) -> App {
        let ctx = cc.egui_ctx.clone();
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::BLACK;
        ctx.set_visuals(visuals);
        let paths = Paths::current();
        let mut cfg = Config::load(&paths);
        if let Some(g) = games_override {
            cfg.games_once = Some(g);
        }
        let c2 = ctx.clone();
        let pad = pad::start(move || c2.request_repaint());
        let places = setup_core::install::Places::here(&paths);
        let runtime = setup_core::install::runtime_files_for(&cfg.program_for(&paths));
        let sh_options = setup_core::shaders::Options::load(&paths);
        let last_prepare = setup_core::shaders::LastRun::load(&paths);
        let shooting = shot.is_some();
        let single_port = single.as_ref().and_then(|l| l.local_addr().ok()).map(|a| (crate::single::port_file(&paths.user), a.port()));
        let mut app = App {
            paths,
            cfg,
            games: Vec::new(),
            scan: None,
            backgrounds: VecDeque::new(),
            background_load: None,
            sel: 0,
            screen: Screen::Home,
            row: 0,
            list_top: 0,
            return_row: None,
            fade_from: None,
            fade_since: Instant::now(),
            pad,
            running: None,
            toast: None,
            shot,
            started: Instant::now(),
            first: 0,
            scanned: None,
            front: Default::default(),
            conversion: None,
            focused: false,
            want: None,
            checks: Default::default(),
            places,
            runtime,
            draft: None,
            install: None,
            installed: None,
            prepare: None,
            prepare_for_play: false,
            play_after_prepare: None,
            prepare_asked: None,
            prepare_keep: false,
            play_checked: false,
            sh_options,
            last_prepare,
            update_checked: false,
            pc: setup_core::pc::read(),
            display: None,
            modes: Default::default(),
            saves_view: None,
            restore: 0,
            steam: Default::default(),
            safe_asked: false,
            win: Default::default(),
            upd: crate::update_ui::UpdState::new(),
        };
        if let Some(l) = single {
            let c3 = ctx.clone();
            crate::single::listen(l, app.front.clone(), move || c3.request_repaint());
        }
        app.rescan(&ctx);
        if app.cfg.games_dir().is_none() {
            app.go(Screen::Settings);
        }
        app.windows_startup();
        app.update_startup(upd, shooting, single_port);
        app
    }

    pub(crate) fn rescan(&mut self, ctx: &egui::Context) {
        self.checks.clear();
        self.games.clear();
        self.backgrounds.clear();
        self.background_load = None;
        self.scanned = None;
        self.sel = 0;
        self.fade_from = None;
        self.scan = self.cfg.games_dir().cloned().map(|d| {
            let c = ctx.clone();
            library::scan(d, self.paths.user.join("os-library"), move || c.request_repaint())
        });
    }

    /// Takes in the games read so far (their pictures made textures), in recent-play order.
    fn poll_scan(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.scan.take() else { return };
        let mut done = false;
        let mut added = false;
        let chosen = self.games.get(self.sel).map(|g| g.e.file.clone());
        let fading = self.fade_from.and_then(|i| self.games.get(i)).map(|g| g.e.file.clone());
        // Limit texture uploads in one frame, even when the scan is faster than drawing.
        for _ in 0..4 {
            let e = match rx.try_recv() {
                Ok(Some(e)) => e,
                Err(mpsc::TryRecvError::Empty) => break,
                Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            };
            let tex = |img: &Option<setup_core::icon::Rgba>, name: String| {
                img.as_ref().map(|i| ctx.load_texture(name, egui::ColorImage::from_rgba_unmultiplied([i.w as usize, i.h as usize], &i.px), egui::TextureOptions::LINEAR))
            };
            let icon = tex(&e.icon, format!("icon {}", e.file));
            let o = if e.id.is_empty() { Owned::default() } else { Owned::load(&self.paths, &e.id) };
            let (owned, addons) = (o.game, o.game && o.all_addons);
            self.games.push(Game { e: Entry { icon: None, background: None, ..e }, icon, owned, addons });
            added = true;
        }
        if added {
            let wanted = self.want.as_ref().filter(|f| self.games.iter().any(|g| &g.e.file == *f));
            let keep = wanted.cloned().or(chosen);
            self.sort(keep.as_deref());
            self.fade_from = fading.and_then(|f| self.games.iter().position(|g| g.e.file == f));
            ctx.request_repaint();
        }
        if !done {
            self.scan = Some(rx);
        } else {
            self.scanned = Some(Instant::now());
            self.want = None;
            if let Some(s) = &self.shot {
                self.sel = s.select.min(self.games.len().saturating_sub(1));
                let screen = s.screen;
                self.open_screen(screen, ctx);
            }
        }
    }

    /// Recently played first (as `recent` lists them), then by title; `keep` stays chosen.
    fn sort(&mut self, keep: Option<&str>) {
        let recent = &self.cfg.recent;
        self.games.sort_by_cached_key(|g| (recent.iter().position(|r| *r == g.e.file).unwrap_or(usize::MAX), g.e.title.to_lowercase()));
        if let Some(k) = keep {
            self.sel = self.games.iter().position(|g| g.e.file == k).unwrap_or(0);
        }
    }

    /// The games folder is still being read.
    pub(crate) fn scanning(&self) -> bool {
        self.scan.is_some()
    }

    fn select(&mut self, i: usize) {
        if i != self.sel && i < self.games.len() {
            self.fade_from = Some(self.sel);
            self.fade_since = Instant::now();
            self.sel = i;
        }
    }

    pub(crate) fn toast(&mut self, t: impl Into<String>) {
        self.toast = Some((t.into(), Instant::now()));
    }

    pub(crate) fn save_cfg(&mut self) {
        if let Err(e) = self.cfg.save(&self.paths) {
            self.toast(format!("Settings could not be saved: {e}"));
        }
    }

    /// Play: asks once whether the player owns the game, then starts it (`safe`: this once in the
    /// game's safe mode; Windows).
    pub(crate) fn play(&mut self, safe: bool) {
        if let Some(p) = &self.prepare {
            let t = format!("Shaders are being prepared for {}. Stop that first (the game's options, Prepare shaders).", p.title);
            self.toast(t);
            return;
        }
        if self.install.is_some() {
            self.toast("A game is being installed. Play once it is done.");
            return;
        }
        if self.cache_moving() {
            self.toast("Prepared shaders and logs are being moved. Play once it is done.");
            return;
        }
        let Some(g) = self.games.get(self.sel) else { return };
        if let Some(p) = &g.e.problem {
            self.toast(format!("{} cannot be started: {p}", g.e.title));
            return;
        }
        if !g.owned {
            self.safe_asked = safe;
            self.go(Screen::Confirm);
            return;
        }
        // (Shaders the last sessions met and no preparation made: prepared first, on their own
        // screen with Skip; `prepare_then_play`.)
        if !std::mem::take(&mut self.play_checked) && self.sh_options.before_play
            && setup_core::shaders::play_wants_preparing(&self.cfg.game_paths(&self.paths, g.e.stem()), &self.cfg.program_for(&self.paths))
        {
            self.play_after_prepare = Some((safe, Instant::now()));
            return;
        }
        match crate::launch::start(&self.cfg, &self.paths, &g.e, true, safe) {
            Ok(mut child) => {
                let exit = Arc::new(Mutex::new(None));
                let e2 = exit.clone();
                std::thread::spawn(move || {
                    let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);
                    *e2.lock().unwrap() = Some(code);
                });
                self.pad.pause(true);
                let file = g.e.file.clone();
                self.running = Some(Running { exit, title: g.e.title.clone(), log: crate::launch::log_file(&self.paths, &g.e), progress: crate::launch::progress_file(&self.paths, &g.e), began: std::time::Instant::now() });
                self.screen = Screen::Playing;
                self.cfg.played(&file);
                self.save_cfg();
            }
            Err(e) => self.toast(e),
        }
    }

    /// The controller's presses so far, dropped: made during a game, or while a folder was being
    /// picked (the picker holds this window's thread).
    pub(crate) fn drop_presses(&self) {
        while self.pad.rx.try_recv().is_ok() {}
    }

    /// The system's folder picker.
    pub(crate) fn pick_folder(&self, title: &str, at: Option<&PathBuf>) -> Option<PathBuf> {
        let mut d = rfd::FileDialog::new().set_title(title);
        if let Some(a) = at {
            d = d.set_directory(a);
        }
        let picked = d.pick_folder();
        self.drop_presses();
        picked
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
        self.drop_presses();
        self.focused = false;
        self.screen = Screen::Home;
        let chosen = self.games.get(self.sel).map(|g| g.e.file.clone());
        self.sort(chosen.as_deref());
        self.fade_from = None;
        if code != 0 {
            self.toast(format!("{} ended with an error (exit code {code}). Its log: {}", r.title, r.log.display()));
        }
        come_forward(ctx);
    }

    /// The note shown with the conversion's screens.
    pub(crate) fn convert_note(&self) -> String {
        let fname = |p: &PathBuf| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match (self.screen, self.conversion.as_ref(), self.games.get(self.sel)) {
            (Screen::ConvertAsk, _, Some(g)) => {
                let out = dsconfig::convert::zar_beside(&g.e.path);
                let what = if g.e.path.is_dir() { "this game's folder" } else { "this .pkg package" };
                let free = setup_core::install::free_space(&out).map(|f| format!(" Free on that drive: {}.", setup_core::gb(f))).unwrap_or_default();
                format!(
                    "Makes {} beside it from {what}: one file that PriSm5 reads in place, and faster than a package. It is checked byte for byte against the original, which is kept until you choose. A package's archive can be larger than the package itself.{free}",
                    fname(&out)
                )
            }
            (Screen::Converted, Some(c), _) => format!("{} is ready and was checked byte for byte against the original. Keep the original, or delete it to free its space?", fname(&c.out)),
            (Screen::DeleteConfirm, Some(c), _) => format!("Delete {}? PriSm5 checks it against {} again before deleting. This cannot be undone.", c.source.as_ref().unwrap_or(&c.entry).display(), fname(&c.out)),
            _ => String::new(),
        }
    }

    /// Converts the chosen game into a `.zar` beside it, on a thread of its own.
    pub(crate) fn start_convert(&mut self, ctx: &egui::Context) {
        if self.prepared_now() {
            self.toast("This game's shaders are being prepared from this copy. Stop that first (the game's options, Prepare shaders).");
            return;
        }
        let Some(g) = self.games.get(self.sel) else { return };
        let entry = g.e.path.clone();
        let out = dsconfig::convert::zar_beside(&entry);
        let progress = Arc::new(Mutex::new((Phase::Writing, 0u64, 0u64)));
        let stop = Arc::new(AtomicBool::new(false));
        let result = Arc::new(Mutex::new(None));
        let (p2, s2, r2, e2, o2, c2) = (progress.clone(), stop.clone(), result.clone(), entry.clone(), out.clone(), ctx.clone());
        let thread = std::thread::spawn(move || {
            let r = library::source(&e2).and_then(|src| {
                dsconfig::convert::convert(&src, &o2, dsconfig::convert::default_threads(), &|phase, done, total| {
                    *p2.lock().unwrap() = (phase, done, total);
                    c2.request_repaint_after(Duration::from_millis(100));
                    !s2.load(Ordering::Relaxed)
                })
                .map(|_| src.path().to_path_buf())
            });
            *r2.lock().unwrap() = Some(r);
            c2.request_repaint();
        });
        self.conversion = Some(Conversion { title: g.e.title.clone(), file: g.e.file.clone(), entry, out, progress, stop, result, thread: Some(thread), source: None, deleting: false });
        self.screen = Screen::Converting;
    }

    /// A conversion's end: done (the new `.zar` listed and chosen; the player asked about the
    /// original), stopped or failed (said, back home).
    fn poll_conversion(&mut self, ctx: &egui::Context) {
        let Some(c) = self.conversion.as_mut() else { return };
        if c.source.is_some() && !c.deleting {
            return;
        }
        let Some(r) = c.result.lock().unwrap().take() else { return };
        if let Some(t) = c.thread.take() {
            let _ = t.join();
        }
        if c.deleting {
            let c = self.conversion.take().unwrap();
            self.screen = Screen::Home;
            match r {
                Ok(_) => self.toast(format!("The original of {} was deleted; its .zar stays.", c.title)),
                Err(e) => self.toast(format!("The original of {} could not be deleted: {e}", c.title)),
            }
            self.want = c.out.file_name().map(|n| n.to_string_lossy().into_owned());
            self.rescan(ctx);
            return;
        }
        match r {
            Ok(source) => {
                c.source = Some(source);
                let new_file = c.out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let old_file = c.file.clone();
                self.cfg.renamed(&old_file, &new_file);
                self.save_cfg();
                self.screen = Screen::Converted;
                self.row = 0;
                self.want = Some(new_file);
                self.rescan(ctx);
            }
            Err(e) => {
                let title = c.title.clone();
                self.conversion = None;
                self.screen = Screen::Home;
                if e.kind() == std::io::ErrorKind::Interrupted {
                    self.toast(format!("The conversion of {title} was stopped; nothing of it was kept."));
                } else {
                    self.toast(format!("{title} could not be converted: {e}. Nothing of it was kept."));
                }
            }
        }
    }

    /// Deletes the converted original (the package, or the application folder, and the folder
    /// the games folder listed when nothing else is left in it).
    pub(crate) fn delete_original(&mut self, ctx: &egui::Context) {
        let Some(mut c) = self.conversion.take() else { return };
        if self.prepare.as_ref().is_some_and(|p| p.game == c.entry) {
            self.toast(format!("The original of {} was kept: its shaders are being prepared from it.", c.title));
            return;
        }
        let Some(src) = c.source.clone() else { return };
        let (entry, out, progress, stop, result, wake) = (c.entry.clone(), c.out.clone(), c.progress.clone(), c.stop.clone(), c.result.clone(), ctx.clone());
        *progress.lock().unwrap() = (Phase::Verifying, 0, 0);
        stop.store(false, Ordering::Relaxed);
        c.deleting = true;
        c.thread = Some(std::thread::spawn(move || {
            let r = dsconfig::convert::delete_verified_original(&src, &out, &|done, total| {
                *progress.lock().unwrap() = (Phase::Verifying, done, total);
                wake.request_repaint_after(Duration::from_millis(100));
                !stop.load(Ordering::Relaxed)
            }).map(|()| {
                if entry != src && entry.is_dir() && std::fs::read_dir(&entry).is_ok_and(|mut d| d.next().is_none()) {
                    let _ = std::fs::remove_dir(&entry);
                }
                src
            });
            *result.lock().unwrap() = Some(r);
            wake.request_repaint();
        }));
        self.conversion = Some(c);
        self.screen = Screen::Converting;
    }

    /// Whether the chosen game's shaders are being prepared now, from the copy chosen.
    fn prepared_now(&self) -> bool {
        self.prepare.as_ref().is_some_and(|p| self.games.get(self.sel).is_some_and(|g| g.e.path == p.game))
    }

    pub(crate) fn set_owned(&mut self, on: bool) {
        let Some(g) = self.games.get(self.sel) else { return };
        if g.e.id.is_empty() {
            return;
        }
        let id = g.e.id.clone();
        let mut o = Owned::load(&self.paths, &id);
        o.game = on;
        o.all_addons &= on;
        self.save_owned(&id, o);
    }

    pub(crate) fn set_addons(&mut self, on: bool) {
        let Some(g) = self.games.get(self.sel) else { return };
        if g.e.id.is_empty() || !g.owned {
            return;
        }
        let id = g.e.id.clone();
        let mut o = Owned::load(&self.paths, &id);
        o.all_addons = on;
        self.save_owned(&id, o);
    }

    fn save_owned(&mut self, id: &str, owned: Owned) {
        if let Err(e) = owned.save(&self.paths, id) {
            self.toast(format!("Could not keep that: {e}"));
            return;
        }
        for g in self.games.iter_mut().filter(|g| g.e.id == id) {
            g.owned = owned.game;
            g.addons = owned.game && owned.all_addons;
        }
    }

    /// `--screen`: a page shown as its row would open it.
    fn open_screen(&mut self, s: Screen, ctx: &egui::Context) {
        let id = match s {
            Screen::Display => "display",
            Screen::Saves => "saves",
            Screen::Install => "install",
            Screen::CacheFolder => "cache",
            Screen::PrismUninstall => "uninstall-prism5",
            _ => "",
        };
        if s == Screen::PreparingToPlay {
            // (`--shot --screen preparing`: Play, as pressed, its preparation shown.)
            self.play(false);
        } else if id.is_empty() {
            self.go(s);
        } else {
            self.activate(&crate::menu::Row::action(id, ""), ctx);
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
                Action::Accept => self.play(false),
                Action::Options if n > 0 => self.go(Screen::Options),
                Action::Menu | Action::Up => self.go(Screen::Settings),
                Action::Down => self.open_update_notice(),
                _ => {}
            },
            Screen::Converting => {
                if matches!(a, Action::Back | Action::Options | Action::Menu) {
                    if let Some(c) = &self.conversion {
                        c.stop.store(true, Ordering::Relaxed);
                    }
                }
            }
            Screen::PreparingToPlay => {
                // (Asked at the two minutes: Cross keeps preparing to the end, anything else plays now.)
                // (The choice logged, R2 2026-12-22: why a start waited, or did not.)
                if a == Action::Accept && self.prepare_asked.is_some() && !self.prepare_keep {
                    eprintln!("preparing before play: at the two minutes the player chose Keep preparing");
                    self.prepare_keep = true;
                } else if matches!(a, Action::Back | Action::Options | Action::Menu | Action::Accept) {
                    if self.prepare_asked.is_some() && !self.prepare_keep {
                        eprintln!("preparing before play: at the two minutes the player chose Play now");
                    }
                    if let Some(p) = self.prepare.as_mut() {
                        p.job.stop(&p.paths);
                    }
                }
            }
            Screen::Installing => {
                if matches!(a, Action::Back | Action::Options | Action::Menu) {
                    if let Some(j) = &self.install {
                        j.cancel.store(true, Ordering::Relaxed);
                    }
                }
            }
            Screen::CacheMoving => {
                if matches!(a, Action::Back | Action::Options | Action::Menu) {
                    self.cache_stop();
                }
            }
            _ => {
                let page = self.page(ctx);
                self.settle_row(&page);
                let rows = &page.rows;
                match a {
                    Action::Up => self.row = crate::menu::step(rows, self.row, -1),
                    Action::Down => self.row = crate::menu::step(rows, self.row, 1),
                    Action::Left | Action::Right => {
                        if let Some(r) = rows.get(self.row).filter(|r| r.selectable()) {
                            if let crate::menu::Kind::Choice(opts, at) = &r.kind {
                                let m = opts.len().max(1);
                                let to = if a == Action::Left { (at + m - 1) % m } else { (at + 1) % m };
                                let r = r.clone();
                                self.choose(&r, to, ctx);
                            }
                        }
                    }
                    Action::Back | Action::Options | Action::Menu => self.back(),
                    Action::Accept => {
                        if let Some(r) = rows.get(self.row).filter(|r| r.selectable()).cloned() {
                            self.activate(&r, ctx);
                        }
                    }
                }
            }
        }
    }

    /// The chosen row made one that can be chosen (a page just opened: its first such row, or the
    /// one that opened the page Back came from).
    fn settle_row(&mut self, page: &crate::menu::Page) {
        if self.row == usize::MAX {
            let want = self.return_row.take().map(Screen::opened_by).unwrap_or("");
            self.row = page.rows.iter().position(|r| !want.is_empty() && r.id == want && r.selectable()).unwrap_or(0);
        }
        self.row = crate::menu::settle(&page.rows, self.row);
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
        let settled = self.cfg.games_dir().is_none() || self.scanned.is_some_and(|t| t.elapsed() >= Duration::from_millis(500));
        let ready = self.scan.is_none() && self.background_load.is_none() && settled && self.shot.as_ref().is_some_and(|s| self.started.elapsed() >= s.after);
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

impl eframe::App for App {
    /// A conversion under way is stopped and waited for, so its partial `.zar` is removed rather
    /// than left in the games folder; an install is cancelled (and removed); a preparation is asked
    /// to stop (it goes on from there next time).
    fn on_exit(&mut self) {
        if let Some(j) = &self.install {
            j.cancel.store(true, Ordering::Relaxed);
            for _ in 0..600 {
                if self.install.as_ref().and_then(|j| j.take()).is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        if let Some(pr) = self.prepare.as_mut() {
            pr.job.stop(&pr.paths);
        }
        if let Some(c) = self.conversion.as_mut() {
            c.stop.store(true, Ordering::Relaxed);
            if let Some(t) = c.thread.take() {
                let _ = t.join();
            }
        }
        self.steam_exit();
        self.windows_exit();
        self.update_exit();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_scan(&ctx);
        self.poll_running(&ctx);
        self.poll_conversion(&ctx);
        self.poll_install(&ctx);
        self.poll_prepare(&ctx);
        self.poll_steam(&ctx);
        self.poll_windows(&ctx);
        self.prepare_after_update(&ctx);
        self.prepare_then_play(&ctx);
        self.poll_update(&ctx);
        // (A later start: this window to the front, unless a game is being played over it.)
        if self.front.swap(false, std::sync::atomic::Ordering::SeqCst) && self.screen != Screen::Playing {
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            come_forward(&ctx);
        }
        let mut actions: Vec<Action> = self.pad.rx.try_iter().collect();
        // (The controllers are read whichever window is in front: presses meant for another
        // program are dropped.)
        let focused = ctx.input(|i| i.focused);
        self.focused |= focused;
        if self.focused && !focused {
            actions.clear();
        }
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
        self.poll_background(&ctx);
        self.draw_background(&p, r, s);
        self.draw_top_bar(&p, r, s);
        if self.screen == Screen::Playing {
            let title = self.running.as_ref().map(|x| x.title.clone()).unwrap_or_default();
            p.rect_filled(r, 0.0, Color32::from_black_alpha(170));
            p.text(r.center() - vec2(0.0, 30.0 * s), Align2::CENTER_CENTER, format!("Playing {title}"), FontId::proportional(52.0 * s), WHITE);
            let start = self.running.as_ref().and_then(|x| crate::launch::read_progress(&x.progress).map(|p| (p, x.began.elapsed().as_secs())));
            if let Some(((frac, text), secs)) = start {
                // The game is starting: a bar (moving back and forth while the step's length
                // isn't known), what it is doing and how long it has taken.
                let w = 720.0 * s;
                let bar = Rect::from_center_size(r.center() + vec2(0.0, 50.0 * s), vec2(w, 10.0 * s));
                p.rect_filled(bar, 5.0 * s, Color32::from_white_alpha(40));
                let fill = match frac {
                    Some(f) => Rect::from_min_size(bar.min, vec2(w * f, bar.height())),
                    None => {
                        let t = ctx.input(|i| i.time) as f32;
                        let x = (t * 0.8).fract();
                        let x = if (t * 0.8) as i64 % 2 == 0 { x } else { 1.0 - x };
                        Rect::from_min_size(bar.min + vec2((w - w * 0.25) * x, 0.0), vec2(w * 0.25, bar.height()))
                    }
                };
                p.rect_filled(fill, 5.0 * s, WHITE);
                let pct = frac.map_or(String::new(), |f| format!("  {:.0}%", f * 100.0));
                p.text(bar.center_bottom() + vec2(0.0, 30.0 * s), Align2::CENTER_CENTER, format!("{text}{pct}  ·  {secs} s"), FontId::proportional(24.0 * s), DIM);
                ctx.request_repaint_after(Duration::from_millis(33));
            } else {
                p.text(r.center() + vec2(0.0, 40.0 * s), Align2::CENTER_CENTER, "PriSm5 comes back when the game ends.", FontId::proportional(26.0 * s), DIM);
            }
            return;
        }
        if self.games.is_empty() {
            let msg = if self.scan.is_some() {
                "Looking for games…".to_string()
            } else if self.cfg.games_dir().is_none() {
                "Choose the folder with your games in Settings.".to_string()
            } else {
                format!("No games were found in {}. PriSm5 lists .zar archives, .pkg packages and game folders there.", self.cfg.games_dir().unwrap().display())
            };
            p.text(r.center(), Align2::CENTER_CENTER, msg, FontId::proportional(30.0 * s), DIM);
        } else {
            self.draw_tiles(ui, &p, r, s);
            self.draw_details(ui, &p, r, s);
        }
        self.draw_hints(&p, r, s);
        if self.screen == Screen::Home {
            self.draw_update_notice(ui, &p, r, s);
        }
        match self.screen {
            Screen::Converting => self.draw_converting(ui, &p, r, s),
            Screen::Installing => self.draw_installing(ui, &p, r, s),
            Screen::PreparingToPlay => self.draw_preparing_to_play(ui, &p, r, s),
            Screen::CacheMoving => self.draw_cache_moving(ui, &p, r, s),
            x if x.is_list() => {
                let page = self.page(&ctx);
                self.settle_row(&page);
                if let Some(i) = self.draw_list(ui, &p, r, s, &page) {
                    if let Some(row) = page.rows.get(i).filter(|r| r.selectable()).cloned() {
                        self.row = i;
                        self.activate(&row, &ctx);
                    }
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

    /// One decode in flight, at most four textures kept; a slow package never blocks the UI.
    fn poll_background(&mut self, ctx: &egui::Context) {
        if let Some((path, rx)) = self.background_load.take() {
            match rx.try_recv() {
                Ok(img) => {
                    if self.fade_from.is_some() && self.games.get(self.sel).is_some_and(|g| g.e.path == path) {
                        self.fade_since = Instant::now();
                    }
                    let texture = img.map(|i| ctx.load_texture(format!("bg {}", path.display()), egui::ColorImage::from_rgba_unmultiplied([i.w as usize, i.h as usize], &i.px), egui::TextureOptions::LINEAR));
                    self.backgrounds.push_front((path, texture));
                    self.backgrounds.truncate(4);
                }
                Err(mpsc::TryRecvError::Empty) => self.background_load = Some((path, rx)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    if self.fade_from.is_some() && self.games.get(self.sel).is_some_and(|g| g.e.path == path) {
                        self.fade_since = Instant::now();
                    }
                    self.backgrounds.push_front((path, None));
                    self.backgrounds.truncate(4);
                }
            }
        }
        let Some(g) = self.games.get(self.sel) else { return };
        let path = &g.e.path;
        if let Some(i) = self.backgrounds.iter().position(|(p, _)| p == path) {
            if i != 0 {
                let entry = self.backgrounds.remove(i).unwrap();
                self.backgrounds.push_front(entry);
            }
        } else if self.background_load.is_none() {
            let (tx, rx) = mpsc::channel();
            let (path, c) = (path.clone(), ctx.clone());
            let source = path.clone();
            let cache = self.paths.user.join("os-library");
            std::thread::spawn(move || {
                let _ = tx.send(library::background(&source, &cache));
                c.request_repaint();
            });
            self.background_load = Some((path, rx));
        }
    }

    fn draw_background(&mut self, p: &egui::Painter, r: Rect, s: f32) {
        let ready = self.games.get(self.sel).is_none_or(|g| self.backgrounds.iter().any(|(p, _)| p == &g.e.path));
        let t = if ready { (self.fade_since.elapsed().as_secs_f32() / FADE).min(1.0) } else { 0.0 };
        if t >= 1.0 {
            self.fade_from = None;
        }
        let paint = |i: usize, alpha: f32| {
            let Some(g) = self.games.get(i) else { return };
            let tint = Color32::from_white_alpha((alpha * 255.0) as u8);
            match self.backgrounds.iter().find(|(path, _)| path == &g.e.path).and_then(|(_, tex)| tex.as_ref()) {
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
            if i == self.sel { self.play(false) } else { self.select(i) }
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
                self.play(false);
            }
            if ui.interact(more, egui::Id::unique("more"), Sense::click()).clicked() {
                self.go(Screen::Options);
            }
        }
    }

    /// The conversion's progress: its phase, a bar, the bytes done, Stop.
    fn draw_converting(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let Some(c) = &self.conversion else { return };
        let (phase, done, total) = *c.progress.lock().unwrap();
        let stopping = c.stop.load(Ordering::Relaxed);
        let name = c.out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let what = if stopping { "Stopping…".to_string() } else { format!("{} ({name})…", phase.text()) };
        let title = if c.deleting { format!("Checking {} before deletion", c.title) } else { format!("Converting {}", c.title) };
        if progress_card(ui, p, r, s, &title, &what, done, total, "Stop", stopping) {
            c.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Before a start: "Preparing shaders", the programs done of those to prepare, Skip.
    fn draw_preparing_to_play(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let Some(j) = self.prepare.as_mut() else { return };
        let stopping = j.job.stopping();
        // (Programs, the count the player sees, not the code words the time left is measured by.)
        let (done, total) = j.progress.as_ref().map_or((0, 0), |g| (g.done, g.all));
        let asked = self.prepare_asked.filter(|_| !self.prepare_keep && !stopping);
        let what = match &j.progress {
            _ if stopping => "Skipping… (the game starts next)".to_string(),
            Some(g) if asked.is_some() => format!(
                "Two minutes passed with {} programs left{}. Keep preparing, or play now (in {} s)",
                g.all.saturating_sub(g.done),
                j.eta.left().map_or(String::new(), |t| format!(", about {} more", setup_core::shaders::duration_text(t))),
                ASK_FOR.saturating_sub(asked.map_or(Duration::ZERO, |t| t.elapsed())).as_secs()
            ),
            Some(g) => format!("{}{}{}", g.why.as_deref().map_or(String::new(), |w| format!("{w}. ")), setup_core::shaders::stage_text(&g.stage), j.eta.left().map_or(String::new(), |t| format!(", about {} left", setup_core::shaders::duration_text(t)))),
            None => "Starting…".to_string(),
        };
        let title = format!("Preparing shaders for {}", j.title);
        let amount = |frac: f32| format!("{done} of {total} programs   ·   {:.0}%", frac * 100.0);
        let button = if asked.is_some() { "Play now" } else { "Skip" };
        if asked.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
        if progress_card_with(ui, p, r, s, &title, &what, done, total, &amount, button, stopping) {
            j.job.stop(&j.paths);
        }
    }

    /// A start waiting for its preparation (`play`): that preparation begun; a Skip not obeyed
    /// within seconds, or one past the cap, ends it (VULKAN and R2 2026-12-22: the two never share
    /// the card, and a hung compile never holds the start). A preparation that cannot begin
    /// starts the game at once.
    fn prepare_then_play(&mut self, ctx: &egui::Context) {
        if self.prepare.is_none() {
            self.prepare_asked = None;
            self.prepare_keep = false;
        }
        const CAP: Duration = Duration::from_secs(120);
        const SKIP_GRACE: Duration = Duration::from_secs(5);
        if let Some(p) = self.prepare.as_mut().filter(|_| self.prepare_for_play) {
            // (At the cap the player is asked; without an answer in ASK_FOR it plays, the cap's
            // end as before. Kept on, a stuck compile is still ended by the runtime's own watchdog.)
            if p.job.started.elapsed() >= CAP && !self.prepare_keep {
                let asked = *self.prepare_asked.get_or_insert_with(Instant::now);
                if asked.elapsed() >= ASK_FOR && !p.job.stopping() {
                    eprintln!("preparing before play: no answer at the two minutes in {} s; playing", ASK_FOR.as_secs());
                    p.job.stop(&p.paths);
                }
            }
            p.job.enforce_stop(SKIP_GRACE);
            return;
        }
        let Some((safe, asked)) = self.play_after_prepare else { return };
        if self.prepare.is_some() {
            return;
        }
        // (The game's check runs on a thread: waited for, up to seconds.)
        if self.check_of_sel(ctx).is_none() && asked.elapsed() < Duration::from_secs(10) {
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        self.start_prepare(ctx, "", true);
        if !self.prepare_for_play {
            self.play_after_prepare = None;
            self.play_checked = true;
            self.play(safe);
        }
    }

    /// An install's progress: its step, a bar, the bytes done, Cancel.
    fn draw_installing(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let Some(j) = &self.install else { return };
        let (step, done, total) = *j.progress.lock().unwrap();
        let cancelling = j.cancel.load(Ordering::Relaxed);
        let what = if cancelling { "Cancelling…".to_string() } else { format!("{}…", step.text()) };
        let title = format!("Installing {}", j.title);
        if progress_card(ui, p, r, s, &title, &what, done, if total > 1 { total } else { 0 }, "Cancel", cancelling) {
            j.cancel.store(true, Ordering::Relaxed);
        }
    }

    fn draw_hints(&self, p: &egui::Painter, r: Rect, s: f32) {
        let hints: &[(Glyph, &str)] = match self.screen {
            Screen::Home => &[(Glyph::Cross, "Play"), (Glyph::Triangle, "Options"), (Glyph::Menu, "Settings")],
            Screen::Converting => &[(Glyph::Circle, "Stop")],
            Screen::Installing => &[(Glyph::Circle, "Cancel")],
            Screen::PreparingToPlay if self.prepare_asked.is_some() && !self.prepare_keep => &[(Glyph::Cross, "Keep preparing"), (Glyph::Circle, "Play now")],
            Screen::PreparingToPlay => &[(Glyph::Circle, "Skip")],
            Screen::CacheMoving => &[(Glyph::Circle, "Stop")],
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

    /// A list over the home screen (a game's options, Settings and their pages, a question); the
    /// row clicked. A list taller than the screen shows the rows around the chosen one, with an
    /// arrow where more are.
    fn draw_list(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32, page: &crate::menu::Page) -> Option<usize> {
        use crate::menu::Kind;
        p.rect_filled(r, 0.0, Color32::from_black_alpha(150));
        let w = 1100.0 * s;
        let inner = w - 80.0 * s;
        let note_g = page.note.as_ref().map(|n| p.layout(n.to_string(), FontId::proportional(21.0 * s), DIM, inner));
        let note_h = note_g.as_ref().map_or(0.0, |g| g.size().y + 24.0 * s);
        // Each row's height: one line for a choosable row, the text's own for one that only says
        // something.
        let heights: Vec<f32> = page
            .rows
            .iter()
            .map(|row| match row.kind {
                Kind::Info => {
                    let width = if row.value.is_empty() { inner } else { inner * 0.55 };
                    p.layout(row.label.clone(), FontId::proportional(22.0 * s), DIM, width).size().y.max(24.0 * s) + 16.0 * s
                }
                Kind::Heading => 54.0 * s,
                Kind::Progress(_) => 96.0 * s,
                _ => 64.0 * s,
            })
            .collect();
        let max_h = (r.height() - 160.0 * s).max(300.0 * s);
        let head = 110.0 * s + note_h;
        let room = (max_h - head - 30.0 * s).max(64.0 * s);
        // The rows in view: from `list_top`, moved so the chosen one shows.
        let n = page.rows.len();
        let sel = self.row.min(n.saturating_sub(1));
        let fits = |top: usize| {
            let mut hsum = 0.0;
            let mut k = 0;
            for h in &heights[top..] {
                if hsum + h > room && k > 0 {
                    break;
                }
                hsum += h;
                k += 1;
            }
            k
        };
        let mut top = self.list_top.min(n.saturating_sub(1));
        if sel < top {
            top = sel;
        }
        while top < sel && top + fits(top) <= sel {
            top += 1;
        }
        // (Back up while rows above still fit: a short page shows whole.)
        while top > 0 && fits(top - 1) >= n - (top - 1) {
            top -= 1;
        }
        self.list_top = top;
        let shown = fits(top);
        let rows_h: f32 = heights[top..top + shown].iter().sum();
        let h = head + rows_h + 30.0 * s;
        let card = Rect::from_center_size(r.center(), vec2(w, h));
        p.rect_filled(card, 18.0 * s, Color32::from_rgb(22, 26, 34));
        p.text(card.min + vec2(40.0, 52.0) * s, Align2::LEFT_CENTER, &page.title, FontId::proportional(34.0 * s), WHITE);
        let mut y = card.top() + 96.0 * s;
        if let Some(g) = note_g {
            p.galley(pos2(card.left() + 40.0 * s, y), g, DIM);
            y += note_h;
        }
        let arrow = |y: f32, up: bool| {
            let c = pos2(card.right() - 40.0 * s, y);
            let (dx, dy) = (12.0 * s, if up { -8.0 * s } else { 8.0 * s });
            p.add(egui::Shape::line(vec![c + vec2(-dx, -dy), c + vec2(0.0, dy), c + vec2(dx, -dy)], Stroke::new(3.0 * s, DIM)));
        };
        if top > 0 {
            arrow(y - 10.0 * s, true);
        }
        let mut clicked = None;
        for i in top..top + shown {
            let row = &page.rows[i];
            let rh = heights[i];
            let rect = Rect::from_min_size(pos2(card.left() + 20.0 * s, y), vec2(w - 40.0 * s, rh - 6.0 * s));
            let chosen = i == sel && row.selectable();
            let fg = if !row.enabled { Color32::from_gray(110) } else { WHITE };
            match &row.kind {
                Kind::Heading => {
                    p.text(pos2(rect.left() + 20.0 * s, rect.bottom() - 14.0 * s), Align2::LEFT_BOTTOM, &row.label, FontId::proportional(20.0 * s), ACCENT.gamma_multiply(1.6));
                }
                Kind::Info => {
                    let width = if row.value.is_empty() { inner } else { inner * 0.55 };
                    let g = p.layout(row.label.clone(), FontId::proportional(22.0 * s), DIM, width);
                    p.galley(pos2(rect.left() + 20.0 * s, rect.top() + 6.0 * s), g, DIM);
                    if !row.value.is_empty() {
                        p.text(pos2(rect.right() - 20.0 * s, rect.top() + 6.0 * s), Align2::RIGHT_TOP, &row.value, FontId::proportional(21.0 * s), WHITE);
                    }
                }
                Kind::Progress(frac) => {
                    p.text(pos2(rect.left() + 20.0 * s, rect.top() + 18.0 * s), Align2::LEFT_CENTER, &row.label, FontId::proportional(22.0 * s), WHITE);
                    let bar = Rect::from_min_size(pos2(rect.left() + 20.0 * s, rect.top() + 36.0 * s), vec2(rect.width() - 40.0 * s, 16.0 * s));
                    p.rect_filled(bar, 8.0 * s, Color32::from_white_alpha(30));
                    p.rect_filled(Rect::from_min_size(bar.min, vec2(bar.width() * frac, bar.height())), 8.0 * s, ACCENT);
                    p.text(pos2(bar.left(), bar.bottom() + 18.0 * s), Align2::LEFT_CENTER, &row.value, FontId::proportional(20.0 * s), DIM);
                }
                kind => {
                    if chosen {
                        p.rect_filled(rect, 10.0 * s, ACCENT);
                    }
                    p.text(pos2(rect.left() + 20.0 * s, rect.center().y), Align2::LEFT_CENTER, &row.label, FontId::proportional(25.0 * s), fg);
                    let right = rect.right() - 20.0 * s;
                    let vc = if chosen { WHITE } else if row.enabled { DIM } else { Color32::from_gray(90) };
                    match kind {
                        Kind::Choice(opts, at) => {
                            let t = opts.get(*at).cloned().unwrap_or_default();
                            let tr = p.text(pos2(right - 26.0 * s, rect.center().y), Align2::RIGHT_CENTER, t, FontId::proportional(21.0 * s), vc);
                            if row.enabled {
                                let k = 7.0 * s;
                                let (l, rr, cy) = (tr.left() - 18.0 * s, right - 8.0 * s, rect.center().y);
                                p.add(egui::Shape::line(vec![pos2(l + k, cy - k), pos2(l, cy), pos2(l + k, cy + k)], Stroke::new(2.5 * s, vc)));
                                p.add(egui::Shape::line(vec![pos2(rr - k, cy - k), pos2(rr, cy), pos2(rr - k, cy + k)], Stroke::new(2.5 * s, vc)));
                            }
                        }
                        Kind::Toggle(on) => {
                            let sw = Rect::from_center_size(pos2(right - 30.0 * s, rect.center().y), vec2(56.0, 30.0) * s);
                            p.rect_filled(sw, 15.0 * s, if *on { if chosen { Color32::WHITE.gamma_multiply(0.9) } else { ACCENT } } else { Color32::from_white_alpha(40) });
                            let knob = if *on { sw.right() - 15.0 * s } else { sw.left() + 15.0 * s };
                            p.circle_filled(pos2(knob, sw.center().y), 11.0 * s, if *on && chosen { ACCENT } else { WHITE });
                        }
                        _ => {
                            if !row.value.is_empty() {
                                p.text(pos2(right, rect.center().y), Align2::RIGHT_CENTER, &row.value, FontId::proportional(21.0 * s), vc);
                            }
                        }
                    }
                    if row.selectable() && ui.interact(rect, egui::Id::unique(("row", i)), Sense::click()).clicked() {
                        clicked = Some(i);
                    }
                }
            }
            y += rh;
        }
        if top + shown < n {
            arrow(y + 6.0 * s, false);
        }
        clicked
    }
}

/// A job's progress over the screen: its title, what it is doing, a bar with the bytes done, and
/// its Stop or Cancel button; true when that button was clicked.
#[allow(clippy::too_many_arguments)]
pub(crate) fn progress_card(ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32, title: &str, what: &str, done: u64, total: u64, button: &str, stopping: bool) -> bool {
    let amount = |frac: f32| format!("{} of {}   ·   {:.0}%", library::size_text(done), library::size_text(total), frac * 100.0);
    progress_card_with(ui, p, r, s, title, what, done, total, &amount, button, stopping)
}

/// `progress_card` with the line under the bar from its fraction (`amount`; shown when `total`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn progress_card_with(ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32, title: &str, what: &str, done: u64, total: u64, amount: &dyn Fn(f32) -> String, button: &str, stopping: bool) -> bool {
    p.rect_filled(r, 0.0, Color32::from_black_alpha(150));
    let (w, h) = (1000.0 * s, 330.0 * s);
    let card = Rect::from_center_size(r.center(), vec2(w, h));
    p.rect_filled(card, 18.0 * s, Color32::from_rgb(22, 26, 34));
    p.text(card.min + vec2(40.0, 52.0) * s, Align2::LEFT_CENTER, title, FontId::proportional(34.0 * s), WHITE);
    p.text(card.min + vec2(40.0, 112.0) * s, Align2::LEFT_CENTER, what, FontId::proportional(24.0 * s), DIM);
    let frac = if total > 0 { (done as f32 / total as f32).min(1.0) } else { 0.0 };
    let bar = Rect::from_min_size(card.min + vec2(40.0, 150.0) * s, vec2(w - 80.0 * s, 22.0 * s));
    p.rect_filled(bar, 11.0 * s, Color32::from_white_alpha(30));
    p.rect_filled(Rect::from_min_size(bar.min, vec2(bar.width() * frac, bar.height())), 11.0 * s, ACCENT);
    let amount = if total > 0 { amount(frac) } else { String::new() };
    p.text(pos2(bar.left(), bar.bottom() + 34.0 * s), Align2::LEFT_CENTER, amount, FontId::proportional(22.0 * s), WHITE);
    let stop = Rect::from_min_size(pos2(card.left() + 40.0 * s, card.bottom() - 84.0 * s), vec2(220.0, 56.0) * s);
    p.rect_filled(stop, 28.0 * s, if stopping { Color32::from_white_alpha(30) } else { Color32::from_white_alpha(60) });
    p.text(stop.center(), Align2::CENTER_CENTER, button, FontId::proportional(24.0 * s), WHITE);
    ui.ctx().request_repaint_after(Duration::from_millis(250));
    !stopping && ui.interact(stop, egui::Id::unique(("stop", title)), Sense::click()).clicked()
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
pub(crate) fn clock() -> String {
    #[cfg(unix)]
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if !libc::localtime_r(&t, &mut tm).is_null() {
            return format!("{:02}:{:02}", tm.tm_hour, tm.tm_min);
        }
    }
    #[cfg(windows)]
    unsafe {
        let mut t: windows_sys::Win32::Foundation::SYSTEMTIME = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        return format!("{:02}:{:02}", t.wHour, t.wMinute);
    }
    #[allow(unreachable_code)]
    String::new()
}

/// The window to the front with the keyboard. On macOS the app activates itself too: winit's
/// focus request uses `activateIgnoringOtherApps:`, which macOS 14 and later ignore; `activate`
/// works when the app that was active yielded to this one (a game PriSm5 OS started does, as
/// it ends: the runtime's `window::return_to_launcher`).
fn come_forward(ctx: &egui::Context) {
    #[cfg(target_os = "macos")]
    unsafe {
        use objc2::msg_send;
        use objc2::runtime::{AnyClass, AnyObject};
        if let Some(class) = AnyClass::get(c"NSApplication") {
            let app: *mut AnyObject = msg_send![class, sharedApplication];
            if !app.is_null() {
                let modern: bool = msg_send![app, respondsToSelector: objc2::sel!(activate)];
                if modern {
                    let _: () = msg_send![app, activate];
                } else {
                    let _: () = msg_send![app, activateIgnoringOtherApps: true];
                }
            }
        }
    }
    // Windows lets a program take the foreground only while it holds the last input: a press of
    // Alt (sent and let go at once, as other launchers do) gives it that, then the window comes
    // forward. (The game that just ended held the foreground.)
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{keybd_event, KEYEVENTF_KEYUP, VK_MENU};
        use windows_sys::Win32::UI::WindowsAndMessaging::{FindWindowExW, GetWindowThreadProcessId, SetForegroundWindow, ShowWindow, SW_RESTORE};
        let title: Vec<u16> = crate::TITLE.encode_utf16().chain(std::iter::once(0)).collect();
        // (This process's own window of that title: a file window on a folder named PriSm5 has it too.)
        let mut h = std::ptr::null_mut();
        loop {
            h = FindWindowExW(std::ptr::null_mut(), h, std::ptr::null(), title.as_ptr());
            let mut pid = 0;
            if h.is_null() || (GetWindowThreadProcessId(h, &mut pid) != 0 && pid == std::process::id()) {
                break;
            }
        }
        if !h.is_null() {
            keybd_event(VK_MENU as u8, 0, 0, 0);
            keybd_event(VK_MENU as u8, 0, KEYEVENTF_KEYUP, 0);
            ShowWindow(h, SW_RESTORE);
            SetForegroundWindow(h);
        }
    }
    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
}
