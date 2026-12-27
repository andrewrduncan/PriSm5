//! Add to Steam: a game as a non-Steam shortcut in the Steam library of this computer's Steam user
//! (`setup_core::steam`), with its own art from the player's copy (cover, banner, hero, logo and
//! icon made from `sce_sys`'s icon and background).
//!
//! The entry starts the installed app when the game is installed (Install as an app), else the
//! copy in the games folder through `prism5-os --play` (the same settings and saves as the home
//! screen, without it). Installing, or uninstalling, a game in Steam points its entry again.
//!
//! Steam writes its shortcuts file back when it exits, so it must be closed while a game is
//! added: when it is open, PriSm5 OS asks, closes Steam, adds the game and opens Steam again.
//! When Steam started PriSm5 OS (Gaming Mode), closing Steam would close PriSm5 OS too, so it
//! says to add the game from the desktop instead.

use crate::app::{App, Screen};
use crate::menu::{Page, Row};
use eframe::egui;
use setup_core::steam;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// How long Steam may take to close.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(45);

/// What to do in Steam.
#[derive(Clone, Debug)]
pub enum Change {
    Add(steam::Shortcut, steam::Art),
    Remove(steam::Shortcut),
}

impl Change {
    fn name(&self) -> &str {
        match self {
            Change::Add(s, _) | Change::Remove(s) => &s.name,
        }
    }
}

#[derive(Default)]
pub struct SteamState {
    /// This computer's Steam and the user whose library games go in (looked for once).
    found: Option<Option<(steam::Install, steam::User)>>,
    /// Whether each game (by its path) is in that library, as last read.
    added: HashMap<PathBuf, bool>,
    /// Whether PriSm5 itself is in that library, and with all its pictures, as last read.
    own: Option<(bool, bool)>,
    /// The question was asked from Settings (Back returns there).
    pub(crate) from_settings: bool,
    /// A change asked while Steam is open: the question shown.
    pub pending: Option<(PathBuf, Change)>,
    /// A change being made on a thread (Steam closed first and opened again after): its game,
    /// its outcome once done.
    job: Option<(PathBuf, Arc<Mutex<Option<Result<String, String>>>>)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// The game's icon and background, as PNG files, from its copy.
fn art_of(path: &Path) -> steam::Art {
    let Ok(src) = crate::library::source(path) else { return steam::Art::default() };
    let first = |names: &[&str]| names.iter().filter(|n| src.is_file(n)).find_map(|n| src.read(n).ok());
    steam::Art { icon_png: first(&crate::library::ICONS), background_png: first(&crate::library::BACKGROUNDS), ..steam::Art::default() }
}

/// PriSm5's own library pictures, for its own entry.
fn own_art() -> steam::Art {
    macro_rules! picture {
        ($f:literal) => {
            &include_bytes!(concat!("../../../assets/steam/", $f))[..]
        };
    }
    let ready = vec![
        (steam::ArtKind::Portrait, picture!("library/library_capsule_600x900.png")),
        (steam::ArtKind::Wide, picture!("library/library_header_920x430.png")),
        (steam::ArtKind::Hero, picture!("library/library_hero_3840x1240.png")),
        (steam::ArtKind::Logo, picture!("library/library_logo_1280x300.png")),
        (steam::ArtKind::Icon, picture!("icons/client_icon_512x512.png")),
    ];
    steam::Art { ready, ..steam::Art::default() }
}

/// The entry that starts the PriSm5 app itself (its key among the games: the program).
fn own_shortcut() -> Option<(PathBuf, steam::Shortcut)> {
    let exe = std::env::current_exe().ok()?;
    let start_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let s = steam::Shortcut { name: crate::TITLE.into(), exe: exe.clone(), start_dir, launch_options: String::new(), icon_path: None };
    Some((exe, s))
}

impl App {
    fn steam_user(&mut self) -> Option<(steam::Install, steam::User)> {
        self.steam.found.get_or_insert_with(steam::default_user).clone()
    }

    /// The shortcut for the game at `path` titled `name`: its installed app when there is one,
    /// else PriSm5 OS playing the copy in the games folder.
    fn shortcut_for(&self, path: &Path, name: &str, installed: Option<&setup_core::install::Installed>) -> Result<steam::Shortcut, String> {
        if let Some(i) = installed {
            let (exe, opts) = if cfg!(target_os = "macos") {
                // (The bundle's own start, which sets what the game needs under Rosetta.)
                (i.target.join("Contents").join("MacOS").join("launch"), String::new())
            } else {
                (i.program.clone(), format!("--app {}", steam::arg(&i.data)))
            };
            let start_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
            return Ok(steam::Shortcut { name: name.to_string(), exe, start_dir, launch_options: opts, icon_path: None });
        }
        let exe = std::env::current_exe().map_err(|e| format!("PriSm5's own program was not found: {e}"))?;
        let start_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
        Ok(steam::Shortcut { name: name.to_string(), exe, start_dir, launch_options: format!("--play {}", steam::arg(path)), icon_path: None })
    }

    /// The chosen game's shortcut as it would be added now.
    fn sel_shortcut(&self) -> Option<(PathBuf, steam::Shortcut)> {
        let g = self.games.get(self.sel)?;
        let installed = (!g.e.id.is_empty()).then(|| setup_core::install::installed_game(&self.places, &g.e.id)).flatten();
        let s = self.shortcut_for(&g.e.path, &g.e.title, installed.as_ref()).ok()?;
        Some((g.e.path.clone(), s))
    }

    /// Whether the game is in the Steam library (read once, then kept until it changes here).
    fn in_steam(&mut self, path: &Path) -> bool {
        if let Some(b) = self.steam.added.get(path) {
            return *b;
        }
        let Some((_, user)) = self.steam_user() else { return false };
        let Some((_, s)) = self.sel_shortcut().filter(|(p, _)| p == path) else { return false };
        let b = steam::is_added(&user.config, &s).unwrap_or(false);
        self.steam.added.insert(path.to_path_buf(), b);
        b
    }

    /// The game's options' Steam row.
    pub(crate) fn steam_option_rows(&mut self, game: &Path, ok: bool, owned: bool) -> Vec<Row> {
        if self.steam_user().is_none() {
            return vec![Row::action("steam-add", "Add to Steam").value("Steam not found").enabled(false)];
        }
        if self.steam.job.as_ref().is_some_and(|(p, _)| p == game) {
            return vec![Row::action("steam-add", "Add to Steam").value("Working…").enabled(false)];
        }
        if self.in_steam(game) {
            return vec![Row::action("steam-remove", "Remove from Steam").value("In Steam").enabled(self.steam.job.is_none())];
        }
        let why = if !owned { "Say that you own it first" } else { "" };
        vec![Row::action("steam-add", "Add to Steam").value(why).enabled(ok && owned && self.steam.job.is_none())]
    }

    /// Settings' Steam row: PriSm5 itself in the Steam library. An entry without all its
    /// pictures (one made in Steam by hand) can get them.
    pub(crate) fn steam_own_row(&mut self) -> Option<Row> {
        let (_, user) = self.steam_user()?;
        let (_, s) = own_shortcut()?;
        if self.steam.job.is_some() {
            return Some(Row::action("steam-add", "Add PriSm5 to Steam").value("Working…").enabled(false));
        }
        // (Read once, then kept until it changes here: the page is made anew every frame.)
        let (added, art) = *self.steam.own.get_or_insert_with(|| (steam::is_added(&user.config, &s).unwrap_or(false), steam::has_art(&user.config, &s)));
        Some(match (added, art) {
            (false, _) => Row::action("steam-add", "Add PriSm5 to Steam"),
            (true, false) => Row::action("steam-add", "Add PriSm5's artwork to Steam"),
            (true, true) => Row::action("steam-remove", "Remove PriSm5 from Steam").value("In Steam"),
        })
    }

    /// What the Steam rows of this page are about: PriSm5 itself in Settings, else the chosen
    /// game.
    fn steam_subject(&self) -> Option<(PathBuf, steam::Shortcut)> {
        if self.screen == Screen::Settings { own_shortcut() } else { self.sel_shortcut() }
    }

    /// The Install page's "also add to Steam".
    pub(crate) fn steam_install_rows(&mut self) -> Vec<Row> {
        if self.steam_user().is_none() {
            return Vec::new();
        }
        let on = self.draft.as_ref().is_some_and(|d| d.steam);
        vec![Row::toggle("steam-with-install", "Also add it to Steam", on)]
    }

    pub(crate) fn steam_confirm_page(&self) -> Page {
        let (verb, name) = match self.steam.pending.as_ref().map(|(_, c)| c) {
            Some(c @ Change::Add(..)) => ("add", c.name().to_string()),
            Some(c) => ("remove", c.name().to_string()),
            None => ("change", String::new()),
        };
        Page {
            title: "Steam is open".into(),
            note: Some(format!("Steam keeps its library open while it runs, so it closes to {verb} {name}, then opens again. A game you are playing in Steam would close with it.")),
            rows: vec![Row::action("back", "Cancel"), Row::action("steam-confirm", format!("Close Steam, {verb} it, open Steam"))],
        }
    }

    pub(crate) fn steam_activate(&mut self, id: &str, _ctx: &egui::Context) {
        match id {
            "steam-add" => {
                let Some((path, s)) = self.steam_subject() else { return };
                let art = if self.screen == Screen::Settings { own_art() } else { art_of(&path) };
                self.steam_change(path, Change::Add(s, art));
            }
            "steam-remove" => {
                let Some((path, s)) = self.steam_subject() else { return };
                self.steam_change(path, Change::Remove(s));
            }
            "steam-confirm" => {
                if let Some((path, c)) = self.steam.pending.take() {
                    self.steam_start(path, c, true);
                }
                self.back();
            }
            _ => {}
        }
    }

    pub(crate) fn steam_toggle(&mut self, id: &str, on: bool, _ctx: &egui::Context) {
        if id == "steam-with-install" {
            if let Some(d) = self.draft.as_mut() {
                d.steam = on;
            }
        }
    }

    /// A change in Steam: made now when Steam is closed; asked first when it is open; refused
    /// when Steam started PriSm5 OS.
    fn steam_change(&mut self, path: PathBuf, c: Change) {
        if self.steam.job.is_some() {
            return;
        }
        if steam::is_running() {
            if steam::started_by_steam() {
                self.toast("Steam started PriSm5, and Steam must close to change its library. Do it from PriSm5 started outside Steam (on a Steam Deck: Desktop Mode).");
                return;
            }
            self.steam.pending = Some((path, c));
            if self.screen != Screen::SteamConfirm {
                self.steam.from_settings = self.screen == Screen::Settings;
                self.go(Screen::SteamConfirm);
            }
            return;
        }
        self.steam_start(path, c, false);
    }

    /// The change made on a thread: Steam closed first when `restart`, and opened again after.
    fn steam_start(&mut self, path: PathBuf, c: Change, restart: bool) {
        let Some((install, user)) = self.steam_user() else { return };
        let slot = Arc::new(Mutex::new(None));
        let s2 = slot.clone();
        self.steam.thread = Some(std::thread::spawn(move || {
            let r = (|| {
                if restart {
                    steam::shutdown(&install, SHUTDOWN_WAIT)?;
                }
                let text = match &c {
                    Change::Add(s, art) => {
                        let a = steam::add(&user.config, s, art)?;
                        let mut t = if a.replaced { format!("{} is updated in Steam.", s.name) } else { format!("{} is in your Steam library now.", s.name) };
                        if !a.notes.is_empty() {
                            t.push_str(&format!(" ({})", a.notes.join("; ")));
                        }
                        t
                    }
                    Change::Remove(s) => {
                        if steam::remove(&user.config, s)? { format!("{} is removed from Steam.", s.name) } else { format!("{} was not in Steam.", s.name) }
                    }
                };
                Ok(text)
            })();
            let r = match (r, restart) {
                (Ok(t), true) => match steam::start(&install) {
                    Ok(()) => Ok(t),
                    Err(e) => Ok(format!("{t} Steam could not be opened again ({e}); open it yourself.")),
                },
                (r, _) => r,
            };
            *s2.lock().unwrap() = Some(r);
        }));
        if restart {
            self.toast("Closing Steam…");
        }
        self.steam.job = Some((path, slot));
    }

    /// Whether a change in Steam's library is being made.
    pub(crate) fn steam_working(&self) -> bool {
        self.steam.job.is_some()
    }

    /// PriSm5 OS closing: a change under way is finished (Steam, closed for it, opens again).
    pub(crate) fn steam_exit(&mut self) {
        if let Some(t) = self.steam.thread.take() {
            let _ = t.join();
        }
    }

    /// A change's end: said; the game's Steam row read again.
    pub(crate) fn poll_steam(&mut self, ctx: &egui::Context) {
        let Some((path, slot)) = &self.steam.job else { return };
        let Some(r) = slot.lock().unwrap().take() else {
            ctx.request_repaint_after(Duration::from_millis(300));
            return;
        };
        let path = path.clone();
        self.steam.job = None;
        self.steam.added.remove(&path);
        self.steam.own = None;
        match r {
            Ok(t) => self.toast(t),
            Err(e) => self.toast(format!("Steam's library was not changed: {e}")),
        }
    }

    /// An install made with "Also add it to Steam" (or of a game in Steam already): its entry
    /// starts the installed app.
    pub(crate) fn add_to_steam_installed(&mut self, i: &setup_core::install::Installed, game: &Path) {
        let Some(title) = self.games.iter().find(|g| g.e.path == game).map(|g| g.e.title.clone()) else { return };
        let Ok(s) = self.shortcut_for(game, &title, Some(i)) else { return };
        let art = art_of(game);
        self.steam_change(game.to_path_buf(), Change::Add(s, art));
    }

    /// A game uninstalled: its Steam entry, if it has one, starts the copy in the games folder
    /// again (Steam closed) or is said to need it (Steam open).
    pub(crate) fn remove_installed_from_steam(&mut self, i: &setup_core::install::Installed) {
        let Some((path, title)) = self.games.iter().find(|g| g.e.id == i.id).map(|g| (g.e.path.clone(), g.e.title.clone())) else { return };
        let Some((_, user)) = self.steam_user() else { return };
        let Ok(old) = self.shortcut_for(&path, &title, Some(i)) else { return };
        if !steam::is_added(&user.config, &old).unwrap_or(false) {
            return;
        }
        if steam::is_running() {
            self.toast(format!("{title} is still in Steam, pointing at the app just uninstalled. Add to Steam (the game's options) points it at the copy in your games folder."));
            return;
        }
        if let Ok(s) = self.shortcut_for(&path, &title, None) {
            let art = art_of(&path);
            self.steam_start(path, Change::Add(s, art), false);
        }
    }
}
