//! PriSm5 OS's own settings, `os.txt` in PriSm5's user folder (`key = value` lines, as the
//! launcher's): where the games are, where each game keeps its saves, which PriSm5 starts them,
//! the order they were last played in, and how PriSm5 updates itself (`update`).

use dsconfig::paths::{read_kv, Paths};
use std::path::{Path, PathBuf};

pub const FILE: &str = "os.txt";

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The folders with the games: `.zar` archives, `.pkg` packages and game folders, one level
    /// down (games may be spread over drives; one not plugged in is passed over).
    pub games: Vec<PathBuf>,
    /// `--games`: the folder looked in this time, instead of `games`; never written to the file.
    pub games_once: Option<PathBuf>,
    /// The folders with add-on packages (DLC); none chosen: an `Add-ons` folder in each games
    /// folder (`dsconfig::addons`).
    pub addons: Vec<PathBuf>,
    /// A folder for each game's saves and settings (`<saves>/<game>`, PriSm5's portable layout);
    /// None: PriSm5's own folder, shared by every game (what the setup app and launcher use).
    pub saves: Option<PathBuf>,
    /// The per-game folders' place after "Stop using per-game folders" (Settings turns them on
    /// again from it).
    pub saves_before: Option<PathBuf>,
    /// The PriSm5 program; None: the one beside this app.
    pub program: Option<PathBuf>,
    /// os.txt's old "Start games fullscreen" (before 2027-01-01), read once: the app moves it to
    /// Window mode (`setup_core::settings::window_mode_for_start_fullscreen`) and never writes it.
    pub start_fullscreen: Option<bool>,
    /// The controller buttons that open a game's panel (handed to the game it starts).
    pub panel_button: dsconfig::panel_button::PanelButton,
    /// The button combos that open the in-game menu and touch mode (`dsconfig::combo`, handed
    /// to the game it starts); None: the default.
    pub menu_combo: Option<dsconfig::combo::Combo>,
    pub touch_combo: Option<dsconfig::combo::Combo>,
    /// The games last played, most recent first (their file names in the games folder).
    pub recent: Vec<String>,
    /// Updates: the channel followed, whether it is checked by itself, and the build the player
    /// said Later to (not offered again; a newer one is).
    pub update_channel: crate::update::Channel,
    pub update_auto: bool,
    pub update_later: Option<u64>,
}

impl Default for Config {
    fn default() -> Config {
        Config { games: Vec::new(), games_once: None, addons: Vec::new(), saves: None, saves_before: None, program: None, start_fullscreen: None, panel_button: Default::default(), menu_combo: None, touch_combo: None, recent: Vec::new(), update_channel: Default::default(), update_auto: true, update_later: None }
    }
}

impl Config {
    /// The combo in use for `role`: the player's, or the default.
    pub fn combo(&self, role: dsconfig::combo::Role) -> dsconfig::combo::Combo {
        let chosen = match role {
            dsconfig::combo::Role::Menu => self.menu_combo,
            dsconfig::combo::Role::Touch => self.touch_combo,
        };
        chosen.unwrap_or(role.default_combo())
    }

    /// Keeps `c` as `role`'s combo (the default kept as none chosen).
    pub fn set_combo(&mut self, role: dsconfig::combo::Role, c: dsconfig::combo::Combo) {
        let v = (c != role.default_combo()).then_some(c);
        match role {
            dsconfig::combo::Role::Menu => self.menu_combo = v,
            dsconfig::combo::Role::Touch => self.touch_combo = v,
        }
    }

    pub fn path(paths: &Paths) -> PathBuf {
        paths.user.join(FILE)
    }

    pub fn load(paths: &Paths) -> Config {
        Config::from_kv(&read_kv(&Config::path(paths)))
    }

    fn from_kv(kv: &[(String, String)]) -> Config {
        let get = |k: &str| kv.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str()).filter(|v| !v.is_empty());
        let dir = |k: &str| get(k).map(expand);
        // (Each folder of a list on a line of its own; a file from before lists had one games line.)
        let dirs = |k: &str| kv.iter().filter(|(x, v)| x == k && !v.is_empty()).map(|(_, v)| expand(v)).collect::<Vec<_>>();
        Config {
            games: dirs("games"),
            games_once: None,
            addons: dirs("addons"),
            saves: dir("saves"),
            saves_before: dir("saves_before"),
            program: dir("program"),
            start_fullscreen: get("fullscreen").map(|v| v != "0"),
            panel_button: get("panel_button").and_then(dsconfig::panel_button::PanelButton::from_key).unwrap_or_default(),
            menu_combo: get("menu_combo").and_then(dsconfig::combo::Combo::parse),
            touch_combo: get("touch_combo").and_then(dsconfig::combo::Combo::parse),
            recent: get("recent").map(|v| v.split('|').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()).unwrap_or_default(),
            update_channel: get("update_channel").and_then(crate::update::Channel::from_key).unwrap_or_default(),
            update_auto: get("update_auto") != Some("0"),
            update_later: get("update_later").and_then(|v| v.parse().ok()),
        }
    }

    pub fn save(&self, paths: &Paths) -> std::io::Result<()> {
        std::fs::create_dir_all(&paths.user)?;
        std::fs::write(Config::path(paths), self.text())
    }

    fn text(&self) -> String {
        let p = |d: &Option<PathBuf>| d.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
        let lines = |k: &str, v: &[PathBuf]| if v.is_empty() { format!("{k} =\n") } else { v.iter().map(|d| format!("{k} = {}\n", d.display())).collect() };
        format!(
            "# The PriSm5 app's settings; written by the app (Settings)\n\
             # games: a folder with games (.zar archives, .pkg packages or game folders); one line each\n\
             # addons: a folder with add-on packages (DLC), one line each; none: an Add-ons folder in each games folder\n\
             # saves: a folder for each game's saves and settings; empty: PriSm5's own folder\n\
             # saves_before: that folder after \"Stop using per-game folders\"\n\
             # program: the PriSm5 program; empty: the one beside the app\n\
             # panel_button: what opens a game's panel: either (PS / Guide or the button combo), guide or combo (the button combo)\n\
             # menu_combo, touch_combo: the buttons held to open the menu and touch mode (view+menu, view); empty: those\n\
             # update_channel: dev (Developer) or stable; update_auto: 1 checks by itself; update_later: the build not offered again\n\
             {}{}saves = {}\nsaves_before = {}\nprogram = {}\npanel_button = {}\nmenu_combo = {}\ntouch_combo = {}\nrecent = {}\nupdate_channel = {}\nupdate_auto = {}\nupdate_later = {}\n",
            lines("games", &self.games),
            lines("addons", &self.addons),
            p(&self.saves),
            p(&self.saves_before),
            p(&self.program),
            self.panel_button.key(),
            self.menu_combo.map(|c| c.key()).unwrap_or_default(),
            self.touch_combo.map(|c| c.key()).unwrap_or_default(),
            self.recent.join(" | "),
            self.update_channel.key(),
            self.update_auto as u8,
            self.update_later.map(|b| b.to_string()).unwrap_or_default()
        )
    }

    /// The folders to look for games in (this time's, or the chosen ones).
    pub fn games_dirs(&self) -> Vec<PathBuf> {
        match &self.games_once {
            Some(once) => vec![once.clone()],
            None => self.games.clone(),
        }
    }

    /// Whether no games folder is chosen.
    pub fn no_games_folder(&self) -> bool {
        self.games_dirs().is_empty()
    }

    /// The folders to look for add-ons in: the chosen ones, else an `Add-ons` folder in each
    /// games folder.
    pub fn addons_dirs(&self) -> Vec<PathBuf> {
        dsconfig::addons::chosen_dirs(&self.games_dirs(), &self.addons)
    }

    /// The folders games only read (`DS_READONLY_ROOTS`): the games and add-ons folders.
    pub fn readonly_dirs(&self) -> Vec<PathBuf> {
        let mut v = self.games_dirs();
        v.extend(self.addons_dirs());
        v
    }

    /// The read-only folder `saves` would be in (a saves folder there could not be written).
    pub fn readonly_holding(&self, saves: &Path) -> Option<PathBuf> {
        self.readonly_dirs().into_iter().find(|d| saves_in_games(saves, d))
    }

    /// `name` (a game's file name) moved to the front of the recent games.
    pub fn played(&mut self, name: &str) {
        self.recent.retain(|r| r != name);
        self.recent.insert(0, name.to_string());
        self.recent.truncate(100);
    }

    /// A game's file renamed (converted into a `.zar`): it keeps its place among the recent ones.
    pub fn renamed(&mut self, from: &str, to: &str) {
        self.recent.retain(|r| r != to);
        for r in self.recent.iter_mut().filter(|r| *r == from) {
            *r = to.to_string();
        }
    }

    /// The PriSm5 program to start games with.
    pub fn program_for(&self, paths: &Paths) -> PathBuf {
        let program = self.program.clone().unwrap_or_else(|| setup_core::launch::game_program(paths));
        std::path::absolute(&program).unwrap_or(program)
    }

    /// Where the game `stem` keeps its saves and settings, when each game has its own folder.
    pub fn saves_for(&self, stem: &str) -> Option<PathBuf> {
        self.saves.as_ref().map(|s| {
            let home = s.join(stem);
            std::path::absolute(&home).unwrap_or(home)
        })
    }

    pub fn validate_saves_location(&self, paths: &Paths, entry: &Path) -> Result<(), String> {
        let Some(saves) = self.saves.clone().or_else(|| paths.chosen_saves()) else { return Ok(()) };
        if entry.parent().is_some_and(|dir| saves_in_games(&saves, dir)) {
            return Err("The saves folder is inside the games folder, which games cannot write to. Choose another saves folder in Settings.".into());
        }
        if self.addons_dirs().iter().any(|d| saves_in_games(&saves, d)) {
            return Err("The saves folder is inside the add-ons folder, which games cannot write to. Choose another saves folder in Settings.".into());
        }
        Ok(())
    }

    pub fn preparation(&self, paths: &Paths, entry: &Path, game: &dsconfig::game::Game, options: &setup_core::shaders::Options) -> Result<(Paths, setup_core::shaders::Request), String> {
        self.validate_saves_location(paths, entry)?;
        let file = entry.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
        let stem = crate::library::stem_of(&file);
        let request = setup_core::shaders::Request {
            program: self.program_for(paths),
            home: self.saves_for(stem),
            readonly_roots: entry.parent().map(Path::to_path_buf).into_iter().chain(self.addons_dirs().into_iter().filter(|d| d.is_dir())).collect(),
            app: game.app.clone(),
            title_id: game.id.clone(),
            threads: options.threads_for(setup_core::pc::threads()),
            tour: options.tour && setup_core::shaders::tour_offered(game),
        };
        let game = self.game_paths(paths, stem);
        share_settings(paths, &game).map_err(|e| format!("{}: {e}", game.user.display()))?;
        Ok((game, request))
    }

    /// The paths a game uses at runtime, including its legacy portable layout.
    pub fn game_paths(&self, paths: &Paths, stem: &str) -> Paths {
        match self.saves_for(stem) {
            Some(home) => Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: paths.exe_dir.clone(), user: home.clone(), cache: home, root: None },
            None if self.program.is_some() => {
                let mut runtime = Paths::for_exe(&self.program_for(paths));
                if setup_core::cachemove::offered(paths) && setup_core::cachemove::offered(&runtime) {
                    runtime.cache = paths.cache.clone();
                }
                runtime
            }
            None => paths.clone(),
        }
    }
}

/// The player's advanced settings (`paths`, the app's folders, where Settings keeps them) put
/// where the game reads them (`game`, `Config::game_paths`): a game with folders of its own, or
/// started with another PriSm5 program, reads its own `advanced.txt`. Each setting is written
/// only where it differs; lines the app doesn't know stay.
pub fn share_advanced(paths: &Paths, game: &Paths) -> std::io::Result<()> {
    if game.advanced_file() == paths.advanced_file() {
        return Ok(());
    }
    for s in dsconfig::advanced::CATALOGUE {
        let chosen = s.chosen(paths);
        if s.chosen(game) != chosen {
            s.choose(game, chosen)?;
        }
    }
    Ok(())
}

/// Every setting is global: the Display and in-game panel settings (pcsettings.txt), the monitor
/// and screen refresh rate (display.txt) and the advanced settings (`share_advanced`) put where
/// the game reads them, when that is not the app's folder (a game with folders of its own, or
/// another PriSm5 program). Only saves and shaders are the game's own. When the app has no file
/// yet and the game has one (per-game folders from before 2027-01-01), the game's becomes the
/// shared one.
pub fn share_settings(paths: &Paths, game: &Paths) -> std::io::Result<()> {
    share_advanced(paths, game)?;
    for (app, own) in [(paths.settings_file(), game.settings_file()), (paths.display_file(), game.display_file())] {
        if app == own {
            continue;
        }
        if app.is_file() {
            if std::fs::read(&app).ok() != std::fs::read(&own).ok() {
                if let Some(d) = own.parent() {
                    std::fs::create_dir_all(d)?;
                }
                std::fs::copy(&app, &own)?;
            }
        } else if own.is_file() {
            if let Some(d) = app.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::copy(&own, &app)?;
        }
    }
    Ok(())
}

/// After a game with folders of its own ends: what its in-game panel changed there (its copies
/// from `share_settings`) becomes the shared setting, so the next game starts with it too.
pub fn take_back_settings(paths: &Paths, game: &Paths) -> std::io::Result<()> {
    if game.advanced_file() != paths.advanced_file() {
        for s in dsconfig::advanced::CATALOGUE {
            let own = s.chosen(game);
            if s.chosen(paths) != own {
                s.choose(paths, own)?;
            }
        }
    }
    for (app, own) in [(paths.settings_file(), game.settings_file()), (paths.display_file(), game.display_file())] {
        if app != own && own.is_file() && std::fs::read(&app).ok() != std::fs::read(&own).ok() {
            if let Some(d) = app.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::copy(&own, &app)?;
        }
    }
    Ok(())
}

/// Whether `saves` is the games folder or inside it. Games run with that folder read-only
/// (`launch::start`), so none would start with its saves there.
pub fn saves_in_games(saves: &Path, games: &Path) -> bool {
    real(saves).starts_with(real(games))
}

/// `p` with its links resolved: its nearest folder that exists, the rest (not made yet) joined.
fn real(p: &Path) -> PathBuf {
    for a in p.ancestors() {
        if let Ok(c) = a.canonicalize() {
            return match p.strip_prefix(a) {
                Ok(rest) if !rest.as_os_str().is_empty() => c.join(rest),
                _ => c,
            };
        }
    }
    p.to_path_buf()
}

/// `~/x` as the home folder's `x`.
fn expand(v: &str) -> PathBuf {
    match (v.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
        _ => PathBuf::from(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A game reading its settings from folders of its own gets the player's advanced choices,
    /// and Automatic again after a reset; the app's own folders are left as they are.
    #[test]
    fn advanced_choices_reach_a_game_with_its_own_folders() {
        use dsconfig::advanced::ADDRESS_RANGE;
        use dsconfig::paths::Layout;
        let dir = std::env::temp_dir().join(format!("prism5-os-share-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let at = |d: &str| Paths { layout: Layout::Portable, exe_dir: dir.clone(), user: dir.join(d), cache: dir.join(d), root: None };
        let (app, game) = (at("app"), at("game"));
        super::share_advanced(&app, &game).unwrap();
        assert!(!game.advanced_file().exists(), "nothing chosen: nothing written");
        ADDRESS_RANGE.choose(&app, Some("42")).unwrap();
        super::share_advanced(&app, &game).unwrap();
        assert_eq!(ADDRESS_RANGE.chosen(&game), Some("42"));
        ADDRESS_RANGE.choose(&app, None).unwrap();
        super::share_advanced(&app, &game).unwrap();
        assert_eq!(ADDRESS_RANGE.chosen(&game), None);
        super::share_advanced(&app, &app).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A game with its own folder gets the shared Display and panel settings, and what its panel
    /// changed comes back; its saves are not touched. A per-game folder from before, with the
    /// app's file not made yet, gives its settings to every game.
    #[test]
    fn settings_reach_a_game_with_its_own_folder_and_come_back() {
        use dsconfig::advanced::ADDRESS_RANGE;
        use dsconfig::paths::Layout;
        let dir = std::env::temp_dir().join(format!("prism5-os-share-settings-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let at = |d: &str| Paths { layout: Layout::Portable, exe_dir: dir.clone(), user: dir.join(d), cache: dir.join(d), root: None };
        let (app, game) = (at("app"), at("game"));
        std::fs::create_dir_all(&game.user).unwrap();
        std::fs::write(game.settings_file(), "Setting_PC_WindowMode = 2\n").unwrap();
        std::fs::write(game.user.join("save.dat"), "mine").unwrap();
        super::share_settings(&app, &game).unwrap();
        assert_eq!(std::fs::read_to_string(app.settings_file()).unwrap(), "Setting_PC_WindowMode = 2\n", "the old per-game file is adopted");
        std::fs::write(app.settings_file(), "Setting_PC_WindowMode = 0\n").unwrap();
        dsconfig::display::write_choice(&app.display_file(), &dsconfig::display::Choice { monitor: String::new(), hz: 120 }).unwrap();
        super::share_settings(&app, &game).unwrap();
        assert_eq!(std::fs::read_to_string(game.settings_file()).unwrap(), "Setting_PC_WindowMode = 0\n");
        assert_eq!(dsconfig::display::read_choice(&game.display_file()).hz, 120);
        // (The game's panel changes them.)
        std::fs::write(game.settings_file(), "Setting_PC_WindowMode = 1\n").unwrap();
        ADDRESS_RANGE.choose(&game, Some("42")).unwrap();
        super::take_back_settings(&app, &game).unwrap();
        assert_eq!(std::fs::read_to_string(app.settings_file()).unwrap(), "Setting_PC_WindowMode = 1\n");
        assert_eq!(ADDRESS_RANGE.chosen(&app), Some("42"));
        assert_eq!(std::fs::read_to_string(game.user.join("save.dat")).unwrap(), "mine");
        super::take_back_settings(&app, &app).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The old Start games fullscreen is read, never written again.
    #[test]
    fn start_fullscreen_is_read_once() {
        let kv = vec![("fullscreen".to_string(), "0".to_string())];
        assert_eq!(Config::from_kv(&kv).start_fullscreen, Some(false));
        assert_eq!(Config::from_kv(&[]).start_fullscreen, None);
        assert!(!Config::from_kv(&kv).text().contains("fullscreen"));
    }

    #[test]
    fn round_trip() {
        let c = Config { games: vec!["/g".into(), "/other drive/g".into()], games_once: None, addons: vec!["/dlc".into()], saves: None, saves_before: Some("/s".into()), program: Some("/p/prism5".into()), start_fullscreen: None, panel_button: dsconfig::panel_button::PanelButton::Combo, menu_combo: Some(dsconfig::combo::Combo::of(&["l3", "r3"])), touch_combo: None, recent: vec!["A.zar".into(), "B".into()], update_channel: crate::update::Channel::Stable, update_auto: false, update_later: Some(812) };
        let kv: Vec<(String, String)> = c.text().lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim().into(), v.trim().into())).collect();
        assert_eq!(Config::from_kv(&kv), c);
    }

    /// `--games` is for this time: what is written keeps the folder chosen in Settings.
    #[test]
    fn games_for_once_are_not_saved() {
        let c = Config { games: vec!["/g".into()], games_once: Some("/other".into()), ..Config::default() };
        assert_eq!(c.games_dirs(), [PathBuf::from("/other")]);
        assert!(c.text().contains("games = /g\n") && !c.text().contains("/other"));
    }

    #[test]
    fn saves_inside_the_games_folder() {
        let (g, s) = (Path::new("/no-such/games"), |p: &str| PathBuf::from(p));
        assert!(saves_in_games(&s("/no-such/games"), g) && saves_in_games(&s("/no-such/games/Saves"), g));
        assert!(!saves_in_games(&s("/no-such/games-saves"), g) && !saves_in_games(&s("/no-such"), g));
    }

    /// A saves folder not made yet, the games folder reached through a link.
    #[cfg(unix)]
    #[test]
    fn saves_not_made_yet_inside_a_linked_games_folder() {
        let d = std::env::temp_dir().join(format!("prism5-os-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("real/games")).unwrap();
        std::os::unix::fs::symlink(d.join("real"), d.join("link")).unwrap();
        let g = d.join("link/games");
        assert!(saves_in_games(&g.join("saves/Game"), &g) && saves_in_games(&d.join("real/games/saves"), &g));
        assert!(!saves_in_games(&d.join("link/saves"), &g));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn preparation_uses_the_selected_runtime_and_per_game_home() {
        let root = std::env::temp_dir().join("prism5-os-prep-config");
        let paths = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: root.join("bin"), user: root.join("user"), cache: root.join("cache"), root: None };
        let program = root.join("custom/prism5");
        let entry = root.join("games/Game.zar");
        let cfg = Config { program: Some(program.clone()), saves: Some(root.join("saves")), ..Config::default() };
        let game = dsconfig::game::Game { id: "TEST00001".into(), name: None, profile: None, modules: Vec::new(), app: entry.clone(), code: entry.clone(), source: dsconfig::zar::Source::Dir(entry.clone()), code_dir: String::new(), version: String::new() };
        let (game_paths, request) = cfg.preparation(&paths, &entry, &game, &setup_core::shaders::Options::default()).unwrap();
        let home = root.join("saves/Game");
        assert_eq!(request.program, program);
        assert_eq!(request.home.as_ref(), Some(&home));
        assert_eq!(request.readonly_roots, [entry.parent().unwrap()]);
        assert_eq!(game_paths.user, home);
        assert_eq!(game_paths.cache, home);
        let invalid = Config { saves: Some(root.join("games/saves")), ..cfg };
        assert!(invalid.preparation(&paths, &entry, &game, &setup_core::shaders::Options::default()).is_err());
    }

    /// A settings file from before the lists (one games line, no addons line) loads, and its
    /// add-ons are looked for beside its games.
    #[test]
    fn settings_from_before_the_lists() {
        let kv = vec![("games".to_string(), "/g".to_string()), ("saves".to_string(), String::new())];
        let c = Config::from_kv(&kv);
        assert_eq!(c.games, [PathBuf::from("/g")]);
        assert!(c.addons.is_empty());
        assert_eq!(c.addons_dirs(), [PathBuf::from("/g/Add-ons")]);
        assert_eq!(Config::from_kv(&[]).games, Vec::<PathBuf>::new());
    }

    /// Add-ons: an Add-ons folder in each games folder, else the chosen folders; the games folder
    /// itself may be chosen. Saves are refused inside any of them.
    #[test]
    fn addons_folders() {
        let c = Config { games: vec!["/a/games".into(), "/b/games".into()], ..Config::default() };
        assert_eq!(c.addons_dirs(), [PathBuf::from("/a/games/Add-ons"), PathBuf::from("/b/games/Add-ons")]);
        let chosen = Config { addons: vec!["/a/games".into()], ..c.clone() };
        assert_eq!(chosen.addons_dirs(), [PathBuf::from("/a/games")]);
        let root = std::env::temp_dir().join(format!("prism5-os-addons-{}", std::process::id()));
        let paths = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: root.clone(), user: root.clone(), cache: root.clone(), root: None };
        let entry = root.join("games/Game.zar");
        let inside = Config { games: vec![root.join("games")], addons: vec![root.join("dlc")], saves: Some(root.join("dlc/saves")), ..Config::default() };
        assert!(inside.validate_saves_location(&paths, &entry).unwrap_err().contains("add-ons folder"));
        let fine = Config { saves: Some(root.join("saves")), ..inside.clone() };
        assert!(fine.validate_saves_location(&paths, &entry).is_ok());
        assert_eq!(inside.readonly_holding(&root.join("games/Add-ons/x")), Some(root.join("games")));
    }

    #[test]
    fn played_moves_to_front() {
        let mut c = Config { recent: vec!["a".into(), "b".into()], ..Config::default() };
        c.played("b");
        assert_eq!(c.recent, ["b", "a"]);
    }
}
