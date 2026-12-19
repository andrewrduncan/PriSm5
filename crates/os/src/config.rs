//! PriSm5 OS's own settings, `os.txt` in PriSm5's user folder (`key = value` lines, as the
//! launcher's): where the games are, where each game keeps its saves, which PriSm5 starts them,
//! and the order they were last played in.

use dsconfig::paths::{read_kv, Paths};
use std::path::{Path, PathBuf};

pub const FILE: &str = "os.txt";

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The folder with the games: `.zar` archives, `.pkg` packages and game folders, one level
    /// down.
    pub games: Option<PathBuf>,
    /// `--games`: the folder looked in this time, instead of `games`; never written to the file.
    pub games_once: Option<PathBuf>,
    /// A folder for each game's saves and settings (`<saves>/<game>`, PriSm5's portable layout);
    /// None: PriSm5's own folder, shared by every game (what the setup app and launcher use).
    pub saves: Option<PathBuf>,
    /// The per-game folders' place after "Stop using per-game folders" (Settings turns them on
    /// again from it).
    pub saves_before: Option<PathBuf>,
    /// The PriSm5 program; None: the one beside this app.
    pub program: Option<PathBuf>,
    /// Games start fullscreen.
    pub fullscreen: bool,
    /// The games last played, most recent first (their file names in the games folder).
    pub recent: Vec<String>,
}

impl Default for Config {
    fn default() -> Config {
        Config { games: None, games_once: None, saves: None, saves_before: None, program: None, fullscreen: true, recent: Vec::new() }
    }
}

impl Config {
    pub fn path(paths: &Paths) -> PathBuf {
        paths.user.join(FILE)
    }

    pub fn load(paths: &Paths) -> Config {
        Config::from_kv(&read_kv(&Config::path(paths)))
    }

    fn from_kv(kv: &[(String, String)]) -> Config {
        let get = |k: &str| kv.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str()).filter(|v| !v.is_empty());
        let dir = |k: &str| get(k).map(expand);
        Config {
            games: dir("games"),
            games_once: None,
            saves: dir("saves"),
            saves_before: dir("saves_before"),
            program: dir("program"),
            fullscreen: get("fullscreen") != Some("0"),
            recent: get("recent").map(|v| v.split('|').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()).unwrap_or_default(),
        }
    }

    pub fn save(&self, paths: &Paths) -> std::io::Result<()> {
        std::fs::create_dir_all(&paths.user)?;
        std::fs::write(Config::path(paths), self.text())
    }

    fn text(&self) -> String {
        let p = |d: &Option<PathBuf>| d.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
        format!(
            "# The PriSm5 app's settings; written by the app (Settings)\n\
             # games: the folder with the games (.zar archives, .pkg packages or game folders)\n\
             # saves: a folder for each game's saves and settings; empty: PriSm5's own folder\n\
             # saves_before: that folder after \"Stop using per-game folders\"\n\
             # program: the PriSm5 program; empty: the one beside the app\n\
             games = {}\nsaves = {}\nsaves_before = {}\nprogram = {}\nfullscreen = {}\nrecent = {}\n",
            p(&self.games),
            p(&self.saves),
            p(&self.saves_before),
            p(&self.program),
            self.fullscreen as u8,
            self.recent.join(" | ")
        )
    }

    /// The folder to look for games in.
    pub fn games_dir(&self) -> Option<&PathBuf> {
        self.games_once.as_ref().or(self.games.as_ref())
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
        self.program.clone().unwrap_or_else(|| setup_core::launch::game_program(paths))
    }

    /// Where the game `stem` keeps its saves and settings, when each game has its own folder.
    pub fn saves_for(&self, stem: &str) -> Option<PathBuf> {
        self.saves.as_ref().map(|s| s.join(stem))
    }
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

    #[test]
    fn round_trip() {
        let c = Config { games: Some("/g".into()), games_once: None, saves: None, saves_before: Some("/s".into()), program: Some("/p/prism5".into()), fullscreen: false, recent: vec!["A.zar".into(), "B".into()] };
        let kv: Vec<(String, String)> = c.text().lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim().into(), v.trim().into())).collect();
        assert_eq!(Config::from_kv(&kv), c);
    }

    /// `--games` is for this time: what is written keeps the folder chosen in Settings.
    #[test]
    fn games_for_once_are_not_saved() {
        let c = Config { games: Some("/g".into()), games_once: Some("/other".into()), ..Config::default() };
        assert_eq!(c.games_dir(), Some(&PathBuf::from("/other")));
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
    fn played_moves_to_front() {
        let mut c = Config { recent: vec!["a".into(), "b".into()], ..Config::default() };
        c.played("b");
        assert_eq!(c.recent, ["b", "a"]);
    }
}
