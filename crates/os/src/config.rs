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
    /// A folder for each game's saves and settings (`<saves>/<game>`, PriSm5's portable layout);
    /// None: PriSm5's own folder, shared by every game (what the setup app and launcher use).
    pub saves: Option<PathBuf>,
    /// The PriSm5 program; None: the one beside this app.
    pub program: Option<PathBuf>,
    /// Games start fullscreen.
    pub fullscreen: bool,
    /// The games last played, most recent first (their file names in the games folder).
    pub recent: Vec<String>,
}

impl Default for Config {
    fn default() -> Config {
        Config { games: None, saves: None, program: None, fullscreen: true, recent: Vec::new() }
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
            saves: dir("saves"),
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
             # program: the PriSm5 program; empty: the one beside the app\n\
             games = {}\nsaves = {}\nprogram = {}\nfullscreen = {}\nrecent = {}\n",
            p(&self.games),
            p(&self.saves),
            p(&self.program),
            self.fullscreen as u8,
            self.recent.join(" | ")
        )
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
        let c = Config { games: Some("/g".into()), saves: None, program: Some("/p/prism5".into()), fullscreen: false, recent: vec!["A.zar".into(), "B".into()] };
        let kv: Vec<(String, String)> = c.text().lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim().into(), v.trim().into())).collect();
        assert_eq!(Config::from_kv(&kv), c);
    }

    #[test]
    fn played_moves_to_front() {
        let mut c = Config { recent: vec!["a".into(), "b".into()], ..Config::default() };
        c.played("b");
        assert_eq!(c.recent, ["b", "a"]);
    }
}
