//! The game folder as the player chose it: `dsconfig::game::check` (the runtime's own check) and
//! the words the player is shown about it.

use dsconfig::game::{Game, Problem};
use std::path::{Path, PathBuf};

/// Shown while no game folder is chosen.
pub const PROMPT: &str = "Choose a PS5 game's folder, its .zar archive or a debug (fake) .pkg package, with its executable and libraries decrypted.";

/// A game folder or archive, checked.
#[derive(Clone, Debug)]
pub struct Checked {
    /// The game when it passed (`dsconfig::game::check`).
    pub game: Result<Game, Problem>,
    /// What the player is told: that it is ready, with its release, or what is wrong.
    pub text: String,
    /// The executable differs from the tested one, or could not be read (shown, not a failure).
    pub warning: bool,
}

impl Checked {
    pub fn ok(&self) -> bool {
        self.game.is_ok()
    }

    /// The checked game's title id (its saves' folder).
    pub fn id(&self) -> Option<&str> {
        self.game.as_ref().ok().map(|g| g.id.as_str())
    }

    /// The application folder when the game is a folder (what can be compressed into a `.zar`).
    pub fn folder(&self) -> Option<&Path> {
        self.game.as_ref().ok().filter(|g| !g.source.is_archive()).map(|g| g.app.as_path())
    }

    /// The game's files when they can be converted into a `.zar` (a folder or a `.pkg` package:
    /// `dsconfig::convert`), else None (a `.zar` already, or a game that did not pass).
    pub fn convertible(&self) -> Option<&dsconfig::zar::Source> {
        self.game.as_ref().ok().map(|g| &g.source).filter(|s| dsconfig::convert::convertible(s))
    }

    /// What the game's start is given (`--app` on Linux and macOS, game.txt on Windows): the
    /// application folder or the archive.
    pub fn app(&self) -> Option<PathBuf> {
        self.game.as_ref().ok().map(|g| g.app.clone())
    }
}

/// Checks the folder, `.zar` archive or `.pkg` package `dir` (reads the executable: call it off
/// the UI thread).
pub fn check(dir: &Path) -> Checked {
    match dsconfig::game::check(dir) {
        Ok(g) => {
            let (text, warning) = describe(&g);
            Checked { game: Ok(g), text, warning }
        }
        Err(e) => Checked { text: e.to_string(), game: Err(e), warning: false },
    }
}

/// What the player is told about a game that passed the check, and whether part of it is a
/// warning (another release, an executable that differs from the tested one).
pub fn describe(g: &Game) -> (String, bool) {
    let what = if g.source.is_pkg() {
        "Found in the package"
    } else if g.source.is_archive() {
        "Found in the archive"
    } else {
        "Found in"
    };
    let name = g.profile.map(|p| p.name.to_string()).or_else(|| g.name.clone()).unwrap_or_else(|| g.id.clone());
    let Some(p) = g.profile else {
        // (A game without a profile: PriSm5's general support only, nothing made for it.)
        let t = format!(
            "{name} {} can be started.\n{what} {}.\nPriSm5 has not been tested with {name} ({}). It starts with PriSm5's general support only, without fixes made for this game, and may not run.",
            g.version,
            crate::short(&g.app, 90),
            g.id
        );
        return (t, true);
    };
    let mut t = format!("{name} {} is ready.\n{what} {}.", g.version, crate::short(&g.app, 90));
    let mut warning = false;
    match p.releases.iter().find(|(r, _)| *r == g.id) {
        Some((_, region)) => t.push_str(&format!("\nThe release for {region} ({}). PriSm5 has fixes made for this game.", g.id)),
        None => {
            warning = true;
            let known: Vec<&str> = p.releases.iter().map(|(r, _)| *r).collect();
            t.push_str(&format!("\nThis is the {} release. PriSm5 was tested with {}.", g.id, known.join(" and ")))
        }
    }
    match dsconfig::game::tested_executable(g) {
        Ok(true) => {}
        Ok(false) => {
            warning = true;
            t.push_str("\nIts executable differs from the one PriSm5 was tested with. It may not work.")
        }
        Err(e) => {
            warning = true;
            t.push_str(&format!("\nIts executable could not be read ({e})."))
        }
    }
    (t, warning)
}

#[cfg(test)]
mod tests {
    #[test]
    fn missing_folder_says_so() {
        let c = super::check(std::path::Path::new("/nonexistent/prism5-test"));
        assert!(!c.ok());
        assert!(c.text.contains("No PS5 game files"), "{}", c.text);
    }

    fn game(id: &str, profile: Option<&'static dsconfig::game::Profile>) -> dsconfig::game::Game {
        let app = std::path::PathBuf::from("/games/x-app0");
        dsconfig::game::Game {
            id: id.into(),
            name: Some("Some Game".into()),
            profile,
            modules: Vec::new(),
            code: app.clone(),
            source: dsconfig::zar::Source::Dir(app.clone()),
            app,
            code_dir: String::new(),
            version: "01.000.000".into(),
        }
    }

    #[test]
    fn profiled_and_unprofiled_games_are_told_apart() {
        let (t, warning) = super::describe(&game("PPSA99999", None));
        assert!(warning && t.starts_with("Some Game 01.000.000 can be started.") && t.contains("has not been tested with Some Game (PPSA99999)"), "{t}");
        // (A profiled game's release; its executable is not there to read: a warning, but it says
        // the game has fixes.)
        let (t, _) = super::describe(&game("PPSA01342", Some(&dsconfig::game::DEMONS_SOULS)));
        assert!(t.starts_with("Demon's Souls 01.000.000 is ready.") && t.contains("PriSm5 has fixes made for this game"), "{t}");
    }
}
