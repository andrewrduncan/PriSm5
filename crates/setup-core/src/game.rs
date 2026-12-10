//! The game folder as the player chose it: `dsconfig::game::check` (the runtime's own check) and
//! the words the player is shown about it.

use dsconfig::game::{Game, Problem};
use std::path::{Path, PathBuf};

/// Shown while no game folder is chosen.
pub const PROMPT: &str = "Choose a PS5 game's folder or its .zar archive, with its executable and libraries decrypted.";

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

    /// What the game's start is given (`--app` on Linux and macOS, game.txt on Windows): the
    /// application folder or the archive.
    pub fn app(&self) -> Option<PathBuf> {
        self.game.as_ref().ok().map(|g| g.app.clone())
    }
}

/// Checks the folder or `.zar` archive `dir` (reads the executable: call it off the UI thread).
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
    let what = if g.source.is_archive() { "Found in the archive" } else { "Found in" };
    let name = g.profile.map(|p| p.name.to_string()).or_else(|| g.name.clone()).unwrap_or_else(|| g.id.clone());
    let mut t = format!("{name} {} is ready.\n{what} {}.", g.version, crate::short(&g.app, 90));
    let mut warning = false;
    let Some(p) = g.profile else {
        warning = true;
        t.push_str(&format!("\n{name} ({}) has not been tested with PriSm5 yet. It runs on the shared layer alone and may not work.", g.id));
        return (t, warning);
    };
    match p.releases.iter().find(|(r, _)| *r == g.id) {
        Some((_, region)) => t.push_str(&format!("\nThe release for {region} ({}).", g.id)),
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
}
