//! What a player says they own, game by game: the game itself, and its add-on content, which a
//! dump does not tell. Kept in `owned.txt` in the settings folder, one line a game:
//! `PPSA01234 = game`, with `, all` for all its add-on content or the add-ons' entitlement
//! labels: `PPSA01234 = game, GAMEADDON0000001`. The setup app writes it and neither plays nor
//! installs a game without `game`; the runtime reads the add-ons when a game asks about one.
//! Nothing is owned unless it is listed.

use crate::paths::{read_kv, Paths};

const FILE: &str = "owned.txt";
const HEADER: &str = "# What you own, by game: <title id> = game, then all (its add-on content) or add-on labels.";

/// What a player owns of one game.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Owned {
    /// The game itself.
    pub game: bool,
    /// All its add-on content.
    pub all_addons: bool,
    /// The add-ons named one by one.
    pub addons: Vec<String>,
}

impl Owned {
    /// `game`, `all` and add-on labels, separated by commas.
    pub fn parse(v: &str) -> Owned {
        let mut o = Owned::default();
        for word in v.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match word.to_ascii_lowercase().as_str() {
                "game" => o.game = true,
                "all" => o.all_addons = true,
                _ => o.addons.push(word.to_string()),
            }
        }
        o
    }

    fn line(&self) -> String {
        let words = [(self.game, "game"), (self.all_addons, "all")];
        let words = words.iter().filter(|(on, _)| *on).map(|(_, w)| *w);
        words.chain(self.addons.iter().map(String::as_str)).collect::<Vec<_>>().join(", ")
    }

    pub fn has_addon(&self, label: &str) -> bool {
        self.all_addons || self.addons.iter().any(|x| x == label)
    }

    /// What the player says they own of the game `title_id`.
    pub fn load(paths: &Paths, title_id: &str) -> Owned {
        let lines = read_kv(&paths.user.join(FILE));
        lines.iter().find(|(k, _)| k == title_id).map(|(_, v)| Owned::parse(v)).unwrap_or_default()
    }

    /// Keeps this as what is owned of the game `title_id`; the other games' lines stay.
    pub fn save(&self, paths: &Paths, title_id: &str) -> std::io::Result<()> {
        let path = paths.user.join(FILE);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|_| format!("{HEADER}\n"));
        let of_game = |l: &str| l.split_once('=').is_some_and(|(k, _)| k.trim() == title_id);
        let mut lines: Vec<String> = text.lines().filter(|l| !of_game(l)).map(String::from).collect();
        if *self != Owned::default() {
            lines.push(format!("{title_id} = {}", self.line()));
        }
        std::fs::create_dir_all(&paths.user)?;
        std::fs::write(path, lines.join("\n") + "\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::Layout;

    #[test]
    fn nothing_is_owned_unless_listed() {
        assert_eq!(Owned::parse(""), Owned::default());
        let some = Owned::parse("game, GAMEADDON0000001");
        assert!(some.game && some.has_addon("GAMEADDON0000001") && !some.has_addon("GAMEADDON0000002"));
        assert!(Owned::parse("Game, All").has_addon("GAMEADDON0000002"));
        assert!(!Owned::parse("game").has_addon("GAMEADDON0000001"));
    }

    #[test]
    fn each_game_has_its_own_line() {
        let dir = std::env::temp_dir().join(format!("prism5-owned-{}", std::process::id()));
        let paths = Paths { layout: Layout::Portable, exe_dir: dir.clone(), user: dir.clone(), cache: dir.clone(), root: None };
        let (game, both) = (Owned::parse("game"), Owned::parse("game, all, GAMEADDON0000001"));
        assert_eq!(Owned::load(&paths, "PPSA00001"), Owned::default());
        both.save(&paths, "PPSA00001").unwrap();
        both.save(&paths, "PPSA00002").unwrap();
        game.save(&paths, "PPSA00001").unwrap();
        assert_eq!(Owned::load(&paths, "PPSA00001"), game);
        assert_eq!(Owned::load(&paths, "PPSA00002"), both);
        Owned::default().save(&paths, "PPSA00002").unwrap();
        assert_eq!(Owned::load(&paths, "PPSA00002"), Owned::default());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
