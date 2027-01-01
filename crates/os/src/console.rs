//! Console settings: what PriSm5 tells games about the console and the TV they run on. Each game
//! decides what to do with it; PriSm5 changes nothing in the picture for it. One set for every
//! game, kept in console.txt in the settings folder (`Paths::user`), handed to a game at its start
//! (`launch::start`) as environment variables the runtime reads.
//!
//! - TV resolution (`tv_lines`): 2160 (4K, the default) or 1080. Only a game whose
//!   `sce_sys/param.json` has bit 4 of `attribute3` set (`Entry::asks_tv_size`) is told
//!   (`DS_OUTPUT_LINES`, the runtime's `videoout::output_resolution`); any other always hears 4K.
//!   That the bit means "asks the TV's resolution" is likely, not proven on a real PS5. No 720p
//!   or 1440p: there are no confirmed values for them.
//! - Game preset (`preset`, not shown yet: `SHOW_PRESET`): Game default passes nothing,
//!   Performance and Resolution `DS_GAME_PRIORITY` (`performance`, `quality`).
//! - TV refresh rate (`tv_hz`, not shown yet: `SHOW_TV_HZ`): kept only. Games always hear 60 Hz
//!   today; 120 needs the runtime first.

use dsconfig::paths::Paths;
use std::path::PathBuf;

/// Whether the Game preset row is shown (not until Andrew says: the runtime's part is not in main).
pub const SHOW_PRESET: bool = false;
/// Whether the TV refresh rate row is shown (not until the runtime tells games 120 Hz).
pub const SHOW_TV_HZ: bool = false;

/// The TV resolutions offered (lines, label).
pub const TV_RESOLUTIONS: [(u32, &str); 2] = [(2160, "4K"), (1080, "1080p")];
/// The TV refresh rates (Hz, label).
pub const TV_RATES: [(u32, &str); 2] = [(60, "60 Hz"), (120, "120 Hz")];

/// The game preset: what some games use to choose their starting mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preset {
    #[default]
    GameDefault,
    Performance,
    Resolution,
}

impl Preset {
    pub const ALL: [Preset; 3] = [Preset::GameDefault, Preset::Performance, Preset::Resolution];

    pub fn label(self) -> &'static str {
        match self {
            Preset::GameDefault => "Game default",
            Preset::Performance => "Performance",
            Preset::Resolution => "Resolution",
        }
    }

    /// Its word in console.txt.
    fn key(self) -> &'static str {
        match self {
            Preset::GameDefault => "default",
            Preset::Performance => "performance",
            Preset::Resolution => "resolution",
        }
    }

    /// `DS_GAME_PRIORITY`'s value for it; None: the variable is not passed.
    fn priority(self) -> Option<&'static str> {
        match self {
            Preset::GameDefault => None,
            Preset::Performance => Some("performance"),
            Preset::Resolution => Some("quality"),
        }
    }
}

/// The console settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Console {
    /// The TV resolution games that ask are told, in lines: 2160 or 1080.
    pub tv_lines: u32,
    pub preset: Preset,
    /// The TV refresh rate, Hz: 60 or 120 (kept only, `SHOW_TV_HZ`).
    pub tv_hz: u32,
}

impl Default for Console {
    fn default() -> Self {
        Console { tv_lines: 2160, preset: Preset::GameDefault, tv_hz: 60 }
    }
}

/// console.txt in the settings folder.
pub fn file(paths: &Paths) -> PathBuf {
    paths.user.join("console.txt")
}

impl Console {
    /// Reads console.txt (missing, or a value this version has not: the default).
    pub fn load(paths: &Paths) -> Console {
        let mut c = Console::default();
        for (k, v) in dsconfig::paths::read_kv(&file(paths)) {
            match k.as_str() {
                "tv_resolution" => {
                    if let Some((lines, _)) = TV_RESOLUTIONS.iter().find(|(l, _)| v.parse() == Ok(*l)) {
                        c.tv_lines = *lines;
                    }
                }
                "game_preset" => {
                    if let Some(p) = Preset::ALL.iter().find(|p| p.key() == v) {
                        c.preset = *p;
                    }
                }
                "tv_refresh" => {
                    if let Some((hz, _)) = TV_RATES.iter().find(|(h, _)| v.parse() == Ok(*h)) {
                        c.tv_hz = *hz;
                    }
                }
                _ => {}
            }
        }
        c
    }

    pub fn save(&self, paths: &Paths) -> std::io::Result<()> {
        let f = file(paths);
        if let Some(d) = f.parent() {
            std::fs::create_dir_all(d)?;
        }
        let text = format!(
            "# PriSm5's console settings: what games are told about the console and TV; written by PriSm5 OS\n\
             # tv_resolution: 2160 (4K) or 1080, told only to games that ask\n\
             # game_preset: default, performance or resolution\n\
             # tv_refresh: 60 or 120 (games hear 60 for now)\n\
             tv_resolution = {}\ngame_preset = {}\ntv_refresh = {}\n",
            self.tv_lines,
            self.preset.key(),
            self.tv_hz
        );
        std::fs::write(f, text)
    }

    /// The environment a game's start gets: `asks_tv_size`, its `attribute3` bit 4
    /// (`Entry::asks_tv_size`).
    pub fn env(&self, asks_tv_size: bool) -> Vec<(&'static str, String)> {
        let mut env = Vec::new();
        if asks_tv_size {
            env.push(("DS_OUTPUT_LINES", self.tv_lines.to_string()));
        }
        if let Some(p) = self.preset.priority() {
            env.push(("DS_GAME_PRIORITY", p.to_string()));
        }
        env
    }
}

/// Whether a game's `sce_sys/param.json` (`v`) has bit 4 of `attribute3`: it asks for the TV's
/// resolution (likely, not proven on a real PS5). Missing: 0.
pub fn asks_tv_size(v: &serde_json::Value) -> bool {
    v.get("attribute3").and_then(serde_json::Value::as_u64).unwrap_or(0) & 4 != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_games_that_ask_are_told_the_tv_resolution() {
        let four_k = Console::default();
        let hd = Console { tv_lines: 1080, ..Console::default() };
        assert_eq!(four_k.env(true), [("DS_OUTPUT_LINES", "2160".to_string())]);
        assert_eq!(hd.env(true), [("DS_OUTPUT_LINES", "1080".to_string())]);
        assert!(hd.env(false).is_empty() && four_k.env(false).is_empty());
        let j = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
        assert!(asks_tv_size(&j(r#"{"attribute3": 4}"#)));
        assert!(asks_tv_size(&j(r#"{"attribute3": 1092}"#)));
        assert!(!asks_tv_size(&j(r#"{"attribute3": 3}"#)));
        assert!(!asks_tv_size(&j(r#"{"titleId": "PPSA00000"}"#)));
    }

    #[test]
    fn the_preset_is_passed_only_when_chosen() {
        let c = |preset| Console { preset, ..Console::default() };
        assert!(c(Preset::GameDefault).env(false).is_empty());
        assert_eq!(c(Preset::Performance).env(false), [("DS_GAME_PRIORITY", "performance".to_string())]);
        assert_eq!(c(Preset::Resolution).env(false), [("DS_GAME_PRIORITY", "quality".to_string())]);
    }

    #[test]
    fn round_trip_and_unknown_values() {
        let tmp = std::env::temp_dir().join(format!("prism5-os-console-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let paths = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: tmp.clone(), user: tmp.clone(), cache: tmp.clone(), root: None };
        assert_eq!(Console::load(&paths), Console::default());
        let c = Console { tv_lines: 1080, preset: Preset::Resolution, tv_hz: 120 };
        c.save(&paths).unwrap();
        assert_eq!(Console::load(&paths), c);
        std::fs::write(file(&paths), "tv_resolution = 720\ngame_preset = fast\n").unwrap();
        assert_eq!(Console::load(&paths), Console::default());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
