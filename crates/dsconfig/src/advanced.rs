//! The advanced settings: one catalogue ([`CATALOGUE`]) that the runtime reads its values from and
//! PriSm5 OS lists, so a new setting is an entry here and a reader in the runtime, and needs no
//! work in the app.
//!
//! Each setting is automatic until the player chooses a value. Only choices are kept, in
//! advanced.txt (`Paths::advanced_file`, `<id> = <key>` lines); the automatic value is asked for at
//! every start, never kept, so another card, driver or memory size needs no re-check, and nothing
//! automatic ever overwrites a choice.
//!
//! The runtime reads a value once, when the game starts, and keeps it: a change made in the app
//! takes effect at the next start ([`TAKES_EFFECT`]). Nothing asks here per draw or per frame.
//! (The HDR values, `crate::hdr`, are also read again when the game's panel opens, and the panel
//! writes them here: they have no other store.)

use crate::paths::{read_kv, Paths};
use std::path::Path;

/// Said with the settings in the app: true of every one.
pub const TAKES_EFFECT: &str = "Changes take effect the next time a game starts.";

/// A value a setting can have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    /// As kept in the file.
    pub key: &'static str,
    /// As the player reads it.
    pub label: &'static str,
}

/// A setting of the catalogue.
#[derive(Debug)]
pub struct Setting {
    /// Its name in the file.
    pub id: &'static str,
    /// Its row in the app.
    pub name: &'static str,
    /// One plain sentence for the player: what it is for, or when to change it.
    pub about: &'static str,
    pub choices: &'static [Choice],
    /// The key used while the player has chosen none: one of `choices`, or [`AT_START`] where the
    /// runtime works the value out at each start.
    pub automatic: &'static str,
    /// The systems whose runtime reads it (`std::env::consts::OS`); none: no runtime reads it yet,
    /// and the app doesn't list it.
    pub systems: &'static [&'static str],
}

/// `Setting::automatic` of a setting whose automatic value only the running game knows.
pub const AT_START: &str = "at_start";

/// How large a range of addresses the graphics card is asked for (`address_range`).
pub static ADDRESS_RANGE: Setting = Setting {
    id: "address_range",
    name: "Graphics address range",
    about: "Only change this if games crash while starting.",
    choices: &[Choice { key: "84", label: "84 GB" }, Choice { key: "42", label: "42 GB" }, Choice { key: "off", label: "Off (slower)" }],
    automatic: "84",
    systems: &["windows", "linux"],
};

/// The most video memory a game may use, in GB (`video_memory_limit`). The automatic limit follows
/// the card and what the driver grants, so it is worked out at each start.
pub static VIDEO_MEMORY_LIMIT: Setting = Setting {
    id: "video_memory_limit",
    name: "Video memory limit",
    about: "Choose a lower limit to leave more of the graphics card's memory to other programs.",
    choices: &[
        Choice { key: "6", label: "6 GB" },
        Choice { key: "8", label: "8 GB" },
        Choice { key: "10", label: "10 GB" },
        Choice { key: "12", label: "12 GB" },
        Choice { key: "16", label: "16 GB" },
        Choice { key: "20", label: "20 GB" },
        Choice { key: "24", label: "24 GB" },
    ],
    automatic: AT_START,
    systems: &["windows", "linux"],
};

/// What a draw does whose shaders are not compiled yet (the runtime's switch `async_gfx`, which
/// reads the choice by this id): wait for them (whole pictures, a stall the first time a scene is
/// seen), or be left out until they are (#42: a player's jersey and shoes missing for two frames
/// at a camera cut).
pub static ASYNC_GFX: Setting = Setting {
    id: "async_gfx",
    name: "Shaders still compiling",
    about: "Skipping what is not compiled yet stalls less, but parts of people or scenes can be missing for a moment.",
    choices: &[Choice { key: "0", label: "Wait (whole picture)" }, Choice { key: "1", label: "Skip (fewer stalls)" }],
    automatic: "0",
    systems: &["windows", "linux"],
};

/// The shader progress (the runtime's `shaderprog`, which reads the choice by this id): a small
/// box in the picture's corner while a game's shaders are being built (and, if chosen, while
/// finished ones load), how far along and about how long is left, so stutters and missing graphics
/// then have a reason.
pub static SHADER_PROGRESS: Setting = Setting {
    id: "shader_progress",
    name: "Shader progress",
    about: "Shows a small box in the corner while a game's shaders are being built: why it stutters or misses graphics for now, and about how long until it smooths out. It can also show while shaders built before are only being loaded.",
    choices: &[Choice { key: "auto", label: "Building only" }, Choice { key: "all", label: "Loading and building" }, Choice { key: "off", label: "Off" }],
    automatic: "auto",
    systems: &["windows", "linux", "macos"],
};

/// Build the handed-over shader programs before the title's time goes on.
pub static BUILD_SHADERS_FIRST: Setting = Setting {
    id: "build_shaders_first",
    name: "Build shaders before playing",
    about: "On: The game waits at the start until its shaders are built. The first start takes some minutes longer and then stutters less. This also applies when a level brings new shaders. Off: The game starts at once and builds shaders as they are needed.",
    choices: &[Choice { key: "on", label: "On" }, Choice { key: "off", label: "Off" }],
    automatic: "on",
    systems: &["windows", "linux", "macos"],
};

/// Whether the game is paused while PriSm5's own panel is open (the runtime's `userpause`, which
/// reads the choice by this id).
pub static PAUSE_PANEL: Setting = Setting {
    id: "pause_panel",
    name: "Pause while this panel is open",
    about: "Stops the game and its sound while PriSm5's settings are open over it. Turn it off for online play, where a paused game can be disconnected.",
    choices: &[Choice { key: "on", label: "On" }, Choice { key: "off", label: "Off" }],
    automatic: "on",
    systems: &["windows", "linux", "macos"],
};

/// Whether the game is paused while another app's window is in front (the runtime's `userpause`).
pub static PAUSE_FOCUS: Setting = Setting {
    id: "pause_focus",
    name: "Pause when another app is in front",
    about: "Stops the game and its sound while its window is not the one in use. Leave it off to keep a game running on a second screen or while playing online.",
    choices: &[Choice { key: "on", label: "On" }, Choice { key: "off", label: "Off" }],
    automatic: "off",
    systems: &["windows", "linux", "macos"],
};

/// The touch pad played with the sticks (the runtime's `touchsticks`, which reads the choice by
/// this id): holding View / Create opens touch mode, where the sticks move two fingers on the
/// touch pad, for controllers that have none (Automatic) or for any (On).
pub static TOUCHPAD_STICKS: Setting = Setting {
    id: "touchpad_sticks",
    name: "Touch pad with sticks",
    about: "Hold View (Create on a PlayStation controller) to use the sticks as the touch pad: they move two fingers, L2 and R2 touch with them. Automatic turns it on only for a controller without a touch pad.",
    choices: &[Choice { key: "auto", label: "Automatic" }, Choice { key: "on", label: "On" }, Choice { key: "off", label: "Off" }],
    automatic: "auto",
    systems: &["windows", "linux", "macos"],
};

/// Touch mode's fingers touch by themselves while their stick is pushed (the runtime's
/// `touchsticks`), instead of only while L2 or R2 is held.
pub static TOUCHPAD_AUTO: Setting = Setting {
    id: "touchpad_auto",
    name: "Auto touch",
    about: "In touch mode, pushing a stick puts its finger on the touch pad and letting go lifts it, without L2 or R2. Turn it off to place a finger first and touch with L2 or R2.",
    choices: &[Choice { key: "on", label: "On" }, Choice { key: "off", label: "Off" }],
    automatic: "on",
    systems: &["windows", "linux", "macos"],
};

/// Every advanced setting, in the app's order.
pub static CATALOGUE: &[&Setting] = &[&ADDRESS_RANGE, &VIDEO_MEMORY_LIMIT, &ASYNC_GFX, &SHADER_PROGRESS, &BUILD_SHADERS_FIRST, &PAUSE_PANEL, &PAUSE_FOCUS, &TOUCHPAD_STICKS, &TOUCHPAD_AUTO, &crate::hdr::HDR, &crate::hdr::RANGE, &crate::hdr::PEAK, &crate::hdr::FULL_SCREEN, &crate::hdr::BLACK];

/// The settings this system's runtime reads: the app's list.
pub fn here() -> impl Iterator<Item = &'static Setting> {
    CATALOGUE.iter().copied().filter(|s| s.systems.contains(&std::env::consts::OS))
}

impl Setting {
    fn choice(&self, key: &str) -> Option<&'static Choice> {
        self.choices.iter().find(|c| c.key == key)
    }

    /// The player's choice; None: automatic (nothing kept, or a value this version has not).
    pub fn chosen(&self, paths: &Paths) -> Option<&'static str> {
        self.chosen_in(&paths.advanced_file())
    }

    /// The player's choice in the advanced settings file `file` (`chosen`; the runtime, which
    /// knows the file and not the app's `Paths`).
    pub fn chosen_in(&self, file: &Path) -> Option<&'static str> {
        read_kv(file).iter().rev().find(|(k, _)| k == self.id).and_then(|(_, v)| self.choice(v)).map(|c| c.key)
    }

    /// The value in force: the player's, else the automatic one ([`AT_START`]: the runtime's own).
    pub fn value(&self, paths: &Paths) -> &'static str {
        self.chosen(paths).unwrap_or(self.automatic)
    }

    /// The app's choices for this setting: automatic first (None, its value named if known), then each
    /// value. The first of each pair is what [`Setting::choose`] takes. A choice labelled
    /// Automatic is that first entry itself, not listed twice.
    pub fn options(&self) -> Vec<(Option<&'static str>, String)> {
        let named = self.choice(self.automatic).filter(|c| c.label != "Automatic");
        let auto = named.map_or("Automatic".into(), |c| format!("Automatic ({})", c.label));
        let own = |c: &&Choice| c.key != self.automatic || named.is_some();
        std::iter::once((None, auto)).chain(self.choices.iter().filter(own).map(|c| (Some(c.key), c.label.to_string()))).collect()
    }

    /// Keeps the player's choice, or None: automatic again. The file's other lines stay, those of
    /// settings this version doesn't know too.
    pub fn choose(&self, paths: &Paths, key: Option<&str>) -> std::io::Result<()> {
        self.choose_in(&paths.advanced_file(), key)
    }

    /// `choose` in the advanced settings file `file` (its folder made if need be). Only this
    /// setting's line changes: the app and a running game's panel may both write the file.
    pub fn choose_in(&self, file: &Path, key: Option<&str>) -> std::io::Result<()> {
        if key.is_some_and(|k| self.choice(k).is_none()) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: no such value: {}", self.id, key.unwrap_or_default())));
        }
        let text = match std::fs::read_to_string(file) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => "# Advanced settings chosen in PriSm5 OS; one without a line here is automatic\n".into(),
            Err(e) => return Err(e),
        };
        let mine = |l: &str| l.split_once('=').is_some_and(|(k, _)| k.trim() == self.id);
        let mut lines: Vec<String> = text.lines().filter(|l| !mine(l)).map(String::from).collect();
        lines.extend(key.map(|k| format!("{} = {k}", self.id)));
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(file, lines.join("\n") + "\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::Layout;

    fn folders(name: &str) -> (Paths, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("prism5-advanced-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        (Paths { layout: Layout::Portable, exe_dir: dir.clone(), user: dir.join("user"), cache: dir.join("cache"), root: None }, dir)
    }

    /// Ids and keys are unique and can be kept in the file, the automatic value is one of the
    /// choices, and the player finds words and a system for each.
    #[test]
    fn the_catalogue_is_whole() {
        let plain = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        // (A key may hold a decimal point: the HDR black level's nits.)
        let key = |s: &str| plain(&s.replace('.', "_"));
        for (i, s) in CATALOGUE.iter().enumerate() {
            assert!(plain(s.id) && CATALOGUE[..i].iter().all(|o| o.id != s.id), "{}", s.id);
            assert!(!s.name.is_empty() && s.about.ends_with('.'), "{}", s.id);
            assert!(s.choice(s.automatic).is_some() != (s.automatic == AT_START), "{}: automatic", s.id);
            for (j, c) in s.choices.iter().enumerate() {
                assert!(key(c.key) && !c.label.is_empty() && s.choices[..j].iter().all(|o| o.key != c.key), "{}: {}", s.id, c.key);
            }
        }
    }

    /// A setting no runtime reads yet is in the catalogue and not in the app's list; one worked out
    /// at the start is called Automatic, without a value.
    #[test]
    fn a_setting_without_a_reader_is_not_listed() {
        for s in CATALOGUE.iter().filter(|s| s.systems.is_empty()) {
            assert!(here().all(|h| h.id != s.id), "{}", s.id);
        }
        assert_eq!(VIDEO_MEMORY_LIMIT.options()[0], (None, "Automatic".to_string()));
        assert_eq!(ADDRESS_RANGE.options()[0], (None, "Automatic (84 GB)".to_string()));
        // (A choice called Automatic is the automatic entry, once.)
        assert_eq!(TOUCHPAD_STICKS.options(), [(None, "Automatic".to_string()), (Some("on"), "On".to_string()), (Some("off"), "Off".to_string())]);
    }

    #[test]
    fn a_choice_is_kept_until_automatic_is_asked_for() {
        let (p, dir) = folders("kept");
        for s in CATALOGUE {
            assert_eq!((s.chosen(&p), s.value(&p)), (None, s.automatic));
            for (key, _) in s.options() {
                s.choose(&p, key).unwrap();
                assert_eq!((s.chosen(&p), s.value(&p)), (key, key.unwrap_or(s.automatic)));
            }
            s.choose(&p, None).unwrap();
            assert_eq!(s.chosen(&p), None);
        }
        assert_eq!(ADDRESS_RANGE.options()[0], (None, "Automatic (84 GB)".to_string()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn build_first_is_on_for_new_and_old_settings_and_keeps_an_explicit_off() {
        let (p, dir) = folders("build-first");
        assert_eq!(BUILD_SHADERS_FIRST.value(&p), "on", "no settings file");
        std::fs::create_dir_all(&p.user).unwrap();
        std::fs::write(p.advanced_file(), "shader_progress = all\npause_focus = off\n").unwrap();
        assert_eq!(BUILD_SHADERS_FIRST.value(&p), "on", "old settings file");
        BUILD_SHADERS_FIRST.choose(&p, Some("off")).unwrap();
        assert_eq!(BUILD_SHADERS_FIRST.value(&p), "off");
        assert_eq!(SHADER_PROGRESS.value(&p), "all");
        BUILD_SHADERS_FIRST.choose(&p, None).unwrap();
        assert_eq!(BUILD_SHADERS_FIRST.value(&p), "on");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A value this version hasn't is automatic; one it can't keep is refused; other lines stay.
    #[test]
    fn unknown_values_and_lines_do_no_harm() {
        let (p, dir) = folders("unknown");
        std::fs::create_dir_all(&p.user).unwrap();
        std::fs::write(p.advanced_file(), "# mine\naddress_range = 63\nfrom_a_newer_version = 7\n").unwrap();
        assert_eq!(ADDRESS_RANGE.chosen(&p), None);
        assert!(ADDRESS_RANGE.choose(&p, Some("63")).is_err());
        ADDRESS_RANGE.choose(&p, Some("42")).unwrap();
        assert_eq!(std::fs::read_to_string(p.advanced_file()).unwrap(), "# mine\nfrom_a_newer_version = 7\naddress_range = 42\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
