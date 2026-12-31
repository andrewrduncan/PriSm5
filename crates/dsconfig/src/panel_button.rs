//! Which controller buttons open the game's Advanced Settings panel: PriSm5 OS's Settings choice
//! (`os.txt`'s `panel_button`), handed to the game it starts as `PRISM5_PANEL_BUTTON` (`ENV`).
//!
//! The PS / Guide button is also the system's on some machines (Steam's overlay in SteamOS's
//! Gaming Mode, Big Picture and games started from Steam, Xbox Game Bar on Windows, macOS's Game
//! Controllers setting): there one press would open both. `Auto`, the default, keeps the panel
//! off it under Steam (`under_steam`); the button combo (`combo::Role::Menu`: View + Menu, Create
//! and Options on a PlayStation pad, unless the player recorded another) always works there.

/// The variable PriSm5 OS sets for the game (`PanelButton::key`); unset: `PanelButton::Auto`.
pub const ENV: &str = "PRISM5_PANEL_BUTTON";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PanelButton {
    /// `Combo` under Steam, whose overlay takes the PS / Guide button too; else `Either`.
    #[default]
    Auto,
    /// A tap of the PS / Guide button, or the button combo held (`combo::Role::Menu`).
    Either,
    /// A tap of the PS / Guide button only.
    Guide,
    /// The button combo held only.
    Combo,
}

impl PanelButton {
    pub const ALL: [PanelButton; 4] = [PanelButton::Auto, PanelButton::Either, PanelButton::Guide, PanelButton::Combo];

    pub fn key(self) -> &'static str {
        match self {
            PanelButton::Auto => "auto",
            PanelButton::Either => "either",
            PanelButton::Guide => "guide",
            PanelButton::Combo => "combo",
        }
    }

    pub fn from_key(k: &str) -> Option<PanelButton> {
        PanelButton::ALL.into_iter().find(|b| b.key() == k.trim())
    }

    /// The Settings choice's label.
    pub fn label(self) -> &'static str {
        match self {
            PanelButton::Auto => "Automatic",
            PanelButton::Either => "PS / Guide or the button combo",
            PanelButton::Guide => "PS / Guide button only",
            PanelButton::Combo => "The button combo only",
        }
    }

    /// `Auto` made `Combo` or `Either` (`steam`: running under Steam, `under_steam`); the
    /// others as they are.
    pub fn resolve(self, steam: bool) -> PanelButton {
        match self {
            PanelButton::Auto if steam => PanelButton::Combo,
            PanelButton::Auto => PanelButton::Either,
            b => b,
        }
    }

    /// The PS / Guide button's tap opens the panel (after `resolve`).
    pub fn guide(self) -> bool {
        matches!(self, PanelButton::Either | PanelButton::Guide)
    }

    /// The button combo held opens the panel (after `resolve`).
    pub fn combo(self) -> bool {
        matches!(self, PanelButton::Auto | PanelButton::Either | PanelButton::Combo)
    }

    /// This process's choice (`ENV`; unset or unknown: `Auto`), resolved for this process's
    /// environment.
    pub fn from_env() -> PanelButton {
        let b = std::env::var(ENV).ok().and_then(|v| PanelButton::from_key(&v)).unwrap_or_default();
        b.resolve(under_steam(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty())))
    }
}

/// Running under Steam, whose overlay answers the PS / Guide button: started from Steam (a Steam
/// game or a shortcut added to Steam: `SteamGameId`, `SteamAppId`), or in SteamOS's Gaming Mode
/// (gamescope's session: `GAMESCOPE_WAYLAND_DISPLAY`, `SteamDeck`). `set`: whether a variable is
/// set and not empty. (PriSm5 OS started from Steam hands these on to the game it starts.)
pub fn under_steam(set: impl Fn(&str) -> bool) -> bool {
    ["SteamGameId", "SteamAppId", "GAMESCOPE_WAYLAND_DISPLAY", "SteamDeck"].into_iter().any(set)
}

#[cfg(test)]
mod tests {
    use super::PanelButton;

    #[test]
    fn every_choice_reads_back_from_its_key() {
        for b in PanelButton::ALL {
            assert_eq!(PanelButton::from_key(b.key()), Some(b));
        }
        assert_eq!(PanelButton::from_key(" combo "), Some(PanelButton::Combo));
        assert_eq!(PanelButton::from_key("select+start"), None);
    }

    #[test]
    fn each_choice_keeps_at_least_one_way_in() {
        for b in PanelButton::ALL {
            for steam in [false, true] {
                let r = b.resolve(steam);
                assert!(r.guide() || r.combo(), "{b:?} under Steam {steam}");
            }
        }
        assert!(PanelButton::Either.guide() && PanelButton::Either.combo());
        assert!(!PanelButton::Guide.combo() && !PanelButton::Combo.guide());
    }

    /// Automatic leaves the PS / Guide button to Steam's overlay under Steam, and only there; a
    /// choice made in Settings is kept under Steam too.
    #[test]
    fn automatic_leaves_the_guide_button_to_steam() {
        assert_eq!(PanelButton::Auto.resolve(true), PanelButton::Combo);
        assert_eq!(PanelButton::Auto.resolve(false), PanelButton::Either);
        assert_eq!(PanelButton::Either.resolve(true), PanelButton::Either);
        assert_eq!(PanelButton::Guide.resolve(true), PanelButton::Guide);
        let only = |name: &'static str| move |k: &str| k == name;
        assert!(super::under_steam(only("SteamGameId")));
        assert!(super::under_steam(only("GAMESCOPE_WAYLAND_DISPLAY")));
        assert!(!super::under_steam(only("STEAM_RUNTIME_NOT_A_SIGN")));
        assert!(!super::under_steam(|_| false));
    }
}
