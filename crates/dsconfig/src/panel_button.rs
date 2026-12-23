//! Which controller buttons open the game's Advanced Settings panel: PriSm5 OS's Settings choice
//! (`os.txt`'s `panel_button`), handed to the game it starts as `PRISM5_PANEL_BUTTON` (`ENV`).
//!
//! The PS / Guide button is also the system's on some machines (Steam's overlay in Steam's
//! Gaming Mode and Big Picture, Xbox Game Bar on Windows, macOS's Game Controllers setting): there
//! one press would open both, and View + Menu only keeps the panel off it. View + Menu only
//! (Create / Share and Options on a PlayStation pad) gives the buttons back to the game.

/// The variable PriSm5 OS sets for the game (`PanelButton::key`); unset: `PanelButton::Either`.
pub const ENV: &str = "PRISM5_PANEL_BUTTON";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PanelButton {
    /// A tap of the PS / Guide button, or View and Menu held together.
    #[default]
    Either,
    /// A tap of the PS / Guide button only.
    Guide,
    /// View and Menu held together only.
    Combo,
}

impl PanelButton {
    pub const ALL: [PanelButton; 3] = [PanelButton::Either, PanelButton::Guide, PanelButton::Combo];

    pub fn key(self) -> &'static str {
        match self {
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
            PanelButton::Either => "PS / Guide or View + Menu",
            PanelButton::Guide => "PS / Guide button only",
            PanelButton::Combo => "View + Menu only",
        }
    }

    /// The PS / Guide button's tap opens the panel.
    pub fn guide(self) -> bool {
        self != PanelButton::Combo
    }

    /// View and Menu held together open the panel.
    pub fn combo(self) -> bool {
        self != PanelButton::Guide
    }

    /// This process's choice (`ENV`; unset or unknown: `Either`).
    pub fn from_env() -> PanelButton {
        std::env::var(ENV).ok().and_then(|v| PanelButton::from_key(&v)).unwrap_or_default()
    }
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
            assert!(b.guide() || b.combo(), "{b:?}");
        }
        assert!(PanelButton::Either.guide() && PanelButton::Either.combo());
        assert!(!PanelButton::Guide.combo() && !PanelButton::Combo.guide());
    }
}
