//! Controller touch-pad emulation choice shared with the app and its overlay.
//! Stored in advanced.txt under KEY; the UI owns its row and drawing.

pub const KEY: &str = "touchpad_sticks";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    On,
    Off,
}

impl Mode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::On, Self::Off];

    pub const fn key(self) -> &'static str {
        match self { Self::Auto => "auto", Self::On => "on", Self::Off => "off" }
    }

    pub fn from_key(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.key() == value.trim())
    }

    pub const fn enabled(self, has_touchpad: bool) -> bool {
        match self { Self::Auto => !has_touchpad, Self::On => true, Self::Off => false }
    }
}

/// Storage contract only. The app/overlay adds its own setting row.
pub static SETTING: crate::advanced::Setting = crate::advanced::Setting {
    id: KEY,
    name: "Touch pad with the sticks",
    about: "Hold View or Select to use the sticks as two fingers on the touch pad.",
    choices: &[
        crate::advanced::Choice { key: "auto", label: "Automatic" },
        crate::advanced::Choice { key: "on", label: "On" },
        crate::advanced::Choice { key: "off", label: "Off" },
    ],
    automatic: "auto",
    systems: &["windows", "linux", "macos"],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_round_trip_and_auto_only_emulates_a_missing_pad() {
        for mode in Mode::ALL { assert_eq!(Mode::from_key(mode.key()), Some(mode)); }
        assert_eq!(Mode::from_key(" on "), Some(Mode::On));
        assert_eq!(Mode::from_key("unknown"), None);
        assert!(Mode::Auto.enabled(false));
        assert!(!Mode::Auto.enabled(true));
        assert!(Mode::On.enabled(true));
        assert!(!Mode::Off.enabled(false));
        assert_eq!(SETTING.id, KEY);
        assert_eq!(SETTING.automatic, Mode::default().key());
    }
}
