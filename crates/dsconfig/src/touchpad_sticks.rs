//! Controller touch-pad emulation choice shared with the app and its overlay.
//! Stored in advanced.txt under KEY; its row is `advanced::TOUCHPAD_STICKS`.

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

/// The setting, as the app and the panel list it.
pub use crate::advanced::TOUCHPAD_STICKS as SETTING;

/// How the sticks move the fingers: the game's touch mode and PriSm5 OS's Try touch mode share it.
pub mod motion {
    /// The pad's width over its height (1920 x 943 units).
    pub const ASPECT: f32 = 1920.0 / 943.0;
    /// Each finger's place where touch mode opens.
    pub const START: [[f32; 2]; 2] = [[0.25, 0.5], [0.75, 0.5]];
    /// Auto touch (`advanced::TOUCHPAD_AUTO`): how long a stick rests before its finger lifts, so
    /// that a curve through the stick's middle stays one touch.
    pub const LIFT: std::time::Duration = std::time::Duration::from_millis(120);
    /// A stick moves its finger from past this part of its travel.
    pub const DEAD: f32 = 8000.0 / 32767.0;
    /// How far a stick axis at `v` (-1 to 1) takes its finger in a second, in pad widths: a full
    /// push crosses the pad in one. The same distance up as across (`ASPECT` for the height), so a
    /// diagonal push draws a diagonal.
    pub fn speed(v: f32) -> f32 {
        ((v.abs() - DEAD).max(0.0) / (1.0 - DEAD)).min(1.0) * v.signum()
    }
}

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
