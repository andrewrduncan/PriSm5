//! Why this process loads a game. Chosen before module loading, never from environment flags.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    Player,
    Diagnosis,
    Benchmark,
    Preparation,
}

impl Purpose {
    pub fn parse(value: &str) -> Result<Self, &'static str> {
        match value {
            "player" => Ok(Self::Player),
            "diagnosis" => Ok(Self::Diagnosis),
            "benchmark" => Ok(Self::Benchmark),
            _ => Err("--session-purpose needs player, diagnosis or benchmark; self-play selects preparation"),
        }
    }

    pub fn for_run(requested: Option<Self>, preparation: bool) -> Result<Self, &'static str> {
        match (requested, preparation) {
            (Some(Self::Player), true) => Err("a player's session cannot run self-play"),
            (Some(purpose), _) => Ok(purpose),
            (None, true) => Ok(Self::Preparation),
            (None, false) => Ok(Self::Player),
        }
    }

    pub fn tools(self) -> bool {
        self != Self::Player
    }
}

static PURPOSE: std::sync::OnceLock<Purpose> = std::sync::OnceLock::new();

pub fn init(purpose: Purpose) {
    PURPOSE.set(purpose).expect("session purpose initialized twice");
}

pub fn purpose() -> Purpose {
    PURPOSE.get().copied().unwrap_or(Purpose::Player)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_purpose_defaults_to_player_and_self_play_is_explicit() {
        assert_eq!(Purpose::for_run(None, false), Ok(Purpose::Player));
        assert_eq!(Purpose::for_run(None, true), Ok(Purpose::Preparation));
        assert!(Purpose::for_run(Some(Purpose::Player), true).is_err());
        for name in ["player", "diagnosis", "benchmark"] {
            let purpose = Purpose::parse(name).unwrap();
            assert_eq!(Purpose::for_run(Some(purpose), false), Ok(purpose));
        }
        for name in ["", "0", "1", "DS_CAMDEBUG", "preparation"] {
            assert!(Purpose::parse(name).is_err());
        }
    }
}
