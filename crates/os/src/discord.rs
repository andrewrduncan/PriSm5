//! The PriSm5 Discord: Settings' row shows its address and opens it in the browser where one
//! opens. Steam's gaming mode (gamescope's session, as on Steam Deck) has no browser to open:
//! there the row only shows the address, to type in on a phone or computer.

/// The invitation.
pub const URL: &str = "https://discord.gg/f5nU8nqPpE";

/// The address as the row shows it: without its scheme.
pub fn shown() -> &'static str {
    URL.strip_prefix("https://").unwrap_or(URL)
}

/// What choosing the row does.
#[derive(Debug, PartialEq, Eq)]
pub enum Choice {
    /// The browser opens the invitation.
    Open,
    /// No browser opens here: what the row says instead.
    Tell(String),
}

/// What choosing the row does; `gaming_mode`: in Steam's gaming mode (`in_gaming_mode`).
pub fn choice(gaming_mode: bool) -> Choice {
    if gaming_mode {
        Choice::Tell(format!("To join PriSm5's Discord, open {} on a phone or computer.", shown()))
    } else {
        Choice::Open
    }
}

/// Whether this runs in Steam's gaming mode (gamescope's session).
pub fn in_gaming_mode() -> bool {
    std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_discord_row_opens_the_invitation_or_names_it_in_gaming_mode() {
        assert_eq!(shown(), "discord.gg/f5nU8nqPpE");
        assert_eq!(choice(false), Choice::Open);
        assert_eq!(choice(true), Choice::Tell("To join PriSm5's Discord, open discord.gg/f5nU8nqPpE on a phone or computer.".into()));
    }
}
