//! PriSm5's setup logic without a user interface, for every desktop system the port runs on
//! (Windows, Linux, macOS): the game folder's check and what to tell the player about it
//! (`game`), what this computer brings (`pc`), the game's logs (`logs`), the game's start
//! (`launch`), the file manager (`open`), the settings chosen before a start (`settings`) and
//! the saves and their backups (`saves`), the shaders prepared ahead (`shaders`), and the game
//! added to Steam as a non-Steam shortcut with its artwork (`steam`).
//!
//! The setup app (`crates/setup`, egui) and the Windows launcher (`crates/launcher`, Win32)
//! both call these, so that a check or a message is written once (docs/setup-app.md). What the
//! game itself shares with them stays in `dsconfig`.

pub mod game;
pub mod icon;
pub mod install;
pub mod launch;
pub mod logs;
pub mod open;
pub mod pc;
pub mod png;
pub mod saves;
pub mod settings;
pub mod shaders;
pub mod steam;

/// `p` shortened to about `max` characters, its middle left out ("C:\Games\...\PPSA01341-app0").
pub fn short(p: &std::path::Path, max: usize) -> String {
    let s = p.display().to_string();
    let c: Vec<char> = s.chars().collect();
    if c.len() <= max {
        return s;
    }
    let head = max / 3;
    let tail = max - head - 3;
    format!("{}...{}", c[..head].iter().collect::<String>(), c[c.len() - tail..].iter().collect::<String>())
}

/// Bytes as gigabytes with one decimal ("15.9 GB"; GiB, as the systems' own tools show memory).
pub fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
}

#[cfg(test)]
mod tests {
    #[test]
    fn short_keeps_both_ends() {
        let p = std::path::Path::new("/Volumes/Games/Demon's Souls/PPSA01341-app0");
        assert_eq!(super::short(p, 100), p.display().to_string());
        let s = super::short(p, 24);
        assert_eq!(s.chars().count(), 24);
        assert!(s.starts_with("/Volume") && s.ends_with("-app0"));
    }
}
