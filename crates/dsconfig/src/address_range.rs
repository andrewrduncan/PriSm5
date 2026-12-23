//! How large a range of addresses the graphics card is asked for (front end 2's mirror,
//! `gpu::resident` in the runtime): the player's choice in PriSm5 OS's advanced settings, kept in
//! address-range.txt (`Paths::address_range_file`: `size=84`, `42` or `off`). 84 GB is the default
//! and what every start asks for unless the player chose otherwise; nothing changes it by itself.
//! A driver that can't make the range chosen leaves the game running a slower way, and the start
//! leaves a mark ([`note_fallback`]) from which PriSm5 OS names this setting ([`fell_back`]).

use crate::paths::Paths;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AddressRange {
    /// Every address titles' graphics memory can have.
    #[default]
    Large,
    /// The two parts of it titles use, side by side.
    Small,
    /// None: the slower way.
    Off,
}

impl AddressRange {
    pub const ALL: [AddressRange; 3] = [AddressRange::Large, AddressRange::Small, AddressRange::Off];

    /// As kept in the file.
    pub fn key(self) -> &'static str {
        match self {
            AddressRange::Large => "84",
            AddressRange::Small => "42",
            AddressRange::Off => "off",
        }
    }

    pub fn from_key(k: &str) -> Option<AddressRange> {
        AddressRange::ALL.into_iter().find(|r| r.key() == k.trim())
    }

    /// The Settings choice's label.
    pub fn label(self) -> &'static str {
        match self {
            AddressRange::Large => "84 GB (default)",
            AddressRange::Small => "42 GB",
            AddressRange::Off => "Off (slower)",
        }
    }
}

/// The player's choice (no file, or a value that isn't one: the default).
pub fn read(paths: &Paths) -> AddressRange {
    crate::paths::read_kv(&paths.address_range_file()).iter().rev().find(|(k, _)| k == "size").and_then(|(_, v)| AddressRange::from_key(v)).unwrap_or_default()
}

pub fn write(paths: &Paths, r: AddressRange) -> std::io::Result<()> {
    std::fs::create_dir_all(&paths.user)?;
    std::fs::write(paths.address_range_file(), format!("# Graphics address range (PriSm5 OS, Settings, Advanced): 84, 42 or off\nsize={}\n", r.key()))
}

/// The range the last start asked for and didn't get (None: it got it, or none was asked for).
pub fn fell_back(paths: &Paths) -> Option<AddressRange> {
    AddressRange::from_key(&std::fs::read_to_string(paths.address_range_mark()).ok()?)
}

/// A start's outcome: the range it couldn't get, or None. (Best effort: only the hint hangs on it.)
pub fn note_fallback(paths: &Paths, r: Option<AddressRange>) {
    let f = paths.address_range_mark();
    match r {
        Some(r) => {
            let _ = std::fs::create_dir_all(&paths.cache);
            let _ = std::fs::write(f, r.key());
        }
        None => {
            let _ = std::fs::remove_file(f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::Layout;

    /// Every choice reads back; none, or an unknown one, is the default; a start's mark is there
    /// until a start gets its range.
    #[test]
    fn a_choice_and_a_fallback_read_back() {
        let dir = std::env::temp_dir().join(format!("prism5-address-range-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = Paths { layout: Layout::Portable, exe_dir: dir.clone(), user: dir.join("user"), cache: dir.join("cache"), root: None };
        assert_eq!(read(&p), AddressRange::Large);
        for r in AddressRange::ALL {
            write(&p, r).unwrap();
            assert_eq!(read(&p), r);
        }
        std::fs::write(p.address_range_file(), "size=63\n").unwrap();
        assert_eq!(read(&p), AddressRange::Large);
        assert_eq!(fell_back(&p), None);
        note_fallback(&p, Some(AddressRange::Large));
        assert_eq!(fell_back(&p), Some(AddressRange::Large));
        note_fallback(&p, None);
        note_fallback(&p, None);
        assert_eq!(fell_back(&p), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
