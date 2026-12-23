//! Rendering Tricks: speed tricks that guess about a game or show it older or less exact data
//! (overhaul/refs/TRICKS-DESIGN.md). Each is off unless turned on, and turning one on sets the
//! switch it names before anything reads it.
//!
//! Where a trick's state comes from, the first that has one: the environment set by hand (its
//! switch named there), the player's file for this game (`tricks.txt` in the game's user folder,
//! `id = on|off`), the game's title pack (`packs/<ID>/tricks.defaults`, one id a line), the
//! catalogue's default (`title_packs::TRICKS_CATALOGUE`). Each one on is logged with its source.
//! The catalogue and the packs are built in and checked by tests; the player's file is not, so a
//! line in it that names no trick is logged and left out, never a failed start.

use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A guess about the game.
    Guess,
    /// The game sees older data, or later signals, than on the console.
    OlderData,
    /// Less exact pictures.
    PictureCost,
}

/// One `tested` line: a game it was tried in and what was seen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tested {
    pub game: String,
    pub line: String,
    /// Nothing wrong was seen.
    pub clean: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trick {
    pub id: String,
    /// The switch it sets when on: (name, value).
    pub switch: (String, String),
    pub kind: Kind,
    pub name: String,
    pub does: String,
    pub risk: String,
    pub default_on: bool,
    pub tested: Vec<Tested>,
}

impl Trick {
    /// Tested in `game` with nothing wrong seen there.
    pub fn tested_clean_in(&self, game: &str) -> bool {
        self.tested.iter().any(|t| t.game == game && t.clean) && !self.tested.iter().any(|t| t.game == game && !t.clean)
    }
}

/// The catalogue's tricks, or the first thing wrong in it.
pub fn parse_catalogue(text: &str) -> Result<Vec<Trick>, String> {
    let mut out: Vec<Trick> = Vec::new();
    let mut fields: Option<(String, HashMap<String, String>, Vec<String>)> = None;
    let finish = |f: (String, HashMap<String, String>, Vec<String>), out: &mut Vec<Trick>| -> Result<(), String> {
        let (id, m, tested) = f;
        let get = |k: &str| m.get(k).cloned().filter(|v| !v.is_empty()).ok_or(format!("[{id}]: no '{k}'"));
        let switch = get("switch")?;
        let (sk, sv) = switch.split_once('=').ok_or(format!("[{id}]: switch '{switch}' is not NAME=value"))?;
        if !sk.trim().starts_with("DS_") {
            return Err(format!("[{id}]: switch '{sk}' is not a DS_ switch"));
        }
        let kind = match get("kind")?.as_str() {
            "guess" => Kind::Guess,
            "older-data" => Kind::OlderData,
            "picture-cost" => Kind::PictureCost,
            k => return Err(format!("[{id}]: unknown kind '{k}' (guess, older-data, picture-cost)")),
        };
        let default_on = match get("default")?.as_str() {
            "off" => false,
            "on" => true,
            d => return Err(format!("[{id}]: default '{d}' (off or on)")),
        };
        let tested = tested
            .iter()
            .map(|l| {
                let parts: Vec<&str> = l.split('|').map(str::trim).collect();
                if parts.len() != 5 || parts[0].split_whitespace().count() != 2 {
                    return Err(format!("[{id}]: tested line '{l}' is not '<ID> <version> | how far | picture | seen | who, date'"));
                }
                let game = parts[0].split_whitespace().next().unwrap_or("").to_string();
                Ok(Tested { game, line: l.clone(), clean: parts[3].eq_ignore_ascii_case("nothing wrong") })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if default_on && (tested.is_empty() || tested.iter().any(|t| !t.clean)) {
            return Err(format!("[{id}]: on by default needs tested games, none with a problem"));
        }
        if out.iter().any(|t| t.id == id) {
            return Err(format!("[{id}]: listed twice"));
        }
        let (name, does, risk) = (get("name")?, get("does")?, get("risk")?);
        let switch = (sk.trim().to_string(), sv.trim().to_string());
        out.push(Trick { id, switch, kind, name, does, risk, default_on, tested });
        Ok(())
    };
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(id) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            if let Some(f) = fields.take() {
                finish(f, &mut out)?;
            }
            if id.is_empty() || !id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
                return Err(format!("line {}: trick id '{id}' (a-z, 0-9, -)", n + 1));
            }
            fields = Some((id.to_string(), HashMap::new(), Vec::new()));
            continue;
        }
        let Some(f) = fields.as_mut() else { return Err(format!("line {}: a setting before any [trick]", n + 1)) };
        let (k, v) = line.split_once('=').ok_or(format!("line {}: not 'key = value'", n + 1))?;
        let (k, v) = (k.trim(), v.trim());
        match k {
            "tested" => f.2.push(v.to_string()),
            "switch" | "kind" | "name" | "does" | "risk" | "default" => {
                if f.1.insert(k.to_string(), v.to_string()).is_some() {
                    return Err(format!("line {}: '{k}' twice in [{}]", n + 1, f.0));
                }
            }
            _ => return Err(format!("line {}: unknown key '{k}'", n + 1)),
        }
    }
    if let Some(f) = fields.take() {
        finish(f, &mut out)?;
    }
    Ok(out)
}

/// A pack's `tricks.defaults`: the ids it turns on (one a line, `#` comments).
pub fn parse_pack(text: &str) -> Vec<String> {
    text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()).map(str::to_string).collect()
}

/// Checks a pack's list against the catalogue: each id known and tested clean in this game.
pub fn check_pack(game: &str, ids: &[String], catalogue: &[Trick]) -> Result<(), String> {
    for id in ids {
        let t = catalogue.iter().find(|t| &t.id == id).ok_or(format!("{game}: no trick '{id}' in the catalogue"))?;
        if !t.tested_clean_in(game) {
            return Err(format!("{game}: trick '{id}' isn't tested in this game with nothing wrong seen"));
        }
    }
    Ok(())
}

/// The player's choices (`id = on|off`); lines that don't read are returned as notes.
pub fn parse_player(text: &str) -> (HashMap<String, bool>, Vec<String>) {
    let mut out = HashMap::new();
    let mut notes = Vec::new();
    for l in text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()) {
        match l.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
            Some((k, "on")) => {
                out.insert(k.to_string(), true);
            }
            Some((k, "off")) => {
                out.insert(k.to_string(), false);
            }
            _ => notes.push(format!("'{l}' isn't 'id = on|off'")),
        }
    }
    (out, notes)
}

/// Where a trick's state came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    ByHand,
    Player,
    Pack,
    Default,
}

/// Each trick's state for one game: (trick, on, source), and notes for the log.
pub fn resolve<'a>(
    catalogue: &'a [Trick],
    pack: &[String],
    player: &HashMap<String, bool>,
    by_hand: &dyn Fn(&str) -> bool,
) -> (Vec<(&'a Trick, bool, Source)>, Vec<String>) {
    let mut notes = Vec::new();
    for id in player.keys() {
        if !catalogue.iter().any(|t| &t.id == id) {
            notes.push(format!("player's tricks.txt: no trick '{id}' (left out)"));
        }
    }
    let states = catalogue
        .iter()
        .map(|t| {
            if by_hand(&t.switch.0) {
                (t, false, Source::ByHand)
            } else if let Some(&on) = player.get(&t.id) {
                (t, on, Source::Player)
            } else if pack.contains(&t.id) {
                (t, true, Source::Pack)
            } else {
                (t, t.default_on, Source::Default)
            }
        })
        .collect();
    (states, notes)
}

/// Reads the catalogue, the game's pack and the player's file in `user_dir`, and sets the switch of
/// each trick that is on (a switch given by hand is left as it is). Logged; never fails the start.
pub fn apply(game: &str, user_dir: &Path) {
    let catalogue = match parse_catalogue(title_packs::TRICKS_CATALOGUE) {
        Ok(c) => c,
        Err(e) => return crate::warn!("tricks: the catalogue doesn't read ({e}); none applied"),
    };
    if catalogue.is_empty() {
        return;
    }
    let pack: Vec<String> = title_packs::named("tricks.defaults").filter(|f| f.pack == game).flat_map(|f| parse_pack(f.text)).collect();
    let pack = match check_pack(game, &pack, &catalogue) {
        Ok(()) => pack,
        Err(e) => {
            crate::warn!("tricks: {e}; the pack's list left out");
            Vec::new()
        }
    };
    let (player, mut notes) = match std::fs::read_to_string(user_dir.join("tricks.txt")) {
        Ok(t) => parse_player(&t),
        Err(_) => Default::default(),
    };
    let (states, more) = resolve(&catalogue, &pack, &player, &|k| std::env::var_os(k).is_some());
    notes.extend(more);
    for n in notes {
        crate::info!("tricks: {n}");
    }
    for (t, on, source) in states {
        match (on, source) {
            (_, Source::ByHand) => crate::info!("tricks: {} ({}): {} given by hand", t.id, t.name, t.switch.0),
            (true, _) => {
                crate::info!("tricks: {} ({}) on, from {source:?}: {}={}", t.id, t.name, t.switch.0, t.switch.1);
                unsafe { std::env::set_var(&t.switch.0, &t.switch.1) };
            }
            (false, _) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: &str = "\
[hold-signals]
switch = DS_RAISE_JOIN=1
kind = older-data
name = Hold completion signals
does = Holds a finished-work signal up to 2 ms to send several together.
risk = The game hears of finished work later. If a game stutters, turn it off for that game.
default = off
tested = PPSA21567 01.019.000 | Sky Garden gameplay | yes | nothing wrong | VULKAN 2026-12-23
tested = PPSA01342 01.004.000 | tunnel gameplay | yes | a shadow a frame late | WRIG 2026-12-23
";

    #[test]
    fn the_built_in_catalogue_and_packs_read() {
        let c = parse_catalogue(title_packs::TRICKS_CATALOGUE).unwrap();
        for f in title_packs::named("tricks.defaults") {
            check_pack(f.pack, &parse_pack(f.text), &c).unwrap();
        }
    }

    #[test]
    fn a_trick_reads_with_its_tested_games() {
        let c = parse_catalogue(ONE).unwrap();
        assert_eq!(c.len(), 1);
        let t = &c[0];
        assert_eq!((t.id.as_str(), t.kind, t.default_on), ("hold-signals", Kind::OlderData, false));
        assert_eq!(t.switch, ("DS_RAISE_JOIN".to_string(), "1".to_string()));
        assert!(t.tested_clean_in("PPSA21567"));
        assert!(!t.tested_clean_in("PPSA01342"), "a problem was seen there");
        assert!(!t.tested_clean_in("PPSA01474"), "never tested there");
    }

    #[test]
    fn on_by_default_needs_a_clean_tested_list() {
        let on = ONE.replace("default = off", "default = on");
        assert!(parse_catalogue(&on).unwrap_err().contains("on by default"));
        let untested: String = on.lines().filter(|l| !l.starts_with("tested")).map(|l| format!("{l}\n")).collect();
        assert!(parse_catalogue(&untested).unwrap_err().contains("on by default"));
        let clean: String = on.lines().filter(|l| !l.contains("PPSA01342")).map(|l| format!("{l}\n")).collect();
        assert!(parse_catalogue(&clean).unwrap()[0].default_on);
    }

    #[test]
    fn a_trick_without_its_texts_or_with_an_unknown_kind_is_refused() {
        let no_risk: String = ONE.lines().filter(|l| !l.starts_with("risk")).map(|l| format!("{l}\n")).collect();
        assert!(parse_catalogue(&no_risk).unwrap_err().contains("no 'risk'"));
        assert!(parse_catalogue(&ONE.replace("older-data", "faster")).unwrap_err().contains("unknown kind"));
        assert!(parse_catalogue(&ONE.replace("DS_RAISE_JOIN", "RAISE_JOIN")).is_err());
    }

    #[test]
    fn a_pack_may_only_turn_on_a_trick_tested_clean_in_its_game() {
        let c = parse_catalogue(ONE).unwrap();
        let ids = parse_pack("hold-signals  # tested in the garden\n");
        assert!(check_pack("PPSA21567", &ids, &c).is_ok());
        assert!(check_pack("PPSA01342", &ids, &c).is_err());
        assert!(check_pack("PPSA21567", &["nothing".into()], &c).is_err());
    }

    #[test]
    fn order_by_hand_then_player_then_pack_then_default() {
        let c = parse_catalogue(ONE).unwrap();
        let pack = vec!["hold-signals".to_string()];
        let none = |_: &str| false;
        let (s, _) = resolve(&c, &[], &HashMap::new(), &none);
        assert_eq!((s[0].1, s[0].2), (false, Source::Default));
        let (s, _) = resolve(&c, &pack, &HashMap::new(), &none);
        assert_eq!((s[0].1, s[0].2), (true, Source::Pack));
        let (player, _) = parse_player("hold-signals = off\n");
        let (s, _) = resolve(&c, &pack, &player, &none);
        assert_eq!((s[0].1, s[0].2), (false, Source::Player));
        let (s, _) = resolve(&c, &pack, &player, &|k| k == "DS_RAISE_JOIN");
        assert_eq!(s[0].2, Source::ByHand);
    }

    #[test]
    fn an_unknown_id_in_the_players_file_is_noted_and_left_out() {
        let c = parse_catalogue(ONE).unwrap();
        let (player, notes) = parse_player("gone-trick = on\nhold-signals = maybe\n");
        assert_eq!(notes.len(), 1, "'maybe' isn't on or off");
        let (s, notes) = resolve(&c, &[], &player, &|_| false);
        assert_eq!(s.len(), 1);
        assert!(notes[0].contains("gone-trick"));
    }
}
