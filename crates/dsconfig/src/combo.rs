//! The controller button combos the player can change in PriSm5 OS (its Controller page): the
//! one that opens PriSm5's in-game menu (`Role::Menu`, held 1 s; the PS / Guide button is the
//! other way in, `panel_button`) and the one that opens touch mode, the touch pad played with the
//! sticks (`Role::Touch`, held 0.3 s, open while held). Each is a preset or one the player
//! recorded, kept in os.txt and handed to the game as `PRISM5_MENU_COMBO` and
//! `PRISM5_TOUCH_COMBO` (`Role::env`); unset, the first preset.
//!
//! The two can't be the same: one held would open both. Touch mode's combo may be part of the
//! menu's (the default: View alone, and View + Menu; holding the menu's combo closes touch mode),
//! but the menu's may not be part of touch mode's, for holding that would open the menu
//! (`clash`).
//!
//! A combo is the buttons held together, as bits in the game's order of a controller's buttons
//! (`BUTTONS`, the runtime's `input::PAD_BUTTONS`), written as their keys joined by `+`
//! (`view+menu`).

/// A controller's buttons in bit order: (key, PlayStation name, Xbox name).
pub const BUTTONS: [(&str, &str, &str); 16] = [
    ("cross", "Cross", "A"),
    ("circle", "Circle", "B"),
    ("square", "Square", "X"),
    ("triangle", "Triangle", "Y"),
    ("l1", "L1", "LB"),
    ("r1", "R1", "RB"),
    ("l2", "L2", "LT"),
    ("r2", "R2", "RT"),
    ("l3", "L3", "LS"),
    ("r3", "R3", "RS"),
    ("view", "Create", "View"),
    ("menu", "Options", "Menu"),
    ("up", "Up", "Up"),
    ("down", "Down", "Down"),
    ("left", "Left", "Left"),
    ("right", "Right", "Right"),
];

/// Buttons held together (bit i: `BUTTONS[i]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct Combo(pub u32);

const ALL: u32 = (1 << BUTTONS.len()) - 1;

impl Combo {
    pub fn of(keys: &[&str]) -> Combo {
        Combo::parse(&keys.join("+")).expect("known buttons")
    }

    /// `view+menu` read back; None for an empty or unknown one.
    pub fn parse(s: &str) -> Option<Combo> {
        let mut bits = 0;
        for k in s.split('+').map(str::trim) {
            bits |= 1 << BUTTONS.iter().position(|b| b.0.eq_ignore_ascii_case(k))?;
        }
        (bits != 0).then_some(Combo(bits))
    }

    /// As kept: the keys in bit order joined by `+`.
    pub fn key(self) -> String {
        self.each().map(|i| BUTTONS[i].0).collect::<Vec<_>>().join("+")
    }

    /// As the player reads it, named as the controller does (`playstation`): "View + Menu".
    pub fn label(self, playstation: bool) -> String {
        self.each().map(|i| if playstation { BUTTONS[i].1 } else { BUTTONS[i].2 }).collect::<Vec<_>>().join(" + ")
    }

    /// The buttons' places in `BUTTONS`.
    pub fn each(self) -> impl Iterator<Item = usize> {
        (0..BUTTONS.len()).filter(move |i| self.0 & (1 << i) != 0)
    }

    pub fn len(self) -> u32 {
        (self.0 & ALL).count_ones()
    }

    pub fn is_empty(self) -> bool {
        self.0 & ALL == 0
    }

    /// Every button of `other` is one of these.
    pub fn holds(self, other: Combo) -> bool {
        self.0 & other.0 == other.0
    }

    /// Only the buttons a combo can have (bits past `BUTTONS`, the PS / Guide button's, out).
    pub fn buttons(bits: u32) -> Combo {
        Combo(bits & ALL)
    }
}

/// What a combo does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Opens and closes PriSm5's in-game menu, held `hold`.
    Menu,
    /// Opens touch mode, held `hold`; it stays open while held.
    Touch,
}

impl Role {
    pub const BOTH: [Role; 2] = [Role::Menu, Role::Touch];

    /// Its presets, the default first.
    pub fn presets(self) -> [Combo; 2] {
        match self {
            Role::Menu => [Combo::of(&["view", "menu"]), Combo::of(&["l3", "r3"])],
            Role::Touch => [Combo::of(&["view"]), Combo::of(&["l1", "r1"])],
        }
    }

    pub fn default_combo(self) -> Combo {
        self.presets()[0]
    }

    /// How long it is held before it acts, in milliseconds.
    pub const fn hold_ms(self) -> u64 {
        match self {
            Role::Menu => 1000,
            Role::Touch => 300,
        }
    }

    /// The fewest buttons it may have: the menu's takes two, so the game keeps every button
    /// alone; touch mode's may be one, whose short press still goes to the game.
    pub fn fewest(self) -> u32 {
        match self {
            Role::Menu => 2,
            Role::Touch => 1,
        }
    }

    /// Its name in os.txt.
    pub fn key(self) -> &'static str {
        match self {
            Role::Menu => "menu_combo",
            Role::Touch => "touch_combo",
        }
    }

    /// The variable the game is handed it in.
    pub fn env(self) -> &'static str {
        match self {
            Role::Menu => "PRISM5_MENU_COMBO",
            Role::Touch => "PRISM5_TOUCH_COMBO",
        }
    }

    /// What it opens, for the player.
    pub fn opens(self) -> &'static str {
        match self {
            Role::Menu => "the PriSm5 menu",
            Role::Touch => "touch mode",
        }
    }

    pub fn other(self) -> Role {
        match self {
            Role::Menu => Role::Touch,
            Role::Touch => Role::Menu,
        }
    }

    /// How it is used, for the player: "Hold View + Menu for 1 s".
    pub fn usage(self, c: Combo, playstation: bool) -> String {
        match self {
            Role::Menu => format!("Hold {} for 1 s", c.label(playstation)),
            Role::Touch => format!("Hold {}", c.label(playstation)),
        }
    }

    /// This process's combo (`env`; unset or unusable: the default).
    pub fn from_env(self) -> Combo {
        std::env::var(self.env()).ok().and_then(|v| Combo::parse(&v)).filter(|c| c.len() >= self.fewest()).unwrap_or(self.default_combo())
    }
}

/// Why a combo can't be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Clash {
    /// Fewer buttons than the role takes.
    TooFew,
    /// The other role's combo is the same, or holding one would also hold the menu's.
    Other(Role),
}

impl Clash {
    /// What the player is told, buttons named as the controller does.
    pub fn say(&self, role: Role, c: Combo, other: Combo, playstation: bool) -> String {
        match self {
            Clash::TooFew => "The PriSm5 menu takes two or more buttons held together, so the game keeps every single button.".to_string(),
            Clash::Other(o) if c == other => format!("{} already opens {}. Choose other buttons.", c.label(playstation), o.opens()),
            Clash::Other(_) => match role {
                Role::Menu => format!("Holding {} for touch mode would also open the PriSm5 menu. Choose other buttons.", other.label(playstation)),
                Role::Touch => format!("Holding {} would also open the PriSm5 menu ({}). Choose other buttons.", c.label(playstation), other.label(playstation)),
            },
        }
    }
}

/// Whether `c` can be `role`'s combo while the other role's is `other`: not too few buttons,
/// and touch mode's combo never holds all of the menu's.
pub fn clash(role: Role, c: Combo, other: Combo) -> Option<Clash> {
    if c.len() < role.fewest() {
        return Some(Clash::TooFew);
    }
    let (menu, touch) = match role {
        Role::Menu => (c, other),
        Role::Touch => (other, c),
    };
    touch.holds(menu).then_some(Clash::Other(role.other()))
}

/// The buttons a recording keeps: the most held together while it ran. `held` is each poll's
/// buttons; the recording ends when all are let go after some were held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recording {
    /// The buttons held when it began must be let go first (the press that started it).
    armed: bool,
    best: Combo,
}

impl Recording {
    /// One poll: Some(combo) once the buttons were held and all let go.
    pub fn poll(&mut self, held: Combo) -> Option<Combo> {
        if !self.armed {
            self.armed = held.is_empty();
            return None;
        }
        if held.is_empty() {
            return (!self.best.is_empty()).then(|| std::mem::take(&mut self.best));
        }
        // (More held, or the same number of others: the latest grip.)
        if held.len() >= self.best.len() || held.holds(self.best) {
            self.best = held;
        }
        None
    }

    /// The buttons held at most so far.
    pub fn so_far(&self) -> Combo {
        self.best
    }

    /// Waiting for the buttons that began it to be let go.
    pub fn waiting_for_release(&self) -> bool {
        !self.armed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combos_read_back_and_name_the_buttons() {
        let c = Combo::of(&["menu", "view"]);
        assert_eq!(c.key(), "view+menu");
        assert_eq!(Combo::parse(" View + MENU "), Some(c));
        assert_eq!(c.label(false), "View + Menu");
        assert_eq!(c.label(true), "Create + Options");
        assert_eq!(Combo::parse(""), None);
        assert_eq!(Combo::parse("view+guide"), None);
        assert_eq!(Combo::buttons(1 << 16 | 1 << 10), Combo::of(&["view"]));
        for r in Role::BOTH {
            for p in r.presets() {
                assert_eq!(Combo::parse(&p.key()), Some(p));
            }
        }
    }

    /// The presets go together, and the defaults are View + Menu and View.
    #[test]
    fn presets_never_clash() {
        for m in Role::Menu.presets() {
            for t in Role::Touch.presets() {
                assert_eq!(clash(Role::Menu, m, t), None, "{} / {}", m.key(), t.key());
                assert_eq!(clash(Role::Touch, t, m), None);
            }
        }
        assert_eq!(Role::Menu.default_combo().key(), "view+menu");
        assert_eq!(Role::Touch.default_combo().key(), "view");
    }

    /// The same combo for both, or a touch combo holding the menu's, stops; touch mode's inside
    /// the menu's is fine; the menu takes two buttons.
    #[test]
    fn clashes_are_named() {
        let (vm, v, l3r3) = (Combo::of(&["view", "menu"]), Combo::of(&["view"]), Combo::of(&["l3", "r3"]));
        assert_eq!(clash(Role::Touch, vm, vm), Some(Clash::Other(Role::Menu)));
        assert_eq!(clash(Role::Menu, l3r3, l3r3), Some(Clash::Other(Role::Touch)));
        assert_eq!(clash(Role::Touch, Combo::of(&["view", "menu", "cross"]), vm), Some(Clash::Other(Role::Menu)));
        assert_eq!(clash(Role::Touch, v, vm), None);
        assert_eq!(clash(Role::Menu, v, l3r3), Some(Clash::TooFew));
        let said = Clash::Other(Role::Menu).say(Role::Touch, vm, vm, false);
        assert_eq!(said, "View + Menu already opens the PriSm5 menu. Choose other buttons.");
        let said = Clash::Other(Role::Touch).say(Role::Menu, l3r3, l3r3, true);
        assert_eq!(said, "L3 + R3 already opens touch mode. Choose other buttons.");
    }

    /// A recording waits for the press that began it to end, keeps the most buttons held
    /// together, and ends when all are let go.
    #[test]
    fn a_recording_keeps_the_grip() {
        let cross = Combo::of(&["cross"]);
        let mut r = Recording::default();
        assert_eq!(r.poll(cross), None, "Cross that began it, still down");
        assert!(r.waiting_for_release());
        assert_eq!(r.poll(Combo::default()), None);
        assert_eq!(r.poll(Combo::of(&["l3"])), None);
        assert_eq!(r.poll(Combo::of(&["l3", "r3"])), None);
        // (Let go one at a time: the grip stays.)
        assert_eq!(r.poll(Combo::of(&["r3"])), None);
        assert_eq!(r.so_far(), Combo::of(&["l3", "r3"]));
        assert_eq!(r.poll(Combo::default()), Some(Combo::of(&["l3", "r3"])));
    }
}
