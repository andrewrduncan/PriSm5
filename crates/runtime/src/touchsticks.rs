//! Two-finger touch-pad control and a copyable snapshot for the overlay.
//! Input processing publishes here; drawing never owns or advances input state.

use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finger {
    /// Position across the whole pad, left to right, in 0.0..=1.0.
    pub x: f32,
    /// Position down the whole pad, top to bottom, in 0.0..=1.0.
    pub y: f32,
    pub down: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub open: bool,
    /// Left stick / L2 first; right stick / R2 second.
    pub fingers: [Finger; 2],
}

impl State {
    pub const CLOSED: Self = Self {
        open: false,
        fingers: [
            Finger { x: 0.25, y: 0.5, down: false },
            Finger { x: 0.75, y: 0.5, down: false },
        ],
    };
}

impl Default for State {
    fn default() -> Self { Self::CLOSED }
}

static ENGINE: Mutex<Engine> = Mutex::new(Engine::new());

/// A consistent snapshot; positions are normalized to the complete 1920x943 pad.
/// The overlay shows it while open. Reading never changes contacts or their ids.
pub fn state() -> State { ENGINE.lock().view }

use dsconfig::touchpad_sticks::motion;
use std::time::{Duration, Instant};

/// Physical PAD_BUTTONS indices of touch mode's controls. The combo that opens it and the one of
/// PriSm5's menu are the player's (`dsconfig::combo`), kept in `Engine`.
pub struct Bindings {
    pub touch: [usize; 2],
    pub swipe: [usize; 4], // up, down, left, right
    pub click: usize,
}
pub const BINDINGS: Bindings = Bindings {
    touch: [crate::input::PAD_LT, crate::input::PAD_RT],
    swipe: [12, 13, 14, 15], click: 0,
};
pub const HOLD_TIME: Duration = Duration::from_millis(dsconfig::combo::Role::Touch.hold_ms());
const VIEW: u32 = bit(crate::input::PAD_VIEW);
const VIEW_MENU: u32 = VIEW | bit(11);
const DEADZONE: i32 = 8000;
/// Auto touch: how long a stick rests before its finger lifts. A curve drawn through the stick's
/// middle stays one touch.
const LIFT: Duration = Duration::from_millis(120);
const CONTACTS: u32 = 1 << 30;
const fn bit(i: usize) -> u32 { 1 << i }
const fn controls() -> u32 {
    bit(BINDINGS.click) | bit(BINDINGS.touch[0]) | bit(BINDINGS.touch[1])
        | bit(BINDINGS.swipe[0]) | bit(BINDINGS.swipe[1]) | bit(BINDINGS.swipe[2]) | bit(BINDINGS.swipe[3])
}

pub(crate) struct Filter {
    pub suppress: u32,
    pub sticks: [[i16; 2]; 2],
    pub suppress_sticks: [bool; 2],
    pub click: bool,
}

struct Engine {
    /// The buttons that open touch mode while all are held.
    hold: u32,
    /// The buttons that open PriSm5's menu: holding them too closes touch mode.
    menu: u32,
    /// Auto touch: a pushed stick touches by itself (`dsconfig::advanced::TOUCHPAD_AUTO`).
    auto: bool,
    /// Auto touch: when each stick was last pushed, while its finger is down for it.
    drawn: [Option<Instant>; 2],
    view: State,
    positions: [[f32; 2]; 2],
    contacts: [Option<u32>; 2],
    manual: [Option<u32>; 2],
    next: u32,
    held_since: Option<Instant>,
    cancelled: bool,
    last: Option<Instant>,
    was: u32,
    kept: u32,
    stick_kept: [bool; 2],
    swipe: Option<crate::input::Swipe>,
}

impl Engine {
    const fn new() -> Self {
        Self { hold: VIEW, menu: VIEW_MENU, auto: false, drawn: [None; 2], view: State::CLOSED, positions: motion::START,
            contacts: [None; 2], manual: [None; 2], next: 0, held_since: None, cancelled: false,
            last: None, was: 0, kept: 0, stick_kept: [false; 2], swipe: None }
    }

    /// What the game does not get while touch mode is open.
    fn taken(&self) -> u32 { controls() | self.hold }

    fn contact(&mut self) -> u32 {
        self.next = self.next.wrapping_add(1) & (CONTACTS - 1);
        CONTACTS | self.next
    }

    fn close(&mut self) {
        self.view.open = false;
        self.view.fingers.iter_mut().for_each(|f| f.down = false);
        self.contacts = [None; 2];
        self.manual = [None; 2];
        self.drawn = [None; 2];
        self.swipe = None;
    }

    fn step(&mut self, now: Instant, phys: u32, sticks: [[i16; 2]; 2], enabled: bool, connected: bool) -> Filter {
        let active = |xy: [i16; 2]| xy.iter().any(|&v| (v as i32).abs() > DEADZONE);
        let dt = self.last.map_or(0.0, |last| now.saturating_duration_since(last).as_secs_f32().min(0.25));
        self.last = Some(now);
        self.kept &= phys;
        for i in 0..2 { self.stick_kept[i] &= active(sticks[i]); }
        let pressed = phys & !self.was;
        self.was = phys;
        let held = phys & self.hold == self.hold;
        let combo = held && phys & self.menu == self.menu;
        // View alone clicks the touch pad when let go early, so it is kept back at once. Any
        // other combo is the game's own buttons: they reach it until touch mode opens.
        let view_alone = self.hold == VIEW;
        let mut click = false;
        if !connected {
            self.close(); self.held_since = None; self.cancelled = false;
            self.kept = 0; self.stick_kept = [false; 2]; self.was = 0;
        } else if !enabled {
            if self.view.open || self.held_since.is_some() { self.kept |= phys & self.taken(); }
            self.close(); self.held_since = None;
            // A disabled setting or system UI cannot reopen a hold already in progress.
            self.cancelled = held;
        } else if combo {
            self.kept |= phys & (self.taken() | self.menu);
            self.close(); self.held_since = None; self.cancelled = true;
        } else if held {
            if view_alone { self.kept |= self.hold; }
            if !self.cancelled {
                let since = *self.held_since.get_or_insert(now);
                if !self.view.open && now.saturating_duration_since(since) >= HOLD_TIME {
                    self.positions = motion::START;
                    self.view.open = true;
                }
            }
        } else {
            if let Some(since) = self.held_since.take() {
                click = view_alone && !self.view.open && !self.cancelled && now.saturating_duration_since(since) < HOLD_TIME;
            }
            self.close(); self.cancelled = false;
        }
        if self.view.open {
            self.kept |= phys & self.taken();
            self.stick_kept = [true; 2];
            let velocity = |v: i16| motion::speed(v as f32 / 32767.0);
            for i in 0..2 {
                let trigger = phys & bit(BINDINGS.touch[i]) != 0;
                // Auto touch: a new stroke starts in the pad's middle, with room every way (over
                // its own half beside the other finger), and moves from the next poll on.
                let mut dt = dt;
                if self.auto && active(sticks[i]) {
                    if self.drawn[i].is_none() && !trigger && self.manual[i].is_none() {
                        let both = active(sticks[1 - i]) || self.manual[1 - i].is_some();
                        self.positions[i] = if both { motion::START[i] } else { [0.5, 0.5] };
                        dt = 0.0;
                    }
                    self.drawn[i] = Some(now);
                } else if !self.auto || self.drawn[i].is_some_and(|t| now.saturating_duration_since(t) >= LIFT) {
                    self.drawn[i] = None;
                }
                self.positions[i][0] = (self.positions[i][0] + velocity(sticks[i][0]) * dt).clamp(0.0, 1.0);
                self.positions[i][1] = (self.positions[i][1] - velocity(sticks[i][1]) * motion::ASPECT * dt).clamp(0.0, 1.0);
                let down = trigger || self.drawn[i].is_some();
                if down && self.manual[i].is_none() { self.manual[i] = Some(self.contact()); }
                if !down { self.manual[i] = None; }
                self.contacts[i] = self.manual[i];
                self.view.fingers[i] = Finger { x: self.positions[i][0], y: self.positions[i][1], down };
            }
            for (i, &button) in BINDINGS.swipe.iter().enumerate() {
                if pressed & bit(button) != 0 {
                    let path = match i {
                        0 => [(960, 850), (960, 94)],
                        1 => [(960, 94), (960, 850)],
                        2 => [(1728, 471), (192, 471)],
                        _ => [(192, 471), (1728, 471)],
                    };
                    let contact = self.contact();
                    self.swipe = crate::input::make_swipe(&path, Duration::from_millis(300), now, contact);
                    break;
                }
            }
            if let Some(swipe) = self.swipe.as_ref() {
                if let Some((id, x, y)) = crate::input::finger_at(swipe, now) {
                    self.contacts[0] = Some(id);
                    self.view.fingers[0] = Finger { x: x as f32 / (crate::input::TOUCH_SIZE.0 - 1) as f32,
                        y: y as f32 / (crate::input::TOUCH_SIZE.1 - 1) as f32, down: true };
                } else { self.swipe = None; }
            }
            click |= phys & bit(BINDINGS.click) != 0;
        }
        let mut output = sticks;
        for i in 0..2 { if self.stick_kept[i] { output[i] = [0, 0]; } }
        Filter { suppress: self.kept | if self.view.open { self.taken() } else { 0 }, sticks: output, suppress_sticks: self.stick_kept, click }
    }

    fn fingers(&self) -> [Option<(u32, u16, u16)>; 2] {
        std::array::from_fn(|i| self.contacts[i].filter(|_| self.view.open && self.view.fingers[i].down).map(|id| {
            let f = self.view.fingers[i];
            let (x, y) = crate::input::touch_units(f.x, f.y);
            (id, x, y)
        }))
    }
}

/// The player's choices now: touch mode's, and whether a pushed stick touches by itself.
fn mode() -> (dsconfig::touchpad_sticks::Mode, bool) {
    use dsconfig::touchpad_sticks::{Mode, SETTING};
    use dsconfig::advanced::TOUCHPAD_AUTO;
    static CACHE: Mutex<Option<(Instant, (Mode, bool))>> = Mutex::new(None);
    let now = Instant::now();
    let mut cache = CACHE.lock();
    if let Some((at, mode)) = *cache && now.saturating_duration_since(at) < Duration::from_millis(200) { return mode; }
    let file = crate::hdr::advanced_file();
    let mode = file.as_ref().and_then(|p| SETTING.chosen_in(p)).and_then(Mode::from_key).unwrap_or_default();
    let auto = file.as_ref().and_then(|p| TOUCHPAD_AUTO.chosen_in(p)).unwrap_or(TOUCHPAD_AUTO.automatic) == "on";
    let value = (mode, auto);
    *cache = Some((now, value));
    value
}

/// The player's combos that open touch mode and the menu (PriSm5 OS's choice), read once.
fn combos() -> (u32, u32) {
    use dsconfig::combo::Role;
    static COMBOS: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    *COMBOS.get_or_init(|| (Role::Touch.from_env().0, Role::Menu.from_env().0))
}

pub(crate) fn poll(phys: u32, sticks: [[i16; 2]; 2], connected: bool, has_touchpad: bool, system_ui: bool) -> Filter {
    let (hold, menu) = combos();
    let mut e = ENGINE.lock();
    let (mode, auto) = mode();
    (e.hold, e.menu, e.auto) = (hold, menu, auto);
    e.step(Instant::now(), phys, sticks, mode.enabled(has_touchpad) && !system_ui, connected)
}

/// Whether a pushed stick touches by itself, for the card's hints.
pub fn auto_touch() -> bool { ENGINE.lock().auto }

pub(crate) fn fingers() -> Option<[Option<(u32, u16, u16)>; 2]> {
    let e = ENGINE.lock();
    e.view.open.then(|| e.fingers())
}


pub(crate) fn suspend() {
    let mut e = ENGINE.lock();
    e.kept |= e.was & e.taken();
    e.cancelled = e.held_since.is_some() || e.view.open;
    e.held_since = None;
    e.close();
}

#[cfg(test)]
mod tests {
    use super::*;
    const ZERO: [[i16; 2]; 2] = [[0; 2]; 2];
    fn open(e: &mut Engine, t: Instant, extra: u32) {
        e.step(t, VIEW, ZERO, true, true);
        e.step(t + HOLD_TIME, VIEW | extra, ZERO, true, true);
        assert!(e.view.open);
    }

    #[test]
    fn short_select_clicks_once_but_a_hold_opens_without_a_click() {
        let t = Instant::now(); let mut e = Engine::new();
        let a = e.step(t, VIEW, ZERO, true, true);
        assert!(!a.click && a.suppress & VIEW != 0);
        let b = e.step(t + Duration::from_millis(299), 0, ZERO, true, true);
        assert!(b.click && !e.view.open);
        assert!(!e.step(t + HOLD_TIME, 0, ZERO, true, true).click);
        open(&mut e, t + Duration::from_secs(1), 0);
        assert!(!e.step(t + Duration::from_secs(2), 0, ZERO, true, true).click);
        assert!(!e.view.open);
    }

    #[test]
    fn two_fingers_keep_positions_and_get_new_ids_for_each_press() {
        let t = Instant::now(); let mut e = Engine::new();
        let both = bit(BINDINGS.touch[0]) | bit(BINDINGS.touch[1]);
        open(&mut e, t, both);
        assert_eq!(e.view.fingers, [Finger { x: 0.25, y: 0.5, down: true }, Finger { x: 0.75, y: 0.5, down: true }]);
        let first = e.fingers();
        assert_ne!(first[0].unwrap().0, first[1].unwrap().0);
        let t = t + HOLD_TIME;
        e.step(t + Duration::from_millis(50), VIEW | both, [[32767, 32767], [-32768, -32768]], true, true);
        let moved = e.view;
        e.step(t + Duration::from_millis(100), VIEW | both, ZERO, true, true);
        assert_eq!(e.view, moved, "released sticks hold positions");
        assert_eq!(e.fingers()[0].unwrap().0, first[0].unwrap().0);
        e.step(t + Duration::from_millis(150), VIEW, ZERO, true, true);
        assert!(e.fingers().iter().all(Option::is_none));
        e.step(t + Duration::from_millis(200), VIEW | both, ZERO, true, true);
        assert_ne!(e.fingers()[0].unwrap().0, first[0].unwrap().0);
        assert_ne!(e.fingers()[1].unwrap().0, first[1].unwrap().0);
    }

    #[test]
    fn finger_speed_is_independent_of_normal_and_slow_game_polling() {
        let t = Instant::now(); let mut fast = Engine::new(); let mut slow = Engine::new();
        open(&mut fast, t, 0); open(&mut slow, t, 0);
        let sticks = [[16000, 0], [0, 16000]];
        for i in 1..=20 { fast.step(t + HOLD_TIME + Duration::from_millis(50 * i), VIEW, sticks, true, true); }
        for i in 1..=5 { slow.step(t + HOLD_TIME + Duration::from_millis(200 * i), VIEW, sticks, true, true); }
        assert!((fast.view.fingers[0].x - slow.view.fingers[0].x).abs() < 0.00001);
        assert!((fast.view.fingers[1].y - slow.view.fingers[1].y).abs() < 0.00001);
    }

    #[test]
    fn a_diagonal_push_draws_a_diagonal() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        let from = e.view.fingers[0];
        e.step(t + HOLD_TIME + Duration::from_millis(200), VIEW, [[24000, -24000], [0, 0]], true, true);
        let (x, y) = (e.view.fingers[0].x - from.x, e.view.fingers[0].y - from.y);
        assert!(x > 0.05 && (x * 1920.0 - y * 943.0).abs() < 0.5, "{x} {y}");
    }

    #[test]
    fn auto_touch_draws_one_stroke_per_push_and_starts_each_in_the_middle() {
        let t = Instant::now(); let mut e = Engine::new(); e.auto = true; open(&mut e, t, 0);
        let at = |ms: u64| t + HOLD_TIME + Duration::from_millis(ms);
        let right = [[32767, 0], [0, 0]];
        assert_eq!(e.fingers(), [None; 2], "sticks at rest touch nothing");
        e.step(at(50), VIEW, right, true, true);
        let first = e.fingers()[0].unwrap();
        assert_eq!((e.view.fingers[0].x, e.view.fingers[0].y), (0.5, 0.5));
        assert_eq!(e.fingers()[1], None, "the other stick rests");
        e.step(at(150), VIEW, right, true, true);
        assert!(e.view.fingers[0].x > 0.55);
        // Through the middle on the way to another direction: the same touch.
        e.step(at(200), VIEW, ZERO, true, true);
        assert_eq!(e.fingers()[0].unwrap().0, first.0);
        e.step(at(260), VIEW, [[0, -32767], [0, 0]], true, true);
        assert_eq!(e.fingers()[0].unwrap().0, first.0);
        assert!(e.view.fingers[0].y > 0.5);
        // At rest: lifted. The next push is a new touch, from the middle again.
        e.step(at(260) + LIFT, VIEW, ZERO, true, true);
        assert_eq!(e.fingers()[0], None);
        e.step(at(600), VIEW, right, true, true);
        assert_ne!(e.fingers()[0].unwrap().0, first.0);
        assert_eq!((e.view.fingers[0].x, e.view.fingers[0].y), (0.5, 0.5));
        // Both sticks: each finger over its own half.
        e.step(at(1000), VIEW, ZERO, true, true);
        e.step(at(1100), VIEW, [[32767, 0], [-32767, 0]], true, true);
        assert_eq!(e.view.fingers.map(|f| (f.x, f.down)), [(0.25, true), (0.75, true)]);
        // Let go of View while drawing: closed and lifted.
        e.step(at(1150), 0, right, true, true);
        assert_eq!(e.fingers(), [None; 2]);
    }

    #[test]
    fn without_auto_touch_a_pushed_stick_only_moves_its_finger() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        e.step(t + HOLD_TIME + Duration::from_millis(100), VIEW, [[32767, 0], [0, 0]], true, true);
        assert!(e.view.fingers[0].x > 0.25);
        assert_eq!(e.fingers(), [None; 2]);
    }

    #[test]
    fn fingers_clamp_to_all_four_edges() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        for i in 1..=20 { e.step(t + HOLD_TIME + Duration::from_millis(i * 100), VIEW, [[-32768, 32767], [32767, -32768]], true, true); }
        assert_eq!((e.view.fingers[0].x, e.view.fingers[0].y), (0.0, 0.0));
        assert_eq!((e.view.fingers[1].x, e.view.fingers[1].y), (1.0, 1.0));
    }

    #[test]
    fn held_touch_buttons_and_sticks_stay_suppressed_until_release() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        let touch = controls();
        let axes = [[16000, 0], [0, -20000]];
        e.step(t + HOLD_TIME, VIEW | touch, axes, true, true);
        let closed = e.step(t + Duration::from_secs(1), touch, axes, true, true);
        assert!(!e.view.open && e.fingers() == [None; 2]);
        assert_eq!(closed.suppress & touch, touch);
        assert_eq!(closed.sticks, ZERO);
        let held = e.step(t + Duration::from_secs(2), touch, axes, true, true);
        assert_eq!(held.sticks, ZERO);
        e.step(t + Duration::from_secs(3), 0, ZERO, true, true);
        let fresh = e.step(t + Duration::from_secs(4), touch, axes, true, true);
        assert_eq!(fresh.suppress & touch, 0);
        assert_eq!(fresh.sticks, axes);
    }

    #[test]
    fn select_start_closes_immediately_and_does_not_reopen_until_select_is_released() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, bit(BINDINGS.touch[0]));
        let combo = VIEW_MENU;
        e.step(t + Duration::from_millis(301), combo, ZERO, true, true);
        assert!(!e.view.open && e.fingers() == [None; 2]);
        e.step(t + Duration::from_secs(2), VIEW, ZERO, true, true);
        assert!(!e.view.open);
        assert!(!e.step(t + Duration::from_secs(3), 0, ZERO, true, true).click);
        open(&mut e, t + Duration::from_secs(4), 0);
    }

    #[test]
    fn a_dpad_press_finishes_one_swipe_without_restarting_while_held() {
        let t = Instant::now();
        for dir in 0..4 {
            let mut e = Engine::new(); open(&mut e, t, 0);
            let held = VIEW | bit(BINDINGS.swipe[dir]);
            e.step(t + HOLD_TIME, held, ZERO, true, true);
            let start = e.fingers()[0].unwrap();
            e.step(t + HOLD_TIME + Duration::from_millis(300), held, ZERO, true, true);
            let end = e.fingers()[0].unwrap();
            assert_eq!(start.0, end.0);
            match dir { 0 => assert!(end.2 < start.2), 1 => assert!(end.2 > start.2), 2 => assert!(end.1 < start.1), _ => assert!(end.1 > start.1) }
            e.step(t + HOLD_TIME + Duration::from_millis(400), held, ZERO, true, true);
            assert_eq!(e.fingers()[0], None);
            e.step(t + Duration::from_secs(2), held, ZERO, true, true);
            assert_eq!(e.fingers()[0], None);
        }
    }

    #[test]
    fn click_becomes_touchpad_without_cross_and_unrelated_buttons_are_allowed() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        let phys = VIEW | bit(BINDINGS.click) | bit(1);
        let f = e.step(t + HOLD_TIME, phys, ZERO, true, true);
        assert!(f.click);
        assert_eq!(phys & !f.suppress, bit(1));
    }

    #[test]
    fn disabling_or_disconnecting_lifts_fingers_without_synthesizing_clicks() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, bit(BINDINGS.touch[1]));
        assert!(!e.step(t + HOLD_TIME, VIEW, ZERO, false, true).click);
        assert!(!e.view.open);
        assert!(!e.step(t + Duration::from_secs(1), 0, ZERO, true, true).click);
        open(&mut e, t + Duration::from_secs(2), 0);
        e.step(t + Duration::from_secs(3), 0, ZERO, true, false);
        assert!(!e.view.open && e.fingers() == [None; 2]);
    }

    #[test]
    fn a_recorded_combo_reaches_the_game_until_it_opens_and_never_clicks() {
        let combo = dsconfig::combo::Combo::of(&["l1", "r1"]).0;
        let t = Instant::now(); let mut e = Engine::new(); e.hold = combo;
        // View is the game's again, and one button of the combo does nothing.
        assert_eq!(e.step(t, VIEW | bit(4), ZERO, true, true).suppress, 0);
        let t = t + Duration::from_secs(1);
        assert_eq!(e.step(t, combo, ZERO, true, true).suppress, 0);
        let tap = e.step(t + Duration::from_millis(200), 0, ZERO, true, true);
        assert!(!tap.click && !e.view.open);
        let t = t + Duration::from_secs(1);
        e.step(t, combo, ZERO, true, true);
        let held = e.step(t + HOLD_TIME, combo, ZERO, true, true);
        assert!(e.view.open && held.suppress & combo == combo);
        // Letting go of one closes it; the other stays kept back until it is let go.
        let one = e.step(t + Duration::from_secs(1), bit(4), ZERO, true, true);
        assert!(!e.view.open && !one.click && one.suppress & bit(4) != 0);
        e.step(t + Duration::from_secs(2), 0, ZERO, true, true);
        assert_eq!(e.step(t + Duration::from_secs(3), bit(4), ZERO, true, true).suppress, 0);
    }
}
