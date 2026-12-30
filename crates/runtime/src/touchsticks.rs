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

use std::time::{Duration, Instant};

/// Physical PAD_BUTTONS indices. All touch-mode bindings live here.
pub struct Bindings {
    pub hold: usize,
    pub menu: usize,
    pub touch: [usize; 2],
    pub swipe: [usize; 4], // up, down, left, right
    pub click: usize,
}
pub const BINDINGS: Bindings = Bindings {
    hold: crate::input::PAD_VIEW, menu: 11, touch: [crate::input::PAD_LT, crate::input::PAD_RT],
    swipe: [12, 13, 14, 15], click: 0,
};
pub const HOLD_TIME: Duration = Duration::from_millis(300);
const DEADZONE: i32 = 8000;
const CONTACTS: u32 = 1 << 30;
const fn bit(i: usize) -> u32 { 1 << i }
const fn controls() -> u32 {
    bit(BINDINGS.hold) | bit(BINDINGS.click) | bit(BINDINGS.touch[0]) | bit(BINDINGS.touch[1])
        | bit(BINDINGS.swipe[0]) | bit(BINDINGS.swipe[1]) | bit(BINDINGS.swipe[2]) | bit(BINDINGS.swipe[3])
}

pub(crate) struct Filter {
    pub suppress: u32,
    pub sticks: [[i16; 2]; 2],
    pub suppress_sticks: [bool; 2],
    pub click: bool,
}

struct Engine {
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
        Self { view: State::CLOSED, positions: [[0.25, 0.5], [0.75, 0.5]],
            contacts: [None; 2], manual: [None; 2], next: 0, held_since: None, cancelled: false,
            last: None, was: 0, kept: 0, stick_kept: [false; 2], swipe: None }
    }

    fn contact(&mut self) -> u32 {
        self.next = self.next.wrapping_add(1) & (CONTACTS - 1);
        CONTACTS | self.next
    }

    fn close(&mut self) {
        self.view.open = false;
        self.view.fingers.iter_mut().for_each(|f| f.down = false);
        self.contacts = [None; 2];
        self.manual = [None; 2];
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
        let held = phys & bit(BINDINGS.hold) != 0;
        let combo = held && phys & bit(BINDINGS.menu) != 0;
        let mut click = false;
        if !connected {
            self.close(); self.held_since = None; self.cancelled = false;
            self.kept = 0; self.stick_kept = [false; 2]; self.was = 0;
        } else if !enabled {
            if self.view.open || self.held_since.is_some() { self.kept |= phys & controls(); }
            self.close(); self.held_since = None;
            // A disabled setting or system UI cannot reopen a hold already in progress.
            self.cancelled = held;
        } else if combo {
            self.kept |= phys & (controls() | bit(BINDINGS.menu));
            self.close(); self.held_since = None; self.cancelled = true;
        } else if held {
            self.kept |= bit(BINDINGS.hold);
            if !self.cancelled {
                let since = *self.held_since.get_or_insert(now);
                if !self.view.open && now.saturating_duration_since(since) >= HOLD_TIME {
                    self.positions = [[0.25, 0.5], [0.75, 0.5]];
                    self.view.open = true;
                }
            }
        } else {
            if let Some(since) = self.held_since.take() {
                click = !self.view.open && !self.cancelled && now.saturating_duration_since(since) < HOLD_TIME;
            }
            self.close(); self.cancelled = false;
        }
        if self.view.open {
            self.kept |= phys & controls();
            self.stick_kept = [true; 2];
            let velocity = |v: i16| {
                let v = v as i32;
                let speed = ((v.abs() - DEADZONE).max(0) as f32 / (32767 - DEADZONE) as f32).min(1.0);
                speed * v.signum() as f32
            };
            for i in 0..2 {
                self.positions[i][0] = (self.positions[i][0] + velocity(sticks[i][0]) * dt).clamp(0.0, 1.0);
                self.positions[i][1] = (self.positions[i][1] - velocity(sticks[i][1]) * dt).clamp(0.0, 1.0);
                let down = phys & bit(BINDINGS.touch[i]) != 0;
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
        Filter { suppress: self.kept | if self.view.open { controls() } else { 0 }, sticks: output, suppress_sticks: self.stick_kept, click }
    }

    fn fingers(&self) -> [Option<(u32, u16, u16)>; 2] {
        std::array::from_fn(|i| self.contacts[i].filter(|_| self.view.open && self.view.fingers[i].down).map(|id| {
            let f = self.view.fingers[i];
            let (x, y) = crate::input::touch_units(f.x, f.y);
            (id, x, y)
        }))
    }
}

fn mode() -> dsconfig::touchpad_sticks::Mode {
    use dsconfig::touchpad_sticks::{Mode, SETTING};
    static CACHE: Mutex<Option<(Instant, Mode)>> = Mutex::new(None);
    let now = Instant::now();
    let mut cache = CACHE.lock();
    if let Some((at, mode)) = *cache && now.saturating_duration_since(at) < Duration::from_millis(200) { return mode; }
    let value = crate::hdr::advanced_file().and_then(|p| SETTING.chosen_in(&p)).and_then(Mode::from_key).unwrap_or_default();
    *cache = Some((now, value));
    value
}

pub(crate) fn poll(phys: u32, sticks: [[i16; 2]; 2], connected: bool, has_touchpad: bool, system_ui: bool) -> Filter {
    ENGINE.lock().step(Instant::now(), phys, sticks, mode().enabled(has_touchpad) && !system_ui, connected)
}

pub(crate) fn fingers() -> Option<[Option<(u32, u16, u16)>; 2]> {
    let e = ENGINE.lock();
    e.view.open.then(|| e.fingers())
}


pub(crate) fn suspend() {
    let mut e = ENGINE.lock();
    e.kept |= e.was & controls();
    e.cancelled = e.held_since.is_some() || e.view.open;
    e.held_since = None;
    e.close();
}

#[cfg(test)]
mod tests {
    use super::*;
    const ZERO: [[i16; 2]; 2] = [[0; 2]; 2];
    fn open(e: &mut Engine, t: Instant, extra: u32) {
        e.step(t, bit(BINDINGS.hold), ZERO, true, true);
        e.step(t + HOLD_TIME, bit(BINDINGS.hold) | extra, ZERO, true, true);
        assert!(e.view.open);
    }

    #[test]
    fn short_select_clicks_once_but_a_hold_opens_without_a_click() {
        let t = Instant::now(); let mut e = Engine::new();
        let a = e.step(t, bit(BINDINGS.hold), ZERO, true, true);
        assert!(!a.click && a.suppress & bit(BINDINGS.hold) != 0);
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
        e.step(t + Duration::from_millis(50), bit(BINDINGS.hold) | both, [[32767, 32767], [-32768, -32768]], true, true);
        let moved = e.view;
        e.step(t + Duration::from_millis(100), bit(BINDINGS.hold) | both, ZERO, true, true);
        assert_eq!(e.view, moved, "released sticks hold positions");
        assert_eq!(e.fingers()[0].unwrap().0, first[0].unwrap().0);
        e.step(t + Duration::from_millis(150), bit(BINDINGS.hold), ZERO, true, true);
        assert!(e.fingers().iter().all(Option::is_none));
        e.step(t + Duration::from_millis(200), bit(BINDINGS.hold) | both, ZERO, true, true);
        assert_ne!(e.fingers()[0].unwrap().0, first[0].unwrap().0);
        assert_ne!(e.fingers()[1].unwrap().0, first[1].unwrap().0);
    }

    #[test]
    fn finger_speed_is_independent_of_normal_and_slow_game_polling() {
        let t = Instant::now(); let mut fast = Engine::new(); let mut slow = Engine::new();
        open(&mut fast, t, 0); open(&mut slow, t, 0);
        let sticks = [[16000, 0], [0, 16000]];
        for i in 1..=20 { fast.step(t + HOLD_TIME + Duration::from_millis(50 * i), bit(BINDINGS.hold), sticks, true, true); }
        for i in 1..=5 { slow.step(t + HOLD_TIME + Duration::from_millis(200 * i), bit(BINDINGS.hold), sticks, true, true); }
        assert!((fast.view.fingers[0].x - slow.view.fingers[0].x).abs() < 0.00001);
        assert!((fast.view.fingers[1].y - slow.view.fingers[1].y).abs() < 0.00001);
    }

    #[test]
    fn fingers_clamp_to_all_four_edges() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        for i in 1..=20 { e.step(t + HOLD_TIME + Duration::from_millis(i * 100), bit(BINDINGS.hold), [[-32768, 32767], [32767, -32768]], true, true); }
        assert_eq!((e.view.fingers[0].x, e.view.fingers[0].y), (0.0, 0.0));
        assert_eq!((e.view.fingers[1].x, e.view.fingers[1].y), (1.0, 1.0));
    }

    #[test]
    fn held_touch_buttons_and_sticks_stay_suppressed_until_release() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, 0);
        let touch = controls() & !bit(BINDINGS.hold);
        let axes = [[16000, 0], [0, -20000]];
        e.step(t + HOLD_TIME, bit(BINDINGS.hold) | touch, axes, true, true);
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
        let combo = bit(BINDINGS.hold) | bit(BINDINGS.menu);
        e.step(t + Duration::from_millis(301), combo, ZERO, true, true);
        assert!(!e.view.open && e.fingers() == [None; 2]);
        e.step(t + Duration::from_secs(2), bit(BINDINGS.hold), ZERO, true, true);
        assert!(!e.view.open);
        assert!(!e.step(t + Duration::from_secs(3), 0, ZERO, true, true).click);
        open(&mut e, t + Duration::from_secs(4), 0);
    }

    #[test]
    fn a_dpad_press_finishes_one_swipe_without_restarting_while_held() {
        let t = Instant::now();
        for dir in 0..4 {
            let mut e = Engine::new(); open(&mut e, t, 0);
            let held = bit(BINDINGS.hold) | bit(BINDINGS.swipe[dir]);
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
        let phys = bit(BINDINGS.hold) | bit(BINDINGS.click) | bit(1);
        let f = e.step(t + HOLD_TIME, phys, ZERO, true, true);
        assert!(f.click);
        assert_eq!(phys & !f.suppress, bit(1));
    }

    #[test]
    fn disabling_or_disconnecting_lifts_fingers_without_synthesizing_clicks() {
        let t = Instant::now(); let mut e = Engine::new(); open(&mut e, t, bit(BINDINGS.touch[1]));
        assert!(!e.step(t + HOLD_TIME, bit(BINDINGS.hold), ZERO, false, true).click);
        assert!(!e.view.open);
        assert!(!e.step(t + Duration::from_secs(1), 0, ZERO, true, true).click);
        open(&mut e, t + Duration::from_secs(2), 0);
        e.step(t + Duration::from_secs(3), 0, ZERO, true, false);
        assert!(!e.view.open && e.fingers() == [None; 2]);
    }
}
