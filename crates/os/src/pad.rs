//! Controllers, read through SDL3 on a thread of their own (the same mappings the game uses), as
//! the home screen's moves. While a game runs the controllers are let go (`Pad::pause`), so the
//! game alone reads them and nothing here answers its presses.
//!
//! The controller last used is also kept as it is (`Live`: its buttons, sticks and triggers) for
//! the Controller page's test and its combo recording; while that page watches (`Pad::watch`),
//! every change repaints the window.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Left,
    Right,
    Up,
    Down,
    /// Cross (A): play, choose.
    Accept,
    /// Circle (B): back.
    Back,
    /// Triangle (Y): the game's options.
    Options,
    /// Options / Menu (Start): Settings.
    Menu,
    /// L1 and R1: Settings' tab before and after; elsewhere Left and Right.
    PrevTab,
    NextTab,
}

/// The controller last used, as it is now.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Live {
    pub name: String,
    /// A PlayStation controller (its buttons named as it names them).
    pub playstation: bool,
    /// It has a touch pad.
    pub touchpad: bool,
    /// The buttons held (bits of `dsconfig::combo::BUTTONS`; a trigger from 30 of 255).
    pub buttons: u32,
    /// The PS / Guide button held.
    pub guide: bool,
    /// The sticks, -1 to 1, y down; the triggers, 0 to 1.
    pub left: (f32, f32),
    pub right: (f32, f32),
    pub l2: f32,
    pub r2: f32,
}

pub struct Pad {
    pub rx: mpsc::Receiver<Action>,
    /// The controller last used (None: none yet).
    pub live: Arc<std::sync::Mutex<Option<Live>>>,
    watching: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    /// Controllers connected (shown in the top bar).
    pub connected: Arc<std::sync::atomic::AtomicUsize>,
}

impl Pad {
    /// Lets go of the controllers (a game starts) or takes them again (it ended).
    pub fn pause(&self, on: bool) {
        self.paused.store(on, Ordering::SeqCst);
    }

    /// Every change of the controller repaints the window while `on` (the Controller page).
    pub fn watch(&self, on: bool) {
        self.watching.store(on, Ordering::Relaxed);
    }

    /// The controller last used, as it is now.
    pub fn live(&self) -> Option<Live> {
        self.live.lock().ok().and_then(|l| l.clone())
    }
}

/// A trigger counts as held from this (of 32767: 30 of 255).
const TRIGGER: i16 = 3855;

/// A held direction repeats after this, then every `REPEAT`.
const FIRST_REPEAT: Duration = Duration::from_millis(380);
const REPEAT: Duration = Duration::from_millis(130);
/// A stick counts as pushed past this (of 32767), and let go under `RELEASE`.
const PUSH: i16 = 20000;
const RELEASE: i16 = 12000;

pub fn start(wake: impl Fn() + Send + 'static) -> Pad {
    let (tx, rx) = mpsc::channel();
    let paused = Arc::new(AtomicBool::new(false));
    let connected = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let live = Arc::new(std::sync::Mutex::new(None));
    let watching = Arc::new(AtomicBool::new(false));
    let (p2, c2, l2, w2) = (paused.clone(), connected.clone(), live.clone(), watching.clone());
    std::thread::Builder::new()
        .name("pad".into())
        .spawn(move || run(tx, p2, c2, l2, w2, wake))
        .expect("pad thread");
    Pad { rx, live, watching, paused, connected }
}

/// A button's bit in `dsconfig::combo::BUTTONS` (None: not one a combo can have).
fn bit(b: sdl3::gamepad::Button) -> Option<u32> {
    use sdl3::gamepad::Button::*;
    let i = match b {
        South => 0,
        East => 1,
        West => 2,
        North => 3,
        LeftShoulder => 4,
        RightShoulder => 5,
        LeftStick => 8,
        RightStick => 9,
        Back => 10,
        Start => 11,
        DPadUp => 12,
        DPadDown => 13,
        DPadLeft => 14,
        DPadRight => 15,
        _ => return None,
    };
    Some(1 << i)
}

fn run(tx: mpsc::Sender<Action>, paused: Arc<AtomicBool>, connected: Arc<std::sync::atomic::AtomicUsize>, live: Arc<std::sync::Mutex<Option<Live>>>, watching: Arc<AtomicBool>, wake: impl Fn()) {
    use sdl3::event::Event;
    use sdl3::gamepad::{Axis, Button};
    use std::collections::HashMap;
    // (Presses while the window is not the focused one: SDL has no window of its own here.)
    sdl3::hint::set("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1");
    loop {
        if paused.load(Ordering::SeqCst) {
            connected.store(0, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(200));
            continue;
        }
        let Ok(sdl) = sdl3::init() else { return };
        let (Ok(gamepads), Ok(mut pump)) = (sdl.gamepad(), sdl.event_pump()) else { return };
        let mut pads: HashMap<_, sdl3::gamepad::Gamepad> = HashMap::new();
        // The direction held (from the d-pad or the left stick) and when it repeats next.
        let mut held: Option<(Action, Instant)> = None;
        let (mut sx, mut sy) = (0i16, 0i16);
        let send = |a: Action| {
            let ok = tx.send(a).is_ok();
            wake();
            ok
        };
        while !paused.load(Ordering::SeqCst) {
            // (One event a turn: a stick that never rests sends them without a pause, and a held
            // direction repeats all the same.)
            if let Some(ev) = pump.wait_event_timeout(Duration::from_millis(30)) {
                // (The controller as it is now: the one this event is from.)
                let from = match &ev {
                    Event::GamepadButtonDown { which, .. } | Event::GamepadButtonUp { which, .. } | Event::GamepadAxisMotion { which, .. } => Some(*which),
                    _ => None,
                };
                if let Some(which) = from {
                    let mut l = live.lock().unwrap_or_else(|e| e.into_inner());
                    let was = l.clone();
                    let mut now = l.take().filter(|x: &Live| pads.get(&which).is_some_and(|p| p.name().unwrap_or_default() == x.name)).unwrap_or_else(|| {
                        let p = pads.get(&which);
                        Live {
                            name: p.and_then(|p| p.name()).unwrap_or_default(),
                            playstation: p.is_some_and(|p| matches!(p.r#type(), sdl3::gamepad::GamepadType::PS3 | sdl3::gamepad::GamepadType::PS4 | sdl3::gamepad::GamepadType::PS5)),
                            touchpad: p.is_some_and(|p| p.touchpads_count() > 0),
                            ..Live::default()
                        }
                    });
                    let f = |v: i16| (v as f32 / 32767.0).clamp(-1.0, 1.0);
                    match &ev {
                        Event::GamepadButtonDown { button: Button::Guide, .. } => now.guide = true,
                        Event::GamepadButtonUp { button: Button::Guide, .. } => now.guide = false,
                        Event::GamepadButtonDown { button, .. } => now.buttons |= bit(*button).unwrap_or(0),
                        Event::GamepadButtonUp { button, .. } => now.buttons &= !bit(*button).unwrap_or(0),
                        Event::GamepadAxisMotion { axis, value, .. } => match axis {
                            Axis::LeftX => now.left.0 = f(*value),
                            Axis::LeftY => now.left.1 = f(*value),
                            Axis::RightX => now.right.0 = f(*value),
                            Axis::RightY => now.right.1 = f(*value),
                            Axis::TriggerLeft | Axis::TriggerRight => {
                                let (t, b) = if *axis == Axis::TriggerLeft { (&mut now.l2, 1 << 6) } else { (&mut now.r2, 1 << 7) };
                                *t = f(*value).max(0.0);
                                if *value >= TRIGGER { now.buttons |= b } else { now.buttons &= !b }
                            }
                        },
                        _ => {}
                    }
                    let changed = was.as_ref() != Some(&now);
                    *l = Some(now);
                    drop(l);
                    if changed && watching.load(Ordering::Relaxed) {
                        wake();
                    }
                }
                let a = match ev {
                    Event::GamepadAdded { which, .. } => {
                        if let Ok(p) = gamepads.open(which) {
                            pads.insert(which, p);
                        }
                        None
                    }
                    Event::GamepadRemoved { which, .. } => {
                        pads.remove(&which);
                        if pads.is_empty() {
                            *live.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        }
                        None
                    }
                    Event::GamepadButtonDown { button, .. } => match button {
                        // (L1 and R1 change Settings' tab; elsewhere they step as Left and Right do.)
                        Button::DPadLeft => Some(Action::Left),
                        Button::DPadRight => Some(Action::Right),
                        Button::LeftShoulder => Some(Action::PrevTab),
                        Button::RightShoulder => Some(Action::NextTab),
                        Button::DPadUp => Some(Action::Up),
                        Button::DPadDown => Some(Action::Down),
                        Button::South => Some(Action::Accept),
                        Button::East => Some(Action::Back),
                        Button::North => Some(Action::Options),
                        Button::Start => Some(Action::Menu),
                        _ => None,
                    },
                    Event::GamepadButtonUp {
                        button: Button::DPadLeft | Button::DPadRight | Button::DPadUp | Button::DPadDown | Button::LeftShoulder | Button::RightShoulder,
                        ..
                    } => {
                        held = None;
                        None
                    }
                    Event::GamepadAxisMotion { axis: Axis::LeftX, value, .. } => {
                        sx = value;
                        stick(sx, sy, &mut held)
                    }
                    Event::GamepadAxisMotion { axis: Axis::LeftY, value, .. } => {
                        sy = value;
                        stick(sx, sy, &mut held)
                    }
                    _ => None,
                };
                if let Some(a) = a {
                    if matches!(a, Action::Left | Action::Right | Action::Up | Action::Down) && held.is_none_or(|(h, _)| h != a) {
                        held = Some((a, Instant::now() + FIRST_REPEAT));
                    }
                    if !send(a) {
                        return;
                    }
                }
            }
            connected.store(pads.len(), Ordering::Relaxed);
            if let Some((a, at)) = held {
                if Instant::now() >= at {
                    held = Some((a, Instant::now() + REPEAT));
                    if !send(a) {
                        return;
                    }
                }
            }
        }
        // (A game starts: every controller and SDL itself closed until it ends.)
        drop(pads);
        drop(pump);
        drop(gamepads);
        drop(sdl);
    }
}

/// The left stick's direction as a new press (None while it stays in the same direction or is
/// let go; letting go ends a held direction).
fn stick(x: i16, y: i16, held: &mut Option<(Action, Instant)>) -> Option<Action> {
    let dir = if x.unsigned_abs() >= y.unsigned_abs() {
        if x >= PUSH { Some(Action::Right) } else if x <= -PUSH { Some(Action::Left) } else { None }
    } else if y >= PUSH {
        Some(Action::Down)
    } else if y <= -PUSH {
        Some(Action::Up)
    } else {
        None
    };
    match dir {
        Some(d) if held.is_some_and(|(h, _)| h == d) => None,
        Some(d) => Some(d),
        None => {
            if x.unsigned_abs() < RELEASE as u16 && y.unsigned_abs() < RELEASE as u16 {
                *held = None;
            }
            None
        }
    }
}
