//! Controllers, read through SDL3 on a thread of their own (the same mappings the game uses), as
//! the home screen's moves. While a game runs the controllers are let go (`Pad::pause`), so the
//! game alone reads them and nothing here answers its presses.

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
}

pub struct Pad {
    pub rx: mpsc::Receiver<Action>,
    paused: Arc<AtomicBool>,
    /// Controllers connected (shown in the top bar).
    pub connected: Arc<std::sync::atomic::AtomicUsize>,
}

impl Pad {
    /// Lets go of the controllers (a game starts) or takes them again (it ended).
    pub fn pause(&self, on: bool) {
        self.paused.store(on, Ordering::SeqCst);
    }
}

/// A held direction repeats after this, then every `REPEAT`.
const FIRST_REPEAT: Duration = Duration::from_millis(380);
const REPEAT: Duration = Duration::from_millis(130);
/// A stick counts as pushed past this (of 32767), and let go under `RELEASE`.
const PUSH: i16 = 20000;
const RELEASE: i16 = 12000;

#[cfg(not(windows))]
pub fn start(wake: impl Fn() + Send + 'static) -> Pad {
    let (tx, rx) = mpsc::channel();
    let paused = Arc::new(AtomicBool::new(false));
    let connected = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (p2, c2) = (paused.clone(), connected.clone());
    std::thread::Builder::new()
        .name("pad".into())
        .spawn(move || run(tx, p2, c2, wake))
        .expect("pad thread");
    Pad { rx, paused, connected }
}

#[cfg(windows)]
pub fn start(_wake: impl Fn() + Send + 'static) -> Pad {
    let (_tx, rx) = mpsc::channel();
    Pad { rx, paused: Arc::new(AtomicBool::new(false)), connected: Arc::new(std::sync::atomic::AtomicUsize::new(0)) }
}

#[cfg(not(windows))]
fn run(tx: mpsc::Sender<Action>, paused: Arc<AtomicBool>, connected: Arc<std::sync::atomic::AtomicUsize>, wake: impl Fn()) {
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
        let mut pads = HashMap::new();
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
                let a = match ev {
                    Event::GamepadAdded { which, .. } => {
                        if let Ok(p) = gamepads.open(which) {
                            pads.insert(which, p);
                        }
                        None
                    }
                    Event::GamepadRemoved { which, .. } => {
                        pads.remove(&which);
                        None
                    }
                    Event::GamepadButtonDown { button, .. } => match button {
                        Button::DPadLeft => Some(Action::Left),
                        Button::DPadRight => Some(Action::Right),
                        Button::DPadUp => Some(Action::Up),
                        Button::DPadDown => Some(Action::Down),
                        Button::South => Some(Action::Accept),
                        Button::East => Some(Action::Back),
                        Button::North => Some(Action::Options),
                        Button::Start => Some(Action::Menu),
                        _ => None,
                    },
                    Event::GamepadButtonUp { button: Button::DPadLeft | Button::DPadRight | Button::DPadUp | Button::DPadDown, .. } => {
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
#[cfg(not(windows))]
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
