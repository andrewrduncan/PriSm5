//! Host input aggregation for the PS5 pad: an XInput controller (each button
//! on the PS5 pad's button in its place unless the layout remaps it), the
//! output window's keyboard in a Dark Souls III-style PC layout, and a
//! scripted timeline for reproducible runs.
//!
//! Keyboard (`Layout`, window focused): the layout is read from
//! local-data/controls.txt, written with the defaults (`DEFAULT_LAYOUT`) on
//! first start; each line binds a key (optionally with Shift+, Ctrl+ or Alt+)
//! to a pad button, a stick direction or `walk`. A binding with modifiers wins
//! over the plain one of the same key while its modifiers are held
//! (Shift+Right = R1 instead of Right = d-pad right).
//!
//! The mouse is not the game's (2026-12-11: a game that does not read a mouse
//! itself gets none). Files written before keep loading: their mouse bindings
//! and mouse look settings are read past (`RETIRED_INPUTS`).
//!
//! Scripted input (`DS_INPUT`): `flip:buttons[:hold]` entries separated by
//! `;`, e.g. `DS_INPUT=700:cross;760:down:3;800:cross`. `buttons` joins names
//! with `+` (cross, circle, square, triangle, up, down, left, right, l1, r1,
//! l2, r2, l3, r3, options, touchpad, ls_up/down/left/right,
//! rs_up/down/left/right). Each press lasts `hold` GPU flips (default 6).

use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};
use crate::platform::controller::{XINPUT_GAMEPAD, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState, XInputSetState};

#[path = "input_state.rs"]
mod state;
pub use state::*;
#[path = "input_rec.rs"]
pub mod rec;

/// The pad's buttons as XInput reports them (an Xbox controller's names): the layout file's
/// name (`PadA = cross`), the menu's, and the XInput button bit (0: a trigger).
pub const PAD_BUTTONS: &[(&str, &str, u16)] = &[
    ("PadA", "A", 0x1000),
    ("PadB", "B", 0x2000),
    ("PadX", "X", 0x4000),
    ("PadY", "Y", 0x8000),
    ("PadLB", "LB", 0x0100),
    ("PadRB", "RB", 0x0200),
    ("PadLT", "LT", 0),
    ("PadRT", "RT", 0),
    ("PadLS", "LS", 0x0040),
    ("PadRS", "RS", 0x0080),
    ("PadView", "View", 0x0020),
    ("PadMenu", "Menu", 0x0010),
    ("PadUp", "D-pad Up", 0x0001),
    ("PadDown", "D-pad Down", 0x0002),
    ("PadLeft", "D-pad Left", 0x0004),
    ("PadRight", "D-pad Right", 0x0008),
];
pub const PAD_LT: usize = 6;
pub const PAD_RT: usize = 7;
/// Each pad button's target unless the layout remaps it: the PS5 pad's button in its place.
pub const PAD_DEFAULT: [u32; 16] = [BTN_CROSS, BTN_CIRCLE, BTN_SQUARE, BTN_TRIANGLE, BTN_L1, BTN_R1, BTN_L2, BTN_R2, BTN_L3, BTN_R3, TOUCHPAD_L, BTN_OPTIONS, BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT];

/// A button target's bit (`cross`, `up`, ...; None for stick directions and unknown names).
pub fn button_bit(target: &str) -> Option<u32> {
    parse_name(target)?.ok()
}

/// A pad button's place in `PAD_BUTTONS` by its layout file name.
fn pad_index(name: &str) -> Option<usize> {
    PAD_BUTTONS.iter().position(|(n, _, _)| n.eq_ignore_ascii_case(name.trim()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stick {
    LUp,
    LDown,
    LLeft,
    LRight,
    RUp,
    RDown,
    RLeft,
    RRight,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    flip: u64,
    hold: u64,
    buttons: u32,
    sticks: Vec<Stick>,
}

fn parse_name(n: &str) -> Option<Result<u32, Stick>> {
    Some(match n {
        "cross" | "x" => Ok(BTN_CROSS),
        "circle" | "o" => Ok(BTN_CIRCLE),
        "square" => Ok(BTN_SQUARE),
        "triangle" => Ok(BTN_TRIANGLE),
        "up" => Ok(BTN_UP),
        "down" => Ok(BTN_DOWN),
        "left" => Ok(BTN_LEFT),
        "right" => Ok(BTN_RIGHT),
        "l1" => Ok(BTN_L1),
        "r1" => Ok(BTN_R1),
        "l2" => Ok(BTN_L2),
        "r2" => Ok(BTN_R2),
        "l3" => Ok(BTN_L3),
        "r3" => Ok(BTN_R3),
        "options" | "start" => Ok(BTN_OPTIONS),
        "touchpad" | "touchpad_l" => Ok(TOUCHPAD_L),
        "touchpad_r" => Ok(TOUCHPAD_R),
        "shake" => Ok(SHAKE),
        "ls_up" => Err(Stick::LUp),
        "ls_down" => Err(Stick::LDown),
        "ls_left" => Err(Stick::LLeft),
        "ls_right" => Err(Stick::LRight),
        "rs_up" => Err(Stick::RUp),
        "rs_down" => Err(Stick::RDown),
        "rs_left" => Err(Stick::RLeft),
        "rs_right" => Err(Stick::RRight),
        _ => return None,
    })
}

fn parse_script(s: &str) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    for entry in s.split(';').map(str::trim).filter(|e| !e.is_empty()) {
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() < 2 || parts.len() > 3 {
            return Err(format!("bad entry '{entry}' (want flip:buttons[:hold])"));
        }
        let flip = parts[0].trim().parse::<u64>().map_err(|_| format!("bad flip in '{entry}'"))?;
        let hold = match parts.get(2) {
            Some(h) => h.trim().parse::<u64>().map_err(|_| format!("bad hold in '{entry}'"))?.max(1),
            None => 6,
        };
        let mut step = Step { flip, hold, buttons: 0, sticks: Vec::new() };
        for name in parts[1].split('+').map(|n| n.trim().to_ascii_lowercase()) {
            match parse_name(&name) {
                Some(Ok(b)) => step.buttons |= b,
                Some(Err(st)) => step.sticks.push(st),
                None => return Err(format!("unknown button '{name}' in '{entry}'")),
            }
        }
        steps.push(step);
    }
    Ok(steps)
}

fn script() -> &'static [Step] {
    static SCRIPT: OnceLock<Vec<Step>> = OnceLock::new();
    SCRIPT.get_or_init(|| match std::env::var("DS_INPUT") {
        Ok(s) => match parse_script(&s) {
            Ok(v) => {
                crate::info!("input script: {} steps", v.len());
                v
            }
            Err(e) => {
                crate::error!("DS_INPUT ignored: {e}");
                Vec::new()
            }
        },
        Err(_) => Vec::new(),
    })
}

fn apply_stick(st: &mut PadState, s: Stick) {
    match s {
        Stick::LUp => st.ly = 0,
        Stick::LDown => st.ly = 255,
        Stick::LLeft => st.lx = 0,
        Stick::LRight => st.lx = 255,
        Stick::RUp => st.ry = 0,
        Stick::RDown => st.ry = 255,
        Stick::RLeft => st.rx = 0,
        Stick::RRight => st.rx = 255,
    }
}

/// Presses scheduled at run time (control channel), relative to the flip at
/// which they were requested.
static LIVE: parking_lot::Mutex<Vec<Step>> = parking_lot::Mutex::new(Vec::new());

/// Schedules a press of `names` (joined with '+') for `hold` flips starting
/// at the next flip.
pub fn press_now(names: &str, hold: u64) -> Result<(), String> {
    note_device(DEVICE_PAD);
    let flip = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed) + 1;
    let mut steps = parse_script(&format!("{flip}:{names}:{}", hold.max(1)))?;
    let mut live = LIVE.lock();
    live.retain(|s| s.flip + s.hold > flip);
    live.append(&mut steps);
    Ok(())
}

/// Presses held for a wall-clock duration (control channel `press <b> 4s`):
/// frame rates differ about sixfold between runs with and without GPU
/// execution, so holds counted in flips do not transfer between them. Each
/// is held until its time is up and the game has read it in `MIN_FLIPS`
/// flips (the flip it was first read at, u64::MAX before): a game frozen
/// for the whole hold (a shader compiled in place on a slow PC, seconds)
/// still sees it.
/// (until, the step, the flip it was first read at, the flips it is held at least.)
static LIVE_TIMED: parking_lot::Mutex<Vec<(std::time::Instant, Step, u64, u64)>> = parking_lot::Mutex::new(Vec::new());

/// The flips a timed press stays held at least, from the first the game read it at.
const MIN_FLIPS: u64 = 3;

/// Timed presses and sticks held for their time's flips at the title's 59.94 frames a second
/// instead of the wall clock's time (the shader preparation's levels, a fast-forward:
/// `gamestep::FIXED_FEED`): each frame steps the game as one at 60 a second does, so a hold
/// covers the same game time at any frame rate.
pub static FLIP_TIMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The flips a hold of `dur` lasts under `FLIP_TIMED` (at least one).
fn flips_for(dur: std::time::Duration) -> u64 {
    ((dur.as_secs_f64() * 59.94).ceil() as u64).max(1)
}

/// Under `FLIP_TIMED`, a timed press or a stick the title's automation asked for
/// (`dsport-control: press <buttons> <n>ms` or `stick l|r <x> <y> <ms>`) held from the frame it
/// was printed in (true), instead of from the control file's next poll, up to 250 ms later (30
/// frames of the fast-forward: its fights' presses would have bunched). Other lines: false.
pub fn control_now(line: &str) -> bool {
    if !FLIP_TIMED.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let w: Vec<&str> = line.split_whitespace().collect();
    let r = match w.as_slice() {
        ["press", names, h] if h.ends_with("ms") => match h.trim_end_matches("ms").parse::<u64>() {
            Ok(ms) => press_for(names, std::time::Duration::from_millis(ms)),
            Err(_) => return false,
        },
        ["stick", side @ ("l" | "r"), x, y, ms] => match (x.parse::<i32>(), y.parse::<i32>(), ms.parse::<u64>()) {
            (Ok(x), Ok(y), Ok(ms)) => {
                hold_stick(*side == "r", x, y, std::time::Duration::from_millis(ms));
                Ok(())
            }
            _ => return false,
        },
        _ => return false,
    };
    match r {
        Ok(()) => crate::info!("control: '{line}' at flip {} (at once)", crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed)),
        Err(e) => crate::warn!("control: '{line}': {e}"),
    }
    true
}

/// Presses `names` from now for `dur`.
pub fn press_for(names: &str, dur: std::time::Duration) -> Result<(), String> {
    let steps = parse_script(&format!("0:{names}:1"))?;
    note_device(DEVICE_PAD);
    let now = std::time::Instant::now();
    let mut live = LIVE_TIMED.lock();
    let flip = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    live.retain(|x| x.0 > now || x.2 == u64::MAX || flip < x.2 + x.3);
    let (until, flips) = if FLIP_TIMED.load(std::sync::atomic::Ordering::Relaxed) { (now, flips_for(dur).max(MIN_FLIPS)) } else { (now + dur, MIN_FLIPS) };
    live.extend(steps.into_iter().map(|s| (until, s, u64::MAX, flips)));
    Ok(())
}

/// A press held for `flips` of the game's frames from the first it reads it at, whatever their
/// time (the self-play's menu moves: a hold that spans a long frame lets a menu repeat the
/// direction, 2026-11-21).
pub fn press_flips(names: &str, flips: u64) -> Result<(), String> {
    let steps = parse_script(&format!("0:{names}:1"))?;
    note_device(DEVICE_PAD);
    let now = std::time::Instant::now();
    let mut live = LIVE_TIMED.lock();
    let flip = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    live.retain(|x| x.0 > now || x.2 == u64::MAX || flip < x.2 + x.3);
    live.extend(steps.into_iter().map(|s| (now, s, u64::MAX, flips.max(1))));
    Ok(())
}

/// Sticks held at a tilt by the control channel (`hold_stick`): until when,
/// right stick, x, y, and under `FLIP_TIMED` the flip it was first read at and its flips (0:
/// held by the wall clock).
static STICKS: parking_lot::Mutex<Vec<(std::time::Instant, bool, i32, i32, u64, u64)>> = parking_lot::Mutex::new(Vec::new());

/// Diagnosis (control channel `stick`): holds the left or right stick at
/// (x, y) from the centre (-128..127, y down) for `dur`.
pub fn hold_stick(right: bool, x: i32, y: i32, dur: std::time::Duration) {
    // (A stick tilted past its dead zone makes the pad the device in use, as the pad's own does.)
    if x.abs() > 24 || y.abs() > 24 {
        note_device(DEVICE_PAD);
    }
    let now = std::time::Instant::now();
    let flip = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let mut g = STICKS.lock();
    g.retain(|s| s.0 > now || (s.5 > 0 && (s.4 == u64::MAX || flip < s.4 + s.5)));
    let flips = if FLIP_TIMED.load(std::sync::atomic::Ordering::Relaxed) { flips_for(dur) } else { 0 };
    g.push((if flips > 0 { now } else { now + dur }, right, x.clamp(-128, 127), y.clamp(-128, 127), u64::MAX, flips));
}

/// A finger drawn across the touch pad by the control channel (`swipe`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Swipe {
    /// The stroke's number: each is a contact of its own.
    stroke: u32,
    start: std::time::Instant,
    /// The time to go along the path; the finger then rests `SWIPE_REST` on its last point.
    dur: std::time::Duration,
    /// The path's points (`n` of them, at least 2), in order, the finger down all the way.
    points: [(u16, u16); SWIPE_POINTS],
    n: usize,
}

/// The most points one `swipe` path holds.
pub const SWIPE_POINTS: usize = 32;

/// How long a swipe's finger rests on its last point before it lifts: a stroke the game reads
/// as written to its end (names written on the pad: a stroke's bending tail did not count, 2026-12-26).
const SWIPE_REST: std::time::Duration = std::time::Duration::from_millis(100);

static SWIPE: parking_lot::Mutex<Option<Swipe>> = parking_lot::Mutex::new(None);

/// The touch surface's size as the game is told it (scePadGetControllerInformation's touch pad
/// resolution, 1920x943 as the console's pad library reports it): every finger the game reads is
/// in these units, 0..1919 across and 0..942 down. A DualSense's own units (1080 down) are scaled
/// into them (`pspad::touch_y`); a finger past 942 is off the surface the game maps (a stroke on
/// the pad's lower part was out of place, 2026-12-26).
pub const TOUCH_SIZE: (u16, u16) = (1920, 943);

/// Control channel `swipe`: a finger touches the pad at the path's first point and moves along
/// its straight pieces, at one speed (equal time per length), through the others in `dur`, rests
/// `SWIPE_REST` on the last and lifts; no click; points in `TOUCH_SIZE` units, at most
/// `SWIPE_POINTS` (more are dropped), fewer than 2 draw nothing. (A title has the player write names
/// on the pad; a curved stroke is a path of several points.)
pub fn swipe(path: &[(u16, u16)], dur: std::time::Duration) {
    static STROKES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if let Some(swipe) = make_swipe(path, dur, Instant::now(), STROKES.fetch_add(1, Relaxed)) {
        note_device(DEVICE_PAD);
        *SWIPE.lock() = Some(swipe);
    }
}

/// A stroke shared by control-channel and controller-generated swipes.
pub(crate) fn make_swipe(path: &[(u16, u16)], dur: Duration, start: Instant, stroke: u32) -> Option<Swipe> {
    if path.len() < 2 { return None; }
    let mut points = [(0, 0); SWIPE_POINTS];
    let n = path.len().min(SWIPE_POINTS);
    for (p, q) in points.iter_mut().zip(path) {
        *p = (q.0.min(TOUCH_SIZE.0 - 1), q.1.min(TOUCH_SIZE.1 - 1));
    }
    Some(Swipe { stroke, start, dur, points, n })
}

/// Where the finger of `s` is at `now`; None once it has lifted.
pub(crate) fn finger_at(s: &Swipe, now: std::time::Instant) -> Option<(u32, u16, u16)> {
    let t = now.saturating_duration_since(s.start);
    let pts = &s.points[..s.n];
    let last = *pts.last()?;
    if t >= s.dur + SWIPE_REST {
        return None;
    }
    if t >= s.dur {
        return Some((s.stroke, last.0, last.1));
    }
    let len = |a: (u16, u16), b: (u16, u16)| (a.0 as f32 - b.0 as f32).hypot(a.1 as f32 - b.1 as f32);
    let total: f32 = pts.windows(2).map(|w| len(w[0], w[1])).sum();
    if total == 0.0 {
        return Some((s.stroke, last.0, last.1));
    }
    let mut d = total * (t.as_secs_f32() / s.dur.as_secs_f32());
    for w in pts.windows(2) {
        let l = len(w[0], w[1]);
        if d <= l && l > 0.0 {
            let part = d / l;
            let along = |a: u16, b: u16| (a as f32 + (b as f32 - a as f32) * part).round() as u16;
            return Some((s.stroke, along(w[0].0, w[1].0), along(w[0].1, w[1].1)));
        }
        d -= l;
    }
    Some((s.stroke, last.0, last.1))
}

/// Both touch contacts, from a scripted swipe, emulated fingers or the real controller.
pub fn fingers() -> [Option<(u32, u16, u16)>; 2] {
    {
        let mut g = SWIPE.lock();
        if let Some(s) = g.as_ref() {
            match finger_at(s, Instant::now()) {
                Some(f) => return [Some(f), None],
                None => *g = None,
            }
        }
    }
    if let Some(fingers) = crate::touchsticks::fingers() { return fingers; }
    #[cfg(windows)]
    {
        let fingers = crate::pspad::fingers();
        if fingers.iter().any(Option::is_some) {
            return fingers.map(|f| f.map(|(id, x, y)| (PAD_CONTACTS | id as u32, x.min(TOUCH_SIZE.0 - 1), y.min(TOUCH_SIZE.1 - 1))));
        }
    }
    *PAD_FINGERS.lock()
}

/// Compatibility for callers interested in one contact.
pub fn finger() -> Option<(u32, u16, u16)> { fingers().into_iter().flatten().next() }

static PAD_FINGERS: Mutex<[Option<(u32, u16, u16)>; 2]> = Mutex::new([None; 2]);
const PAD_CONTACTS: u32 = 1 << 31;

/// A normalized SDL position in the console touch surface's units, including its far edges.
pub(crate) fn touch_units(x: f32, y: f32) -> (u16, u16) {
    let at = |v: f32, n: u16| ((v.clamp(0.0, 1.0) * n as f32) as u16).min(n - 1);
    (at(x, TOUCH_SIZE.0), at(y, TOUCH_SIZE.1))
}

pub fn pad_touch(down: bool, at: Option<(f32, f32)>) { pad_touch_finger(0, down, at); }

/// SDL touch pad 0, fingers 0 and 1: down creates a contact, motion keeps it, None lifts it.
pub fn pad_touch_finger(finger: usize, down: bool, at: Option<(f32, f32)>) {
    static CONTACTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let mut fingers = PAD_FINGERS.lock();
    let Some(g) = fingers.get_mut(finger) else { return };
    *g = at.map(|(x, y)| {
        let (x, y) = touch_units(x, y);
        let contact = match *g {
            Some((c, _, _)) if !down => c,
            _ => PAD_CONTACTS | (CONTACTS.fetch_add(1, Relaxed) & !PAD_CONTACTS),
        };
        (contact, x, y)
    });
    if g.is_some() { note_device(DEVICE_PAD); }
}

pub fn clear_pad_touches() { *PAD_FINGERS.lock() = [None; 2]; }

/// Two packed PlayStation HID contacts; the reader supplies its model's offset and Y range.
pub(crate) fn hid_touches(data: &[u8], offset: usize, present: bool, height: u16) -> [Option<(u8, u16, u16)>; 2] {
    std::array::from_fn(|i| {
        let at = offset + i * 4;
        let bytes = data.get(at..at + 4)?;
        if !present || height == 0 || bytes[0] & 0x80 != 0 { return None; }
        let x = u16::from(bytes[1]) | ((u16::from(bytes[2]) & 0xf) << 8);
        let y = (u16::from(bytes[2]) >> 4) | (u16::from(bytes[3]) << 4);
        Some((bytes[0] & 0x7f, x.min(TOUCH_SIZE.0 - 1),
            (u32::from(y) * u32::from(TOUCH_SIZE.1) / u32::from(height)).min(u32::from(TOUCH_SIZE.1 - 1)) as u16))
    })
}


/// The scripted presses and sticks into `st`.
fn scripted(st: &mut PadState, flip: u64) {
    let now = std::time::Instant::now();
    for (until, right, x, y, first, flips) in STICKS.lock().iter_mut() {
        let on = if *flips > 0 {
            if *first == u64::MAX {
                *first = flip;
            }
            flip < *first + *flips
        } else {
            now < *until
        };
        if on {
            let (right, x, y) = (*right, *x, *y);
            let (ax, ay) = ((128 + x) as u8, (128 + y) as u8);
            if right {
                (st.rx, st.ry) = (ax, ay);
            } else {
                (st.lx, st.ly) = (ax, ay);
            }
        }
    }
    for (until, step, first, flips) in LIVE_TIMED.lock().iter_mut() {
        if now < *until || *first == u64::MAX || flip < *first + *flips {
            if *first == u64::MAX {
                *first = flip;
            }
            st.buttons |= step.buttons;
            for &s in &step.sticks {
                apply_stick(st, s);
            }
        }
    }
    for step in LIVE.lock().iter() {
        if flip >= step.flip && flip < step.flip + step.hold {
            st.buttons |= step.buttons;
            for &s in &step.sticks {
                apply_stick(st, s);
            }
        }
    }
    static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    for (i, step) in script().iter().enumerate() {
        if flip >= step.flip && flip < step.flip + step.hold {
            st.buttons |= step.buttons;
            for &s in &step.sticks {
                apply_stick(st, s);
            }
            if LOGGED.fetch_max(i + 1, std::sync::atomic::Ordering::Relaxed) <= i {
                crate::info!("input script: flip {flip} step {i} ({:#x} {:?}) for {} flips", step.buttons, step.sticks, step.hold);
            }
        }
    }
}

/// The system's controllers and keyboard are not read (the shader preparation's self-play,
/// `prepplay`: it plays by its own presses while the player may be using the PC); the presses
/// and sticks given through `press_for`, `hold_stick` and the control channel still reach the game.
pub static SYSTEM_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// An XInput controller connected at some point of the session (`pspad`'s summary when none was).
pub static XINPUT_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The XInput controllers seen: connected at the last ask, their report number when found,
/// whether they changed since (in use), and when a missing one is asked for again.
struct Xi {
    on: [bool; 4],
    first: [u32; 4],
    active: [bool; 4],
    retry: [Option<Instant>; 4],
    /// When an empty slot may be asked again (one at a time, 250 ms apart).
    probe: Option<Instant>,
}
static XI: Mutex<Xi> = Mutex::new(Xi { on: [false; 4], first: [0; 4], active: [false; 4], retry: [None; 4], probe: None });
/// The XInput controllers connected at the last poll (bit i: user index i): the vibration goes
/// to each.
static XI_ON: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The pad in use is a PlayStation controller: the prompts and the bindings name its buttons.
static PAD_PS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The pad in use is a PlayStation controller (read directly or behind Steam Input's pad).
pub fn pad_is_playstation() -> bool {
    #[cfg(windows)]
    { PAD_PS.load(Relaxed) }
    #[cfg(unix)]
    { crate::platform::controller::prompt_style() == 1 }
}

/// A controller's input past the dead zones: a button, a trigger past 40 of 255, a stick.
fn pad_busy(g: &XINPUT_GAMEPAD) -> bool {
    let stick = |v: i16| (v as i32).abs() > 12000;
    g.wButtons != 0 || g.bLeftTrigger > 40 || g.bRightTrigger > 40 || stick(g.sThumbLX) || stick(g.sThumbLY) || stick(g.sThumbRX) || stick(g.sThumbRY)
}

/// `g` into the merged pad `m`: its buttons, each trigger's and each stick's strongest.
fn pad_merge(m: &mut XINPUT_GAMEPAD, g: &XINPUT_GAMEPAD) {
    m.wButtons |= g.wButtons;
    m.bLeftTrigger = m.bLeftTrigger.max(g.bLeftTrigger);
    m.bRightTrigger = m.bRightTrigger.max(g.bRightTrigger);
    let far = |x: i16, y: i16| (x as i32).abs() + (y as i32).abs();
    if far(g.sThumbLX, g.sThumbLY) > far(m.sThumbLX, m.sThumbLY) {
        (m.sThumbLX, m.sThumbLY) = (g.sThumbLX, g.sThumbLY);
    }
    if far(g.sThumbRX, g.sThumbRY) > far(m.sThumbRX, m.sThumbRY) {
        (m.sThumbRX, m.sThumbRY) = (g.sThumbRX, g.sThumbRY);
    }
}

/// Every controller as one pad (the game's one player): the XInput controllers (Xbox and
/// compatible, Steam Input's and DS4Windows' virtual pads too) and the PlayStation controllers
/// read directly (`pspad`, since 2026-11-23: no Steam Input needed), the buttons of all, each
/// trigger's and each stick's strongest. A controller counts once its state has changed since it
/// was found, so a device that only ever reports one state (a stuck trigger or stick) does not
/// drive the game, and a second device for the same controller (Steam Input's pad beside the
/// DualSense itself) presses nothing twice. None when no controller is connected.
pub fn xinput_state() -> Option<XINPUT_STATE> {
    if let Some(s) = rec::replayed() {
        return Some(s);
    }
    if SYSTEM_OFF.load(Relaxed) {
        return None;
    }
    let mut x = XI.lock();
    let now = Instant::now();
    let mut any = false;
    let mut m: XINPUT_GAMEPAD = unsafe { std::mem::zeroed() };
    let mut packets = 0u32;
    let (mut used_ps, mut used_xbox) = (false, false);
    let mut bits = 0u32;
    for i in 0..4usize {
        if !crate::platform::controller::poll_disconnected() && !x.on[i] && x.retry[i].is_some_and(|t| now < t) {
            continue;
        }
        // (Asking for a controller that is not there can take long, and this runs on the game's
        // thread: the empty slots one at a time, 250 ms apart, each at most once a second.)
        if !crate::platform::controller::poll_disconnected() && !x.on[i] && x.retry[i].is_some() && x.probe.is_some_and(|t| now < t) {
            continue;
        }
        let mut s: XINPUT_STATE = unsafe { std::mem::zeroed() };
        let on = unsafe { XInputGetState(i as u32, &mut s) } == 0;
        if on {
            bits |= 1 << i;
            any = true;
            if !x.on[i] {
                x.first[i] = s.dwPacketNumber;
                x.active[i] = crate::platform::controller::initial_sample_active();
                crate::info!("controller: XInput controller {i} connected");
                XINPUT_SEEN.store(true, Relaxed);
            } else if s.dwPacketNumber != x.first[i] {
                x.active[i] = true;
            }
            if x.active[i] {
                pad_merge(&mut m, &s.Gamepad);
                packets = packets.wrapping_add(s.dwPacketNumber);
                used_xbox |= pad_busy(&s.Gamepad);
            }
        } else {
            if x.on[i] {
                crate::info!("controller: XInput controller {i} disconnected");
            }
            x.retry[i] = Some(now + Duration::from_secs(1));
            x.probe = Some(now + Duration::from_millis(250));
        }
        x.on[i] = on;
    }
    drop(x);
    for p in crate::pspad::states() {
        any = true;
        if p.active {
            let g = XINPUT_GAMEPAD { wButtons: p.pad.buttons, bLeftTrigger: p.pad.lt, bRightTrigger: p.pad.rt, sThumbLX: p.pad.lx, sThumbLY: p.pad.ly, sThumbRX: p.pad.rx, sThumbRY: p.pad.ry };
            pad_merge(&mut m, &g);
            packets = packets.wrapping_add(p.packet);
            used_ps |= pad_busy(&g);
        }
    }
    XI_ON.store(bits, Relaxed);
    // The kind of pad in use: the one with input now, a PlayStation controller first (Steam
    // Input's pad for the same controller has the same input); with none yet, a PlayStation
    // controller alone counts as one.
    if used_ps || (!used_xbox && bits == 0 && any) {
        PAD_PS.store(true, Relaxed);
    } else if used_xbox {
        PAD_PS.store(false, Relaxed);
    }
    if any {
        rec::record(&m);
    }
    any.then_some(XINPUT_STATE { dwPacketNumber: packets, Gamepad: m })
}

/// The motor speeds set last (left << 16 | right).
static RUMBLE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The motors of every controller (XInput's speeds; left the strong motor): the XInput
/// controllers connected and the PlayStation controllers (`pspad`). Speeds already set are not
/// sent again.
pub fn rumble(left: u16, right: u16) {
    let packed = (left as u32) << 16 | right as u32;
    if RUMBLE.swap(packed, Relaxed) == packed {
        return;
    }
    let bits = XI_ON.load(Relaxed);
    for i in 0..4u32 {
        if bits & (1 << i) != 0 {
            let mut v = XINPUT_VIBRATION { wLeftMotorSpeed: left, wRightMotorSpeed: right };
            unsafe { XInputSetState(i, &mut v) };
        }
    }
    crate::pspad::set_motors((left >> 8) as u8, (right >> 8) as u8);
}

/// The pad buttons' names on a PlayStation controller (`PAD_BUTTONS` order).
pub const PS_LABELS: [&str; 16] =
    ["Cross", "Circle", "Square", "Triangle", "L1", "R1", "L2", "R2", "L3", "R3", "Touch Pad", "Options", "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right"];

/// Pad button `i`'s name on the controller in use (`PAD_BUTTONS` order).
pub fn pad_label(i: usize) -> &'static str {
    if pad_is_playstation() { PS_LABELS.get(i).copied().unwrap_or("?") } else { PAD_BUTTONS.get(i).map(|b| b.1).unwrap_or("?") }
}

/// The title's haptic waveform (the DualSense actuators' audio port, `audio2`), one grain's RMS per
/// side (0 to 1 full scale): an Xbox controller's motors at that strength (left the heavy
/// motor), so the game's Vibration Mode and Intensity settings carry over. Without a pad nothing
/// is sent.
pub fn haptics(left: f32, right: f32) {
    if !pad_connected() {
        return;
    }
    // A strong hit reaches ~0.18 RMS: about 85% of the motor; weak textures stay light.
    let speed = |rms: f32| -> u16 {
        let x = (rms * 4.5).clamp(0.0, 1.0).powf(0.8);
        if x < 0.06 { 0 } else { (x * 65535.0) as u16 }
    };
    rumble(speed(left), speed(right));
}

fn axis(v: i16, invert: bool) -> u8 {
    let f = (v as f32 + 32768.0) / 65535.0;
    let f = if invert { 1.0 - f } else { f };
    (f * 255.0).round().clamp(0.0, 255.0) as u8
}

/// An XInput pad answered the last poll.
static PAD_CONNECTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Pad buttons held back from the game until released (held when a controller binding was
/// captured: `swallow_pad`).
static PAD_SWALLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Holds the pad buttons `bits` (bit i: PAD_BUTTONS[i]) back from the game until each is released.
pub fn swallow_pad(bits: u32) {
    PAD_SWALLOW.fetch_or(bits, Relaxed);
}

pub fn pad_connected() -> bool {
    PAD_CONNECTED.load(Relaxed)
}

/// The XInput pad into `st`; returns its buttons held (bit i: PAD_BUTTONS[i]) and its left stick
/// (XInput's range, y up) for the system text box.
fn xinput(st: &mut PadState) -> (u32, i16, i16) {
    let s = xinput_state();
    PAD_CONNECTED.store(s.is_some(), Relaxed);
    let Some(s) = s else {
        crate::touchsticks::poll(0, [[0; 2]; 2], false, false, false);
        return (0, 0, 0);
    };
    let g = s.Gamepad;
    // The pad is in use once a button, a trigger or a stick past a dead zone moves.
    let stick = |v: i16| (v as i32).abs() > 12000;
    if g.wButtons != 0 || g.bLeftTrigger > 40 || g.bRightTrigger > 40 || stick(g.sThumbLX) || stick(g.sThumbLY) || stick(g.sThumbRX) || stick(g.sThumbRY) {
        note_device(DEVICE_PAD);
    }
    // The buttons held (bit i: PAD_BUTTONS[i]; a trigger past 30 of 255).
    let mut phys = 0u32;
    for (i, &(_, _, bit)) in PAD_BUTTONS.iter().enumerate() {
        let down = match i {
            PAD_LT => g.bLeftTrigger > 30,
            PAD_RT => g.bRightTrigger > 30,
            _ => g.wButtons & bit != 0,
        };
        if down {
            phys |= 1 << i;
        }
    }
    // (The PS / Guide button, for the Advanced Settings panel only: never the game's.)
    if g.wButtons & crate::panel::XINPUT_GUIDE != 0 {
        phys |= crate::panel::GUIDE_BIT;
    }
    let touch = crate::touchsticks::poll(phys, [[g.sThumbLX, g.sThumbLY], [g.sThumbRX, g.sThumbRY]], true,
        {
            #[cfg(windows)] { pad_is_playstation() }
            #[cfg(unix)] { crate::platform::controller::has_touchpad() }
        }, crate::panel::active() || crate::hle::libs::ime_dialog::active() || crate::hle::libs::savedata::list_active() || crate::gpu::buildfirst::held());
    // The system text box (the character's name) or the save list: the pad is its alone while
    // it is open (`pad_state`).
    if crate::hle::libs::ime_dialog::active() || crate::hle::libs::savedata::list_active() {
        return (phys, g.sThumbLX, g.sThumbLY);
    }
    // (The box sees the buttons as held, also those kept from the game: a box opened again while
    // the button that closed the last one is still down sees no new press.)
    let held = phys;
    let swallowed = PAD_SWALLOW.load(Relaxed) & phys;
    PAD_SWALLOW.store(swallowed, Relaxed);
    let phys = phys & !swallowed & !touch.suppress;
    let l = layout();
    for (i, &t) in l.pad.iter().enumerate() {
        // A trigger on its own target keeps its travel (below).
        if phys & (1 << i) != 0 && !(i == PAD_LT && t == BTN_L2) && !(i == PAD_RT && t == BTN_R2) {
            st.buttons |= t;
        }
    }
    // A PlayStation controller's touch pad click (View here) on the touch pad: the half its
    // finger is on, as the console reads it; an Xbox pad's View or a key keeps its binding's half.
    if phys & (1 << PAD_VIEW) != 0 && l.pad[PAD_VIEW] & BTN_TOUCHPAD != 0
        && let Some(right) = crate::pspad::finger_right()
    {
        st.buttons = (st.buttons & !TOUCH_SIDES) | if right { TOUCH_RIGHT } else { TOUCH_LEFT };
    }
    if l.pad[PAD_LT] == BTN_L2 && (swallowed | touch.suppress) & (1 << PAD_LT) == 0 {
        st.l2 = st.l2.max(g.bLeftTrigger);
    }
    if l.pad[PAD_RT] == BTN_R2 && (swallowed | touch.suppress) & (1 << PAD_RT) == 0 {
        st.r2 = st.r2.max(g.bRightTrigger);
    }
    st.lx = if touch.suppress_sticks[0] { 0x80 } else { axis(touch.sticks[0][0], false) };
    st.ly = if touch.suppress_sticks[0] { 0x80 } else { axis(touch.sticks[0][1], true) };
    st.rx = if touch.suppress_sticks[1] { 0x80 } else { axis(touch.sticks[1][0], false) };
    st.ry = if touch.suppress_sticks[1] { 0x80 } else { axis(touch.sticks[1][1], true) };
    if touch.click { st.buttons |= TOUCHPAD_L; }
    (held, g.sThumbLX, g.sThumbLY)
}

// ---------------------------------------------------------------------------
// Keyboard

/// The default keyboard layout, also written to controls.txt on
/// first start: Dark Souls III's PC defaults on the PS5 pad's buttons.
pub const DEFAULT_LAYOUT: &str = "\
# Keyboard layout of PriSm5 (Dark Souls III-style PC
# controls), and the controller's buttons where remapped. The menu's Key
# Bindings and Controller Bindings write it; or edit it and restart; delete it
# to get the defaults back.
#
# Lines: <input> = <pad target>. Inputs: key names (A..Z, 0..9, Space, Enter,
# Esc, Tab, Backspace, Up, Down, Left, Right, Shift, LShift, RShift, Ctrl,
# LCtrl, RCtrl, Alt, LAlt, RAlt, F2..F12, Insert, Delete, Home, End, PageUp,
# PageDown, CapsLock); each may have Shift+, Ctrl+ or Alt+ in front (that binding then wins while the
# modifier is held). Targets: cross circle square triangle l1 r1 l2 r2 l3 r3
# options touchpad (the touch pad's left half) touchpad_r (its right half; the
# game's Left and Right TouchPad Mode settings choose what each half does),
# up down left right (d-pad), ls_up ls_down ls_left
# ls_right (left stick), rs_up rs_down rs_left rs_right (right stick, the
# camera), walk (the left stick at walking tilt).
# Controller buttons (an Xbox controller's names: PadA PadB PadX PadY PadLB
# PadRB PadLT PadRT PadLS PadRS PadView PadMenu PadUp PadDown PadLeft
# PadRight) take a button target each: PadA = cross is the default.

W = ls_up
S = ls_down
A = ls_left
D = ls_right
LAlt = walk
Space = circle          # dash (hold), backstep, roll; back in menus
LCtrl = l2              # parry / left-hand strong attack
F = triangle            # two-hand
R = square              # use item
E = cross               # interact; confirm in menus
Q = r3                  # lock on / reset camera
G = touchpad            # tool belt
Esc = options           # menu
Up = up                 # switch spell
Down = down             # switch item
Right = right           # switch right-hand weapon
Left = left             # switch left-hand weapon
Shift+Left = l1         # menus: previous page
Shift+Right = r1        # menus: next page
Enter = cross
Backspace = circle
I = rs_up               # camera
K = rs_down
J = rs_left
L = rs_right
";

/// Modifier bits of a binding.
const MOD_SHIFT: u8 = 1;
const MOD_CTRL: u8 = 2;
const MOD_ALT: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    /// A key by virtual-key code.
    Key(u8),
}

/// Inputs and settings of layouts written before the mouse was left to the game
/// (2026-12-11): read past.
const RETIRED_INPUTS: &[&str] = &["mouse1", "mouse2", "mouse3", "mouse4", "mouse5", "wheelup", "wheeldown"];
const RETIRED_SETTINGS: &[&str] = &["mouse_look", "mouse_look_raw", "mouse_sensitivity", "mouse_sensitivity_y", "mouse_invert_y"];

/// A layout line's input (`Shift+Mouse1`) or setting (`mouse_look`) that is no longer read.
fn retired(input: &str) -> bool {
    let n = input.trim().to_ascii_lowercase();
    let base = n.rsplit('+').next().unwrap_or("").trim();
    RETIRED_SETTINGS.contains(&n.as_str()) || RETIRED_INPUTS.contains(&base)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dst {
    Button(u32),
    Stick(Stick),
    Walk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bind {
    src: Src,
    mods: u8,
    dst: Dst,
}

#[derive(Clone, Debug)]
struct Layout {
    binds: Vec<Bind>,
    /// Each binding's comment in the file (`# ...`), kept when the file is written again.
    comments: Vec<Option<String>>,
    /// Lines read past (`retired`).
    retired: usize,
    /// Each pad button's target (`PAD_BUTTONS` order; `PAD_DEFAULT` unless remapped).
    pad: [u32; 16],
    /// The file has the pad's lines (they are written again; else only once remapped).
    pad_lines: bool,
}

/// A key name's virtual-key code.
fn key_code(name: &str) -> Option<u8> {
    let n = name.trim().to_ascii_lowercase();
    if n.len() == 1 {
        let c = n.as_bytes()[0];
        if c.is_ascii_lowercase() {
            return Some(c.to_ascii_uppercase());
        }
        if c.is_ascii_digit() {
            return Some(c);
        }
    }
    if let Some(f) = n.strip_prefix('f').and_then(|d| d.parse::<u8>().ok()) {
        return (1..=24).contains(&f).then_some(0x6F + f);
    }
    Some(match n.as_str() {
        "space" => 0x20,
        "enter" | "return" => 0x0D,
        "esc" | "escape" => 0x1B,
        "tab" => 0x09,
        "backspace" => 0x08,
        "up" => 0x26,
        "down" => 0x28,
        "left" => 0x25,
        "right" => 0x27,
        "shift" => 0x10,
        "lshift" => 0xA0,
        "rshift" => 0xA1,
        "ctrl" | "control" => 0x11,
        "lctrl" => 0xA2,
        "rctrl" => 0xA3,
        "alt" => 0x12,
        "lalt" => 0xA4,
        "ralt" => 0xA5,
        "capslock" => 0x14,
        "insert" => 0x2D,
        "delete" => 0x2E,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        _ => return None,
    })
}

fn parse_src(s: &str) -> Option<(Src, u8)> {
    let mut mods = 0u8;
    let mut rest = s.trim();
    loop {
        let lower = rest.to_ascii_lowercase();
        let (m, len) = if lower.starts_with("shift+") {
            (MOD_SHIFT, 6)
        } else if lower.starts_with("ctrl+") {
            (MOD_CTRL, 5)
        } else if lower.starts_with("alt+") {
            (MOD_ALT, 4)
        } else {
            break;
        };
        mods |= m;
        rest = rest[len..].trim_start();
    }
    Some((Src::Key(key_code(rest)?), mods))
}

fn parse_dst(s: &str) -> Option<Dst> {
    let n = s.trim().to_ascii_lowercase();
    if n == "walk" {
        return Some(Dst::Walk);
    }
    match parse_name(&n)? {
        Ok(b) => Some(Dst::Button(b)),
        Err(st) => Some(Dst::Stick(st)),
    }
}

fn parse_layout(text: &str) -> Result<Layout, String> {
    let mut l = Layout { binds: Vec::new(), comments: Vec::new(), retired: 0, pad: PAD_DEFAULT, pad_lines: false };
    for (i, full) in text.lines().enumerate() {
        let comment = full.find('#').map(|c| full[c..].trim_end().to_string());
        let line = full.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((a, b)) = line.split_once('=') else { return Err(format!("line {}: expected <input> = <target>", i + 1)) };
        let (a, b) = (a.trim(), b.trim());
        match a {
            _ if retired(a) => l.retired += 1,
            _ if pad_index(a).is_some() => {
                let Some(Dst::Button(t)) = parse_dst(b) else { return Err(format!("line {}: a controller button takes a button target, not '{b}'", i + 1)) };
                l.pad[pad_index(a).unwrap()] = t;
                l.pad_lines = true;
            }
            _ => {
                let (src, mods) = parse_src(a).ok_or_else(|| format!("line {}: unknown input '{a}'", i + 1))?;
                let dst = parse_dst(b).ok_or_else(|| format!("line {}: unknown target '{b}'", i + 1))?;
                l.binds.push(Bind { src, mods, dst });
                l.comments.push(comment);
            }
        }
    }
    Ok(l)
}

/// The layout in use (replaced whole when an action is rebound in the menu, `rebind`) and its file.
static LAYOUT: Mutex<Option<std::sync::Arc<Layout>>> = Mutex::new(None);
static LAYOUT_PATH: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);
/// Counts layout changes (the prompts' glyph map follows).
pub static LAYOUT_GEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn layout() -> std::sync::Arc<Layout> {
    LAYOUT.lock().get_or_insert_with(|| std::sync::Arc::new(parse_layout(DEFAULT_LAYOUT).expect("default layout"))).clone()
}

/// Reads the keyboard layout from `path` (written with the
/// defaults when missing; the defaults on errors, logged).
pub fn init(path: &std::path::Path) {
    if !path.exists() {
        if let Err(e) = std::fs::write(path, DEFAULT_LAYOUT) {
            crate::warn!("input: {} not written ({e})", path.display());
        }
    }
    let l = match std::fs::read_to_string(path) {
        Ok(text) => match parse_layout(&text) {
            Ok(l) => {
                crate::info!("input: keyboard layout from {} ({} bindings{})", path.display(), l.binds.len(), if l.retired > 0 { format!("; {} mouse lines ignored", l.retired) } else { String::new() });
                l
            }
            Err(e) => {
                crate::warn!("input: {}: {e}; the default layout is used", path.display());
                parse_layout(DEFAULT_LAYOUT).expect("default layout")
            }
        },
        Err(_) => parse_layout(DEFAULT_LAYOUT).expect("default layout"),
    };
    *LAYOUT.lock() = Some(std::sync::Arc::new(l));
    *LAYOUT_PATH.lock() = Some(path.to_path_buf());
}

/// Binds `target`'s first binding to `input` with `mods` (None: removes that binding). An input
/// another action had as its first binding goes to that action's place in exchange (the two
/// swap), so no input does two things. The file is written again (its other lines and comments
/// as they were; the changed bindings' lines replaced).
pub fn rebind(target: &str, input: Option<(PromptInput, u8)>) -> Result<(), String> {
    let dst = parse_dst(target).ok_or_else(|| format!("unknown target {target}"))?;
    let src_of = |i: PromptInput| match i {
        PromptInput::Key(k) => Src::Key(k),
    };
    let old = layout();
    let mut l = (*old).clone();
    let mine = l.binds.iter().position(|b| b.dst == dst);
    match input {
        Some((i, mods)) => {
            let (src, mods) = (src_of(i), mods);
            // Another action's binding of the same input: it takes this action's old input.
            if let Some(other) = l.binds.iter().position(|b| b.src == src && b.mods == mods && b.dst != dst) {
                match mine {
                    Some(m) => {
                        let (osrc, omods) = (l.binds[m].src, l.binds[m].mods);
                        l.binds[other].src = osrc;
                        l.binds[other].mods = omods;
                    }
                    None => {
                        l.binds.remove(other);
                        if other < l.comments.len() {
                            l.comments.remove(other);
                        }
                    }
                }
            }
            let mine = l.binds.iter().position(|b| b.dst == dst);
            match mine {
                Some(m) => {
                    l.binds[m].src = src;
                    l.binds[m].mods = mods;
                }
                None => {
                    l.binds.push(Bind { src, mods, dst });
                    l.comments.push(None);
                }
            }
        }
        None => {
            if let Some(m) = mine {
                l.binds.remove(m);
                if m < l.comments.len() {
                    l.comments.remove(m);
                }
            }
        }
    }
    *LAYOUT.lock() = Some(std::sync::Arc::new(l.clone()));
    LAYOUT_GEN.fetch_add(1, Relaxed);
    crate::info!("input: {target} bound to {}", input.map(|(i, m)| prompt_name(i, m)).unwrap_or_else(|| "nothing".into()));
    save(&l)
}

/// An input named as in the layout file (`Shift+Left`, `G`): the prompts' form.
pub fn parse_prompt_input(name: &str) -> Option<(PromptInput, u8)> {
    let (Src::Key(k), mods) = parse_src(name)?;
    Some((PromptInput::Key(k), mods))
}

/// An input's name as the layout file writes it.
pub fn prompt_name(i: PromptInput, mods: u8) -> String {
    let mut s = String::new();
    for (bit, name) in [(MOD_SHIFT, "Shift+"), (MOD_CTRL, "Ctrl+"), (MOD_ALT, "Alt+")] {
        if mods & bit != 0 {
            s += name;
        }
    }
    s += &match i {
        PromptInput::Key(k) => key_name(k),
    };
    s
}

/// A virtual-key code's name in the layout file.
fn key_name(k: u8) -> String {
    match k {
        b'A'..=b'Z' | b'0'..=b'9' => (k as char).to_string(),
        0x70..=0x87 => format!("F{}", k - 0x6F),
        _ => ["Space", "Enter", "Esc", "Tab", "Backspace", "Up", "Down", "Left", "Right", "Shift", "LShift", "RShift", "Ctrl", "LCtrl", "RCtrl", "Alt", "LAlt", "RAlt", "CapsLock", "Insert", "Delete", "Home", "End", "PageUp", "PageDown"]
            .into_iter()
            .find(|n| key_code(n) == Some(k))
            .map(str::to_string)
            .unwrap_or_else(|| format!("{k:#04x}")),
    }
}

/// The layout file written again (`render`).
fn save(l: &Layout) -> Result<(), String> {
    let Some(path) = LAYOUT_PATH.lock().clone() else { return Ok(()) };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| DEFAULT_LAYOUT.to_string());
    std::fs::write(&path, render(l, &text)).map_err(|e| format!("{}: {e}", path.display()))
}

/// The layout file's text for `l`: the lines of `text` before its first binding kept (the
/// settings and the explanation), then the bindings in the layout's order, each with its comment.
fn render(l: &Layout, text: &str) -> String {
    let mut head = Vec::new();
    for line in text.lines() {
        let body = line.split('#').next().unwrap_or("").trim();
        let input = body.split_once('=').map(|(a, _)| a.trim());
        if input.is_some_and(|a| parse_src(a).is_some() || pad_index(a).is_some()) {
            break;
        }
        // (A file from before keeps its text, not the mouse settings no longer read.)
        if input.is_some_and(retired) {
            continue;
        }
        head.push(line.to_string());
    }
    let target_name = |d: Dst| -> String {
        let names = ["cross", "circle", "square", "triangle", "up", "down", "left", "right", "l1", "r1", "l2", "r2", "l3", "r3", "options", "touchpad", "touchpad_r", "ls_up", "ls_down", "ls_left", "ls_right", "rs_up", "rs_down", "rs_left", "rs_right", "walk"];
        names.into_iter().find(|n| parse_dst(n) == Some(d)).unwrap_or("?").to_string()
    };
    let mut out = head.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    for (i, b) in l.binds.iter().enumerate() {
        let Src::Key(k) = b.src;
        let input = PromptInput::Key(k);
        let line = format!("{} = {}", prompt_name(input, b.mods), target_name(b.dst));
        match l.comments.get(i).cloned().flatten() {
            Some(c) => out += &format!("{line:<24}{c}\n"),
            None => out += &format!("{line}\n"),
        }
    }
    if l.pad_lines || l.pad != PAD_DEFAULT {
        out += "\n# The controller's buttons (the menu's Controller Bindings).\n";
        for (i, (name, _, _)) in PAD_BUTTONS.iter().enumerate() {
            out += &format!("{name} = {}\n", target_name(Dst::Button(l.pad[i])));
        }
    }
    out
}

/// The pad button (`PAD_BUTTONS` index) on target `target` (a `BTN_*` bit), the first of them.
pub fn pad_button_of(target: u32) -> Option<usize> {
    layout().pad.iter().position(|&t| t == target)
}

/// Pad button `button`'s target now.
pub fn pad_target(button: usize) -> u32 {
    layout().pad.get(button).copied().unwrap_or(0)
}

/// Puts target `target` (a button: `cross`, `r1`, `up`, ...) on pad button `button`; that
/// button's old target goes to the button `target` was on (they swap), so every target keeps a
/// button. The file is written again.
pub fn rebind_pad(target: &str, button: usize) -> Result<(), String> {
    let Some(Dst::Button(t)) = parse_dst(target) else { return Err(format!("{target} is not a button")) };
    if button >= PAD_BUTTONS.len() {
        return Err(format!("no pad button {button}"));
    }
    let mut l = (*layout()).clone();
    let prev = l.pad[button];
    if prev == t {
        return Ok(());
    }
    if let Some(mine) = l.pad.iter().position(|&x| x == t) {
        l.pad[mine] = prev;
    }
    l.pad[button] = t;
    l.pad_lines = true;
    *LAYOUT.lock() = Some(std::sync::Arc::new(l.clone()));
    LAYOUT_GEN.fetch_add(1, Relaxed);
    crate::info!("input: {target} on the controller's {}", PAD_BUTTONS[button].1);
    save(&l)
}

/// Keys held by the control channel (`inject_hold`): until when.
static INJECTED: Mutex<Vec<(Instant, Src)>> = Mutex::new(Vec::new());

/// Diagnosis (control channel `key`): holds a key (a layout input name without
/// modifiers) for `dur`, as if pressed in the window.
pub fn inject_hold(name: &str, dur: Duration) -> Result<(), String> {
    let (src, mods) = parse_src(name).ok_or_else(|| format!("unknown key '{name}'"))?;
    if mods != 0 {
        return Err(format!("'{name}': a key without modifiers"));
    }
    note_device(DEVICE_KBM);
    let now = Instant::now();
    let mut g = INJECTED.lock();
    g.retain(|x| x.0 > now);
    g.push((now + dur, src));
    Ok(())
}

/// Whether `src` is held: in the window or by the control channel (a sided
/// modifier held there also holds the common one).
fn held(src: Src) -> bool {
    let Src::Key(k) = src;
    if crate::gpu::window::key_down(k) {
        return true;
    }
    let now = Instant::now();
    let g = INJECTED.lock();
    g.iter().any(|&(until, s)| {
        now < until
            && (s == src
                || matches!((s, src), (Src::Key(0xA0 | 0xA1), Src::Key(0x10)) | (Src::Key(0xA2 | 0xA3), Src::Key(0x11)) | (Src::Key(0xA4 | 0xA5), Src::Key(0x12))))
    })
}

/// The modifier bits held now.
fn held_mods() -> u8 {
    (if held(Src::Key(0x10)) { MOD_SHIFT } else { 0 }) | (if held(Src::Key(0x11)) { MOD_CTRL } else { 0 }) | (if held(Src::Key(0x12)) { MOD_ALT } else { 0 })
}

/// Of the bindings of `src`, those that apply with `held` modifiers: the
/// ones with the most modifiers, all held.
fn applying(l: &Layout, src: Src, held: u8) -> impl Iterator<Item = &Bind> {
    let best = l.binds.iter().filter(|b| b.src == src && b.mods & !held == 0).map(|b| b.mods.count_ones()).max();
    l.binds.iter().filter(move |b| b.src == src && b.mods & !held == 0 && Some(b.mods.count_ones()) == best)
}

// ---------------------------------------------------------------------------
// The device in use and what a pad target is bound to (the button prompts, `pcsettings::prompts`)

pub const DEVICE_NONE: u8 = 0;
pub const DEVICE_KBM: u8 = 1;
pub const DEVICE_PAD: u8 = 2;
/// The device the player used last: keyboard and mouse (keys; the mouse in the port's own
/// panel and save list) or the pad (a button, a trigger, a stick past a dead zone).
static LAST_DEVICE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(DEVICE_NONE);

pub fn note_device(d: u8) {
    // (The pad in use hides the mouse pointer over the window: `cursor`.)
    if d == DEVICE_PAD {
        crate::cursor::pad_used();
    }
    if LAST_DEVICE.swap(d, Relaxed) != d {
        crate::info!("input: {} in use", if d == DEVICE_PAD { "the pad" } else { "keyboard and mouse" });
    }
}

pub fn last_device() -> u8 {
    LAST_DEVICE.load(Relaxed)
}

/// An input a prompt names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PromptInput {
    /// A key by virtual-key code.
    Key(u8),
}

pub const PROMPT_SHIFT: u8 = MOD_SHIFT;
pub const PROMPT_CTRL: u8 = MOD_CTRL;
pub const PROMPT_ALT: u8 = MOD_ALT;

/// The first binding of a layout target (`cross`, `l1`, `up`, `ls_up`, ...; file order) as
/// its input and modifier bits (`PROMPT_*`).
pub fn binding_of(target: &str) -> Option<(PromptInput, u8)> {
    let dst = parse_dst(target)?;
    layout().binds.iter().find(|b| b.dst == dst).map(|b| {
        let Src::Key(k) = b.src;
        (PromptInput::Key(k), b.mods)
    })
}

/// Every input of the layout's bindings with their modifiers (the prompts' glyph set).
pub fn bound_inputs() -> Vec<(PromptInput, u8)> {
    let mut v: Vec<(PromptInput, u8)> = layout()
        .binds
        .iter()
        .map(|b| {
            let Src::Key(k) = b.src;
            (PromptInput::Key(k), b.mods)
        })
        .collect();
    v.sort();
    v.dedup();
    v
}

/// Every key the layout file accepts (virtual-key codes): the prompts' glyphs for any binding.
pub fn bindable_keys() -> Vec<u8> {
    let mut v: Vec<u8> = (b'A'..=b'Z').chain(b'0'..=b'9').collect();
    for f in 1..=12u8 {
        v.push(0x6F + f);
    }
    for name in ["space", "enter", "esc", "tab", "backspace", "up", "down", "left", "right", "shift", "lshift", "rshift", "ctrl", "lctrl", "rctrl", "alt", "lalt", "ralt", "capslock", "insert", "delete", "home", "end", "pageup", "pagedown"] {
        v.push(key_code(name).expect("key name"));
    }
    v
}

/// The layout's change count (`LAYOUT_GEN`).
pub fn layout_gen() -> u32 {
    LAYOUT_GEN.load(Relaxed)
}

/// Left-stick tilt while `walk` is held.
const WALK_TILT: f32 = 0.4;

fn keyboard(st: &mut PadState) {
    // None at all in the shader preparation's self-play (`SYSTEM_OFF`), nor while a controller
    // recording is made or played.
    if SYSTEM_OFF.load(Relaxed) || rec::on() {
        return;
    }
    let l = layout();
    let mods = held_mods();
    // Stick directions held: left x-, x+, y-, y+, right x-, x+, y-, y+.
    let mut dirs = [false; 8];
    let mut walk = false;
    for b in &l.binds {
        if b.mods & !mods != 0 || !held(b.src) || !applying(&l, b.src, mods).any(|x| x == b) {
            continue;
        }
        match b.dst {
            Dst::Button(x) => st.buttons |= x,
            Dst::Walk => walk = true,
            Dst::Stick(s) => {
                dirs[match s {
                    Stick::LLeft => 0,
                    Stick::LRight => 1,
                    Stick::LUp => 2,
                    Stick::LDown => 3,
                    Stick::RLeft => 4,
                    Stick::RRight => 5,
                    Stick::RUp => 6,
                    Stick::RDown => 7,
                }] = true
            }
        }
    }
    let stick = |neg: bool, pos: bool, cur: u8| -> u8 {
        match (neg, pos) {
            (true, false) => 0,
            (false, true) => 255,
            _ => cur,
        }
    };
    st.lx = stick(dirs[0], dirs[1], st.lx);
    st.ly = stick(dirs[2], dirs[3], st.ly);
    st.rx = stick(dirs[4], dirs[5], st.rx);
    st.ry = stick(dirs[6], dirs[7], st.ry);
    if walk {
        let tilt = |v: u8| (128.0 + (v as f32 - 128.0) * WALK_TILT).round() as u8;
        st.lx = tilt(st.lx);
        st.ly = tilt(st.ly);
    }
}

/// Cross presses (its rising edges in the combined state) since start: the key bindings' capture
/// starts on one (`pcsettings::bindings`).
static CROSS_PRESSES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static CROSS_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn cross_presses() -> u32 {
    CROSS_PRESSES.load(Relaxed)
}

/// Current combined pad state.
pub fn pad_state() -> PadState {
    let mut st = PadState::default();
    let (phys, lx, ly) = xinput(&mut st);
    // The system text box (`ime_dialog`) gets the pad's buttons and left stick each poll, with
    // the control channel's presses (tests) as the pad's; while it is open the game sees no
    // input (as on the console while its keyboard shows) and the window's keys are the box's.
    let mut sc = PadState::default();
    scripted(&mut sc, crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
    let mut script_bits = 0u32;
    for (i, &t) in PAD_DEFAULT.iter().enumerate() {
        if sc.buttons & t != 0 {
            script_bits |= 1 << i;
        }
    }
    let wide = |v: i32| (v * 256).clamp(-32768, 32767) as i16;
    let (lx, ly) = if (sc.lx, sc.ly) != (0x80, 0x80) { (wide(sc.lx as i32 - 128), wide(128 - sc.ly as i32)) } else { (lx, ly) };
    // (The control channel's presses held while the box was open stay its own until released,
    // as the pad's do: `swallow_pad`.)
    static SCRIPT_KEPT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    // (Both see every poll: each keeps the buttons held from before it opened from being a
    // press. The save list: Load Game's characters, `hle::libs::savedata`.)
    if crate::gpu::buildfirst::pad_input(phys | script_bits) {
        crate::touchsticks::suspend();
        SCRIPT_KEPT.store(script_bits, Relaxed);
        return PadState::default();
    }
    let ime = crate::hle::libs::ime_dialog::pad_input(phys | script_bits, lx, ly);
    let list = crate::hle::libs::savedata::list_pad_input(phys | script_bits, lx, ly);
    // (The port's Advanced Settings panel likewise while it is open: `panel`. It also sees the
    // pad while closed, for the buttons that open it.)
    let panel = !ime && !list && crate::panel::pad_input(phys | script_bits, lx, ly);
    if ime || list || panel {
        crate::touchsticks::suspend();
        SCRIPT_KEPT.store(script_bits, Relaxed);
        return PadState::default();
    }
    let kept = SCRIPT_KEPT.load(Relaxed) & script_bits;
    SCRIPT_KEPT.store(kept, Relaxed);
    keyboard(&mut st);
    scripted(&mut st, crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
    for (i, &t) in PAD_DEFAULT.iter().enumerate() {
        if kept & (1 << i) != 0 {
            st.buttons &= !t;
        }
    }
    if st.l2 > 30 {
        st.buttons |= BTN_L2;
    }
    if st.r2 > 30 {
        st.buttons |= BTN_R2;
    }
    if st.buttons & BTN_L2 != 0 {
        st.l2 = st.l2.max(255);
    }
    if st.buttons & BTN_R2 != 0 {
        st.r2 = st.r2.max(255);
    }
    let cross = st.buttons & BTN_CROSS != 0;
    if CROSS_HELD.swap(cross, Relaxed) != cross && cross {
        CROSS_PRESSES.fetch_add(1, Relaxed);
    }
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real controller's finger: down is a new contact, a move keeps it, up lifts it; its
    /// place in the touch surface's units, the far edges inside.
    #[test]
    fn a_real_pads_finger_reaches_the_touch_pad_as_a_contact_of_its_own() {
        assert_eq!(touch_units(0.5, 0.5), (960, 471));
        assert_eq!(touch_units(1.0, 1.0), (1919, 942));
        assert_eq!(touch_units(-0.2, 2.0), (0, 942));
        pad_touch(true, Some((0.25, 0.5)));
        let a = PAD_FINGERS.lock()[0].unwrap();
        assert!(a.0 & PAD_CONTACTS != 0 && (a.1, a.2) == (480, 471));
        pad_touch(false, Some((0.75, 0.25)));
        let b = PAD_FINGERS.lock()[0].unwrap();
        assert_eq!(b, (a.0, 1440, 235), "a move keeps its contact");
        pad_touch(false, None);
        assert_eq!(PAD_FINGERS.lock()[0], None);
        pad_touch(true, Some((0.5, 0.5)));
        assert_ne!(PAD_FINGERS.lock()[0].unwrap().0, a.0, "a new touch is a new contact");
        pad_touch(false, None);
        pad_touch_finger(0, true, Some((0.1, 0.2)));
        pad_touch_finger(1, true, Some((1.0, 1.0)));
        let pair = *PAD_FINGERS.lock();
        assert_ne!(pair[0].unwrap().0, pair[1].unwrap().0);
        assert_eq!((pair[1].unwrap().1, pair[1].unwrap().2), (1919, 942));
        pad_touch_finger(0, false, None);
        assert_eq!(PAD_FINGERS.lock()[1], pair[1]);
        pad_touch_finger(1, false, Some((0.5, 0.5)));
        assert_eq!(PAD_FINGERS.lock()[1].unwrap().0, pair[1].unwrap().0);
        pad_touch_finger(1, true, Some((0.5, 0.5)));
        assert_ne!(PAD_FINGERS.lock()[1].unwrap().0, pair[1].unwrap().0);
        clear_pad_touches();
    }

    #[test]
    fn both_hid_contacts_reach_the_edges_and_inactive_or_short_reports_lift_them() {
        // Contact2: x1919,y1079. Real DualSense units scale to the console's last row942.
        let b = [3, 0xdc, 0x55, 0x20, 4, 0x7f, 0x77, 0x43];
        let f = hid_touches(&b, 0, true, 1080);
        assert_eq!(f, [Some((3, 1500, 451)), Some((4, 1919, 942))]);
        assert_eq!(hid_touches(&b[..4], 0, true, 1080), [f[0], None]);
        assert_eq!(hid_touches(&b, 0, false, 1080), [None; 2]);
        let mut up = b; up[0] |= 0x80;
        assert_eq!(hid_touches(&up, 0, true, 1080), [None, f[1]]);
        let ds4 = [1, 0x2c, 0xe1, 0x3a, 2, 0x7f, 0xe7, 0x3a];
        assert_eq!(hid_touches(&ds4, 0, true, TOUCH_SIZE.1), [Some((1, 300, 942)), Some((2, 1919, 942))]);
    }

    fn path(stroke: u32, start: std::time::Instant, dur: std::time::Duration, p: &[(u16, u16)]) -> Swipe {
        let mut points = [(0, 0); SWIPE_POINTS];
        points[..p.len()].copy_from_slice(p);
        Swipe { stroke, start, dur, points, n: p.len() }
    }

    /// A swipe's finger goes from one end to the other, rests on it and lifts.
    #[test]
    fn a_finger_moves_across_the_touch_pad() {
        let (start, ms) = (std::time::Instant::now(), std::time::Duration::from_millis);
        let s = path(7, start, ms(400), &[(400, 900), (1200, 100)]);
        assert_eq!(finger_at(&s, start), Some((7, 400, 900)));
        assert_eq!(finger_at(&s, start + ms(200)), Some((7, 800, 500)));
        assert_eq!(finger_at(&s, start + ms(400)), Some((7, 1200, 100)), "resting on the last point");
        assert_eq!(finger_at(&s, start + ms(499)), Some((7, 1200, 100)));
        assert_eq!(finger_at(&s, start + ms(500)), None);
    }

    /// A path of three points: equal time per length (a piece of 300 then one of 100: three
    /// quarters of the time on the first), through the corner, the finger down all the way.
    #[test]
    fn a_finger_follows_a_bent_path() {
        let (start, ms) = (std::time::Instant::now(), std::time::Duration::from_millis);
        let s = path(3, start, ms(400), &[(1000, 100), (1000, 400), (900, 400)]);
        assert_eq!(finger_at(&s, start + ms(150)), Some((3, 1000, 250)));
        assert_eq!(finger_at(&s, start + ms(300)), Some((3, 1000, 400)));
        assert_eq!(finger_at(&s, start + ms(350)), Some((3, 950, 400)));
        assert_eq!(finger_at(&s, start + ms(450)), Some((3, 900, 400)));
        assert_eq!(finger_at(&s, start + ms(500)), None);
        // A path that stays in place rests on its point.
        let still = path(4, start, ms(100), &[(5, 5), (5, 5)]);
        assert_eq!(finger_at(&still, start + ms(50)), Some((4, 5, 5)));
    }

    #[test]
    fn script_parses_and_applies() {
        let s = parse_script("700:cross; 760:down+ls_left:3 ;800:Cross").unwrap();
        assert_eq!(s.len(), 3);
        assert_eq!(s[0], Step { flip: 700, hold: 6, buttons: BTN_CROSS, sticks: vec![] });
        assert_eq!(s[1].buttons, BTN_DOWN);
        assert_eq!(parse_script("900:shake:120").unwrap()[0].buttons, SHAKE);
        assert_eq!(s[1].sticks, vec![Stick::LLeft]);
        assert_eq!(s[1].hold, 3);
        assert!(parse_script("700:jump").is_err());
        assert!(parse_script("x:cross").is_err());
    }

    #[test]
    fn default_layout_parses() {
        let l = parse_layout(DEFAULT_LAYOUT).unwrap();
        assert_eq!(l.retired, 0);
        let find = |src: Src, mods: u8| l.binds.iter().find(|b| b.src == src && b.mods == mods).map(|b| b.dst);
        assert_eq!(find(Src::Key(0x27), MOD_SHIFT), Some(Dst::Button(BTN_R1)));
        assert_eq!(find(Src::Key(0x20), 0), Some(Dst::Button(BTN_CIRCLE)));
        assert_eq!(find(Src::Key(0xA4), 0), Some(Dst::Walk));
        assert_eq!(find(Src::Key(0x1B), 0), Some(Dst::Button(BTN_OPTIONS)));
        assert_eq!(find(Src::Key(b'W'), 0), Some(Dst::Stick(Stick::LUp)));
        assert_eq!(find(Src::Key(0x25), 0), Some(Dst::Button(BTN_LEFT)));
    }

    /// A layout written before the mouse was left to the game still loads: its mouse bindings
    /// and settings are read past, and written back without them.
    #[test]
    fn old_mouse_lines_are_ignored() {
        let old = "# Mouse look\nmouse_look = 1\nmouse_look_raw = 1\nmouse_sensitivity = 1.0\nmouse_invert_y = 0\n\nW = ls_up\nMouse1 = r1             # attack\nShift+Mouse1 = r2\nWheelUp = up\nQ = r3\n";
        let l = parse_layout(old).unwrap();
        assert_eq!(l.retired, 7);
        assert_eq!(l.binds.len(), 2);
        let out = render(&l, old);
        assert!(!out.to_ascii_lowercase().contains("mouse1") && !out.contains("mouse_look") && !out.contains("WheelUp"), "{out}");
        assert!(out.contains("W = ls_up\nQ = r3\n"), "{out}");
        assert!(parse_src("Mouse1").is_none() && parse_src("shift+wheelup").is_none());
    }

    #[test]
    fn pad_lines_parse_and_write_back() {
        let text = format!("{DEFAULT_LAYOUT}\nPadA = circle\nPadB = cross\n");
        let l = parse_layout(&text).unwrap();
        assert_eq!(l.pad[0], BTN_CIRCLE);
        assert_eq!(l.pad[1], BTN_CROSS);
        assert_eq!(l.pad[2], BTN_SQUARE);
        assert!(l.pad_lines);
        let out = render(&l, &text);
        assert!(out.contains("PadA = circle\nPadB = cross\nPadX = square\n"), "{out}");
        let again = parse_layout(&out).unwrap();
        assert_eq!(again.pad, l.pad);
        assert_eq!(render(&again, &out), out);
        assert!(parse_layout("PadA = ls_up").is_err());
    }

    #[test]
    fn layout_file_round_trips() {
        let l = parse_layout(DEFAULT_LAYOUT).unwrap();
        assert_eq!(render(&l, DEFAULT_LAYOUT), DEFAULT_LAYOUT);
        // A rebinding keeps the other lines and every comment where it was.
        let mut m = l.clone();
        let i = m.binds.iter().position(|b| b.dst == Dst::Button(BTN_R1)).unwrap();
        m.binds[i].src = Src::Key(b'T');
        m.binds[i].mods = 0;
        let text = render(&m, DEFAULT_LAYOUT);
        let again = parse_layout(&text).unwrap();
        assert_eq!(again.binds.len(), l.binds.len());
        assert_eq!((again.binds[i].src, again.binds[i].mods), (Src::Key(b'T'), 0));
        assert_eq!(again.comments, l.comments);
        assert!(text.contains("T = r1                  # menus: next page"), "{text}");
        assert!(text.contains("LAlt = walk"));
    }

    #[test]
    fn modified_binding_wins() {
        let l = parse_layout("H = r1\nShift+H = r2\nCtrl+Shift+H = l3\n").unwrap();
        let got = |held: u8| applying(&l, Src::Key(b'H'), held).map(|b| b.dst).collect::<Vec<_>>();
        assert_eq!(got(0), vec![Dst::Button(BTN_R1)]);
        assert_eq!(got(MOD_SHIFT), vec![Dst::Button(BTN_R2)]);
        assert_eq!(got(MOD_SHIFT | MOD_CTRL), vec![Dst::Button(BTN_L3)]);
        assert_eq!(got(MOD_CTRL), vec![Dst::Button(BTN_R1)]);
    }

    #[test]
    fn layout_errors_name_the_line() {
        assert!(parse_layout("W = jump").unwrap_err().contains("line 1"));
        assert!(parse_layout("\nHyper+W = ls_up").unwrap_err().contains("line 2"));
        assert!(parse_layout("Hyper+W = ls_up").is_err());
        assert_eq!(key_code("f12"), Some(0x7B));
        assert_eq!(key_code("LAlt"), Some(0xA4));
        assert_eq!(parse_src("shift+G"), Some((Src::Key(b'G'), MOD_SHIFT)));
    }
}
