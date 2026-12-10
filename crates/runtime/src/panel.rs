//! Advanced Settings: the port's own settings panel, drawn by the presenter over the game's
//! picture (`crate::overlay`'s "panel" layer), never into the game's UI (docs/content-policy.md).
//! It changes the translation variables of `pcsettings` (the frame rate limit, render size,
//! window mode, upscaler and its mode, sharpening: `pcsettings::panel_items`, the catalog's
//! items this platform has) while the game runs; the setup app sets the same values before it
//! starts. A change is kept in pcsettings.txt and applied at once (`pcsettings::apply`).
//!
//! Opening and closing: the app menu's Settings… (⌘, on macOS), F2, the controller's PS / Guide
//! button, or its View and Menu buttons (Create / Share and Options on a PlayStation pad) held
//! together for a second. While it is open the game gets neutral input (as while the system
//! text box is open) and keeps running.
//!
//! Navigation: up and down choose a setting, left and right change its value, Cross / A (Enter)
//! applies the changes, Circle / B (Esc) closes and drops changes not applied. The selected
//! setting's description (the catalog's tooltip) shows under the list.

// (Windows draws the panel as the system box's list, `textbox::render`: the SDL window's layout
// and mouse below go unused there.)
#![cfg_attr(windows, allow(dead_code))]

use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A setting's values.
#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    /// The options' labels (the value is the index).
    Choice(Vec<String>),
    /// A number from `min` to `max` in steps of `step` (the value is its f32 bits).
    Slider { min: f32, max: f32, step: f32 },
}

/// A row of the panel: a setting, its value in effect and the value shown (changed, not yet
/// applied, when they differ).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// Its key in pcsettings.txt (`Setting_PC_<id>`).
    pub key: String,
    pub label: String,
    pub tooltip: String,
    pub values: Values,
    pub value: u32,
    pub pending: u32,
}

impl Row {
    /// The value `v` as shown.
    pub fn text(&self, v: u32) -> String {
        match &self.values {
            Values::Choice(o) => o.get(v as usize).cloned().unwrap_or_else(|| v.to_string()),
            Values::Slider { .. } => format!("{:.1}", f32::from_bits(v)),
        }
    }

    /// `v` moved `by` steps, kept within the values (no wrapping: the arrows show the ends).
    fn step(&self, v: u32, by: i32) -> u32 {
        match &self.values {
            Values::Choice(o) => (v as i64 + by as i64).clamp(0, o.len().saturating_sub(1) as i64) as u32,
            Values::Slider { min, max, step } => {
                let x = f32::from_bits(v) + *step * by as f32;
                // (On the step grid from `min`, against rounding drift.)
                let x = min + ((x - min) / step).round() * step;
                x.clamp(*min, *max).to_bits()
            }
        }
    }

    /// Whether the value can move left (`by` -1) or right (1) from what is shown.
    pub fn can_step(&self, by: i32) -> bool {
        self.step(self.pending, by) != self.pending
    }

    /// A value read from the store, made one of the row's (a stored option this platform does
    /// not offer shows as its last, such as Windows' exclusive fullscreen on a Mac).
    fn fit(&self, v: u32) -> u32 {
        match &self.values {
            Values::Choice(o) => v.min(o.len().saturating_sub(1) as u32),
            Values::Slider { min, max, .. } => {
                let x = f32::from_bits(v);
                if x.is_finite() { x.clamp(*min, *max).to_bits() } else { min.to_bits() }
            }
        }
    }
}

/// A step of the panel's navigation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Nav {
    Up,
    Down,
    Left,
    Right,
    Apply,
    Close,
}

/// A value to apply: the setting, its new value and how both read.
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub key: String,
    pub label: String,
    pub bits: u32,
    pub from: String,
    pub to: String,
}

/// What a step did.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    /// Nothing changed (an end of the list or of the values).
    Same,
    /// The selection or a shown value moved.
    Moved,
    /// The changes to keep and apply (none: Apply with nothing changed).
    Apply(Vec<Change>),
    /// The panel closes; changes not applied are dropped.
    Close,
}

/// The panel's state: the rows, the selected one and the first in view.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    pub rows: Vec<Row>,
    pub sel: usize,
    pub top: usize,
    /// The rows in view at most.
    pub visible: usize,
    /// The line under the description: what was applied last.
    pub status: String,
}

/// The rows in view at most (the list scrolls past them).
pub const VISIBLE: usize = 9;

impl Panel {
    pub fn new(rows: Vec<Row>) -> Self {
        Panel { rows, sel: 0, top: 0, visible: VISIBLE, status: String::new() }
    }

    /// The rows whose shown value is not applied yet.
    pub fn pending(&self) -> usize {
        self.rows.iter().filter(|r| r.pending != r.value).count()
    }

    /// Selects row `i` and keeps it in view.
    pub fn select(&mut self, i: usize) {
        if self.rows.is_empty() {
            return;
        }
        self.sel = i.min(self.rows.len() - 1);
        if self.sel < self.top {
            self.top = self.sel;
        }
        if self.sel >= self.top + self.visible {
            self.top = self.sel + 1 - self.visible;
        }
    }

    pub fn nav(&mut self, n: Nav) -> Outcome {
        let len = self.rows.len();
        match n {
            Nav::Close => Outcome::Close,
            _ if len == 0 => Outcome::Same,
            // (Up and down wrap round, as the system's save list does.)
            Nav::Up => {
                self.select((self.sel + len - 1) % len);
                Outcome::Moved
            }
            Nav::Down => {
                self.select((self.sel + 1) % len);
                Outcome::Moved
            }
            Nav::Left | Nav::Right => {
                let r = &mut self.rows[self.sel];
                let v = r.step(r.pending, if n == Nav::Left { -1 } else { 1 });
                if v == r.pending {
                    return Outcome::Same;
                }
                r.pending = v;
                Outcome::Moved
            }
            Nav::Apply => Outcome::Apply(
                self.rows
                    .iter()
                    .filter(|r| r.pending != r.value)
                    .map(|r| Change { key: r.key.clone(), label: r.label.clone(), bits: r.pending, from: r.text(r.value), to: r.text(r.pending) })
                    .collect(),
            ),
        }
    }

    /// The changes are kept and applied: they are the values in effect now.
    pub fn applied(&mut self, changes: &[Change]) {
        for c in changes {
            if let Some(r) = self.rows.iter_mut().find(|r| r.key == c.key) {
                r.value = c.bits;
                r.pending = c.bits;
            }
        }
        self.status = if changes.is_empty() {
            "Nothing to apply: left and right change the selected setting.".into()
        } else {
            format!("Applied and saved: {}.", changes.iter().map(|c| format!("{} {}", c.label, c.to)).collect::<Vec<_>>().join(", "))
        };
    }

    /// The values in effect as `now` reads them (the store): a value changed elsewhere (F11's
    /// window mode, the setup app's, `pcset`) shows; a row changed here and not applied keeps
    /// what it shows.
    pub fn refresh(&mut self, now: impl Fn(&str) -> Option<u32>) -> bool {
        let mut moved = false;
        for r in &mut self.rows {
            let Some(v) = now(&r.key) else { continue };
            let v = r.fit(v);
            if v != r.value {
                if r.pending == r.value {
                    r.pending = v;
                }
                r.value = v;
                moved = true;
            }
        }
        moved
    }
}

/// The panel's rows now: the catalog's items this platform has, their values from the store.
fn rows_now() -> Vec<Row> {
    use crate::pcsettings::{ItemKind, Platform, panel_items, panel_option_count, store};
    let platform = Platform::this();
    panel_items()
        .into_iter()
        .map(|it| {
            let values = match it.kind {
                ItemKind::Slider { min, max, .. } => Values::Slider { min, max, step: 0.1 },
                _ => {
                    let mut o = it.options();
                    o.truncate(panel_option_count(&it.id, o.len(), platform).max(1));
                    Values::Choice(o)
                }
            };
            let key = it.key();
            let mut row = Row { key, label: it.label, tooltip: it.tooltip, values, value: 0, pending: 0 };
            let v = row.fit(store::value(&row.key).unwrap_or(0));
            (row.value, row.pending) = (v, v);
            row
        })
        .collect()
}

static PANEL: Mutex<Option<Panel>> = Mutex::new(None);
/// The panel is open (read on every input poll; `PANEL` holds its state).
static OPEN: AtomicBool = AtomicBool::new(false);
/// Changes to what the panel shows (it is drawn again when this moves).
static EDITS: AtomicU64 = AtomicU64::new(0);
/// The store's change count the rows were last read at (`store::GENERATION`).
static STORE_SEEN: AtomicU64 = AtomicU64::new(0);

/// Whether the panel is open (the game's input is held back meanwhile).
pub fn active() -> bool {
    OPEN.load(Relaxed)
}

/// Opens the panel (`how`: what opened it, for the log).
pub fn open(how: &str) {
    let mut g = PANEL.lock();
    if g.is_some() {
        return;
    }
    STORE_SEEN.store(crate::pcsettings::store::GENERATION.load(Relaxed), Relaxed);
    let p = Panel::new(rows_now());
    crate::info!("panel: Advanced Settings open ({how}): {}", p.rows.iter().map(|r| format!("{} {}", r.label, r.text(r.value))).collect::<Vec<_>>().join(", "));
    *g = Some(p);
    OPEN.store(true, Relaxed);
    EDITS.fetch_add(1, Relaxed);
}

/// Closes the panel; changes not applied are dropped.
pub fn close(how: &str) {
    let Some(p) = PANEL.lock().take() else { return };
    OPEN.store(false, Relaxed);
    EDITS.fetch_add(1, Relaxed);
    let dropped = p.pending();
    crate::info!("panel: Advanced Settings closed ({how}){}", if dropped > 0 { format!(", {dropped} change(s) not applied dropped") } else { String::new() });
}

pub fn toggle(how: &str) {
    if active() { close(how) } else { open(how) }
}

/// A navigation step (from the pad, the keys, the mouse or the control channel); false when
/// the panel is not open.
pub fn nav(n: Nav, how: &str) -> bool {
    let mut g = PANEL.lock();
    let Some(p) = g.as_mut() else { return false };
    match p.nav(n) {
        Outcome::Same => {}
        Outcome::Moved => {
            EDITS.fetch_add(1, Relaxed);
        }
        Outcome::Close => {
            drop(g);
            close(how);
        }
        Outcome::Apply(changes) => {
            p.applied(&changes);
            EDITS.fetch_add(1, Relaxed);
            drop(g);
            if !changes.is_empty() {
                commit(changes);
            }
        }
    }
    true
}

/// Keeps and applies the changes, on a thread of the panel's own (not the game's thread that
/// polled the pad, nor the window's): pcsettings.txt written, then `pcsettings::apply`.
fn commit(changes: Vec<Change>) {
    use std::sync::mpsc::{Sender, channel};
    static WORKER: Mutex<Option<Sender<Vec<Change>>>> = Mutex::new(None);
    let mut w = WORKER.lock();
    let tx = w.get_or_insert_with(|| {
        let (tx, rx) = channel::<Vec<Change>>();
        let _ = std::thread::Builder::new().name("settings panel".into()).spawn(move || {
            for changes in rx {
                for c in &changes {
                    crate::info!("panel: {} {} -> {}", c.label, c.from, c.to);
                    if !crate::pcsettings::store::set_value(&c.key, c.bits) {
                        crate::warn!("panel: {} not kept (no such setting)", c.key);
                    }
                }
                crate::pcsettings::apply();
                crate::info!("panel: applied {} change(s)", changes.len());
            }
        });
        tx
    });
    let _ = tx.send(changes);
}

/// The pad's buttons held (bit i: `input::PAD_BUTTONS[i]`; bit `GUIDE_BIT`: the PS / Guide
/// button) and its left stick (XInput's range, y up), each poll of the game's pad: opens and
/// closes the panel (the Guide button; View and Menu held for `COMBO_HOLD`) and, while it is
/// open, moves in it. True while the panel is open and at the poll that closes it (the game
/// gets no input then).
pub fn pad_input(phys: u32, lx: i16, ly: i16) -> bool {
    const A: u32 = 1 << 0;
    const B: u32 = 1 << 1;
    const VIEW: u32 = 1 << 10;
    const MENU: u32 = 1 << 11;
    const UP: u32 = 1 << 12;
    const DOWN: u32 = 1 << 13;
    const LEFT: u32 = 1 << 14;
    const RIGHT: u32 = 1 << 15;
    const HALF: i16 = 16384;
    static LAST: AtomicU32 = AtomicU32::new(0);
    // (When View and Menu were first held together, and whether that hold toggled already.)
    static COMBO: Mutex<(Option<Instant>, bool)> = Mutex::new((None, false));
    static REPEAT: Mutex<Option<(u32, Instant)>> = Mutex::new(None);
    let mut held = phys;
    if ly > HALF {
        held |= UP;
    }
    if ly < -HALF {
        held |= DOWN;
    }
    if lx < -HALF {
        held |= LEFT;
    }
    if lx > HALF {
        held |= RIGHT;
    }
    // (Every poll, so that a button held when the panel opens is no press.)
    let was = LAST.swap(held, Relaxed);
    let pressed = held & !was;
    let now = Instant::now();
    {
        let mut c = COMBO.lock();
        if held & (VIEW | MENU) == VIEW | MENU {
            // While both are held the game gets neutral input and neither button until it is
            // released: pressed together (in one poll), the game never sees the Options press
            // that would open its own menu. (One pressed a poll before the other reaches it.)
            crate::input::swallow_pad(VIEW | MENU);
            let since = *c.0.get_or_insert(now);
            if !c.1 && now - since >= COMBO_HOLD {
                c.1 = true;
                drop(c);
                toggle("View + Menu held");
            }
            return true;
        } else {
            *c = (None, false);
        }
    }
    if pressed & GUIDE_BIT != 0 {
        toggle("PS / Guide button");
        return true;
    }
    if !active() {
        return false;
    }
    if pressed & A != 0 {
        nav(Nav::Apply, "pad");
    } else if pressed & B != 0 {
        nav(Nav::Close, "pad");
        // (Kept from the game until released; this poll's input is neutral.)
        crate::input::swallow_pad(B);
        return true;
    }
    // Up, down, left and right repeat while held (first after `REPEAT_FIRST`).
    let dir = [UP, DOWN, LEFT, RIGHT].into_iter().find(|d| held & d != 0).unwrap_or(0);
    let mut r = REPEAT.lock();
    let step = if dir == 0 {
        *r = None;
        false
    } else if pressed & dir != 0 || r.is_none_or(|(d, _)| d != dir) {
        *r = Some((dir, now + REPEAT_FIRST));
        true
    } else if r.is_some_and(|(_, next)| now >= next) {
        *r = Some((dir, now + REPEAT_NEXT));
        true
    } else {
        false
    };
    drop(r);
    if step {
        nav(
            match dir {
                UP => Nav::Up,
                DOWN => Nav::Down,
                LEFT => Nav::Left,
                _ => Nav::Right,
            },
            "pad",
        );
    }
    true
}

/// The PS / Guide button's bit in `pad_input`'s buttons (past the 16 of `input::PAD_BUTTONS`).
pub const GUIDE_BIT: u32 = 1 << 16;
/// The XInput button word's bit the window's controller code sets for the PS / Guide button
/// (XInput's own `XINPUT_GAMEPAD_GUIDE` of XInputGetStateEx).
pub const XINPUT_GUIDE: u16 = 0x0400;
/// View and Menu held together this long open or close the panel.
pub const COMBO_HOLD: Duration = Duration::from_millis(1000);
const REPEAT_FIRST: Duration = Duration::from_millis(400);
const REPEAT_NEXT: Duration = Duration::from_millis(130);

/// The panel's hotkey (F2: F1 frees the mouse, F10 saves frames, F11 is fullscreen).
pub const HOTKEY_VK: u8 = 0x71;

/// A key pressed in the game's window (Windows' virtual-key code): true when the panel takes
/// it (F2 always; every key while the panel is open). Up and Down (W, S) choose, Left and Right
/// (A, D) change, Enter (Space, E) applies, Esc (Backspace) closes.
pub fn key_down(vk: u8, repeat: bool) -> bool {
    if vk == HOTKEY_VK {
        if !repeat {
            toggle("F2");
        }
        return true;
    }
    if !active() {
        return false;
    }
    crate::input::note_device(crate::input::DEVICE_KBM);
    let n = match vk {
        0x26 | 0x57 => Some(Nav::Up),
        0x28 | 0x53 => Some(Nav::Down),
        0x25 | 0x41 => Some(Nav::Left),
        0x27 | 0x44 => Some(Nav::Right),
        0x0D | 0x20 | 0x45 if !repeat => Some(Nav::Apply),
        0x1B | 0x08 if !repeat => Some(Nav::Close),
        _ => None,
    };
    if let Some(n) = n {
        nav(n, "keys");
    }
    true
}

/// The mouse wheel over the window while the panel is open: `delta` in WM_MOUSEWHEEL's units
/// (120 a notch, up positive), the rest short of a notch carried (touchpads scroll in small
/// steps).
pub fn wheel(delta: i32) {
    static REST: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    let total = REST.load(Relaxed) + delta;
    let notches = total / 120;
    REST.store(total - notches * 120, Relaxed);
    for _ in 0..notches.unsigned_abs().min(VISIBLE as u32) {
        nav(if notches > 0 { Nav::Up } else { Nav::Down }, "wheel");
    }
}

/// A click at (x, y) in the window's pixels while the panel is open: a row selects it, its
/// value's arrows change it, the Apply and Close buttons do theirs; the right button closes.
/// (The SDL window's, macOS and Linux: Windows' panel is the system box's list, whose layout
/// is not `Geometry`.)
pub fn click(x: i32, y: i32, left: bool) {
    if !active() {
        return;
    }
    if !left {
        nav(Nav::Close, "right click");
        return;
    }
    let Some(placed) = *PLACED.lock() else { return };
    let (px, py, s, geo) = placed;
    let (ux, uy) = ((x - px as i32) as f32 / s, (y - py as i32) as f32 / s);
    match geo.hit(ux, uy) {
        Some(Hit::Row(i, side)) => {
            let mut g = PANEL.lock();
            let Some(p) = g.as_mut() else { return };
            let i = p.top + i;
            if i >= p.rows.len() {
                return;
            }
            if p.sel != i {
                p.select(i);
                EDITS.fetch_add(1, Relaxed);
            }
            drop(g);
            match side {
                -1 => nav(Nav::Left, "click"),
                1 => nav(Nav::Right, "click"),
                _ => true,
            };
        }
        Some(Hit::Apply) => {
            nav(Nav::Apply, "click");
        }
        Some(Hit::Close) => {
            nav(Nav::Close, "click");
        }
        None => {}
    }
}

/// Control channel `panel ...` (tests without a controller): open, close, toggle, up, down,
/// left, right, apply, back, state.
pub fn control(arg: &str) -> Result<(), String> {
    match arg {
        "open" => open("control"),
        "close" => close("control"),
        "toggle" => toggle("control"),
        "state" => {
            let g = PANEL.lock();
            match g.as_ref() {
                None => crate::info!("panel: closed"),
                Some(p) => crate::info!(
                    "panel: open, row {} of {} selected, {} not applied: {}",
                    p.sel + 1,
                    p.rows.len(),
                    p.pending(),
                    p.rows.iter().map(|r| if r.pending != r.value { format!("{} {} (shown {})", r.label, r.text(r.value), r.text(r.pending)) } else { format!("{} {}", r.label, r.text(r.value)) }).collect::<Vec<_>>().join(", ")
                ),
            }
        }
        _ => {
            let n = match arg {
                "up" => Nav::Up,
                "down" => Nav::Down,
                "left" => Nav::Left,
                "right" => Nav::Right,
                "apply" => Nav::Apply,
                "back" => Nav::Close,
                _ => return Err(format!("panel: '{arg}': open, close, toggle, up, down, left, right, apply, back or state")),
            };
            if !nav(n, "control") {
                return Err("panel: not open".into());
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Drawing

/// The panel's layout in design units (a 1080-line picture's pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub rows: usize,
    pub scroll: bool,
}

pub const W: f32 = 960.0;
const SIDE: f32 = 32.0;
const ROW_TOP: f32 = 88.0;
const ROW_PITCH: f32 = 58.0;
const ROW_H: f32 = 52.0;
const VALUE_X: f32 = 500.0;
const VALUE_W: f32 = 420.0;
const ARROW_W: f32 = 16.0;
const SCROLL_H: f32 = 30.0;
const DESC_LINE: f32 = 30.0;
const DESC_LINES: usize = 3;
const STATUS_H: f32 = 36.0;
const HINT_LINE: f32 = 27.0;
const BUTTON_W: f32 = 132.0;
const BUTTON_H: f32 = 46.0;

/// What a point of the panel is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hit {
    /// A row in view and the side of its value clicked (-1 the left arrow's half, 1 the right
    /// one's, 0 the label).
    Row(usize, i32),
    Apply,
    Close,
}

impl Geometry {
    fn rows_end(&self) -> f32 {
        ROW_TOP + self.rows.max(1) as f32 * ROW_PITCH
    }
    fn desc_top(&self) -> f32 {
        self.rows_end() + if self.scroll { SCROLL_H } else { 0.0 } + 14.0
    }
    fn status_top(&self) -> f32 {
        self.desc_top() + DESC_LINES as f32 * DESC_LINE + 6.0
    }
    fn footer_top(&self) -> f32 {
        self.status_top() + STATUS_H + 12.0
    }
    pub fn height(&self) -> f32 {
        self.footer_top() + 2.0 * HINT_LINE + 26.0
    }
    fn button(&self, apply: bool) -> (f32, f32, f32, f32) {
        let x = W - SIDE - BUTTON_W - if apply { BUTTON_W + 14.0 } else { 0.0 };
        (x, self.footer_top() + 6.0, BUTTON_W, BUTTON_H)
    }
    fn hit(&self, x: f32, y: f32) -> Option<Hit> {
        let inside = |r: (f32, f32, f32, f32)| x >= r.0 && x < r.0 + r.2 && y >= r.1 && y < r.1 + r.3;
        if inside(self.button(true)) {
            return Some(Hit::Apply);
        }
        if inside(self.button(false)) {
            return Some(Hit::Close);
        }
        if x < SIDE || x >= W - SIDE || y < ROW_TOP || y >= self.rows_end() {
            return None;
        }
        let i = ((y - ROW_TOP) / ROW_PITCH) as usize;
        if y - ROW_TOP - i as f32 * ROW_PITCH >= ROW_H || i >= self.rows {
            return None;
        }
        let side = if x < VALUE_X { 0 } else if x < VALUE_X + VALUE_W / 2.0 { -1 } else { 1 };
        Some(Hit::Row(i, side))
    }
}

/// Where the panel was last placed (its top-left in the window's pixels, its scale) and its
/// layout: the mouse's clicks are found in it.
static PLACED: Mutex<Option<(u32, u32, f32, Geometry)>> = Mutex::new(None);

/// The panel's scale for a picture `pw` x `ph` (designed at 1080 lines; never wider than the
/// picture's 96%).
pub fn scale_for(pw: u32, ph: u32) -> f32 {
    (ph as f32 / 1080.0).min(pw as f32 * 0.96 / W).max(0.35)
}

/// Words of `text` in lines no wider than `max` (by `measure`), `lines` at most (the last
/// cut short with an ellipsis).
pub fn wrap(text: &str, max: f32, lines: usize, measure: impl Fn(&str) -> f32) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let candidate = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
        if line.is_empty() || measure(&candidate) <= max {
            line = candidate;
        } else {
            out.push(std::mem::replace(&mut line, word.to_string()));
        }
    }
    if !line.is_empty() {
        out.push(line);
    }
    if out.len() > lines {
        out.truncate(lines);
        let last = out.last_mut().unwrap();
        while !last.is_empty() && measure(&format!("{last}…")) > max {
            last.pop();
        }
        last.push('…');
    }
    out
}

/// The panel's buttons and keys, named as the controller in use shows them.
fn hints() -> [String; 2] {
    let (ok, back) = if crate::input::pad_is_playstation() { ("Cross", "Circle") } else { ("A", "B") };
    let menu = if cfg!(target_os = "macos") { "F2 or Cmd+," } else { "F2" };
    [format!("Up/Down Choose    Left/Right Change    {ok} Apply    {back} Close"), format!("Keys: arrows, Enter applies, Esc closes; {menu} opens and closes")]
}

/// The panel drawn, its key and size.
pub struct Picture {
    pub key: (u64, u64),
    pub w: u32,
    pub h: u32,
    pub px: Arc<Vec<u8>>,
}

/// The last drawing: its key and pixels.
static DRAWN: Mutex<Option<((u64, u64), Arc<Vec<u8>>, u32, u32, Geometry, f32)>> = Mutex::new(None);

/// The panel as a picture for a frame shown at `pw` x `ph` (None when it is closed); drawn
/// again only when what it shows, the picture's size or HDR change. `hdr`: HDR10 values.
pub fn picture(pw: u32, ph: u32, hdr: bool) -> Option<Picture> {
    if !active() {
        *PLACED.lock() = None;
        return None;
    }
    // (A value changed elsewhere since: shown.)
    let store = crate::pcsettings::store::GENERATION.load(Relaxed);
    if STORE_SEEN.swap(store, Relaxed) != store {
        let mut g = PANEL.lock();
        if let Some(p) = g.as_mut()
            && p.refresh(|k| crate::pcsettings::store::value(k))
        {
            EDITS.fetch_add(1, Relaxed);
        }
    }
    let key = (EDITS.load(Relaxed), (pw as u64) << 32 | (ph as u64) << 1 | hdr as u64);
    let mut d = DRAWN.lock();
    if let Some((k, px, w, h, _, _)) = d.as_ref()
        && *k == key
    {
        return Some(Picture { key, w: *w, h: *h, px: px.clone() });
    }
    let view = PANEL.lock().clone()?;
    let s = scale_for(pw, ph);
    let (mut px, w, h, geo) = render(&view, s);
    if hdr {
        crate::textbox::to_pq(&mut px, 203.0);
    }
    let px = Arc::new(px);
    *d = Some((key, px.clone(), w, h, geo, s));
    Some(Picture { key, w, h, px })
}

/// Where the overlay put the panel (its top-left in the window's pixels), for the mouse.
pub fn placed(x: u32, y: u32) {
    let d = DRAWN.lock();
    if let Some((_, _, _, _, geo, s)) = d.as_ref() {
        *PLACED.lock() = Some((x, y, *s, *geo));
    }
}

/// The panel at scale `s`: top-down BGRA pixels (alpha 255), its size and layout.
#[cfg(unix)]
fn render(p: &Panel, s: f32) -> (Vec<u8>, u32, u32, Geometry) {
    use crate::platform::text::{Align, Canvas};
    let shown = p.rows.len().min(p.visible);
    let geo = Geometry { rows: shown, scroll: p.rows.len() > p.visible };
    let (w, h) = ((W * s).round() as u32, (geo.height() * s).round() as u32);
    const BACK: [u8; 3] = [14, 13, 16];
    const BRONZE: [u8; 3] = [150, 134, 104];
    const INK: [u8; 3] = [226, 216, 194];
    const MUTED: [u8; 3] = [150, 144, 132];
    const CHANGED: [u8; 3] = [236, 196, 110];
    let mut c = Canvas { pixels: [BACK[2], BACK[1], BACK[0], 255].repeat((w * h) as usize), w: w as usize, h: h as usize, scale: s };
    let hd = h as f32 / s;
    // The frame: a bronze edge and a darker line inside it (the system boxes' look).
    c.fill((0.0, 0.0, W, 2.0), BRONZE);
    c.fill((0.0, hd - 2.0, W, 2.0), BRONZE);
    c.fill((0.0, 0.0, 2.0, hd), BRONZE);
    c.fill((W - 2.0, 0.0, 2.0, hd), BRONZE);
    c.label("Advanced Settings", (SIDE, 18.0, 560.0, 44.0), 34.0, [236, 226, 200], Align::Left);
    let platform = match crate::pcsettings::Platform::this() {
        crate::pcsettings::Platform::Windows => "Windows",
        crate::pcsettings::Platform::MacOS => "macOS",
        crate::pcsettings::Platform::Linux => "Linux",
    };
    c.label(&format!("PriSm5 \u{00B7} {platform}"), (W - SIDE - 300.0, 24.0, 300.0, 32.0), 21.0, MUTED, Align::Right);
    c.fill((SIDE, 72.0, W - 2.0 * SIDE, 1.0), [66, 61, 52]);
    for (i, r) in p.rows.iter().skip(p.top).take(shown).enumerate() {
        let top = ROW_TOP + i as f32 * ROW_PITCH;
        let selected = p.top + i == p.sel;
        let changed = r.pending != r.value;
        let (back, ink, dim) = if selected { (BRONZE, [12, 11, 10], [104, 92, 70]) } else { ([24, 23, 26], INK, [62, 58, 52]) };
        c.fill((SIDE, top, W - 2.0 * SIDE, ROW_H), back);
        c.label(&r.label, (SIDE + 18.0, top, VALUE_X - SIDE - 30.0, ROW_H), 26.0, ink, Align::Left);
        let arrow_h = 22.0;
        let ay = top + (ROW_H - arrow_h) / 2.0;
        c.arrow((VALUE_X + 8.0, ay, ARROW_W, arrow_h), false, if r.can_step(-1) { ink } else { dim });
        c.arrow((VALUE_X + VALUE_W - 8.0 - ARROW_W, ay, ARROW_W, arrow_h), true, if r.can_step(1) { ink } else { dim });
        let value = if changed { format!("{} \u{2022}", r.text(r.pending)) } else { r.text(r.pending) };
        let vcolor = if !changed { ink } else if selected { [96, 40, 0] } else { CHANGED };
        c.label(&value, (VALUE_X + 36.0, top, VALUE_W - 72.0, ROW_H), 26.0, vcolor, Align::Center);
    }
    if geo.scroll {
        let y = geo.rows_end();
        let more = match (p.top > 0, p.top + shown < p.rows.len()) {
            (true, true) => "More above and below",
            (true, false) => "More above",
            (false, true) => "More below",
            _ => "",
        };
        c.label(more, (SIDE + 4.0, y, 400.0, SCROLL_H), 20.0, MUTED, Align::Left);
        c.label(&format!("{} / {}", p.sel + 1, p.rows.len()), (W - SIDE - 200.0, y, 196.0, SCROLL_H), 20.0, MUTED, Align::Right);
    }
    // The selected setting's description.
    let desc_top = geo.desc_top();
    c.fill((SIDE, desc_top - 8.0, W - 2.0 * SIDE, 1.0), [66, 61, 52]);
    if let Some(r) = p.rows.get(p.sel) {
        let max = W - 2.0 * SIDE - 8.0;
        for (i, line) in wrap(&r.tooltip, max, DESC_LINES, |t| c.label_width(t, 23.0)).iter().enumerate() {
            c.label(line, (SIDE + 4.0, desc_top + i as f32 * DESC_LINE, max, DESC_LINE), 23.0, [206, 198, 182], Align::Left);
        }
    }
    let pending = p.pending();
    let (status, scolor) = if pending > 0 {
        let (ok, back) = if crate::input::pad_is_playstation() { ("Cross", "Circle") } else { ("A", "B") };
        let what = if pending == 1 { "1 change not applied: {ok} or Enter applies it, {back} or Esc drops it.".to_string() } else { format!("{pending} changes not applied: {{ok}} or Enter applies them, {{back}} or Esc drops them.") };
        (what.replace("{ok}", ok).replace("{back}", back), CHANGED)
    } else {
        (p.status.clone(), [170, 196, 150])
    };
    c.label(&status, (SIDE + 4.0, geo.status_top(), W - 2.0 * SIDE - 8.0, STATUS_H), 21.0, scolor, Align::Left);
    let ft = geo.footer_top();
    c.fill((SIDE, ft - 6.0, W - 2.0 * SIDE, 1.0), [66, 61, 52]);
    let hint_w = geo.button(true).0 - SIDE - 16.0;
    for (i, line) in hints().iter().enumerate() {
        c.label(line, (SIDE + 4.0, ft + 4.0 + i as f32 * HINT_LINE, hint_w, HINT_LINE), 19.0, [168, 160, 146], Align::Left);
    }
    for (apply, text) in [(true, "Apply"), (false, "Close")] {
        let b = geo.button(apply);
        let lit = apply && pending > 0;
        c.fill(b, if lit { BRONZE } else { [66, 61, 52] });
        c.fill((b.0 + 2.0, b.1 + 2.0, b.2 - 4.0, b.3 - 4.0), if lit { BRONZE } else { [28, 27, 30] });
        c.label(text, b, 23.0, if lit { [12, 11, 10] } else { INK }, Align::Center);
    }
    (c.pixels, w, h, geo)
}

/// The panel at scale `s` on Windows: the system box's list (`textbox::render`, GDI) with a row
/// a setting, its value at the right and the selected one's description under it.
#[cfg(windows)]
fn render(p: &Panel, s: f32) -> (Vec<u8>, u32, u32, Geometry) {
    let shown = p.rows.len().min(p.visible);
    let geo = Geometry { rows: shown, scroll: p.rows.len() > p.visible };
    let rows = p
        .rows
        .iter()
        .enumerate()
        .skip(p.top)
        .take(shown)
        .map(|(i, r)| {
            let value = if r.pending != r.value { format!("< {} > *", r.text(r.pending)) } else { format!("< {} >", r.text(r.pending)) };
            (r.label.clone(), value, if i == p.sel { r.tooltip.clone() } else { String::new() })
        })
        .collect();
    let pending = p.pending();
    let status = if pending > 0 { format!("{pending} not applied") } else { p.status.clone() };
    let [pad, keys] = hints();
    let content = crate::textbox::Content {
        title: "Advanced Settings".into(),
        text: String::new(),
        placeholder: String::new(),
        max_len: 0,
        caret: false,
        hint: format!("{pad}\n{keys}"),
        keys: None,
        list: Some(crate::textbox::List { rows, selected: p.sel - p.top, above: p.top > 0, below: p.top + shown < p.rows.len(), position: status }),
    };
    let frame_h = (s * 1080.0).round() as u32;
    let (px, w, h) = crate::textbox::render(&content, frame_h);
    (px, w, h, geo)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choice(key: &str, opts: &[&str], v: u32) -> Row {
        Row { key: key.into(), label: key.into(), tooltip: format!("{key}'s tooltip"), values: Values::Choice(opts.iter().map(|s| s.to_string()).collect()), value: v, pending: v }
    }

    fn sample() -> Panel {
        Panel::new(vec![
            choice("Setting_PC_FrameRateLimit", &["30 FPS", "60 FPS", "Uncapped", "Automatic"], 1),
            choice("Setting_PC_RenderScale", &["Visual Mode", "50%", "60%"], 0),
            choice("Setting_PC_Sharpness", &["Off", "25%"], 0),
        ])
    }

    #[test]
    fn up_and_down_move_and_wrap() {
        let mut p = sample();
        assert_eq!(p.nav(Nav::Down), Outcome::Moved);
        assert_eq!(p.sel, 1);
        assert_eq!(p.nav(Nav::Down), Outcome::Moved);
        assert_eq!(p.nav(Nav::Down), Outcome::Moved);
        assert_eq!(p.sel, 0);
        assert_eq!(p.nav(Nav::Up), Outcome::Moved);
        assert_eq!(p.sel, 2);
    }

    #[test]
    fn left_and_right_change_the_shown_value_within_its_ends() {
        let mut p = sample();
        assert_eq!(p.nav(Nav::Left), Outcome::Moved);
        assert_eq!(p.rows[0].pending, 0);
        assert_eq!(p.rows[0].value, 1, "not applied before Apply");
        assert_eq!(p.nav(Nav::Left), Outcome::Same, "no wrapping past the first option");
        assert!(!p.rows[0].can_step(-1) && p.rows[0].can_step(1));
        for _ in 0..5 {
            p.nav(Nav::Right);
        }
        assert_eq!(p.rows[0].pending, 3);
        assert_eq!(p.rows[0].text(3), "Automatic");
        assert_eq!(p.pending(), 1);
    }

    #[test]
    fn apply_gives_the_changes_and_makes_them_the_values() {
        let mut p = sample();
        p.nav(Nav::Left); // Frame Rate Limit 30 FPS
        p.nav(Nav::Down);
        p.nav(Nav::Right); // Render Scale 50%
        let Outcome::Apply(changes) = p.nav(Nav::Apply) else { panic!() };
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0], Change { key: "Setting_PC_FrameRateLimit".into(), label: "Setting_PC_FrameRateLimit".into(), bits: 0, from: "60 FPS".into(), to: "30 FPS".into() });
        assert_eq!((changes[1].bits, changes[1].to.as_str()), (1, "50%"));
        p.applied(&changes);
        assert_eq!(p.pending(), 0);
        assert_eq!(p.rows[0].value, 0);
        assert!(p.status.contains("30 FPS"), "{}", p.status);
        let Outcome::Apply(none) = p.nav(Nav::Apply) else { panic!() };
        assert!(none.is_empty());
    }

    #[test]
    fn close_is_close_and_an_empty_panel_stays_put() {
        let mut p = sample();
        assert_eq!(p.nav(Nav::Close), Outcome::Close);
        let mut e = Panel::new(Vec::new());
        assert_eq!(e.nav(Nav::Down), Outcome::Same);
        assert_eq!(e.nav(Nav::Right), Outcome::Same);
        assert_eq!(e.nav(Nav::Close), Outcome::Close);
    }

    #[test]
    fn the_list_scrolls_to_keep_the_selection_in_view() {
        let mut p = Panel::new((0..12).map(|i| choice(&format!("K{i}"), &["a", "b"], 0)).collect());
        for _ in 0..10 {
            p.nav(Nav::Down);
        }
        assert_eq!((p.sel, p.top), (10, 2));
        p.nav(Nav::Down);
        p.nav(Nav::Down); // wraps to the first
        assert_eq!((p.sel, p.top), (0, 0));
    }

    #[test]
    fn values_changed_elsewhere_show_unless_changed_here() {
        let mut p = sample();
        p.nav(Nav::Down);
        p.nav(Nav::Right); // Render Scale shown 50%, not applied
        let store = |k: &str| match k {
            "Setting_PC_FrameRateLimit" => Some(2),
            "Setting_PC_RenderScale" => Some(2),
            // (A stored option this platform does not offer: its last.)
            "Setting_PC_Sharpness" => Some(7),
            _ => None,
        };
        assert!(p.refresh(store));
        assert_eq!((p.rows[0].value, p.rows[0].pending), (2, 2));
        assert_eq!((p.rows[1].value, p.rows[1].pending), (2, 1), "the change made here stays shown");
        assert_eq!((p.rows[2].value, p.rows[2].pending), (1, 1));
        assert!(!p.refresh(store));
    }

    #[test]
    fn sliders_step_on_their_grid() {
        let r = Row { key: "k".into(), label: "k".into(), tooltip: String::new(), values: Values::Slider { min: 0.1, max: 3.0, step: 0.1 }, value: 1.0f32.to_bits(), pending: 1.0f32.to_bits() };
        let up = f32::from_bits(r.step(r.pending, 1));
        assert!((up - 1.1).abs() < 1e-5);
        assert_eq!(f32::from_bits(r.step(3.0f32.to_bits(), 1)), 3.0);
        assert_eq!(r.text(1.0f32.to_bits()), "1.0");
    }

    #[test]
    fn platforms_offer_their_own_settings() {
        use crate::pcsettings::{PanelHost, Platform, panel_offers, panel_option_count};
        let mac = PanelHost { platform: Platform::MacOS, upscaler: true };
        let linux = PanelHost { platform: Platform::Linux, upscaler: false };
        let win = PanelHost { platform: Platform::Windows, upscaler: true };
        let offered = |h: PanelHost| crate::pcsettings::PANEL_IDS.iter().filter(|id| panel_offers(id, 3, h)).copied().collect::<Vec<_>>();
        assert_eq!(offered(mac), ["FrameRateLimit", "RenderScale", "WindowMode", "AntiAliasing", "UpscaleMode", "Sharpness"]);
        assert_eq!(offered(linux), ["FrameRateLimit", "RenderScale", "WindowMode", "AntiAliasing", "Sharpness"]);
        assert_eq!(offered(win), crate::pcsettings::PANEL_IDS);
        // (A monitor list of one: no row.)
        assert!(!panel_offers("Monitor", 1, win));
        assert_eq!(panel_option_count("WindowMode", 3, Platform::MacOS), 2);
        assert_eq!(panel_option_count("WindowMode", 3, Platform::Linux), 2);
        assert_eq!(panel_option_count("WindowMode", 3, Platform::Windows), 3);
        assert_eq!(panel_option_count("FrameRateLimit", 4, Platform::MacOS), 4);
        // Every id is in the catalog, and the game's own settings and bindings are not offered.
        let catalog: Vec<String> = crate::pcsettings::items().into_iter().chain(crate::pcsettings::graphics_items()).map(|i| i.id).collect();
        for id in crate::pcsettings::PANEL_IDS {
            assert!(catalog.iter().any(|c| c == id), "{id} not in the catalog");
        }
        assert!(!crate::pcsettings::PANEL_IDS.contains(&"MouseSensitivity"));
    }

    #[test]
    fn wrap_keeps_lines_within_the_width() {
        let m = |t: &str| t.chars().count() as f32 * 10.0;
        let lines = wrap("one two three four five six seven eight", 100.0, 3, m);
        assert_eq!(lines, ["one two", "three four", "five six…"]);
        assert!(lines.iter().all(|l| m(l) <= 100.0));
        assert_eq!(wrap("", 100.0, 3, m), Vec::<String>::new());
    }

    #[test]
    fn clicks_find_rows_values_and_buttons() {
        let g = Geometry { rows: 6, scroll: false };
        assert_eq!(g.hit(100.0, ROW_TOP + 10.0), Some(Hit::Row(0, 0)));
        assert_eq!(g.hit(VALUE_X + 20.0, ROW_TOP + ROW_PITCH + 10.0), Some(Hit::Row(1, -1)));
        assert_eq!(g.hit(VALUE_X + VALUE_W - 20.0, ROW_TOP + 10.0), Some(Hit::Row(0, 1)));
        assert_eq!(g.hit(100.0, ROW_TOP + 6.0 * ROW_PITCH + 5.0), None);
        let b = g.button(true);
        assert_eq!(g.hit(b.0 + 5.0, b.1 + 5.0), Some(Hit::Apply));
        let b = g.button(false);
        assert_eq!(g.hit(b.0 + 5.0, b.1 + 5.0), Some(Hit::Close));
    }

    #[test]
    #[cfg(unix)]
    fn draws_readably_at_1080p_to_4k() {
        let mut p = sample();
        p.nav(Nav::Left);
        for (pw, ph) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            let s = scale_for(pw, ph);
            let (px, w, h, geo) = render(&p, s);
            assert_eq!(px.len(), (w * h * 4) as usize);
            assert!(w <= pw && h <= ph, "{w}x{h} in {pw}x{ph}");
            assert_eq!(h, (geo.height() * s).round() as u32);
            // Light text drawn (the labels and values).
            assert!(px.chunks_exact(4).filter(|q| q[0] > 180 && q[1] > 180 && q[2] > 180).count() > 500, "{pw}x{ph}");
            if let Some(dir) = std::env::var_os("PRISM5_PANEL_PNG") {
                let rgba: Vec<u8> = px.chunks_exact(4).flat_map(|q| [q[2], q[1], q[0], 255]).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("panel-{ph}.png")), crate::gpu::png::encode(w, h, &rgba)).unwrap();
            }
        }
    }
}
