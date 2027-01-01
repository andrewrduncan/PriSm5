//! Advanced Settings: the port's own settings panel, drawn by the presenter over the game's
//! picture (`crate::overlay`'s "panel" layer), never into the game's UI (docs/content-policy.md).
//! It changes the translation variables of `pcsettings` (the frame rate limit, render size,
//! window mode, upscaler and its mode, sharpening: `pcsettings::panel_items`, the catalog's
//! items this platform has) while the game runs; the setup app sets the same values before it
//! starts. A change is kept in pcsettings.txt and applied at once (`pcsettings::apply`).
//!
//! Opening and closing: the app menu's Settings… (⌘, on macOS), F2, the controller's PS / Guide
//! button, or its button combo (View and Menu, Create and Options on a PlayStation pad, unless the
//! player recorded another in PriSm5 OS: `dsconfig::combo`) held
//! together for a second; PriSm5 OS's Settings may keep only one of the two
//! (`dsconfig::panel_button`, `buttons`). While it is open the game gets neutral input (as while
//! the system text box is open) and keeps running.
//!
//! Navigation (as PriSm5 OS's): up and down choose a setting, left and right change its value,
//! Cross / A selects (an action row such as Calibrate HDR, a Quit Game item), Square / X applies
//! the changes, Circle / B closes and drops changes not applied. On the keyboard Enter selects
//! on an action row and applies elsewhere, X applies, Esc closes. The selected
//! setting's description (the catalog's tooltip) shows under the list.
//!
//! Tabs, as PriSm5 OS's Settings groups the same settings: Quit Game, Console (HDR), Display,
//! Controller (touch mode), System and Advanced; a tab with no setting on this system is left out.
//! L1 / R1 (LB / RB, Tab on the keyboard, or a click on the tab) move between them. The panel
//! opens on Quit Game (the PS button, the button combo, F2), or on Display when Settings… opened
//! it. Quit Game asks once more (Cross again quits, Circle goes back), then
//! the session ends as when the window is closed (`quit::REQUESTED`: the saves being written are
//! waited for). Started from PriSm5 OS (`PRISM5_LAUNCHED_BY=prism5-os`), the item reads Quit to
//! PriSm5 OS: the session's end brings PriSm5 OS back.

// (Windows draws the panel as the system box's list, `textbox::render`: the SDL window's layout
// and mouse below go unused there.)
#![cfg_attr(windows, allow(dead_code))]

use dsconfig::panel_button::PanelButton;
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
    /// No value: Cross / A (Enter) selects it: the row does something (its text, shown as the value).
    Action(String),
}

/// A row's key for an HDR display value (`crate::hdr::SETTINGS`): kept in advanced.txt, not in
/// pcsettings.txt.
const HDR_KEY: &str = "hdr:";
/// The keys of the rows of the other advanced settings (advanced.txt, this system's, as PriSm5 OS
/// lists them: `advanced_settings`).
const ADV_KEY: &str = "adv:";
/// The advanced settings on PriSm5 OS's System and Controller tabs; the rest but HDR (`hdr_rows`)
/// are on Advanced.
const SYSTEM_SETTINGS: [&str; 4] = ["shader_progress", "build_shaders_first", "pause_panel", "pause_focus"];
const CONTROLLER_SETTINGS: [&str; 2] = ["touchpad_sticks", "touchpad_auto"];

/// This system's advanced settings shown as `adv:` rows (HDR's have rows of their own).
fn advanced_settings() -> impl Iterator<Item = &'static dsconfig::advanced::Setting> {
    dsconfig::advanced::here().filter(|s| !crate::hdr::SETTINGS.iter().any(|h| h.id == s.id))
}

/// The tab a row is on, by its key.
pub fn tab_of(key: &str) -> Tab {
    if key.starts_with(HDR_KEY) || key == CALIBRATE_KEY {
        return Tab::Console;
    }
    match key.strip_prefix(ADV_KEY) {
        Some(id) if SYSTEM_SETTINGS.contains(&id) => Tab::System,
        Some(id) if CONTROLLER_SETTINGS.contains(&id) => Tab::Controller,
        Some(_) => Tab::Advanced,
        None => Tab::Display,
    }
}
/// The row that opens the HDR calibration (`crate::hdr`).
const CALIBRATE_KEY: &str = "action:hdr-calibrate";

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
            Values::Action(t) => t.clone(),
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
            Values::Action(_) => v,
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
            Values::Action(_) => 0,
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
    /// Cross / A: an action row's action, a Quit Game item.
    Select,
    /// Square / X: the changes waiting applied.
    Apply,
    Close,
    /// L1 / LB: the tab to the left (the tabs wrap round).
    PrevTab,
    /// R1 / RB: the tab to the right.
    NextTab,
}

/// The panel's tabs, left to right (PriSm5 OS's Settings' but Folders).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    Quit,
    Console,
    Display,
    Controller,
    System,
    Advanced,
}

pub const TABS: [Tab; 6] = [Tab::Quit, Tab::Console, Tab::Display, Tab::Controller, Tab::System, Tab::Advanced];

impl Tab {
    pub fn title(self) -> &'static str {
        match self {
            Tab::Quit => "Quit Game",
            Tab::Console => "Console",
            Tab::Display => "Display",
            Tab::Controller => "Controller",
            Tab::System => "System",
            Tab::Advanced => "Advanced",
        }
    }
}

/// The Quit Game tab's items: quit (asks once more), or back to the game.
pub const QUIT_ITEMS: usize = 2;

/// Who started this session: PriSm5 OS sets `PRISM5_LAUNCHED_BY=prism5-os` (`os::launch`).
pub fn launched_by_os() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PRISM5_LAUNCHED_BY").is_ok_and(|v| v == "prism5-os"))
}

/// The Quit Game tab's items as shown: (label, description).
pub fn quit_items(os: bool) -> [(&'static str, &'static str); QUIT_ITEMS] {
    [
        if os {
            ("Quit to PriSm5", "Ends the game and goes back to your games. Progress since the game's last save is lost.")
        } else {
            ("Quit Game", "Ends the game and closes its window. Progress since the game's last save is lost.")
        },
        ("Return to Game", "Closes this panel; the game goes on."),
    ]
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
    /// Quit Game confirmed: the session ends.
    Quit,
    /// Cross / A on an action row: its key.
    Action(String),
}

/// The panel's state: the rows, the selected one and the first in view.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    /// The tab's rows (`all`'s on it, as shown).
    pub rows: Vec<Row>,
    /// Every tab's rows; a tab's shown rows are kept back here when another is shown.
    all: Vec<Row>,
    pub sel: usize,
    pub top: usize,
    /// The rows in view at most.
    pub visible: usize,
    /// The line under the description: what was applied last.
    pub status: String,
    /// The tab shown.
    pub tab: Tab,
    /// The Quit Game tab's selected item (`quit_items`).
    pub quit_sel: usize,
    /// Quit Game chosen once: the next Apply quits, Close goes back.
    pub confirm: bool,
}

/// The rows in view at most (the list scrolls past them).
pub const VISIBLE: usize = 9;

impl Panel {
    /// The panel on the first row's tab.
    pub fn new(rows: Vec<Row>) -> Self {
        let tab = rows.first().map_or(Tab::Display, |r| tab_of(&r.key));
        let mut p = Panel { rows: Vec::new(), all: rows, sel: 0, top: 0, visible: VISIBLE, status: String::new(), tab: Tab::Quit, quit_sel: 0, confirm: false };
        p.show(tab);
        p
    }

    /// The tabs shown: Quit Game and those with a row.
    pub fn tabs(&self) -> Vec<Tab> {
        TABS.iter().copied().filter(|t| *t == Tab::Quit || self.all.iter().any(|r| tab_of(&r.key) == *t)).collect()
    }

    /// The shown rows' values kept back in `all`.
    fn keep_back(&mut self) {
        for r in &self.rows {
            if let Some(a) = self.all.iter_mut().find(|a| a.key == r.key) {
                *a = r.clone();
            }
        }
    }

    /// Every row, the shown ones as shown.
    fn every_row(&self) -> impl Iterator<Item = &Row> {
        self.all.iter().map(|a| self.rows.iter().find(|r| r.key == a.key).unwrap_or(a))
    }

    /// Shows `tab` (a confirmation not given is dropped); its first row chosen when it changes.
    pub fn show(&mut self, tab: Tab) {
        self.keep_back();
        if tab != self.tab {
            self.sel = 0;
            self.top = 0;
        }
        self.tab = tab;
        self.confirm = false;
        self.rows = self.all.iter().filter(|r| tab_of(&r.key) == tab).cloned().collect();
    }

    /// The Quit Game tab's step.
    fn nav_quit(&mut self, n: Nav) -> Outcome {
        match n {
            Nav::Close if self.confirm => {
                self.confirm = false;
                Outcome::Moved
            }
            Nav::Close => Outcome::Close,
            Nav::Up | Nav::Down if !self.confirm => {
                self.quit_sel = (self.quit_sel + 1) % QUIT_ITEMS;
                Outcome::Moved
            }
            Nav::Select if self.confirm => Outcome::Quit,
            Nav::Select if self.quit_sel == 0 => {
                self.confirm = true;
                Outcome::Moved
            }
            Nav::Select => Outcome::Close,
            _ => Outcome::Same,
        }
    }

    /// The rows whose shown value is not applied yet, on every tab.
    pub fn pending(&self) -> usize {
        self.every_row().filter(|r| r.pending != r.value).count()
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
            Nav::PrevTab | Nav::NextTab => {
                let tabs = self.tabs();
                let i = tabs.iter().position(|t| *t == self.tab).unwrap_or(0);
                let by = if n == Nav::NextTab { 1 } else { tabs.len() - 1 };
                self.show(tabs[(i + by) % tabs.len()]);
                Outcome::Moved
            }
            _ if self.tab == Tab::Quit => self.nav_quit(n),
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
            Nav::Select if matches!(self.rows[self.sel].values, Values::Action(_)) => Outcome::Action(self.rows[self.sel].key.clone()),
            // (Cross on a value: where it is changed and applied, said.)
            Nav::Select => {
                let apply = if crate::input::pad_is_playstation() { "Square" } else { "X" };
                self.status = format!("Left and right change it; {apply} applies the changes.");
                Outcome::Moved
            }
            // (The changes waiting on every tab.)
            Nav::Apply => Outcome::Apply(
                self.every_row()
                    .filter(|r| r.pending != r.value)
                    .map(|r| Change { key: r.key.clone(), label: r.label.clone(), bits: r.pending, from: r.text(r.value), to: r.text(r.pending) })
                    .collect(),
            ),
        }
    }

    /// The changes are kept and applied: they are the values in effect now.
    pub fn applied(&mut self, changes: &[Change]) {
        for c in changes {
            for r in self.rows.iter_mut().chain(self.all.iter_mut()).filter(|r| r.key == c.key) {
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
        self.keep_back();
        let mut moved = false;
        for r in self.rows.iter_mut().chain(self.all.iter_mut()) {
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
        .chain(advanced_rows())
        .chain(hdr_rows())
        .collect()
}

/// The HDR rows: HDR, the display's peak and full-screen brightness and black level (advanced
/// settings, `crate::hdr`, which PriSm5 OS lists too), then Calibrate HDR.
fn hdr_rows() -> Vec<Row> {
    const NEXT_START: &str = "Used by games that ask for it: some at once, others the next time they start.";
    let tooltip = |id: &str| match id {
        "hdr" => "Automatic gives the game HDR while the screen is in HDR mode. Off always gives it a standard (SDR) picture.".to_string(),
        "hdr_range" => "The most the peak and full-screen brightness can be, and the calibration's brightest white. 2000 suits most TVs; the brightest reach about 5,400 nits.".to_string(),
        "hdr_peak" => format!("The brightest a small highlight gets on your screen. Calibrate HDR finds it. {NEXT_START}"),
        "hdr_full_screen" => format!("The brightest your whole screen gets at once, never above the peak. Calibrate HDR finds it. {NEXT_START}"),
        _ => format!("The faintest grey your screen shows above black. Calibrate HDR finds it. {NEXT_START}"),
    };
    let label = |id: &str| match id {
        "hdr" => "HDR",
        "hdr_range" => "HDR Range Maximum",
        "hdr_peak" => "HDR Peak Brightness",
        "hdr_full_screen" => "HDR Full-Screen Brightness",
        _ => "HDR Black Level",
    };
    let mut rows: Vec<Row> = crate::hdr::SETTINGS
        .iter()
        .map(|s| {
            let v = crate::hdr::index(s);
            Row { key: format!("{HDR_KEY}{}", s.id), label: label(s.id).into(), tooltip: tooltip(s.id), values: Values::Choice(crate::hdr::labels(s)), value: v, pending: v }
        })
        .collect();
    rows.push(Row {
        key: CALIBRATE_KEY.into(),
        label: "Calibrate HDR".into(),
        tooltip: "Finds the three values above on this screen, in three steps. Needs the game's picture in HDR.".into(),
        values: Values::Action("Start".into()),
        value: 0,
        pending: 0,
    });
    rows
}

/// The HDR rows' lists of values made those that may be chosen now (`crate::hdr::labels`: the
/// range maximum limits the peak and full screen); true when one changed.
fn hdr_lists(p: &mut Panel) -> bool {
    let mut changed = false;
    for r in p.rows.iter_mut().chain(p.all.iter_mut()) {
        let Some(id) = r.key.strip_prefix(HDR_KEY) else { continue };
        let Some(s) = crate::hdr::SETTINGS.iter().find(|s| s.id == id) else { continue };
        let now = Values::Choice(crate::hdr::labels(s));
        if r.values != now {
            r.values = now;
            r.value = r.fit(r.value);
            r.pending = r.fit(r.pending);
            changed = true;
        }
    }
    changed
}

/// The rows of `advanced_settings`, as PriSm5 OS shows them: Automatic first, then each choice;
/// the one kept in advanced.txt chosen. (The Advanced tab's are read as a game starts: their
/// descriptions say so.)
fn advanced_rows() -> Vec<Row> {
    advanced_settings()
        .map(|s| {
            let v = advanced_value(s);
            let key = format!("{ADV_KEY}{}", s.id);
            let tooltip = if tab_of(&key) == Tab::Advanced { format!("{} {}", s.about, dsconfig::advanced::TAKES_EFFECT) } else { s.about.to_string() };
            Row { key, label: s.name.into(), tooltip, values: Values::Choice(s.options().into_iter().map(|(_, l)| l).collect()), value: v, pending: v }
        })
        .collect()
}

/// The place among `s`'s options (`Setting::options`: Automatic, then the choices) of the one
/// kept.
fn advanced_value(s: &dsconfig::advanced::Setting) -> u32 {
    let chosen = crate::hdr::advanced_file().and_then(|f| s.chosen_in(&f).map(str::to_string));
    s.options().iter().position(|(k, _)| k.map(str::to_string) == chosen).unwrap_or(0) as u32
}

/// A row's value in effect now: the PC settings' store, or an HDR value (`hdr_rows`).
fn value_now(key: &str) -> Option<u32> {
    if let Some(id) = key.strip_prefix(HDR_KEY) {
        return crate::hdr::SETTINGS.iter().find(|s| s.id == id).map(|s| crate::hdr::index(s));
    }
    if let Some(id) = key.strip_prefix(ADV_KEY) {
        return advanced_settings().find(|s| s.id == id).map(advanced_value);
    }
    if key == CALIBRATE_KEY {
        return None;
    }
    crate::pcsettings::store::value(key)
}

static PANEL: Mutex<Option<Panel>> = Mutex::new(None);
/// The panel is open (read on every input poll; `PANEL` holds its state).
static OPEN: AtomicBool = AtomicBool::new(false);
/// Changes to what the panel shows (it is drawn again when this moves).
static EDITS: AtomicU64 = AtomicU64::new(0);
/// The store's change count the rows were last read at (`store::GENERATION`).
static STORE_SEEN: AtomicU64 = AtomicU64::new(0);
/// The HDR values' change count the rows were last read at (`hdr::GENERATION`).
static HDR_SEEN: AtomicU64 = AtomicU64::new(0);

/// Whether the panel is open (the game's input is held back meanwhile).
pub fn active() -> bool {
    OPEN.load(Relaxed)
}

/// Opens the panel on Quit Game (`how`: what opened it, for the log).
pub fn open(how: &str) {
    open_on(Tab::Quit, how);
}

/// Opens the panel on `tab`.
pub fn open_on(tab: Tab, how: &str) {
    let mut g = PANEL.lock();
    if g.is_some() {
        return;
    }
    STORE_SEEN.store(crate::pcsettings::store::GENERATION.load(Relaxed), Relaxed);
    // (The HDR values and the other advanced settings again from advanced.txt: PriSm5 OS may have
    // changed them.)
    crate::hdr::reload();
    crate::shaderprog::reload();
    HDR_SEEN.store(crate::hdr::GENERATION.load(Relaxed), Relaxed);
    let mut p = Panel::new(rows_now());
    p.show(tab);
    crate::info!("panel: open on {} ({how}): {}", tab.title(), p.rows.iter().map(|r| format!("{} {}", r.label, r.text(r.value))).collect::<Vec<_>>().join(", "));
    *g = Some(p);
    OPEN.store(true, Relaxed);
    EDITS.fetch_add(1, Relaxed);
}

/// Closes the panel; changes not applied are dropped.
pub fn close(how: &str) {
    crate::hdr::cancel(how);
    let Some(p) = PANEL.lock().take() else { return };
    OPEN.store(false, Relaxed);
    EDITS.fetch_add(1, Relaxed);
    let dropped = p.pending();
    crate::info!("panel: Advanced Settings closed ({how}){}", if dropped > 0 { format!(", {dropped} change(s) not applied dropped") } else { String::new() });
}

pub fn toggle(how: &str) {
    if active() { close(how) } else { open(how) }
}

/// Settings… (the app menu, ⌘,): the panel on its Display tab; already open on Quit Game,
/// Display shown.
pub fn toggle_settings(how: &str) {
    if !active() {
        return open_on(Tab::Display, how);
    }
    let mut g = PANEL.lock();
    if let Some(p) = g.as_mut()
        && p.tab == Tab::Quit
    {
        p.show(Tab::Display);
        EDITS.fetch_add(1, Relaxed);
        return;
    }
    drop(g);
    close(how);
}

/// A navigation step (from the pad, the keys, the mouse or the control channel); false when
/// the panel is not open.
pub fn nav(n: Nav, how: &str) -> bool {
    if crate::hdr::calibrating() && PANEL.lock().is_some() {
        let status = match crate::hdr::nav(n) {
            crate::hdr::CalOutcome::Same => return true,
            crate::hdr::CalOutcome::Moved => None,
            crate::hdr::CalOutcome::Done(peak, full, black) => Some(format!("HDR calibrated: peak {peak:.0}, full screen {full:.0}, black {black} nits. Games that ask for it use it at once or at their next start.")),
            crate::hdr::CalOutcome::Cancelled => Some("HDR calibration closed; nothing changed.".to_string()),
        };
        if let Some(status) = status
            && let Some(p) = PANEL.lock().as_mut()
        {
            p.status = status;
        }
        EDITS.fetch_add(1, Relaxed);
        return true;
    }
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
        Outcome::Quit => {
            drop(g);
            close(how);
            crate::info!("panel: Quit Game confirmed ({how}): the session ends");
            crate::quit::REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        Outcome::Action(key) => {
            if key == CALIBRATE_KEY {
                match crate::hdr::start() {
                    Ok(()) => crate::info!("panel: HDR calibration opened ({how})"),
                    Err(why) => {
                        crate::info!("panel: HDR calibration not opened: {why}");
                        p.status = why.to_string();
                    }
                }
                EDITS.fetch_add(1, Relaxed);
            }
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
                    if let Some(id) = c.key.strip_prefix(HDR_KEY) {
                        let Some(s) = crate::hdr::SETTINGS.iter().find(|s| s.id == id) else { continue };
                        if let Err(e) = crate::hdr::choose(s, c.bits as usize) {
                            crate::warn!("panel: {} not kept: {e}", c.label);
                        }
                        continue;
                    }
                    if let Some(id) = c.key.strip_prefix(ADV_KEY) {
                        let Some(s) = advanced_settings().find(|s| s.id == id) else { continue };
                        let Some((choice, _)) = s.options().get(c.bits as usize).cloned() else { continue };
                        let kept = crate::hdr::advanced_file().ok_or_else(|| "no advanced settings file (safe mode)".to_string()).and_then(|f| s.choose_in(&f, choice).map_err(|e| e.to_string()));
                        match kept {
                            Ok(()) => {
                                crate::shaderprog::reload();
                            }
                            Err(e) => crate::warn!("panel: {} not kept: {e}", c.label),
                        }
                        continue;
                    }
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
/// closes the panel (the Guide button; the button combo, `chord`, held for `COMBO_HOLD`; either
/// as `buttons` allows) and, while it is
/// open, moves in it. True while the panel is open and at the poll that closes it (the game
/// gets no input then).
pub fn pad_input(phys: u32, lx: i16, ly: i16) -> bool {
    const A: u32 = 1 << 0;
    const B: u32 = 1 << 1;
    const X: u32 = 1 << 2;
    const LB: u32 = 1 << 4;
    const RB: u32 = 1 << 5;
    const UP: u32 = 1 << 12;
    const DOWN: u32 = 1 << 13;
    const LEFT: u32 = 1 << 14;
    const RIGHT: u32 = 1 << 15;
    const HALF: i16 = 16384;
    static LAST: AtomicU32 = AtomicU32::new(0);
    // (When the combo was first held, and whether that hold toggled already.)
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
    let choice = buttons();
    if choice.combo() {
        let mut c = COMBO.lock();
        let chord = chord();
        if held & chord == chord {
            // While all are held the game gets neutral input and none of them until it is
            // released: pressed together (in one poll), the game never sees the Options press
            // that would open its own menu. (One pressed a poll before the others reaches it.)
            crate::input::swallow_pad(chord);
            let since = *c.0.get_or_insert(now);
            if !c.1 && now - since >= COMBO_HOLD {
                c.1 = true;
                drop(c);
                toggle("button combo held");
            }
            return true;
        } else {
            *c = (None, false);
        }
    }
    // The PS / Guide button toggles the panel when it is let go after a tap, not when it goes
    // down: holding it is how a controller is switched off (and the pad then goes away without
    // a release), which must not open the panel.
    if guide_tapped(was, held, &mut GUIDE_DOWN.lock(), now) && choice.guide() {
        toggle("PS / Guide button");
        return true;
    }
    if !active() {
        return false;
    }
    if pressed & LB != 0 {
        nav(Nav::PrevTab, "pad");
    } else if pressed & RB != 0 {
        nav(Nav::NextTab, "pad");
    } else if pressed & A != 0 {
        nav(Nav::Select, "pad");
    } else if pressed & X != 0 {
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

/// The button combo that opens the panel held (bits of `input::PAD_BUTTONS`): PriSm5 OS's choice
/// (`dsconfig::combo::Role::Menu`; View + Menu unless the player recorded another), read once.
fn chord() -> u32 {
    static CHORD: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CHORD.get_or_init(|| {
        let c = dsconfig::combo::Role::Menu.from_env();
        crate::info!("panel: button combo {}", c.label(false));
        c.0
    })
}

/// Which buttons open the panel: PriSm5 OS's choice (`dsconfig::panel_button::ENV`; Automatic:
/// the button combo only under Steam), read once.
fn buttons() -> PanelButton {
    static CHOICE: std::sync::OnceLock<PanelButton> = std::sync::OnceLock::new();
    *CHOICE.get_or_init(|| {
        let b = PanelButton::from_env();
        crate::info!("panel: opened by {}", b.label());
        b
    })
}

/// When the PS / Guide button went down (`pad_input`), and the longest press that still toggles
/// the panel when it is let go: longer is a hold (switching the controller off), not a tap.
static GUIDE_DOWN: Mutex<Option<Instant>> = Mutex::new(None);
const GUIDE_TAP: Duration = Duration::from_millis(600);

/// One poll of the PS / Guide button (the buttons held before and now, `GUIDE_BIT`): true when
/// it was let go now, no later than `GUIDE_TAP` after it went down (`down`, kept here).
fn guide_tapped(was: u32, held: u32, down: &mut Option<Instant>, now: Instant) -> bool {
    if held & GUIDE_BIT != 0 && was & GUIDE_BIT == 0 {
        *down = Some(now);
        false
    } else if held & GUIDE_BIT == 0 && was & GUIDE_BIT != 0 {
        down.take().is_some_and(|t| now - t < GUIDE_TAP)
    } else {
        false
    }
}

/// The PS / Guide button's bit in `pad_input`'s buttons (past the 16 of `input::PAD_BUTTONS`).
pub const GUIDE_BIT: u32 = 1 << 16;
/// The XInput button word's bit the window's controller code sets for the PS / Guide button
/// (XInput's own `XINPUT_GAMEPAD_GUIDE` of XInputGetStateEx).
pub const XINPUT_GUIDE: u16 = 0x0400;
/// The button combo held this long opens or closes the panel.
pub const COMBO_HOLD: Duration = Duration::from_millis(dsconfig::combo::Role::Menu.hold_ms());
const REPEAT_FIRST: Duration = Duration::from_millis(400);
const REPEAT_NEXT: Duration = Duration::from_millis(130);

/// The panel's hotkey (F2: F10 saves frames, F11 is fullscreen).
pub const HOTKEY_VK: u8 = 0x71;

/// A key pressed in the game's window (Windows' virtual-key code): true when the panel takes
/// it (F2 always; every key while the panel is open). Up and Down (W, S) choose, Left and Right
/// (A, D) change, Enter (Space, E) selects on an action row (Calibrate HDR, the Quit Game tab's
/// items) and applies elsewhere, X applies, Esc (Backspace) closes, Tab (Q, R) changes the tab.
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
        0x0D | 0x20 | 0x45 if !repeat => Some(if enter_selects() { Nav::Select } else { Nav::Apply }),
        0x58 if !repeat => Some(Nav::Apply),
        0x1B | 0x08 if !repeat => Some(Nav::Close),
        0x09 | 0x52 if !repeat => Some(Nav::NextTab),
        0x51 if !repeat => Some(Nav::PrevTab),
        _ => None,
    };
    if let Some(n) = n {
        nav(n, "keys");
    }
    true
}

/// Enter selects (on the Quit Game tab, on an action row) rather than applies.
fn enter_selects() -> bool {
    PANEL.lock().as_ref().is_some_and(|p| p.tab == Tab::Quit || p.rows.get(p.sel).is_some_and(|r| matches!(r.values, Values::Action(_))))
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
        Some(Hit::Tab(t)) => {
            let mut g = PANEL.lock();
            if let Some(p) = g.as_mut()
                && let Some(&tab) = p.tabs().get(t)
                && p.tab != tab
            {
                p.show(tab);
                EDITS.fetch_add(1, Relaxed);
            }
        }
        Some(Hit::Row(i, _)) if PANEL.lock().as_ref().is_some_and(|p| p.tab == Tab::Quit) => {
            let mut g = PANEL.lock();
            let Some(p) = g.as_mut() else { return };
            if i >= QUIT_ITEMS || p.confirm {
                return;
            }
            p.quit_sel = i;
            EDITS.fetch_add(1, Relaxed);
            drop(g);
            nav(Nav::Select, "click");
        }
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
/// left, right, select, apply, back, prev-tab, next-tab, state.
pub fn control(arg: &str) -> Result<(), String> {
    match arg {
        "open" => open("control"),
        "close" => close("control"),
        "toggle" => toggle("control"),
        "state" => {
            if let Some(cal) = crate::hdr::describe() {
                crate::info!("panel: {cal}");
            }
            let g = PANEL.lock();
            match g.as_ref() {
                None => crate::info!("panel: closed"),
                Some(p) => crate::info!(
                    "panel: open on {}{}, quit item {}, row {} of {} selected, {} not applied: {}",
                    p.tab.title(),
                    if p.confirm { " (quit asked)" } else { "" },
                    p.quit_sel + 1,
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
                "select" => Nav::Select,
                "apply" => Nav::Apply,
                "back" => Nav::Close,
                "prev-tab" => Nav::PrevTab,
                "next-tab" => Nav::NextTab,
                _ => return Err(format!("panel: '{arg}': open, close, toggle, up, down, left, right, select, apply, back, prev-tab, next-tab or state")),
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
    /// The tabs in the header (`Panel::tabs`).
    pub tabs: usize,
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
    /// A tab (its place in `Panel::tabs`).
    Tab(usize),
}

/// Tab `i` of `n`'s place in the header (x, y, width, height), design units: the header's width
/// shared out.
fn tab_rect(i: usize, n: usize) -> (f32, f32, f32, f32) {
    const GAP: f32 = 8.0;
    let n = n.max(1);
    let w = (W - 2.0 * SIDE - (n - 1) as f32 * GAP) / n as f32;
    (SIDE + i as f32 * (w + GAP), 16.0, w, 50.0)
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
        if let Some(t) = (0..self.tabs).find(|&t| inside(tab_rect(t, self.tabs))) {
            return Some(Hit::Tab(t));
        }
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

/// The panel's buttons and keys for what `p` shows, named as the controller in use shows them.
fn hints(p: &Panel) -> [String; 2] {
    let ps = crate::input::pad_is_playstation();
    let (ok, back, x) = if ps { ("Cross", "Circle", "Square") } else { ("A", "B", "X") };
    let tabs = if ps { "L1/R1" } else { "LB/RB" };
    let menu = if cfg!(target_os = "macos") { "F2 or Cmd+," } else { "F2" };
    match (p.tab, p.confirm) {
        (Tab::Quit, true) => [format!("{ok} Quit    {back} Back"), "Keys: Enter quits, Esc goes back".into()],
        (Tab::Quit, false) => [format!("Up/Down Choose    {ok} Select    {back} Close    {tabs} Tabs"), format!("Keys: arrows, Enter selects, Esc closes, Tab changes tab; {menu} opens and closes")],
        (_, _) => [format!("Up/Down Choose    Left/Right Change    {x} Apply    {ok} Select    {back} Close    {tabs} Tabs"), format!("Keys: arrows, Enter or X applies (Enter selects an action), Esc closes, Tab changes tab; {menu} opens and closes")],
    }
}

/// The rows the panel shows (the Quit Game tab's items, or the settings), for the layout.
fn rows_shown(p: &Panel) -> usize {
    match p.tab {
        Tab::Quit => QUIT_ITEMS,
        _ => p.rows.len().min(p.visible),
    }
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
    // (The HDR calibration covers the picture meanwhile: `crate::hdr::picture`.)
    if !active() || crate::hdr::calibrating() {
        *PLACED.lock() = None;
        return None;
    }
    // (The HDR values read again every 2 s while open: PriSm5 OS's changes show.)
    static RELOADED: Mutex<Option<Instant>> = Mutex::new(None);
    let mut advanced_changed = false;
    {
        let mut r = RELOADED.lock();
        if r.is_none_or(|t| t.elapsed() >= Duration::from_secs(2)) {
            *r = Some(Instant::now());
            crate::hdr::reload();
            advanced_changed = crate::shaderprog::reload();
        }
    }
    // (A value changed elsewhere since: shown.)
    let store = crate::pcsettings::store::GENERATION.load(Relaxed);
    let hdr_gen = crate::hdr::GENERATION.load(Relaxed);
    if STORE_SEEN.swap(store, Relaxed) != store || HDR_SEEN.swap(hdr_gen, Relaxed) != hdr_gen || advanced_changed {
        let mut g = PANEL.lock();
        if let Some(p) = g.as_mut() {
            // (The peak's and full screen's lists follow the range maximum.)
            let lists = hdr_lists(p);
            if p.refresh(value_now) || lists {
                EDITS.fetch_add(1, Relaxed);
            }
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

/// The panel's colours: the look's (`dsconfig::theme`, PriSm5 OS's too).
pub(crate) mod look {
    pub use dsconfig::theme::*;
}

/// The panel at scale `s`: top-down BGRA pixels (alpha 255), its size and layout.
#[cfg(unix)]
fn render(p: &Panel, s: f32) -> (Vec<u8>, u32, u32, Geometry) {
    use crate::platform::text::{Align, Canvas};
    let shown = rows_shown(p);
    let geo = Geometry { rows: shown, scroll: p.tab != Tab::Quit && p.rows.len() > p.visible, tabs: p.tabs().len() };
    let (w, h) = ((W * s).round() as u32, (geo.height() * s).round() as u32);
    use look::*;
    let mut c = Canvas { pixels: [BACK[2], BACK[1], BACK[0], 255].repeat((w * h) as usize), w: w as usize, h: h as usize, scale: s };
    // PriSm5 OS's look (`dsconfig::theme`): a dark card (its corners rounded where it is placed,
    // `overlay`), the selection in its blue.
    // The tabs: the one shown white and underlined.
    let tabs = p.tabs();
    for (i, t) in tabs.iter().enumerate() {
        let r = tab_rect(i, tabs.len());
        let on = *t == p.tab;
        let size = 24.0;
        c.label(t.title(), (r.0, r.1, r.2, r.3 - 6.0), size, if on { INK } else { MUTED }, Align::Center);
        if on {
            let lw = c.label_width(t.title(), size).min(r.2);
            c.fill_round((r.0 + (r.2 - lw) / 2.0, r.1 + r.3 - 4.0, lw, 3.0), 1.5, INK);
        }
    }
    c.fill((SIDE, 72.0, W - 2.0 * SIDE, 1.0), LINE);
    if p.tab == Tab::Quit {
        render_quit(p, &mut c, &geo);
        return (c.pixels, w, h, geo);
    }
    for (i, r) in p.rows.iter().skip(p.top).take(shown).enumerate() {
        let top = ROW_TOP + i as f32 * ROW_PITCH;
        let selected = p.top + i == p.sel;
        let changed = r.pending != r.value;
        let (back, ink, dim) = if selected { (ACCENT, INK, [120, 170, 225]) } else { (ROW, INK, [74, 80, 94]) };
        c.fill_round((SIDE, top, W - 2.0 * SIDE, ROW_H), RADIUS, back);
        c.label(&r.label, (SIDE + 18.0, top, VALUE_X - SIDE - 30.0, ROW_H), 26.0, ink, Align::Left);
        let arrow_h = 22.0;
        let ay = top + (ROW_H - arrow_h) / 2.0;
        c.arrow((VALUE_X + 8.0, ay, ARROW_W, arrow_h), false, if r.can_step(-1) { ink } else { dim });
        c.arrow((VALUE_X + VALUE_W - 8.0 - ARROW_W, ay, ARROW_W, arrow_h), true, if r.can_step(1) { ink } else { dim });
        let value = if changed { format!("{} \u{2022}", r.text(r.pending)) } else { r.text(r.pending) };
        let vcolor = if !changed { ink } else if selected { [255, 226, 160] } else { CHANGED };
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
    c.fill((SIDE, desc_top - 8.0, W - 2.0 * SIDE, 1.0), LINE);
    if let Some(r) = p.rows.get(p.sel) {
        let max = W - 2.0 * SIDE - 8.0;
        for (i, line) in wrap(&r.tooltip, max, DESC_LINES, |t| c.label_width(t, 23.0)).iter().enumerate() {
            c.label(line, (SIDE + 4.0, desc_top + i as f32 * DESC_LINE, max, DESC_LINE), 23.0, TEXT, Align::Left);
        }
    }
    let pending = p.pending();
    let (status, scolor) = if pending > 0 {
        let (ok, back) = if crate::input::pad_is_playstation() { ("Square", "Circle") } else { ("X", "B") };
        let what = if pending == 1 { "1 change not applied: {ok} applies it, {back} or Esc drops it.".to_string() } else { format!("{pending} changes not applied: {{ok}} applies them, {{back}} or Esc drops them.") };
        (what.replace("{ok}", ok).replace("{back}", back), CHANGED)
    } else {
        (p.status.clone(), GOOD)
    };
    c.label(&status, (SIDE + 4.0, geo.status_top(), W - 2.0 * SIDE - 8.0, STATUS_H), 21.0, scolor, Align::Left);
    let ft = geo.footer_top();
    c.fill((SIDE, ft - 6.0, W - 2.0 * SIDE, 1.0), LINE);
    let hint_w = geo.button(true).0 - SIDE - 16.0;
    for (i, line) in hints(p).iter().enumerate() {
        c.label(line, (SIDE + 4.0, ft + 4.0 + i as f32 * HINT_LINE, hint_w, HINT_LINE), 19.0, HINT, Align::Left);
    }
    for (apply, text) in [(true, "Apply"), (false, "Close")] {
        let b = geo.button(apply);
        let lit = apply && pending > 0;
        c.fill_round(b, b.3 / 2.0, if lit { ACCENT } else { BUTTON });
        c.label(text, b, 23.0, INK, Align::Center);
    }
    (c.pixels, w, h, geo)
}

/// The Quit Game tab under the header: its items, the selected one's description (or the
/// question once Quit was chosen), the hints and the buttons (Select / Close, Quit / Back).
#[cfg(unix)]
fn render_quit(p: &Panel, c: &mut crate::platform::text::Canvas, geo: &Geometry) {
    use crate::platform::text::Align;
    use look::*;
    let items = quit_items(launched_by_os());
    for (i, (label, _)) in items.iter().enumerate() {
        let top = ROW_TOP + i as f32 * ROW_PITCH;
        let selected = i == p.quit_sel;
        c.fill_round((SIDE, top, W - 2.0 * SIDE, ROW_H), RADIUS, if selected { ACCENT } else { ROW });
        c.label(label, (SIDE + 18.0, top, W - 2.0 * SIDE - 36.0, ROW_H), 26.0, INK, Align::Left);
    }
    let desc_top = geo.desc_top();
    c.fill((SIDE, desc_top - 8.0, W - 2.0 * SIDE, 1.0), LINE);
    let max = W - 2.0 * SIDE - 8.0;
    let (text, color) = if p.confirm {
        let (ok, back) = if crate::input::pad_is_playstation() { ("Cross", "Circle") } else { ("A", "B") };
        (format!("Quit now? Progress since the game's last save is lost. {ok} or Enter quits, {back} or Esc goes back."), CHANGED)
    } else {
        (items[p.quit_sel.min(QUIT_ITEMS - 1)].1.to_string(), TEXT)
    };
    for (i, line) in wrap(&text, max, DESC_LINES, |t| c.label_width(t, 23.0)).iter().enumerate() {
        c.label(line, (SIDE + 4.0, desc_top + i as f32 * DESC_LINE, max, DESC_LINE), 23.0, color, Align::Left);
    }
    let ft = geo.footer_top();
    c.fill((SIDE, ft - 6.0, W - 2.0 * SIDE, 1.0), LINE);
    let hint_w = geo.button(true).0 - SIDE - 16.0;
    for (i, line) in hints(p).iter().enumerate() {
        c.label(line, (SIDE + 4.0, ft + 4.0 + i as f32 * HINT_LINE, hint_w, HINT_LINE), 19.0, HINT, Align::Left);
    }
    let (ok_text, back_text) = if p.confirm { ("Quit", "Back") } else { ("Select", "Close") };
    for (apply, text) in [(true, ok_text), (false, back_text)] {
        let b = geo.button(apply);
        let lit = apply && p.confirm;
        c.fill_round(b, b.3 / 2.0, if lit { ACCENT } else { BUTTON });
        c.label(text, b, 23.0, INK, Align::Center);
    }
}

/// The panel at scale `s` on Windows: the system box's list (`textbox::render`, GDI) with a row
/// a setting, its value at the right and the selected one's description under it.
#[cfg(windows)]
fn render(p: &Panel, s: f32) -> (Vec<u8>, u32, u32, Geometry) {
    let shown = rows_shown(p);
    let geo = Geometry { rows: shown, scroll: p.tab != Tab::Quit && p.rows.len() > p.visible, tabs: p.tabs().len() };
    let [pad, keys] = hints(p);
    let other = p.tabs().iter().filter(|t| **t != p.tab).map(|t| t.title()).collect::<Vec<_>>().join(", ");
    let frame_h = (s * 1080.0).round() as u32;
    if p.tab == Tab::Quit {
        let items = quit_items(launched_by_os());
        let rows = items.iter().enumerate().map(|(i, (label, desc))| (label.to_string(), String::new(), if i == p.quit_sel { desc.to_string() } else { String::new() })).collect();
        let position = if p.confirm { "Quit now? Progress since the game's last save is lost.".to_string() } else { format!("Also: {other}") };
        let content = crate::textbox::Content {
            title: "Quit Game".into(),
            text: String::new(),
            placeholder: String::new(),
            max_len: 0,
            caret: false,
            hint: format!("{pad}\n{keys}"),
            keys: None,
            list: Some(crate::textbox::List { rows, selected: p.quit_sel, above: false, below: false, position }),
        };
        let (px, w, h) = crate::textbox::render(&content, frame_h);
        return (px, w, h, geo);
    }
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
    let content = crate::textbox::Content {
        title: p.tab.title().into(),
        text: String::new(),
        placeholder: String::new(),
        max_len: 0,
        caret: false,
        hint: format!("{pad}\n{keys}"),
        keys: None,
        list: Some(crate::textbox::List { rows, selected: p.sel - p.top, above: p.top > 0, below: p.top + shown < p.rows.len(), position: status }),
    };
    let (px, w, h) = crate::textbox::render(&content, frame_h);
    (px, w, h, geo)
}

#[cfg(test)]
mod tests {
    /// The PS / Guide button opens the panel on a tap's release; a hold (switching the
    /// controller off) does not, and neither does a pad that went away while it was held.
    #[test]
    fn the_guide_button_toggles_on_a_tap_not_a_hold() {
        use super::{GUIDE_BIT, GUIDE_TAP, guide_tapped};
        let t0 = std::time::Instant::now();
        let ms = |n| t0 + std::time::Duration::from_millis(n);
        let mut down = None;
        assert!(!guide_tapped(0, GUIDE_BIT, &mut down, t0), "down: nothing yet");
        assert!(!guide_tapped(GUIDE_BIT, GUIDE_BIT, &mut down, ms(100)), "held");
        assert!(guide_tapped(GUIDE_BIT, 0, &mut down, ms(200)), "a tap's release");
        assert!(!guide_tapped(0, GUIDE_BIT, &mut down, ms(1000)));
        assert!(!guide_tapped(GUIDE_BIT, 0, &mut down, ms(1000) + GUIDE_TAP), "a hold's release");
        // Held, then the pad goes away (its polls stop) and comes back without the button.
        assert!(!guide_tapped(0, GUIDE_BIT, &mut down, ms(5000)));
        assert!(!guide_tapped(GUIDE_BIT, 0, &mut down, ms(15000)));
        assert!(!guide_tapped(0, 0, &mut down, ms(15100)), "nothing held");
    }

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

    /// The HDR rows are the HDR settings at their defaults (no file: HDR Automatic, 1000, 600,
    /// 0 nits), then Calibrate HDR, whose Cross is its action when nothing waits to be applied.
    #[test]
    fn the_advanced_rows() {
        // (No advanced settings file in tests: the automatic choice.)
        let rows = advanced_rows();
        let mine: Vec<_> = rows.iter().filter(|r| tab_of(&r.key) != Tab::Advanced).map(|r| (r.key.as_str(), r.label.as_str(), r.text(r.value))).collect();
        assert_eq!(mine, [
            ("adv:shader_progress", "Shader progress", "Automatic (Building only)".to_string()),
            ("adv:build_shaders_first", "Build shaders before playing", "Automatic (On)".to_string()),
            ("adv:pause_panel", "Pause the game while the in-game menu is open", "Automatic (On)".to_string()),
            ("adv:pause_focus", "Pause when another app is in front", "Automatic (Off)".to_string()),
            ("adv:touchpad_sticks", "Touch pad with sticks", "Automatic".to_string()),
            ("adv:touchpad_auto", "Auto touch", "Automatic (On)".to_string()),
        ]);
        assert_eq!(value_now("adv:shader_progress"), Some(0));
        assert_eq!(value_now("adv:build_shaders_first"), Some(0));
        let build = rows.iter().find(|r| r.key == "adv:build_shaders_first").unwrap();
        assert_eq!((build.text(1), build.text(2)), ("On".into(), "Off".into()));
        // (As PriSm5 OS lists them; the Advanced tab's say they take effect at the next start.)
        for r in &rows {
            let s = dsconfig::advanced::here().find(|s| r.key == format!("adv:{}", s.id)).unwrap();
            assert_eq!(r.values, Values::Choice(s.options().into_iter().map(|(_, l)| l).collect()));
            assert_eq!(tab_of(&r.key) == Tab::Advanced, r.tooltip.ends_with(dsconfig::advanced::TAKES_EFFECT));
        }
    }

    #[test]
    fn hdr_rows_and_the_calibrate_action() {
        let rows = hdr_rows();
        let text: Vec<String> = rows.iter().map(|r| r.text(r.value)).collect();
        assert_eq!(text, ["Automatic", "2000 nits", "1000 nits", "600 nits", "0 nits", "Start"]);
        assert_eq!(rows.iter().map(|r| r.key.as_str()).collect::<Vec<_>>(), ["hdr:hdr", "hdr:hdr_range", "hdr:hdr_peak", "hdr:hdr_full_screen", "hdr:hdr_black", CALIBRATE_KEY]);
        // (The peak's list ends at the range maximum.)
        assert_eq!(rows[2].text(match &rows[2].values { Values::Choice(l) => l.len() as u32 - 1, _ => 0 }), "2000 nits");
        let mut p = Panel::new(rows);
        p.select(5);
        assert!(!p.rows[5].can_step(1));
        assert_eq!(p.nav(Nav::Select), Outcome::Action(CALIBRATE_KEY.into()));
        // (A change waiting: Square applies it, as anywhere in the list; Cross on a value
        // doesn't.)
        p.select(2);
        assert_eq!(p.nav(Nav::Right), Outcome::Moved);
        assert_eq!(p.nav(Nav::Select), Outcome::Moved);
        assert_eq!(p.pending(), 1);
        p.select(5);
        assert!(matches!(p.nav(Nav::Apply), Outcome::Apply(c) if c.len() == 1 && c[0].to == "1037 nits"));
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
    fn l1_and_r1_change_the_tab_and_wrap() {
        let mut p = sample();
        p.show(Tab::Quit);
        assert_eq!(p.tabs(), [Tab::Quit, Tab::Display], "a tab with no rows is left out");
        assert_eq!(p.nav(Nav::NextTab), Outcome::Moved);
        assert_eq!(p.tab, Tab::Display);
        assert_eq!(p.nav(Nav::NextTab), Outcome::Moved);
        assert_eq!(p.tab, Tab::Quit);
        assert_eq!(p.nav(Nav::PrevTab), Outcome::Moved);
        assert_eq!(p.tab, Tab::Display);
        // (The settings tab moves as before.)
        assert_eq!(p.nav(Nav::Down), Outcome::Moved);
        assert_eq!(p.sel, 1);
    }

    /// The settings are on the tabs PriSm5 OS shows them on, and a change waiting on one tab is
    /// kept, and applied, from another.
    #[test]
    fn settings_are_on_the_apps_tabs() {
        assert_eq!(tab_of("Setting_PC_WindowMode"), Tab::Display);
        assert_eq!(tab_of("hdr:hdr_peak"), Tab::Console);
        assert_eq!(tab_of(CALIBRATE_KEY), Tab::Console);
        assert_eq!(tab_of("adv:build_shaders_first"), Tab::System);
        assert_eq!(tab_of("adv:pause_panel"), Tab::System);
        assert_eq!(tab_of("adv:touchpad_auto"), Tab::Controller);
        assert_eq!(tab_of("adv:address_range"), Tab::Advanced);
        let mut rows = sample().rows;
        rows.extend(hdr_rows());
        rows.extend(advanced_rows());
        let mut p = Panel::new(rows);
        assert_eq!(p.tab, Tab::Display);
        let mut want = vec![Tab::Quit, Tab::Console, Tab::Display, Tab::Controller, Tab::System];
        if dsconfig::advanced::here().any(|s| s.id == "address_range") {
            want.push(Tab::Advanced);
        }
        assert_eq!(p.tabs(), want);
        p.nav(Nav::Left);
        assert_eq!(p.pending(), 1);
        p.show(Tab::System);
        assert!(p.rows.iter().all(|r| tab_of(&r.key) == Tab::System));
        assert_eq!(p.pending(), 1, "kept on another tab");
        p.nav(Nav::Right);
        let Outcome::Apply(changes) = p.nav(Nav::Apply) else { panic!() };
        assert_eq!(changes.len(), 2, "both tabs' changes applied");
        p.applied(&changes);
        assert_eq!(p.pending(), 0);
        p.show(Tab::Display);
        assert_eq!(p.rows[0].value, p.rows[0].pending);
    }

    #[test]
    fn quit_asks_once_more_and_back_is_back() {
        let mut p = sample();
        p.show(Tab::Quit);
        assert_eq!(p.nav(Nav::Left), Outcome::Same, "no values on the Quit Game tab");
        assert_eq!(p.nav(Nav::Select), Outcome::Moved);
        assert!(p.confirm);
        assert_eq!(p.nav(Nav::Down), Outcome::Same, "the question holds the selection");
        assert_eq!(p.nav(Nav::Close), Outcome::Moved, "Circle while asked: back, not closed");
        assert!(!p.confirm);
        assert_eq!(p.nav(Nav::Select), Outcome::Moved);
        assert_eq!(p.nav(Nav::Select), Outcome::Quit);
        // A tab change drops the question.
        let mut p = sample();
        p.show(Tab::Quit);
        p.nav(Nav::Select);
        p.nav(Nav::NextTab);
        p.nav(Nav::PrevTab);
        assert!(!p.confirm);
        assert_eq!(p.nav(Nav::Close), Outcome::Close);
    }

    #[test]
    fn return_to_game_closes() {
        let mut p = sample();
        p.show(Tab::Quit);
        assert_eq!(p.nav(Nav::Down), Outcome::Moved);
        assert_eq!(p.quit_sel, 1);
        assert_eq!(p.nav(Nav::Select), Outcome::Close);
        assert_eq!(p.nav(Nav::Up), Outcome::Moved);
        assert_eq!(p.quit_sel, 0);
    }

    #[test]
    fn the_quit_item_names_prism5_os_when_it_started_the_game() {
        assert_eq!(quit_items(false)[0].0, "Quit Game");
        assert_eq!(quit_items(true)[0].0, "Quit to PriSm5");
    }

    #[test]
    fn clicks_find_the_tabs() {
        let g = Geometry { rows: 2, scroll: false, tabs: 6 };
        for i in [0, 1, 5] {
            let t = tab_rect(i, 6);
            assert_eq!(g.hit(t.0 + 10.0, t.1 + 10.0), Some(Hit::Tab(i)));
        }
        // (Six tabs fit the header.)
        let last = tab_rect(5, 6);
        assert!(last.0 + last.2 <= W - SIDE + 0.01);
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
        let mac = PanelHost { platform: Platform::MacOS };
        let linux = PanelHost { platform: Platform::Linux };
        let win = PanelHost { platform: Platform::Windows };
        let offered = |h: PanelHost| crate::pcsettings::PANEL_IDS.iter().filter(|id| panel_offers(id, 3, h)).copied().collect::<Vec<_>>();
        assert_eq!(offered(mac), ["FrameRateLimit", "WindowMode", "Sharpness", "TextureMemory"]);
        assert_eq!(offered(linux), ["FrameRateLimit", "WindowMode", "Sharpness", "TextureMemory"]);
        assert_eq!(offered(win), ["FrameRateLimit", "WindowMode", "Monitor", "RefreshRate", "Sharpness", "TextureMemory"]);
        // (The render size, the upscaler and its mode and the output resolution are gone from
        // the panel on every system, and the output resolution from the catalog.)
        for gone in ["RenderScale", "AntiAliasing", "UpscaleMode", "Resolution"] {
            assert!(!crate::pcsettings::PANEL_IDS.contains(&gone));
            assert!(crate::pcsettings::panel_items().iter().all(|i| i.id != gone));
        }
        // (A monitor list of one: no row.)
        assert!(!panel_offers("Monitor", 1, win));
        assert_eq!(panel_option_count("WindowMode", 3, Platform::MacOS), 3);
        assert_eq!(panel_option_count("WindowMode", 3, Platform::Linux), 2);
        assert_eq!(panel_option_count("WindowMode", 3, Platform::Windows), 3);
        assert_eq!(panel_option_count("FrameRateLimit", 4, Platform::MacOS), 4);
        // Every id is in the catalog, and the game's own settings and bindings are not offered.
        let catalog: Vec<String> = crate::pcsettings::items().into_iter().chain(crate::pcsettings::graphics_items()).map(|i| i.id).collect();
        for id in crate::pcsettings::PANEL_IDS {
            assert!(catalog.iter().any(|c| c == id), "{id} not in the catalog");
        }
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
        let g = Geometry { rows: 6, scroll: false, tabs: 6 };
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
        let mut quit = sample();
        quit.show(Tab::Quit);
        let mut asked = quit.clone();
        asked.nav(Nav::Select);
        for (name, p) in [("settings", &p), ("quit", &quit), ("asked", &asked)] {
        for (pw, ph) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            let s = scale_for(pw, ph);
            let (px, w, h, geo) = render(p, s);
            assert_eq!(px.len(), (w * h * 4) as usize);
            assert!(w <= pw && h <= ph, "{w}x{h} in {pw}x{ph}");
            assert_eq!(h, (geo.height() * s).round() as u32);
            // Light text drawn (the labels and values).
            assert!(px.chunks_exact(4).filter(|q| q[0] > 180 && q[1] > 180 && q[2] > 180).count() > 500, "{pw}x{ph}");
            if let Some(dir) = std::env::var_os("PRISM5_PANEL_PNG") {
                let rgba: Vec<u8> = px.chunks_exact(4).flat_map(|q| [q[2], q[1], q[0], 255]).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("panel-{name}-{ph}.png")), crate::gpu::png::encode(w, h, &rgba)).unwrap();
            }
        }
        }
    }
}
