//! Settings' Controller page: the controller connected, touch mode (the touch pad played with the
//! sticks, for controllers without one) and the PriSm5 menu's buttons, and two screens of its
//! own:
//!
//! - Record (`Screen::ComboRecord`): the player holds the buttons they want together and lets go;
//!   the most held at once are the combo (`dsconfig::combo::Recording`). One that would clash with
//!   the other combo (`dsconfig::combo::clash`) is not kept: the screen says why and records
//!   again. While it records, the controller's presses are the recording's, not moves in the
//!   window (Esc on the keyboard cancels).
//! - Try touch mode (`Screen::TouchTest`): the controller as it is now (each button lit while
//!   held, the sticks, the triggers), and touch mode as a game shows it, opened by its combo held
//!   for 0.3 s: the same card, the sticks moving the fingers and touching (Auto touch), or L2
//!   and R2 touching, the d-pad swiping, Cross clicking. While it is open the presses are touch mode's.
//!
//! The combos are kept in os.txt (`Config::set_combo`) and handed to the game it starts; Touch pad
//! with sticks is the advanced setting (`dsconfig::advanced::TOUCHPAD_STICKS`).

use crate::app::{rgb, App, Screen, ACCENT, DIM, WHITE};
use crate::menu::{Page, Row};
use crate::pad::{Action, Live};
use dsconfig::advanced::{TOUCHPAD_AUTO, TOUCHPAD_STICKS};
use dsconfig::combo::{clash, Combo, Recording, Role};
use dsconfig::panel_button::PanelButton;
use dsconfig::theme;
use dsconfig::touchpad_sticks::motion;
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Stroke};
use std::time::{Duration, Instant};

/// The Controller page's screens' state.
#[derive(Default)]
pub(crate) struct CtlState {
    record: Option<Rec>,
    test: Test,
}

/// A recording under way, or its outcome.
struct Rec {
    role: Role,
    rec: Recording,
    /// The combo recorded: kept (Ok) or why not (Err).
    result: Option<Result<Combo, String>>,
}

/// Touch mode on the test screen.
struct Test {
    /// When its combo was first held (None: not held).
    held_since: Option<Instant>,
    open: bool,
    fingers: [(f32, f32, bool); 2],
    /// A swipe under way: its direction (x, y) and when it began.
    swipe: Option<((f32, f32), Instant)>,
    click: Option<Instant>,
    /// The menu's combo was held while it was open (it closes, as in a game).
    menu_held: bool,
    last: Option<Instant>,
    buttons: u32,
    /// Auto touch is on: a pushed stick touches (`dsconfig::advanced::TOUCHPAD_AUTO`).
    auto: bool,
    /// When each stick was last pushed, while its finger is down for it.
    drawn: [Option<Instant>; 2],
}

impl Default for Test {
    fn default() -> Test {
        Test { held_since: None, open: false, fingers: START, swipe: None, click: None, menu_held: false, last: None, buttons: 0, auto: false, drawn: [None; 2] }
    }
}

/// The fingers where touch mode opens: each over its half of the pad.
const START: [(f32, f32, bool); 2] = [(motion::START[0][0], motion::START[0][1], false), (motion::START[1][0], motion::START[1][1], false)];
const SWIPE: Duration = Duration::from_millis(300);
const CLICK: Duration = Duration::from_millis(180);

const UP: u32 = 1 << 12;
const DOWN: u32 = 1 << 13;
const LEFT: u32 = 1 << 14;
const RIGHT: u32 = 1 << 15;
const CROSS: u32 = 1 << 0;

impl App {
    /// The Controller page.
    pub(crate) fn controller_page(&self) -> Page {
        let live = self.pad.live();
        let ps = live.as_ref().is_some_and(|l| l.playstation);
        let mut rows = vec![Row::info(status(live.as_ref(), TOUCHPAD_STICKS.value(&self.paths)), "")];
        rows.push(Row::heading("Touch mode"));
        let options = TOUCHPAD_STICKS.options();
        let at = options.iter().position(|(k, _)| *k == TOUCHPAD_STICKS.chosen(&self.paths)).unwrap_or(0);
        rows.push(Row::choice("touchpad-sticks", TOUCHPAD_STICKS.name, options.into_iter().map(|(_, l)| l).collect(), at));
        let options = TOUCHPAD_AUTO.options();
        let at = options.iter().position(|(k, _)| *k == TOUCHPAD_AUTO.chosen(&self.paths)).unwrap_or(0);
        rows.push(Row::choice("touchpad-auto", TOUCHPAD_AUTO.name, options.into_iter().map(|(_, l)| l).collect(), at));
        let (labels, at) = self.combo_choices(Role::Touch, ps);
        rows.push(Row::choice("touch-combo", "Opens touch mode", labels, at));
        rows.push(Row::action("record-touch", "Record your own touch mode buttons"));
        rows.push(Row::action("touch-test", "Try touch mode"));
        rows.push(Row::heading("PriSm5 menu"));
        let labels = PanelButton::ALL.iter().map(|b| b.label().to_string()).collect();
        let at = PanelButton::ALL.iter().position(|b| *b == self.cfg.panel_button).unwrap_or(0);
        rows.push(Row::choice("panel-button", "Open the in-game menu with", labels, at));
        let (labels, at) = self.combo_choices(Role::Menu, ps);
        rows.push(Row::choice("menu-combo", "Button combo", labels, at));
        rows.push(Row::action("record-menu", "Record your own menu buttons"));
        let note = format!("Touch mode lets a controller without a touch pad play the PS5's: hold its buttons, then the sticks move two fingers on the pad, the d-pad swipes and Cross clicks. With Auto touch, pushing a stick touches and letting go lifts the finger; without it, L2 and R2 touch. The two combos can't be the same. {}", dsconfig::advanced::TAKES_EFFECT);
        Page { title: "Controller".into(), note: Some(note), rows }
    }

    /// A combo row's choices (its presets, and the recorded one when it is none of them) and the
    /// one in use.
    fn combo_choices(&self, role: Role, ps: bool) -> (Vec<String>, usize) {
        let now = self.cfg.combo(role);
        let mut labels: Vec<String> = role.presets().iter().map(|c| role.usage(*c, ps)).collect();
        let at = role.presets().iter().position(|c| *c == now).unwrap_or_else(|| {
            labels.push(format!("{} (recorded)", role.usage(now, ps)));
            labels.len() - 1
        });
        (labels, at)
    }

    /// A row of the Controller page done (Cross); false: not one of its rows.
    pub(crate) fn controller_activate(&mut self, id: &str) -> bool {
        match id {
            "record-touch" | "record-menu" => {
                let role = if id == "record-touch" { Role::Touch } else { Role::Menu };
                self.ctl.record = Some(Rec { role, rec: Recording::default(), result: None });
                self.screen = Screen::ComboRecord;
            }
            "touch-test" => {
                self.ctl.test = Test::default();
                self.screen = Screen::TouchTest;
            }
            _ => return false,
        }
        true
    }

    /// A choice on the Controller page; false: not one of its rows.
    pub(crate) fn controller_choose(&mut self, id: &str, at: usize) -> bool {
        match id {
            "touchpad-sticks" | "touchpad-auto" => {
                let setting = if id == "touchpad-auto" { &TOUCHPAD_AUTO } else { &TOUCHPAD_STICKS };
                let Some((key, _)) = setting.options().get(at).cloned() else { return true };
                if let Err(e) = setting.choose(&self.paths, key) {
                    self.toast(format!("Could not keep the choice for {}: {e}", setting.name));
                }
            }
            "touch-combo" | "menu-combo" => {
                let role = if id == "touch-combo" { Role::Touch } else { Role::Menu };
                // (The recorded one, after the presets, stays as it is.)
                if let Some(c) = role.presets().get(at).copied()
                    && let Err(why) = self.keep_combo(role, c)
                {
                    self.toast(why);
                }
            }
            _ => return false,
        }
        true
    }

    /// `c` kept as `role`'s combo, or the player told why it can't be (and nothing kept).
    fn keep_combo(&mut self, role: Role, c: Combo) -> Result<(), String> {
        let other = self.cfg.combo(role.other());
        let ps = self.pad.live().is_some_and(|l| l.playstation);
        if let Some(why) = clash(role, c, other) {
            return Err(why.say(role, c, other, ps));
        }
        self.cfg.set_combo(role, c);
        self.save_cfg();
        Ok(())
    }

    /// The pad's moves are the Controller screens' own now (recording, or touch mode open): not
    /// moves in the window.
    pub(crate) fn controller_takes_pad(&self) -> bool {
        match self.screen {
            Screen::ComboRecord => self.ctl.record.as_ref().is_some_and(|r| r.result.is_none()),
            Screen::TouchTest => self.ctl.test.open || self.ctl.test.held_since.is_some(),
            _ => false,
        }
    }

    /// A move on the record or test screen.
    pub(crate) fn controller_act(&mut self, a: Action) {
        match self.screen {
            Screen::ComboRecord => {
                let Some(r) = self.ctl.record.as_mut() else { return self.back() };
                match (&r.result, a) {
                    // (Recording: only the keyboard's Esc comes here.)
                    (None, Action::Back) => self.back(),
                    (Some(Ok(_)), Action::Accept) => self.back(),
                    (Some(Err(_)), Action::Accept) | (Some(Ok(_)), Action::Options) => {
                        // (Record again: the press that chose this is let go first. A combo kept
                        // stays kept until another is.)
                        r.rec = Recording::default();
                        r.result = None;
                    }
                    (Some(_), Action::Back) => self.back(),
                    _ => {}
                }
            }
            Screen::TouchTest => {
                if a == Action::Back {
                    self.back();
                }
            }
            _ => {}
        }
    }

    /// Back from the Controller page's screens.
    pub(crate) fn controller_back(&self) -> Option<Screen> {
        match self.screen {
            Screen::Controller => Some(Screen::Settings),
            Screen::ComboRecord | Screen::TouchTest => Some(Screen::Controller),
            _ => None,
        }
    }

    /// The recording screen.
    pub(crate) fn draw_record(&mut self, p: &egui::Painter, r: Rect, s: f32) {
        let live = self.pad.live();
        let ps = live.as_ref().is_some_and(|l| l.playstation);
        let held = Combo::buttons(live.as_ref().map_or(0, |l| l.buttons));
        let Some(rec) = self.ctl.record.as_mut() else { return };
        let role = rec.role;
        if rec.result.is_none()
            && let Some(c) = rec.rec.poll(held)
        {
            rec.result = Some(Ok(c));
        }
        // (A combo just recorded: kept, or why not.)
        let fresh = matches!(rec.result, Some(Ok(c)) if self.cfg.combo(role) != c);
        if fresh {
            let Some(Some(Ok(c))) = self.ctl.record.as_ref().map(|r| r.result.clone()) else { return };
            let kept = self.keep_combo(role, c);
            if let Some(rec) = self.ctl.record.as_mut() {
                rec.result = Some(kept.map(|_| c));
            }
        }
        let Some(rec) = self.ctl.record.as_ref() else { return };
        p.rect_filled(r, 0.0, Color32::from_black_alpha(170));
        let card = Rect::from_center_size(r.center(), vec2(1000.0, 520.0) * s);
        p.rect_filled(card, theme::CARD_RADIUS * s, rgb(theme::BACK));
        let title = match role {
            Role::Menu => "Record the PriSm5 menu's buttons",
            Role::Touch => "Record touch mode's buttons",
        };
        p.text(card.min + vec2(48.0, 56.0) * s, Align2::LEFT_CENTER, title, FontId::proportional(34.0 * s), WHITE);
        let mid = pos2(card.center().x, card.top() + 210.0 * s);
        let (big, line, color) = match &rec.result {
            None if live.is_none() => ("No controller".to_string(), "Connect a controller, or press Esc to cancel.".to_string(), DIM),
            None if rec.rec.waiting_for_release() => ("Let go of every button".to_string(), "Then hold the buttons you want together.".to_string(), DIM),
            None if rec.rec.so_far().is_empty() => (
                "Hold the buttons together".to_string(),
                match role {
                    Role::Menu => "Two or more, then let go. In a game they open the menu when held for 1 s.".to_string(),
                    Role::Touch => "One or more, then let go. In a game touch mode stays open while they are held.".to_string(),
                },
                DIM,
            ),
            None => (rec.rec.so_far().label(ps), "Let go to finish.".to_string(), WHITE),
            Some(Ok(c)) => (role.usage(*c, ps), format!("Kept: this opens {} in games started from now on.", role.opens()), rgb(theme::GOOD)),
            Some(Err(why)) => ("Not kept".to_string(), why.clone(), rgb(theme::PROBLEM)),
        };
        p.text(mid, Align2::CENTER_CENTER, big, FontId::proportional(44.0 * s), color);
        let g = p.layout(line, FontId::proportional(24.0 * s), if rec.result.is_some() { color } else { DIM }, card.width() - 120.0 * s);
        p.galley(pos2(card.center().x - g.size().x / 2.0, mid.y + 48.0 * s), g, DIM);
        buttons_row(p, pos2(card.center().x, card.bottom() - 130.0 * s), s * 0.9, live.as_ref());
        let hint = match &rec.result {
            None => "Esc cancels".to_string(),
            Some(Ok(_)) => format!("{} Done    {} Record again    {} Back", ok(ps), tri(ps), back(ps)),
            Some(Err(_)) => format!("{} Record again    {} Back", ok(ps), back(ps)),
        };
        p.text(pos2(card.center().x, card.bottom() - 44.0 * s), Align2::CENTER_CENTER, hint, FontId::proportional(22.0 * s), DIM);
    }

    /// The touch mode test screen.
    pub(crate) fn draw_touch_test(&mut self, ui: &egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let live = self.pad.live();
        let ps = live.as_ref().is_some_and(|l| l.playstation);
        let touch = self.cfg.combo(Role::Touch);
        let menu = self.cfg.combo(Role::Menu);
        let now = Instant::now();
        self.ctl.test.auto = TOUCHPAD_AUTO.value(&self.paths) == "on";
        step(&mut self.ctl.test, live.as_ref(), touch, menu, now);
        let t = &self.ctl.test;
        p.rect_filled(r, 0.0, Color32::from_black_alpha(170));
        let card = Rect::from_center_size(r.center(), vec2(1300.0, 760.0) * s);
        p.rect_filled(card, theme::CARD_RADIUS * s, rgb(theme::BACK));
        p.text(card.min + vec2(48.0, 56.0) * s, Align2::LEFT_CENTER, "Try touch mode", FontId::proportional(34.0 * s), WHITE);
        let setting = TOUCHPAD_STICKS.value(&self.paths);
        let line = match live.as_ref() {
            None => "Connect a controller to try it.".to_string(),
            Some(_) if t.menu_held => format!("{} opens the PriSm5 menu in a game, which closes touch mode.", menu.label(ps)),
            Some(_) if t.open && t.auto => "Push a stick to touch, let go to lift the finger; the d-pad swipes, Cross clicks. Let go of the buttons to close.".to_string(),
            Some(_) if t.open => "The sticks move the fingers, L2 and R2 touch, the d-pad swipes, Cross clicks. Let go to close.".to_string(),
            Some(l) => format!("{} to open it.{}", Role::Touch.usage(touch, ps), off_note(setting, l)),
        };
        let g = p.layout(line, FontId::proportional(23.0 * s), DIM, card.width() - 96.0 * s);
        p.galley(card.min + vec2(48.0, 96.0) * s, g, DIM);
        // The controller, left; touch mode's card as a game shows it, right.
        controller(p, Rect::from_min_size(card.min + vec2(48.0, 170.0) * s, vec2(520.0, 520.0) * s), s, live.as_ref());
        let area = Rect::from_min_size(card.min + vec2(640.0, 170.0) * s, vec2(612.0, 520.0) * s);
        if t.open {
            touch_card(p, area.center(), s * 1.6, t, touch, ps, now);
        } else {
            p.rect_filled(area, theme::RADIUS * s, rgb(theme::FIELD));
            p.text(area.center(), Align2::CENTER_CENTER, "Touch mode is closed", FontId::proportional(24.0 * s), DIM);
        }
        let hint = if t.open || t.held_since.is_some() { String::new() } else { format!("{} Back", back(ps)) };
        p.text(pos2(card.center().x, card.bottom() - 36.0 * s), Align2::CENTER_CENTER, hint, FontId::proportional(22.0 * s), DIM);
        if t.open || t.held_since.is_some() || t.swipe.is_some() || t.click.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
    }
}

/// What the page says about the controller connected and touch mode's setting (`setting`).
fn status(live: Option<&Live>, setting: &str) -> String {
    let Some(l) = live else { return "No controller is connected. Connect one to record buttons or try touch mode.".into() };
    let name = if l.name.is_empty() { "A controller" } else { &l.name };
    let pad = if l.touchpad { "has a touch pad" } else { "has no touch pad" };
    let on = match (setting, l.touchpad) {
        ("off", _) => "Touch mode is off.",
        ("on", _) | (_, false) => "Touch mode is on for it in games.",
        _ => "Touch mode is off for it (Automatic), as it has its own.",
    };
    format!("{name} {pad}. {on}")
}

/// Said under the test's title when touch mode would not open in a game with this controller.
fn off_note(setting: &str, l: &Live) -> &'static str {
    match setting {
        "off" => " (Touch pad with sticks is Off: in a game it doesn't open.)",
        "auto" if l.touchpad => " (This controller has a touch pad: in a game it opens only with Touch pad with sticks On.)",
        _ => "",
    }
}

fn ok(ps: bool) -> &'static str {
    if ps { "Cross" } else { "A" }
}
fn back(ps: bool) -> &'static str {
    if ps { "Circle" } else { "B" }
}
fn tri(ps: bool) -> &'static str {
    if ps { "Triangle" } else { "Y" }
}

/// One frame of the test's touch mode, as a game's: open once its combo was held 0.3 s, closed
/// when let go or when the menu's combo is held; the sticks move the fingers, the triggers touch,
/// a d-pad press swipes finger 1 from the middle, Cross clicks.
fn step(t: &mut Test, live: Option<&Live>, touch: Combo, menu: Combo, now: Instant) {
    let dt = t.last.map_or(0.0, |l| (now - l).as_secs_f32().min(0.1));
    t.last = Some(now);
    let Some(l) = live else {
        *t = Test { auto: t.auto, ..Test::default() };
        return;
    };
    let held = Combo::buttons(l.buttons);
    let pressed = l.buttons & !t.buttons;
    t.buttons = l.buttons;
    t.menu_held = held.holds(menu) && (t.open || t.held_since.is_some());
    if held.holds(touch) && !t.menu_held {
        let since = *t.held_since.get_or_insert(now);
        if !t.open && now - since >= Duration::from_millis(Role::Touch.hold_ms()) {
            t.open = true;
            t.fingers = START;
            t.drawn = [None; 2];
        }
    } else {
        t.held_since = None;
        t.open = false;
    }
    if !t.open {
        t.swipe = None;
        return;
    }
    let sticks = [l.left, l.right];
    let pushed = sticks.map(|(x, y)| x.abs().max(y.abs()) > motion::DEAD);
    let triggers = [l.l2 > 0.3, l.r2 > 0.3];
    for (i, (x, y)) in sticks.into_iter().enumerate() {
        // Auto touch, as in a game (the runtime's `touchsticks`).
        let mut dt = dt;
        if t.auto && pushed[i] {
            if t.drawn[i].is_none() && !triggers[i] {
                let both = pushed[1 - i] || triggers[1 - i];
                let (x, y) = if both { (START[i].0, START[i].1) } else { (0.5, 0.5) };
                (t.fingers[i].0, t.fingers[i].1) = (x, y);
                dt = 0.0;
            }
            t.drawn[i] = Some(now);
        } else if !t.auto || t.drawn[i].is_some_and(|at| now - at >= motion::LIFT) {
            t.drawn[i] = None;
        }
        let f = &mut t.fingers[i];
        f.0 = (f.0 + motion::speed(x) * dt).clamp(0.0, 1.0);
        f.1 = (f.1 + motion::speed(y) * motion::ASPECT * dt).clamp(0.0, 1.0);
        f.2 = triggers[i] || t.drawn[i].is_some();
    }
    for (bit, dir) in [(UP, (0.0, -1.0)), (DOWN, (0.0, 1.0)), (LEFT, (-1.0, 0.0)), (RIGHT, (1.0, 0.0))] {
        if pressed & bit != 0 {
            t.swipe = Some((dir, now));
        }
    }
    if pressed & CROSS != 0 {
        t.click = Some(now);
    }
    if t.swipe.is_some_and(|(_, at)| now - at >= SWIPE) {
        t.swipe = None;
    }
    if t.click.is_some_and(|at| now - at >= CLICK) {
        t.click = None;
    }
}

/// The controller as it is now: its buttons (lit while held), the sticks and the triggers.
fn controller(p: &egui::Painter, area: Rect, s: f32, live: Option<&Live>) {
    p.rect_filled(area, theme::RADIUS * s, rgb(theme::FIELD));
    let Some(l) = live else {
        p.text(area.center(), Align2::CENTER_CENTER, "No controller", FontId::proportional(24.0 * s), DIM);
        return;
    };
    let ps = l.playstation;
    // The sticks: a ring each, the dot where it is pushed.
    for (i, (x, y)) in [l.left, l.right].into_iter().enumerate() {
        let c = area.min + vec2(140.0 + 240.0 * i as f32, 120.0) * s;
        p.circle_filled(c, 70.0 * s, rgb(theme::ROW));
        p.circle_stroke(c, 70.0 * s, Stroke::new(2.0 * s, rgb(theme::EDGE)));
        p.circle_filled(c + vec2(x, y) * 56.0 * s, 16.0 * s, if l.buttons & (1 << (8 + i)) != 0 { ACCENT } else { WHITE });
        p.text(c + vec2(0.0, 92.0) * s, Align2::CENTER_CENTER, if i == 0 { "Left stick" } else { "Right stick" }, FontId::proportional(18.0 * s), DIM);
    }
    // The triggers: how far down.
    for (i, v) in [l.l2, l.r2].into_iter().enumerate() {
        let bar = Rect::from_min_size(area.min + vec2(40.0 + 260.0 * i as f32, 240.0) * s, vec2(180.0, 14.0) * s);
        p.rect_filled(bar, 7.0 * s, rgb(theme::LINE));
        p.rect_filled(Rect::from_min_size(bar.min, vec2(bar.width() * v, bar.height())), 7.0 * s, ACCENT);
        let name = dsconfig::combo::BUTTONS[6 + i];
        p.text(bar.left_top() - vec2(0.0, 14.0 * s), Align2::LEFT_CENTER, if ps { name.1 } else { name.2 }, FontId::proportional(18.0 * s), DIM);
    }
    buttons_row(p, pos2(area.center().x, area.top() + 330.0 * s), s, Some(l));
    let pad = if l.touchpad { "Has a touch pad" } else { "No touch pad" };
    p.text(pos2(area.center().x, area.bottom() - 30.0 * s), Align2::CENTER_CENTER, format!("{}  ·  {pad}", if l.name.is_empty() { "Controller" } else { &l.name }), FontId::proportional(19.0 * s), DIM);
}

/// Every button a combo can have, in rows, each lit while held.
fn buttons_row(p: &egui::Painter, top_centre: Pos2, s: f32, live: Option<&Live>) {
    let ps = live.is_some_and(|l| l.playstation);
    let held = live.map_or(0, |l| l.buttons);
    let (w, h, gap) = (108.0 * s, 36.0 * s, 8.0 * s);
    let per_row = 4;
    for (i, b) in dsconfig::combo::BUTTONS.iter().enumerate() {
        let (col, row) = ((i % per_row) as f32, (i / per_row) as f32);
        let x = top_centre.x - (per_row as f32 * (w + gap) - gap) / 2.0 + col * (w + gap);
        let r = Rect::from_min_size(pos2(x, top_centre.y + row * (h + gap)), vec2(w, h));
        let on = held & (1 << i) != 0;
        p.rect_filled(r, h / 2.0, if on { ACCENT } else { rgb(theme::BUTTON) });
        p.text(r.center(), Align2::CENTER_CENTER, if ps { b.1 } else { b.2 }, FontId::proportional(17.0 * s), if on { WHITE } else { DIM });
    }
}

/// Touch mode's card as the game draws it (`runtime::touchview`, at `k` times its 1080-line
/// size), centred at `c`.
fn touch_card(p: &egui::Painter, c: Pos2, k: f32, t: &Test, combo: Combo, ps: bool, now: Instant) {
    const W: f32 = 360.0;
    const H: f32 = 270.0;
    const SIDE: f32 = 16.0;
    const FINGER: f32 = 15.0;
    let card = Rect::from_center_size(c, vec2(W, H) * k);
    let at = |x: f32, y: f32| card.min + vec2(x, y) * k;
    p.rect_filled(card, theme::CARD_RADIUS * k, rgb(theme::BACK));
    p.rect_stroke(card, theme::CARD_RADIUS * k, Stroke::new(1.0, rgb(theme::EDGE)), egui::StrokeKind::Inside);
    let pad_w = W - 2.0 * SIDE;
    let pad = Rect::from_min_size(at(SIDE, 46.0), vec2(pad_w, pad_w * 943.0 / 1920.0) * k);
    p.rect_filled(pad, 16.0 * k, rgb(theme::EDGE));
    let surface = if t.click.is_some() { rgb(theme::ROW) } else { rgb(theme::FIELD) };
    p.rect_filled(pad.shrink(2.0 * k), 14.0 * k, surface);
    p.text(at(SIDE, 24.0), Align2::LEFT_CENTER, "Touch pad", FontId::proportional(20.0 * k), rgb(theme::TEXT));
    p.text(at(W - SIDE, 24.0), Align2::RIGHT_CENTER, format!("Let go of {} to close", combo.label(ps)), FontId::proportional(15.0 * k), rgb(theme::HINT));
    let (triggers, click) = if ps { ("L2 / R2", "Cross") } else { ("LT / RT", "A") };
    let touch = if t.auto { "Push to touch".to_string() } else { format!("{triggers}  Touch") };
    let hint_top = 46.0 + pad_w * 943.0 / 1920.0 + 12.0;
    p.text(at(SIDE, hint_top + 12.0), Align2::LEFT_CENTER, "Left stick  Finger 1      Right stick  Finger 2", FontId::proportional(15.0 * k), rgb(theme::HINT));
    p.text(at(SIDE, hint_top + 36.0), Align2::LEFT_CENTER, format!("{touch}      D-pad  Swipe      {click}  Click"), FontId::proportional(15.0 * k), rgb(theme::HINT));
    // The fingers inside the pad (as `finger_at` there), a swipe moving finger 1 from the middle.
    let m = (FINGER + 3.0) * k;
    let place = |x: f32, y: f32| pos2(pad.left() + m + (pad.width() - 2.0 * m) * x, pad.top() + m + (pad.height() - 2.0 * m) * y);
    let mut fingers = t.fingers;
    if let Some(((dx, dy), began)) = t.swipe {
        let f = ((now - began).as_secs_f32() / SWIPE.as_secs_f32()).min(1.0);
        fingers[0] = (0.5 + dx * 0.45 * f, 0.5 + dy * 0.45 * f, true);
    }
    let mut order = [0usize, 1];
    order.sort_by_key(|&i| fingers[i].2);
    for i in order {
        let (x, y, down) = fingers[i];
        let c = place(x, y);
        if down {
            p.circle_filled(c, 24.0 * k, ACCENT.gamma_multiply(0.28));
            p.circle_filled(c, FINGER * k, ACCENT);
            p.text(c, Align2::CENTER_CENTER, format!("{}", i + 1), FontId::proportional(15.0 * k), WHITE);
        } else {
            p.circle_stroke(c, (FINGER - 1.25) * k, Stroke::new(2.5 * k, rgb(theme::MUTED)));
            p.text(c, Align2::CENTER_CENTER, format!("{}", i + 1), FontId::proportional(15.0 * k), rgb(theme::MUTED));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad(buttons: u32, left: (f32, f32), l2: f32) -> Live {
        Live { name: "Test pad".into(), buttons, left, l2, ..Live::default() }
    }

    /// The test's touch mode opens after its combo is held 0.3 s, moves finger 1 with the left
    /// stick, touches with L2, and closes when let go or when the menu's combo is held.
    #[test]
    fn the_test_opens_moves_touches_and_closes() {
        let (view, menu) = (1 << 10, 1 << 11);
        let (touch, menu_combo) = (Role::Touch.default_combo(), Role::Menu.default_combo());
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut t = Test::default();
        step(&mut t, Some(&pad(view, (0.0, 0.0), 0.0)), touch, menu_combo, at(0));
        assert!(!t.open);
        step(&mut t, Some(&pad(view, (0.0, 0.0), 0.0)), touch, menu_combo, at(320));
        assert!(t.open);
        let x0 = t.fingers[0].0;
        step(&mut t, Some(&pad(view, (1.0, 0.0), 1.0)), touch, menu_combo, at(400));
        assert!(t.fingers[0].0 > x0 && t.fingers[0].2, "{:?}", t.fingers[0]);
        step(&mut t, Some(&pad(view | menu, (0.0, 0.0), 0.0)), touch, menu_combo, at(450));
        assert!(!t.open && t.menu_held);
        step(&mut t, Some(&pad(0, (0.0, 0.0), 0.0)), touch, menu_combo, at(500));
        assert!(!t.open && !t.menu_held);
    }

    /// With Auto touch a pushed stick touches from the pad's middle, and its finger lifts once the
    /// stick has rested.
    #[test]
    fn auto_touch_draws_as_in_a_game() {
        let view = 1 << 10;
        let (touch, menu) = (Role::Touch.default_combo(), Role::Menu.default_combo());
        let t0 = Instant::now();
        let mut t = Test { auto: true, ..Test::default() };
        let mut go = |ms: u64, x: f32| {
            step(&mut t, Some(&pad(view, (x, 0.0), 0.0)), touch, menu, t0 + Duration::from_millis(ms));
            t.fingers[0]
        };
        go(0, 0.0);
        assert!(!go(320, 0.0).2);
        assert_eq!(go(340, 1.0), (0.5, 0.5, true));
        assert!(go(400, 1.0).0 > 0.5);
        assert!(go(450, 0.0).2, "a short rest keeps the touch");
        assert!(!go(530, 0.0).2);
        assert_eq!(go(700, 1.0), (0.5, 0.5, true));
    }

    #[test]
    fn the_status_names_the_controller_and_touch_mode() {
        assert!(status(None, "auto").starts_with("No controller"));
        let mut l = pad(0, (0.0, 0.0), 0.0);
        assert_eq!(status(Some(&l), "auto"), "Test pad has no touch pad. Touch mode is on for it in games.");
        l.touchpad = true;
        assert_eq!(status(Some(&l), "auto"), "Test pad has a touch pad. Touch mode is off for it (Automatic), as it has its own.");
        assert_eq!(status(Some(&l), "on"), "Test pad has a touch pad. Touch mode is on for it in games.");
    }
}
