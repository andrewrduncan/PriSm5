//! The HDR display values in force (`dsconfig::hdr`: HDR Automatic or Off, the peak and
//! full-screen brightness, the black level) and the HDR calibration screen of the Advanced
//! Settings panel.
//!
//! **Values.** Kept in advanced.txt only, which PriSm5 OS lists and the panel changes; read at
//! the start (`init`), again whenever the panel opens and every 2 s while it is open (`reload`: a
//! value changed in the app meanwhile shows), and written by the panel (`choose`). Readers get the
//! cached values (`values`): the game's `sceSystemServiceGetHdrToneMapLuminance`
//! (`hle::libs::app::tone_map_luminance`), the output status (`videoout::dynamic_range`) and the
//! Vulkan presenter's HDR10 metadata (`metadata`). Some games ask again as they run and take a
//! change at once (Astro Bot: its highlights went from ~550 to ~10,000 nits within a second of
//! the peak changing from 522 to 8845); others may ask only at their start, and some never ask
//! (none of the Galactic Racer or Demon's Souls logs show the call): the panel says so. HDR Off
//! takes effect within 2 s.
//!
//! **Calibration.** HGIG's three values in its order, on pages laid out as a PS5's Adjust HDR
//! (title and page number, instruction, a framed square holding a sun symbol, the value and a bar
//! of its place in the range under it, a Next button, a tick at each step; the
//! first page also gives the advice: the TV's HGIG mode, the room's light). Each is adjusted
//! until the symbol is barely visible: the full-screen brightness (the whole picture at the HDR
//! range maximum, the symbol at the value), the peak (a square of a tenth of the picture at the maximum on
//! a 1-nit background, the symbol at the value) and the black level (the square at 0 nits, the
//! symbol at the value). The peak is held at or above the full-screen brightness. The fields are
//! PQ codes written directly
//! (`dsconfig::hdr::pq_code`, 8 bits: the overlays are BGRA8; HGIG's screens use 12), not
//! `textbox::to_pq`'s 203-nit white. Offered only while the frame shown is HDR10
//! (`note_frame_hdr`). While it is open the HDR10 metadata says the range maximum
//! (`Metadata::calibration`); `hdrmeta` (the control channel) or `DS_HDR_CAL_METADATA=keep`
//! changes that, for comparisons: a compositor may tone-map by it (KWin does) and spoil the
//! fields. The values are kept when the last step is confirmed; closing drops them.

use dsconfig::hdr::{BLACK, FULL_SCREEN, HDR, Metadata, PEAK, RANGE, Values};
use dsconfig::advanced::Setting;
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// advanced.txt (None before `init`, and in unit tests: the defaults).
static FILE: Mutex<Option<PathBuf>> = Mutex::new(None);
static NOW: Mutex<Option<Values>> = Mutex::new(None);
/// Safe mode: HDR off whatever the setting (an HDR swapchain is the display path most likely to
/// differ between drivers).
static SAFE_OFF: AtomicBool = AtomicBool::new(false);
/// Moves whenever the values, or the metadata (the calibration opening or closing), change.
pub static GENERATION: AtomicU64 = AtomicU64::new(0);

/// The values at the start: advanced.txt (`file`), and the PC settings' HDR Off of before
/// (`pcsettings`: pcsettings.txt's text) carried over once. Safe mode: the defaults with HDR
/// off, the file neither read nor written (as the PC settings' own in safe mode).
pub fn init(file: PathBuf, safe: bool, pcsettings: &str) {
    SAFE_OFF.store(safe, Relaxed);
    if !safe {
        match dsconfig::hdr::legacy_off(pcsettings, &file) {
            Ok(true) => crate::info!("hdr: the PC settings' HDR Off carried over to {}", file.display()),
            Ok(false) => {}
            Err(e) => crate::warn!("hdr: the PC settings' HDR Off not carried over to {}: {e}", file.display()),
        }
        *FILE.lock() = Some(file);
        reload();
    }
    crate::shaderprog::reload();
    let v = values();
    crate::info!("hdr: {}, range to {} nits, peak {} nits, full screen {} nits, black {} nits{}", if v.on { "Automatic" } else { "Off" }, v.range, v.peak, v.full_screen, v.black, if safe { " (safe mode: Off)" } else { "" });
}

/// The advanced settings file (advanced.txt), the HDR values' and the other advanced settings
/// the game reads as it runs (`crate::shaderprog`); None in safe mode.
pub fn advanced_file() -> Option<PathBuf> {
    FILE.lock().clone()
}

/// The values read again from advanced.txt (a change made in PriSm5 OS); true when they changed.
pub fn reload() -> bool {
    let Some(file) = FILE.lock().clone() else { return false };
    let v = Values::read(&file);
    let mut g = NOW.lock();
    if g.as_ref() == Some(&v) {
        return false;
    }
    let first = g.is_none();
    *g = Some(v);
    drop(g);
    GENERATION.fetch_add(1, Relaxed);
    if !first {
        crate::info!("hdr: values now {}, range to {} nits, peak {} nits, full screen {} nits, black {} nits", if v.on { "Automatic" } else { "Off" }, v.range, v.peak, v.full_screen, v.black);
    }
    true
}

/// The values in force (safe mode: HDR Off).
pub fn values() -> Values {
    let mut v = NOW.lock().unwrap_or_default();
    if SAFE_OFF.load(Relaxed) {
        v.on = false;
    }
    v
}

/// HDR allowed: Automatic (the game is told the output is HDR while the screen shows HDR).
pub fn enabled() -> bool {
    values().on
}

/// The panel's settings, in its order.
pub const SETTINGS: [&Setting; 5] = [&HDR, &RANGE, &PEAK, &FULL_SCREEN, &BLACK];

/// The panel's labels for `s`'s values that may be chosen now (the peak's and the full
/// screen's up to the range maximum: `dsconfig::hdr::allowed`), in the order of its choices.
pub fn labels(s: &Setting) -> Vec<String> {
    s.choices[..dsconfig::hdr::allowed(s, values().range)].iter().map(|c| if s.id == HDR.id && c.key == "auto" { "Automatic".to_string() } else { c.label.to_string() }).collect()
}

/// The place among `s`'s choices of the value in force.
pub fn index(s: &Setting) -> u32 {
    let v = values();
    let key = match s.id {
        id if id == HDR.id => return if v.on { 0 } else { 1 },
        id if id == RANGE.id => dsconfig::hdr::nearest(&RANGE, v.range),
        id if id == PEAK.id => dsconfig::hdr::nearest(&PEAK, v.peak),
        id if id == FULL_SCREEN.id => dsconfig::hdr::nearest(&FULL_SCREEN, v.full_screen),
        _ => dsconfig::hdr::nearest(&BLACK, v.black),
    };
    s.choices.iter().position(|c| c.key == key).unwrap_or(0) as u32
}

/// Keeps `s`'s choice `i` in advanced.txt (the peak then held to the range maximum, the full
/// screen to the peak) and reads the values again.
pub fn choose(s: &Setting, i: usize) -> Result<(), String> {
    let file = FILE.lock().clone().ok_or("no advanced settings file")?;
    let key = s.choices.get(i).ok_or_else(|| format!("{}: no value {i}", s.id))?.key;
    s.choose_in(&file, Some(key)).map_err(|e| format!("{}: {e}", file.display()))?;
    dsconfig::hdr::tidy(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    reload();
    Ok(())
}

/// The calibration's metadata chosen by the control channel (`hdrmeta`): None the default
/// (the range maximum, or `DS_HDR_CAL_METADATA`); Some(0.0) the usual values; Some(n) n nits.
static CAL_META: Mutex<Option<f32>> = Mutex::new(None);

/// `hdrmeta <nits|keep|auto>`: the metadata while the calibration shows (comparisons of what a
/// compositor or TV does with it).
pub fn set_cal_metadata(arg: &str) -> Result<(), String> {
    let v = match arg {
        "auto" => None,
        "keep" => Some(0.0),
        n => Some(n.parse::<f32>().ok().filter(|n| (1.0..=10000.0).contains(n)).ok_or_else(|| format!("hdrmeta: '{n}': nits (1-10000), keep or auto"))?),
    };
    *CAL_META.lock() = v;
    GENERATION.fetch_add(1, Relaxed);
    crate::info!("hdr: calibration metadata {arg}: {:?} while it shows", {
        let v = values();
        cal_metadata(&v)
    });
    Ok(())
}

/// The metadata while the calibration shows.
fn cal_metadata(v: &Values) -> Metadata {
    let min = v.metadata().min_luminance;
    match *CAL_META.lock() {
        Some(n) if n > 0.0 => Metadata { max_luminance: n, min_luminance: min, max_cll: n, max_fall: n },
        Some(_) => v.metadata(),
        None if std::env::var("DS_HDR_CAL_METADATA").is_ok_and(|m| m.trim() == "keep") => v.metadata(),
        None => Metadata::calibration(min, v.range),
    }
}

/// The HDR10 metadata for an HDR swapchain now: the values', or the range maximum while the
/// calibration shows (`cal_metadata`).
pub fn metadata() -> Metadata {
    let v = values();
    if calibrating() {
        return cal_metadata(&v);
    }
    v.metadata()
}

// ---------------------------------------------------------------------------
// The calibration screen

/// The calibration's pages, in HGIG's order (MaxFFTML, MaxTML, MinTML).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    FullScreen,
    Peak,
    Black,
}

/// The calibration's state: the page, and each value as a place among its setting's choices.
#[derive(Clone, Debug, PartialEq)]
struct Cal {
    step: Step,
    peak: usize,
    full: usize,
    black: usize,
}

impl Cal {
    /// The setting and place the page changes.
    fn slot(&mut self) -> Option<(&'static Setting, &mut usize)> {
        match self.step {
            Step::Peak => Some((&PEAK, &mut self.peak)),
            Step::FullScreen => Some((&FULL_SCREEN, &mut self.full)),
            Step::Black => Some((&BLACK, &mut self.black)),
        }
    }

    /// The smallest place of the peak: not below the full-screen brightness (found first).
    fn peak_min(&self) -> usize {
        let full = nits_of(&FULL_SCREEN, self.full);
        PEAK.choices.iter().position(|c| c.key.parse::<f32>().is_ok_and(|n| n >= full)).unwrap_or(PEAK.choices.len() - 1)
    }

    /// The value moved `by` steps (the peak and full screen up to the range maximum); false at
    /// an end.
    fn step_value(&mut self, by: i32) -> bool {
        let peak_min = self.peak_min();
        let range = values().range;
        let Some((s, at)) = self.slot() else { return false };
        let min = if s.id == PEAK.id { peak_min } else { 0 };
        let max = dsconfig::hdr::allowed(s, range) - 1;
        let to = (*at as i64 + by as i64).clamp(min.min(max) as i64, max as i64) as usize;
        let moved = to != *at;
        *at = to;
        moved
    }
}

fn nits_of(s: &Setting, i: usize) -> f32 {
    s.choices.get(i).and_then(|c| c.key.parse().ok()).unwrap_or(0.0)
}

/// What a step of the calibration did.
#[derive(Debug, PartialEq)]
pub enum CalOutcome {
    Same,
    Moved,
    /// Confirmed on its last page: the values kept (peak, full screen, black, in nits).
    Done(f32, f32, f32),
    /// Closed: nothing kept.
    Cancelled,
}

static CAL: Mutex<Option<Cal>> = Mutex::new(None);
static CAL_OPEN: AtomicBool = AtomicBool::new(false);
/// Changes to what the calibration shows (drawn again when this moves).
static CAL_EDITS: AtomicU64 = AtomicU64::new(0);
/// The frame last shown was HDR10 (the overlays' `hdr`).
static FRAME_HDR: AtomicBool = AtomicBool::new(false);

/// Each frame's overlays: whether the frame shown is HDR10.
pub fn note_frame_hdr(hdr: bool) {
    FRAME_HDR.store(hdr, Relaxed);
}

/// The frame shown is HDR10 (the calibration is offered then only).
pub fn frame_hdr() -> bool {
    FRAME_HDR.load(Relaxed)
}

/// Whether the calibration screen is open.
pub fn calibrating() -> bool {
    CAL_OPEN.load(Relaxed)
}

/// Why the calibration can't open now (None: it can).
pub fn why_not() -> Option<&'static str> {
    if !enabled() {
        Some("HDR calibration needs HDR: set HDR to Automatic.")
    } else if !frame_hdr() {
        Some("HDR calibration needs an HDR picture, and the game's picture is SDR now: the screen is not in HDR mode, or the game chose SDR.")
    } else {
        None
    }
}

/// Opens the calibration on its first page, from the values in force (HGIG: the calibration
/// starts from the values the console has).
pub fn start() -> Result<(), &'static str> {
    if let Some(why) = why_not() {
        return Err(why);
    }
    let at = |s: &Setting| index(s) as usize;
    let c = Cal { step: Step::FullScreen, peak: at(&PEAK), full: at(&FULL_SCREEN), black: at(&BLACK) };
    *CAL.lock() = Some(c);
    CAL_OPEN.store(true, Relaxed);
    CAL_EDITS.fetch_add(1, Relaxed);
    GENERATION.fetch_add(1, Relaxed);
    crate::info!("hdr: calibration open (metadata {:?})", metadata());
    Ok(())
}

/// Closes the calibration; nothing kept.
pub fn cancel(how: &str) {
    if CAL.lock().take().is_none() {
        return;
    }
    CAL_OPEN.store(false, Relaxed);
    CAL_EDITS.fetch_add(1, Relaxed);
    GENERATION.fetch_add(1, Relaxed);
    crate::info!("hdr: calibration closed ({how}), nothing kept (metadata {:?})", metadata());
}

/// A navigation step: left and right (up and down) change the value, Cross / A the next page (on the last,
/// the values kept), Circle / B the page before (on the first, closed).
pub fn nav(n: crate::panel::Nav) -> CalOutcome {
    use crate::panel::Nav;
    let mut g = CAL.lock();
    let Some(c) = g.as_mut() else { return CalOutcome::Same };
    let out = match n {
        // (Up and down too, as on a PS5: up brighter.)
        Nav::Left | Nav::Right | Nav::Up | Nav::Down => {
            if c.step_value(if matches!(n, Nav::Left | Nav::Down) { -1 } else { 1 }) {
                // (A tick for each step, so that a change too small to see is still heard.)
                crate::audio::ui_tick();
                CalOutcome::Moved
            } else {
                CalOutcome::Same
            }
        }
        // (Cross / A, as everywhere; Square / X and Enter too.)
        Nav::Select | Nav::Apply => {
            c.step = match c.step {
                Step::FullScreen => {
                    c.peak = c.peak.max(c.peak_min());
                    Step::Peak
                }
                Step::Peak => Step::Black,
                Step::Black => {
                    let done = (nits_of(&PEAK, c.peak), nits_of(&FULL_SCREEN, c.full), nits_of(&BLACK, c.black));
                    let keep = [(&PEAK, c.peak), (&FULL_SCREEN, c.full), (&BLACK, c.black)];
                    drop(g);
                    for (s, i) in keep {
                        if let Err(e) = choose(s, i) {
                            crate::warn!("hdr: calibration: {} not kept: {e}", s.name);
                        }
                    }
                    CAL.lock().take();
                    CAL_OPEN.store(false, Relaxed);
                    CAL_EDITS.fetch_add(1, Relaxed);
                    GENERATION.fetch_add(1, Relaxed);
                    crate::info!("hdr: calibrated: peak {} nits, full screen {} nits, black {} nits (metadata {:?})", done.0, done.1, done.2, metadata());
                    return CalOutcome::Done(done.0, done.1, done.2);
                }
            };
            CalOutcome::Moved
        }
        Nav::Close => {
            c.step = match c.step {
                Step::FullScreen => {
                    drop(g);
                    cancel("Circle on its first page");
                    return CalOutcome::Cancelled;
                }
                Step::Peak => Step::FullScreen,
                Step::Black => Step::Peak,
            };
            CalOutcome::Moved
        }
        _ => CalOutcome::Same,
    };
    if out == CalOutcome::Moved {
        CAL_EDITS.fetch_add(1, Relaxed);
    }
    out
}

/// The calibration's state for the control channel's `panel state`.
pub fn describe() -> Option<String> {
    let g = CAL.lock();
    let c = g.as_ref()?;
    Some(format!("HDR calibration on {:?}: peak {} nits, full screen {} nits, black {} nits", c.step, nits_of(&PEAK, c.peak), nits_of(&FULL_SCREEN, c.full), nits_of(&BLACK, c.black)))
}

/// The last picture: its key and pixels.
static DRAWN: Mutex<Option<((u64, u64), Arc<Vec<u8>>)>> = Mutex::new(None);

/// The calibration's picture over a frame `w` x `h` (HDR10: PQ codes): its key and top-down
/// BGRA8 pixels covering the frame. None while closed; closed when the frame is no longer HDR.
pub fn picture(w: u32, h: u32, hdr: bool) -> Option<((u64, u64), Arc<Vec<u8>>)> {
    if !calibrating() {
        return None;
    }
    if !hdr {
        cancel("the picture is no longer HDR");
        return None;
    }
    let key = (CAL_EDITS.load(Relaxed), (w as u64) << 32 | h as u64);
    let mut d = DRAWN.lock();
    if let Some((k, px)) = d.as_ref()
        && *k == key
    {
        return Some((key, px.clone()));
    }
    let c = CAL.lock().clone()?;
    let px = Arc::new(render(&c, w, h));
    *d = Some((key, px.clone()));
    Some((key, px))
}

/// The 8-bit PQ code of `nits`.
fn code(nits: f32) -> u8 {
    dsconfig::hdr::pq_code(nits as f64, 8) as u8
}

/// Fills the rectangle (x, y, w, h) of a `pw`-wide BGRA8 picture with the grey `v`.
fn fill(px: &mut [u8], pw: u32, r: (u32, u32, u32, u32), v: u8) {
    let row = [v, v, v, 255].repeat(r.2 as usize);
    for y in r.1..r.1 + r.3 {
        let at = ((y * pw + r.0) * 4) as usize;
        px[at..at + row.len()].copy_from_slice(&row);
    }
}

/// The calibration's sun: a ring and eight rays (squares on the axes, diamonds between) in a
/// box `side` pixels square centred at (cx, cy), in grey `v` (no smoothing: every pixel of it
/// is the value tested).
fn sun(px: &mut [u8], pw: u32, (cx, cy): (u32, u32), side: u32, v: u8) {
    let s = side as f32;
    let (r_out, r_in, ray_at, ray) = (0.23 * s, 0.15 * s, 0.36 * s, 0.035 * s);
    let k = ray_at * std::f32::consts::FRAC_1_SQRT_2;
    let reach = (ray_at + ray * 1.5) as i32;
    for dy in -reach..=reach {
        for dx in -reach..=reach {
            let (x, y) = (dx as f32 + 0.5, dy as f32 + 0.5);
            let d = (x * x + y * y).sqrt();
            let ring = d <= r_out && d >= r_in;
            let axis = [(ray_at, 0.0), (-ray_at, 0.0), (0.0, ray_at), (0.0, -ray_at)].iter().any(|(ax, ay)| (x - ax).abs() <= ray && (y - ay).abs() <= ray);
            let diag = [(k, k), (-k, k), (k, -k), (-k, -k)].iter().any(|(ax, ay)| (x - ax).abs() + (y - ay).abs() <= ray * 1.45);
            if ring || axis || diag {
                let at = (((cy as i32 + dy) as u32 * pw + (cx as i32 + dx) as u32) * 4) as usize;
                px[at..at + 3].copy_from_slice(&[v, v, v]);
            }
        }
    }
}

/// The calibration's page as BGRA8 PQ codes at `w` x `h`, laid out as a PS5's Adjust HDR pages
/// (a title with the page's number, the instruction, a framed square holding the symbol, a
/// Next button; no controller picture) over HGIG's test fields: the full-screen brightness a
/// picture at the range maximum with the symbol at the value; the peak a square of a tenth of
/// the picture at the maximum on a 1-nit background, the symbol in it at the value; the black level
/// the square at 0 nits on the 1-nit background, the symbol at the value. Each is adjusted until
/// the symbol is barely visible. The words are dark on the bright page, dim on the dark ones.
fn render(c: &Cal, w: u32, h: u32) -> Vec<u8> {
    // (The reference white: the range maximum.)
    let (white, one, zero) = (code(values().range), code(1.0), 0u8);
    let (back, square, value, ink, line) = match c.step {
        Step::FullScreen => (white, white, code(nits_of(&FULL_SCREEN, c.full)), code(20.0), code(60.0)),
        Step::Peak => (one, white, code(nits_of(&PEAK, c.peak)), code(80.0), code(40.0)),
        Step::Black => (one, zero, code(nits_of(&BLACK, c.black)), code(30.0), code(15.0)),
    };
    let mut px = [back, back, back, 255].repeat((w * h) as usize);
    // The square: a tenth of the picture's area, centred a little below the middle, under the words.
    let side = (((w as f64 * h as f64) * 0.1).sqrt() as u32).min(h * 9 / 20);
    let (sx, sy) = ((w - side) / 2, (h * 14 / 25).saturating_sub(side / 2));
    fill(&mut px, w, (sx, sy, side, side), square);
    sun(&mut px, w, (sx + side / 2, sy + side / 2), side, value);
    let (n, title) = match c.step {
        Step::FullScreen => (1, "Full-screen brightness"),
        Step::Peak => (2, "Peak brightness"),
        Step::Black => (3, "Black level"),
    };
    let lines: &[&str] = match c.step {
        Step::FullScreen => &[
            "Turn on your TV's HGIG mode if it has one (LG: Dynamic Tone Mapping) and adjust in the light you play in.",
            "Press left and right to adjust the brightness until the symbol is barely visible.",
        ],
        _ => &["Press left and right to adjust the brightness until the symbol is barely visible."],
    };
    let button = if c.step == Step::Black { "Done" } else { "Next" };
    // The value in nits and where it sits in its range, under the square.
    let (s, at) = match c.step {
        Step::FullScreen => (&FULL_SCREEN, c.full),
        Step::Peak => (&PEAK, c.peak),
        Step::Black => (&BLACK, c.black),
    };
    let v = nits_of(s, at);
    let label = if v < 1.0 { format!("{v} nits") } else { format!("{v:.0} nits") };
    let meter = (label.as_str(), at as f32 / (dsconfig::hdr::allowed(s, values().range) - 1).max(1) as f32);
    draw_words(&mut px, w, h, (sx, sy, side), &format!("Adjust HDR    {n}/3"), title, lines, button, meter, (ink, line, back));
    px
}

/// The page's words and frames (`render`): the title, the step's name, the instruction lines,
/// a frame round the square (`sq`: x, y, side) and the button, in `ink` and `line` on `back`.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn draw_words(px: &mut Vec<u8>, w: u32, h: u32, sq: (u32, u32, u32), title: &str, step: &str, lines: &[&str], button: &str, (value, frac): (&str, f32), (ink, line, back): (u8, u8, u8)) {
    use crate::platform::text::{Align, Canvas};
    let s = h as f32 / 1080.0;
    let dw = w as f32 / s;
    let mut c = Canvas { pixels: std::mem::take(px), w: w as usize, h: h as usize, scale: s };
    let (ink, line, back) = ([ink; 3], [line; 3], [back; 3]);
    c.label(title, (0.0, 70.0, dw, 70.0), 54.0, ink, Align::Center);
    c.label(step, (0.0, 140.0, dw, 40.0), 28.0, line, Align::Center);
    let block = 1500.0f32.min(dw - 80.0);
    for (i, l) in lines.iter().enumerate() {
        c.label(l, ((dw - block) / 2.0, 200.0 + i as f32 * 40.0, block, 40.0), 26.0, ink, Align::Left);
    }
    // The frame: a fine line just outside the square.
    let (x, y, side) = (sq.0 as f32 / s, sq.1 as f32 / s, sq.2 as f32 / s);
    for r in [(x - 4.0, y - 4.0, side + 8.0, 2.0), (x - 4.0, y + side + 2.0, side + 8.0, 2.0), (x - 4.0, y - 4.0, 2.0, side + 8.0), (x + side + 2.0, y - 4.0, 2.0, side + 8.0)] {
        c.fill(r, line);
    }
    // The meter under the square: a bar filled to the value's place in its range, the value
    // beside it.
    let bar = (x, y + side + 22.0, side * 0.72, 10.0);
    c.fill_round(bar, 5.0, line);
    c.fill_round((bar.0 + 2.0, bar.1 + 2.0, bar.2 - 4.0, bar.3 - 4.0), 3.0, back);
    c.fill_round((bar.0, bar.1, (bar.2 * frac.clamp(0.0, 1.0)).max(bar.3), bar.3), 5.0, ink);
    c.label(value, (x + side * 0.76, bar.1 - 15.0, side * 0.24, 40.0), 26.0, ink, Align::Right);
    // The button: an outlined pill.
    let b = ((dw - 520.0) / 2.0, 940.0, 520.0, 72.0);
    c.fill_round(b, 36.0, line);
    c.fill_round((b.0 + 3.0, b.1 + 3.0, b.2 - 6.0, b.3 - 6.0), 33.0, back);
    c.label(button, b, 30.0, ink, Align::Center);
    *px = c.pixels;
}

/// Windows: the words in the system box at the bottom (`textbox`, GDI), dim.
#[cfg(not(unix))]
#[allow(clippy::too_many_arguments)]
fn draw_words(px: &mut Vec<u8>, w: u32, h: u32, _sq: (u32, u32, u32), title: &str, step: &str, lines: &[&str], button: &str, (value, _): (&str, f32), _colours: (u8, u8, u8)) {
    let content = crate::textbox::Content {
        title: title.into(),
        text: String::new(),
        placeholder: String::new(),
        max_len: 0,
        caret: false,
        hint: format!("{}\n{button}", lines.join(" ")),
        keys: None,
        list: Some(crate::textbox::List { rows: vec![(step.to_string(), value.to_string(), String::new())], selected: usize::MAX, above: false, below: false, position: String::new() }),
    };
    let (bw, bh) = crate::textbox::size_for(h, &content);
    if bw > w || bh > h {
        return;
    }
    let (mut bpx, bw, bh) = crate::textbox::render(&content, h);
    crate::textbox::to_pq(&mut bpx, 60.0);
    let (x0, y0) = ((w - bw) / 2, h.saturating_sub(bh + h / 24));
    for y in 0..bh {
        let src = (y * bw * 4) as usize;
        let dst = (((y0 + y) * w + x0) * 4) as usize;
        px[dst..dst + (bw * 4) as usize].copy_from_slice(&bpx[src..src + (bw * 4) as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test fields are the PQ codes themselves: the range maximum, a 1-nit background, the
    /// symbol at the value in the square.
    #[test]
    fn fields_are_pq_codes() {
        assert_eq!(code(10000.0), 255);
        assert_eq!(code(0.0), 0);
        // (No file: the range maximum's default, 2000 nits.)
        let top = code(values().range);
        assert_eq!(top, code(2000.0));
        assert_eq!(code(1000.0), (769.0f32 * 255.0 / 1023.0).round() as u8);
        let (w, h) = (640, 360);
        let side = ((w as f64 * h as f64 * 0.1).sqrt() as u32).min(h * 9 / 20);
        let (sx, sy) = ((w - side) / 2, h * 14 / 25 - side / 2);
        let at = |px: &[u8], x: u32, y: u32| px[((y * w + x) * 4) as usize];
        // (The ring's middle, right of the centre; the square's corner, inside the frame; a point
        // of the background beside the square, below the words.)
        let ring = (sx + side / 2 + (0.19 * side as f32) as u32, sy + side / 2);
        let corner = (sx + 4, sy + 4);
        let outside = (sx / 2, sy + side / 2);
        let peak = PEAK.choices.iter().position(|c| c.key == "1000").unwrap();
        let full = FULL_SCREEN.choices.iter().position(|c| c.key == "600").unwrap();
        let black = BLACK.choices.iter().position(|c| c.key == "0.1").unwrap();
        let px = render(&Cal { step: Step::Peak, peak, full, black }, w, h);
        assert_eq!((at(&px, outside.0, outside.1), at(&px, corner.0, corner.1), at(&px, ring.0, ring.1)), (code(1.0), top, code(1000.0)));
        let px = render(&Cal { step: Step::FullScreen, peak, full, black }, w, h);
        assert_eq!((at(&px, outside.0, outside.1), at(&px, corner.0, corner.1), at(&px, ring.0, ring.1)), (top, top, code(600.0)));
        let px = render(&Cal { step: Step::Black, peak, full, black }, w, h);
        assert_eq!((at(&px, outside.0, outside.1), at(&px, corner.0, corner.1), at(&px, ring.0, ring.1)), (code(1.0), 0, code(0.1)));
    }

    /// The peak can't be moved below the full-screen brightness, and is brought up to it.
    #[test]
    fn peak_stays_above_full_screen() {
        // (The full-screen grid runs through 600, the peak's through 1000: their steps differ.)
        let key = dsconfig::hdr::nearest(&FULL_SCREEN, 1000.0);
        let full = FULL_SCREEN.choices.iter().position(|c| c.key == key).unwrap();
        let full_nits = nits_of(&FULL_SCREEN, full);
        let mut c = Cal { step: Step::Peak, peak: 0, full, black: 0 };
        c.peak = c.peak.max(c.peak_min());
        let lowest = nits_of(&PEAK, c.peak);
        assert!(lowest >= full_nits && nits_of(&PEAK, c.peak - 1) < full_nits, "{lowest} for {full_nits}");
        assert!(!c.step_value(-1));
        assert!(c.step_value(1));
        assert!(nits_of(&PEAK, c.peak) > lowest);
    }

    /// Without a file the values are the old defaults, and so are the metadata.
    #[test]
    fn defaults_without_a_file() {
        assert_eq!(values(), Values::default());
        assert_eq!(metadata(), Values::default().metadata());
    }
}
