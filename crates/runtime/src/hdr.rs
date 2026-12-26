//! The HDR display values in force (`dsconfig::hdr`: HDR Automatic or Off, the peak and
//! full-screen brightness, the black level) and the HDR calibration screen of the Advanced
//! Settings panel.
//!
//! **Values.** Kept in advanced.txt only, which PriSm5 OS lists and the panel changes; read at
//! the start (`init`), again whenever the panel opens and every 2 s while it is open (`reload`: a
//! value changed in the app meanwhile shows), and written by the panel (`choose`). Readers get the
//! cached values (`values`): the game's `sceSystemServiceGetHdrToneMapLuminance`
//! (`hle::libs::app::tone_map_luminance`), the output status (`videoout::dynamic_range`) and the
//! Vulkan presenter's HDR10 metadata (`metadata`). A game may read the luminances only at its
//! start, and some never ask (none of the Galactic Racer or Demon's Souls logs show the call):
//! the panel says a change takes effect at the next start. HDR Off takes effect within 2 s.
//!
//! **Calibration.** Three steps, each "adjust until barely visible", after a page of advice (the
//! TV's HGIG mode, the room's light): the peak (a black screen, a patch of a tenth of its area at
//! 10,000 nits, a symbol in it at the value), the full-screen brightness (the whole picture at
//! 10,000 nits, the symbol at the value) and the black level (a black screen, the symbol at the
//! value). The patches are PQ codes written directly (`dsconfig::hdr::pq_code`, 8 bits: the
//! overlays are BGRA8), not `textbox::to_pq`'s 203-nit white. Offered only while the frame shown
//! is HDR10 (`note_frame_hdr`). While it is open the HDR10 metadata says 10,000 nits
//! (`Metadata::calibration`), so a TV or compositor that tone-maps by the metadata leaves the
//! patches alone; the values come back when it closes. (`DS_HDR_CAL_METADATA=keep` keeps the
//! usual metadata during the test: a comparison.) The values are kept when the last step is
//! confirmed; closing drops them.

use dsconfig::hdr::{BLACK, FULL_SCREEN, HDR, Metadata, PEAK, Values};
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
    let v = values();
    crate::info!("hdr: {}, peak {} nits, full screen {} nits, black {} nits{}", if v.on { "Automatic" } else { "Off" }, v.peak, v.full_screen, v.black, if safe { " (safe mode: Off)" } else { "" });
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
        crate::info!("hdr: values now {}, peak {} nits, full screen {} nits, black {} nits", if v.on { "Automatic" } else { "Off" }, v.peak, v.full_screen, v.black);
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
pub const SETTINGS: [&Setting; 4] = [&HDR, &PEAK, &FULL_SCREEN, &BLACK];

/// The panel's labels for `s`'s values, in the order of its choices.
pub fn labels(s: &Setting) -> Vec<String> {
    s.choices.iter().map(|c| if s.id == HDR.id && c.key == "auto" { "Automatic".to_string() } else { c.label.to_string() }).collect()
}

/// The place among `s`'s choices of the value in force.
pub fn index(s: &Setting) -> u32 {
    let v = values();
    let key = match s.id {
        id if id == HDR.id => return if v.on { 0 } else { 1 },
        id if id == PEAK.id => dsconfig::hdr::nearest(&PEAK, v.peak),
        id if id == FULL_SCREEN.id => dsconfig::hdr::nearest(&FULL_SCREEN, v.full_screen),
        _ => dsconfig::hdr::nearest(&BLACK, v.black),
    };
    s.choices.iter().position(|c| c.key == key).unwrap_or(0) as u32
}

/// Keeps `s`'s choice `i` in advanced.txt (the full-screen brightness then held to the peak) and
/// reads the values again.
pub fn choose(s: &Setting, i: usize) -> Result<(), String> {
    let file = FILE.lock().clone().ok_or("no advanced settings file")?;
    let key = s.choices.get(i).ok_or_else(|| format!("{}: no value {i}", s.id))?.key;
    s.choose_in(&file, Some(key)).map_err(|e| format!("{}: {e}", file.display()))?;
    dsconfig::hdr::tidy(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    reload();
    Ok(())
}

/// The calibration's metadata chosen by the control channel (`hdrmeta`): None the default
/// (10,000 nits, or `DS_HDR_CAL_METADATA`); Some(0.0) the usual values; Some(n) n nits.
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
        None => Metadata::calibration(min),
    }
}

/// The HDR10 metadata for an HDR swapchain now: the values', or 10,000 nits while the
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

/// The calibration's pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Intro,
    Peak,
    FullScreen,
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
            Step::Intro => None,
            Step::Peak => Some((&PEAK, &mut self.peak)),
            Step::FullScreen => Some((&FULL_SCREEN, &mut self.full)),
            Step::Black => Some((&BLACK, &mut self.black)),
        }
    }

    /// The largest place of the full-screen brightness: not above the peak.
    fn full_max(&self) -> usize {
        let peak = nits_of(&PEAK, self.peak);
        FULL_SCREEN.choices.iter().rposition(|c| c.key.parse::<f32>().is_ok_and(|n| n <= peak)).unwrap_or(0)
    }

    /// The value moved `by` steps; false at an end.
    fn step_value(&mut self, by: i32) -> bool {
        let full_max = self.full_max();
        let Some((s, at)) = self.slot() else { return false };
        let max = if s.id == FULL_SCREEN.id { full_max } else { s.choices.len() - 1 };
        let to = (*at as i64 + by as i64).clamp(0, max as i64) as usize;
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

/// Opens the calibration on its advice page, from the values in force (the black level from the
/// top of its range while it is at 0, so that the symbol shows to begin with).
pub fn start() -> Result<(), &'static str> {
    if let Some(why) = why_not() {
        return Err(why);
    }
    let at = |s: &Setting| index(s) as usize;
    let black = if values().black > 0.0 { at(&BLACK) } else { BLACK.choices.len() - 1 };
    let mut c = Cal { step: Step::Intro, peak: at(&PEAK), full: at(&FULL_SCREEN), black };
    c.full = c.full.min(c.full_max());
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

/// A navigation step: left and right change the value, Cross / A the next page (on the last,
/// the values kept), Circle / B the page before (on the first, closed).
pub fn nav(n: crate::panel::Nav) -> CalOutcome {
    use crate::panel::Nav;
    let mut g = CAL.lock();
    let Some(c) = g.as_mut() else { return CalOutcome::Same };
    let out = match n {
        Nav::Left | Nav::Right => {
            if c.step_value(if n == Nav::Left { -1 } else { 1 }) {
                CalOutcome::Moved
            } else {
                CalOutcome::Same
            }
        }
        Nav::Apply => {
            c.step = match c.step {
                Step::Intro => Step::Peak,
                Step::Peak => {
                    c.full = c.full.min(c.full_max());
                    Step::FullScreen
                }
                Step::FullScreen => Step::Black,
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
                Step::Intro => {
                    drop(g);
                    cancel("Circle on its first page");
                    return CalOutcome::Cancelled;
                }
                Step::Peak => Step::Intro,
                Step::FullScreen => Step::Peak,
                Step::Black => Step::FullScreen,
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

/// The symbol: a plus sign `size` pixels across centred at (cx, cy), in grey `v`.
fn symbol(px: &mut [u8], pw: u32, (cx, cy): (u32, u32), size: u32, v: u8) {
    let (half, bar) = (size / 2, (size / 4).max(2));
    fill(px, pw, (cx - half, cy - bar / 2, size, bar), v);
    fill(px, pw, (cx - bar / 2, cy - half, bar, size), v);
}

/// The calibration's page as BGRA8 PQ codes at `w` x `h`: the test picture, then the advice or
/// the instruction in the system box (`textbox`) at the bottom, its white dim (100 nits; 40 on
/// the black level's page, so as not to light the room's dark).
fn render(c: &Cal, w: u32, h: u32) -> Vec<u8> {
    let (black, white) = (0u8, code(10000.0));
    let mut px = [black, black, black, 255].repeat((w * h) as usize);
    let centre = (w / 2, h * 2 / 5);
    let (value_nits, step_no, what, how) = match c.step {
        Step::Intro => (0.0, 0, "", ""),
        Step::Peak => {
            // A square of a tenth of the picture's area at 10,000 nits; the symbol at the value.
            let side = (((w as f64 * h as f64) * 0.1).sqrt() as u32).min(h * 3 / 5);
            fill(&mut px, w, (centre.0 - side / 2, centre.1 - side / 2, side, side), white);
            symbol(&mut px, w, centre, side * 2 / 5, code(nits_of(&PEAK, c.peak)));
            (nits_of(&PEAK, c.peak), 1, "Peak brightness", "Raise the value until the symbol in the bright square is barely visible.")
        }
        Step::FullScreen => {
            fill(&mut px, w, (0, 0, w, h), white);
            symbol(&mut px, w, centre, h / 5, code(nits_of(&FULL_SCREEN, c.full)));
            (nits_of(&FULL_SCREEN, c.full), 2, "Full-screen brightness", "Raise the value until the symbol is barely visible.")
        }
        Step::Black => {
            symbol(&mut px, w, centre, h / 5, code(nits_of(&BLACK, c.black)));
            (nits_of(&BLACK, c.black), 3, "Black level", "Lower the value until the symbol is barely visible.")
        }
    };
    let (ok, back) = if crate::input::pad_is_playstation() { ("Cross", "Circle") } else { ("A", "B") };
    let rows = if c.step == Step::Intro {
        vec![
            ("Turn on your TV's HGIG mode, if it has one".to_string(), String::new(), "On an LG TV it is under Dynamic Tone Mapping. It lets the TV show the values as sent.".to_string()),
            ("Calibrate in the light you play in".to_string(), String::new(), "Three steps: peak brightness, full-screen brightness, black level.".to_string()),
            ("For each, adjust until the symbol is barely visible".to_string(), String::new(), "Only games that ask for these values use them, from their next start.".to_string()),
        ]
    } else {
        let value = if value_nits < 1.0 { format!("{value_nits} nits") } else { format!("{value_nits:.0} nits") };
        vec![(format!("{step_no} of 3: {what}"), value, how.to_string())]
    };
    let hint = match c.step {
        Step::Intro => [format!("{ok} Start    {back} Cancel"), "Keys: Enter starts, Esc cancels".to_string()],
        Step::Black => [format!("Left/Right Adjust    {ok} Save    {back} Back"), "Keys: arrows adjust, Enter saves the three values, Esc goes back".to_string()],
        _ => [format!("Left/Right Adjust    {ok} Next    {back} Back"), "Keys: arrows adjust, Enter goes on, Esc goes back".to_string()],
    };
    let content = crate::textbox::Content {
        title: "HDR Calibration".into(),
        text: String::new(),
        placeholder: String::new(),
        max_len: 0,
        caret: false,
        hint: hint.join("\n"),
        keys: None,
        list: Some(crate::textbox::List { rows, selected: usize::MAX, above: false, below: false, position: if step_no > 0 { format!("{step_no} / 3") } else { String::new() } }),
    };
    let (bw, bh) = crate::textbox::size_for(h, &content);
    if bw <= w && bh <= h {
        let (mut bpx, bw, bh) = crate::textbox::render(&content, h);
        crate::textbox::to_pq(&mut bpx, if c.step == Step::Black { 40.0 } else { 100.0 });
        let (x0, y0) = ((w - bw) / 2, h.saturating_sub(bh + h / 24));
        for y in 0..bh {
            let src = (y * bw * 4) as usize;
            let dst = (((y0 + y) * w + x0) * 4) as usize;
            px[dst..dst + (bw * 4) as usize].copy_from_slice(&bpx[src..src + (bw * 4) as usize]);
        }
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The patches are the PQ codes themselves: 10,000 nits is 255, the symbol at its value.
    #[test]
    fn patches_are_pq_codes() {
        assert_eq!(code(10000.0), 255);
        assert_eq!(code(0.0), 0);
        assert_eq!(code(1000.0), (769.0f32 * 255.0 / 1023.0).round() as u8);
        let c = Cal { step: Step::Peak, peak: PEAK.choices.iter().position(|c| c.key == "1000").unwrap(), full: 0, black: 0 };
        let (w, h) = (320, 180);
        let px = render(&c, w, h);
        let at = |x: u32, y: u32| px[((y * w + x) * 4) as usize];
        assert_eq!(at(2, 2), 0);
        assert_eq!(at(w / 2, h * 2 / 5), code(1000.0));
        let side = ((w as f64 * h as f64 * 0.1).sqrt()) as u32;
        assert_eq!(at(w / 2 - side / 2 + 1, h * 2 / 5 - side / 2 + 1), 255);
    }

    /// The full-screen brightness can't be moved above the peak, and is brought down to it.
    #[test]
    fn full_screen_stays_under_the_peak() {
        let peak = PEAK.choices.iter().position(|c| c.key == "420").unwrap();
        let mut c = Cal { step: Step::FullScreen, peak, full: FULL_SCREEN.choices.len() - 1, black: 0 };
        c.full = c.full.min(c.full_max());
        assert_eq!(nits_of(&FULL_SCREEN, c.full), 420.0);
        assert!(!c.step_value(1));
        assert!(c.step_value(-1));
        assert!(nits_of(&FULL_SCREEN, c.full) < 420.0);
    }

    /// Without a file the values are the old defaults, and so are the metadata.
    #[test]
    fn defaults_without_a_file() {
        assert_eq!(values(), Values::default());
        assert_eq!(metadata(), Values::default().metadata());
    }
}
