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
//! **Calibration.** HGIG's three screens after a page of advice (the TV's HGIG mode, the room's
//! light), each adjusted until the squares at the value just disappear: the full-screen
//! brightness (a checkerboard over the whole picture, 10,000-nit squares and squares at the
//! value), the peak (the same in a patch of a tenth of the picture on a 1-nit background) and
//! the black level (0-nit squares and squares at the value in the patch). The peak is held at or
//! above the full-screen brightness. The patches are PQ codes written directly
//! (`dsconfig::hdr::pq_code`, 8 bits: the overlays are BGRA8; HGIG's screens use 12), not
//! `textbox::to_pq`'s 203-nit white. Offered only while the frame shown is HDR10
//! (`note_frame_hdr`). While it is open the HDR10 metadata says 10,000 nits
//! (`Metadata::calibration`); `hdrmeta` (the control channel) or `DS_HDR_CAL_METADATA=keep`
//! changes that, for comparisons: a compositor may tone-map by it (KWin does) and spoil the
//! patches. The values are kept when the last step is confirmed; closing drops them.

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

/// The calibration's pages, in HGIG's order (MaxFFTML, MaxTML, MinTML).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Intro,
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
            Step::Intro => None,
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

    /// The value moved `by` steps; false at an end.
    fn step_value(&mut self, by: i32) -> bool {
        let peak_min = self.peak_min();
        let Some((s, at)) = self.slot() else { return false };
        let min = if s.id == PEAK.id { peak_min } else { 0 };
        let to = (*at as i64 + by as i64).clamp(min as i64, s.choices.len() as i64 - 1) as usize;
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

/// Opens the calibration on its advice page, from the values in force (HGIG: the calibration
/// starts from the values the console has).
pub fn start() -> Result<(), &'static str> {
    if let Some(why) = why_not() {
        return Err(why);
    }
    let at = |s: &Setting| index(s) as usize;
    let c = Cal { step: Step::Intro, peak: at(&PEAK), full: at(&FULL_SCREEN), black: at(&BLACK) };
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
                Step::Intro => Step::FullScreen,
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
                Step::Intro => {
                    drop(g);
                    cancel("Circle on its first page");
                    return CalOutcome::Cancelled;
                }
                Step::FullScreen => Step::Intro,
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

/// HGIG's test patch: a checkerboard of `cols` x `rows` squares over the rectangle `r`, the
/// first square (top left) and every other one `a`, the rest `b`.
fn checker(px: &mut [u8], pw: u32, r: (u32, u32, u32, u32), (cols, rows): (u32, u32), a: u8, b: u8) {
    for j in 0..rows {
        for i in 0..cols {
            let (x0, x1) = (r.0 + r.2 * i / cols, r.0 + r.2 * (i + 1) / cols);
            let (y0, y1) = (r.1 + r.3 * j / rows, r.1 + r.3 * (j + 1) / rows);
            fill(px, pw, (x0, y0, x1 - x0, y1 - y0), if (i + j) % 2 == 0 { a } else { b });
        }
    }
}

/// The calibration's page as BGRA8 PQ codes at `w` x `h`, HGIG's three screens: the full-screen
/// brightness a checkerboard over the whole picture of 10,000-nit squares and squares at the
/// value; the peak the same in a patch of a tenth of the picture on a 1-nit background; the black
/// level a patch of 0-nit squares and squares at the value on the 1-nit background. Each is
/// adjusted until the squares at the value just disappear. Then the advice or the instruction in
/// the system box (`textbox`) at the bottom, its white dim (100 nits; 40 on the black level's
/// page, so as not to light the room's dark).
fn render(c: &Cal, w: u32, h: u32) -> Vec<u8> {
    let (white, one, zero) = (code(10000.0), code(1.0), 0u8);
    let mut px = [one, one, one, 255].repeat((w * h) as usize);
    // HGIG's patches: 4 x 8 squares, a tenth of the area (in the picture's shape) above the box.
    let patch = {
        let (pw, ph) = ((w as f64 * 0.1f64.sqrt()) as u32, (h as f64 * 0.1f64.sqrt()) as u32);
        ((w - pw) / 2, (h * 2 / 5).saturating_sub(ph / 2), pw, ph)
    };
    let (value_nits, step_no, what, how) = match c.step {
        Step::Intro => {
            fill(&mut px, w, (0, 0, w, h), zero);
            (0.0, 0, "", "")
        }
        Step::FullScreen => {
            let v = nits_of(&FULL_SCREEN, c.full);
            checker(&mut px, w, (0, 0, w, h), (8, 4), white, code(v));
            (v, 1, "Full-screen brightness", "Raise the value until the grey squares just disappear.")
        }
        Step::Peak => {
            let v = nits_of(&PEAK, c.peak);
            checker(&mut px, w, patch, (8, 4), white, code(v));
            (v, 2, "Peak brightness", "Raise the value until the grey squares just disappear.")
        }
        Step::Black => {
            let v = nits_of(&BLACK, c.black);
            checker(&mut px, w, patch, (8, 4), zero, code(v));
            (v, 3, "Black level", "Lower the value until the grey squares just disappear.")
        }
    };
    let (ok, back) = if crate::input::pad_is_playstation() { ("Cross", "Circle") } else { ("A", "B") };
    let rows = if c.step == Step::Intro {
        vec![
            ("Turn on your TV's HGIG mode, if it has one".to_string(), String::new(), "On an LG TV it is under Dynamic Tone Mapping. It lets the TV show the values as sent.".to_string()),
            ("Calibrate in the light you play in".to_string(), String::new(), "Three steps: full-screen brightness, peak brightness, black level.".to_string()),
            ("For each, adjust until the grey squares just disappear".to_string(), String::new(), "Only games that ask for these values use them, from their next start.".to_string()),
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

    /// The patches are the PQ codes themselves: 10,000 nits is 255, a 1-nit background, the
    /// checkerboard's other squares at the value.
    #[test]
    fn patches_are_pq_codes() {
        assert_eq!(code(10000.0), 255);
        assert_eq!(code(0.0), 0);
        assert_eq!(code(1000.0), (769.0f32 * 255.0 / 1023.0).round() as u8);
        let (w, h) = (320, 180);
        let peak = PEAK.choices.iter().position(|c| c.key == "1000").unwrap();
        let px = render(&Cal { step: Step::Peak, peak, full: 0, black: 0 }, w, h);
        let at = |px: &[u8], x: u32, y: u32| px[((y * w + x) * 4) as usize];
        assert_eq!(at(&px, 2, 2), code(1.0));
        let (pw, ph) = ((w as f64 * 0.1f64.sqrt()) as u32, (h as f64 * 0.1f64.sqrt()) as u32);
        let (x0, y0) = ((w - pw) / 2, h * 2 / 5 - ph / 2);
        assert_eq!(at(&px, x0 + 1, y0 + 1), 255);
        assert_eq!(at(&px, x0 + pw / 8 + 1, y0 + 1), code(1000.0));
        let full = FULL_SCREEN.choices.iter().position(|c| c.key == "600").unwrap();
        let px = render(&Cal { step: Step::FullScreen, peak, full, black: 0 }, w, h);
        assert_eq!((at(&px, 1, 1), at(&px, w / 8 + 1, 1)), (255, code(600.0)));
        let black = BLACK.choices.iter().position(|c| c.key == "0.1").unwrap();
        let px = render(&Cal { step: Step::Black, peak, full, black }, w, h);
        assert_eq!((at(&px, 2, 2), at(&px, x0 + 1, y0 + 1), at(&px, x0 + pw / 8 + 1, y0 + 1)), (code(1.0), 0, code(0.1)));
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
