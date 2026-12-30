//! The picture of touch mode (the touch pad played with the sticks, the advanced setting
//! `dsconfig::advanced::TOUCHPAD_STICKS`): while it is open, a card at the bottom of the picture
//! with a small touch pad, the two fingers on it where the sticks have put them, and the buttons
//! below. A finger only over the pad is a ring; one touching it is a filled disc in the accent with
//! a halo, so the two can't be mistaken. Each carries its number (finger 1: the left stick, L2;
//! finger 2: the right stick, R2).
//!
//! What it shows comes from the runtime side (`touchsticks::state`: open, and each finger's place,
//! 0 to 1 across the pad, and whether it touches). Here only the picture is made; reading the
//! controller and the touches the game gets are there.
//!
//! The card is drawn once for a frame height and controller (its words name the controller's
//! buttons, as the panel's do); each frame only the fingers are put on a copy, and only when they
//! moved. Colours are the look's (`dsconfig::theme`), at 203 nits in an HDR10 frame. Closed, it
//! costs a lock-free read a frame.

use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Touch mode now, as the runtime side gives it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State {
    pub open: bool,
    /// Each finger's place (0 to 1 across the pad, left to right and top to bottom) and whether it
    /// touches the pad.
    pub fingers: [(f32, f32, bool); 2],
}

/// The state from the runtime side.
fn state() -> State {
    standin::state()
}

/// A stand-in for `touchsticks::state` until the runtime side (branch codex/touch-sticks) lands:
/// closed, unless `DS_TOUCH_VIEW_DEMO=1`, which shows it open with finger 1 circling over the
/// pad and finger 2 touching, then lifting, at the right (to see the picture in a running game).
mod standin {
    use super::State;
    use std::sync::OnceLock;
    use std::time::Instant;

    pub fn state() -> State {
        static DEMO: OnceLock<Option<Instant>> = OnceLock::new();
        let Some(t0) = *DEMO.get_or_init(|| (std::env::var("DS_TOUCH_VIEW_DEMO").as_deref() == Ok("1")).then(Instant::now)) else {
            return State::default();
        };
        at(t0.elapsed().as_secs_f32())
    }

    /// The demo `t` seconds in.
    pub fn at(t: f32) -> State {
        let (s, c) = (t * 1.3).sin_cos();
        State { open: true, fingers: [(0.3 + 0.18 * c, 0.5 + 0.3 * s, false), (0.75, 0.3 + 0.4 * (t * 0.5).fract(), (t * 0.5).fract() < 0.6)] }
    }
}

/// The card's picture.
pub struct Picture {
    pub key: (u64, u64),
    pub w: u32,
    pub h: u32,
    pub px: Arc<Vec<u8>>,
    /// Its corners' radius in pixels (`overlay::Layer::corner`).
    pub corner: u32,
}

use dsconfig::theme::{ACCENT, BACK, EDGE, FIELD, HINT, INK, MUTED, Rgb, TEXT};

/// The card at 1080 lines: its size, the pad in it (the PS5's touch pad is 1920 by 943), and the
/// fingers' radius.
const W: f32 = 360.0;
const H: f32 = 270.0;
const SIDE: f32 = 16.0;
const PAD: (f32, f32, f32, f32) = (SIDE, 46.0, W - 2.0 * SIDE, (W - 2.0 * SIDE) * 943.0 / 1920.0);
const PAD_RADIUS: f32 = 16.0;
/// A finger: its disc touching, its ring hovering, the halo around one touching.
const FINGER: f32 = 15.0;
const RING: f32 = 2.5;
const HALO: f32 = 24.0;
/// The hints' lines.
const HINT_TOP: f32 = PAD.1 + PAD.3 + 12.0;
const HINT_LINE: f32 = 24.0;

/// The words on the card, as the controller in use names its buttons.
#[derive(Clone, Debug, PartialEq)]
struct Words {
    close: String,
    hints: [String; 2],
}

fn words(playstation: bool, combo: dsconfig::combo::Combo) -> Words {
    let (triggers, click) = if playstation { ("L2 / R2", "Cross") } else { ("LT / RT", "A") };
    Words { close: format!("Let go of {} to close", combo.label(playstation)), hints: ["Left stick  Finger 1      Right stick  Finger 2".into(), format!("{triggers}  Touch      D-pad  Swipe      {click}  Click")] }
}

/// The combo that opens touch mode (PriSm5 OS's choice, `dsconfig::combo::Role::Touch`), read once.
fn touch_combo() -> dsconfig::combo::Combo {
    static COMBO: std::sync::OnceLock<dsconfig::combo::Combo> = std::sync::OnceLock::new();
    *COMBO.get_or_init(|| dsconfig::combo::Role::Touch.from_env())
}

/// The card without the fingers, for a frame height and words, and the fingers' numbers as
/// coverage masks (`DIGIT` pixels square).
struct Base {
    frame_h: u32,
    words: Words,
    scale: f32,
    w: u32,
    h: u32,
    px: Vec<u8>,
    digits: [Vec<u8>; 2],
    digit: u32,
}

static BASE: Mutex<Option<Base>> = Mutex::new(None);
/// The picture last made: what it shows, and it.
static DRAWN: Mutex<Option<(u64, [(i32, i32, bool); 2], bool, Arc<Picture>)>> = Mutex::new(None);
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Touch mode's card for a frame `frame_h` lines high (HDR10 values when `hdr`), None while it
/// is closed.
pub fn picture(frame_h: u32, hdr: bool) -> Option<Arc<Picture>> {
    let s = state();
    if !s.open {
        return None;
    }
    let words = words(crate::input::pad_is_playstation(), touch_combo());
    let mut b = BASE.lock();
    let base_gen = match b.as_ref() {
        Some(x) if x.frame_h == frame_h && x.words == words => GENERATION.load(Relaxed),
        _ => {
            *b = Some(base(frame_h, words));
            GENERATION.fetch_add(1, Relaxed) + 1
        }
    };
    let base = b.as_ref()?;
    let places = s.fingers.map(|(x, y, down)| {
        let (cx, cy) = finger_at(base.scale, x, y);
        (cx.round() as i32, cy.round() as i32, down)
    });
    let mut d = DRAWN.lock();
    if let Some((g, p, r, pic)) = d.as_ref()
        && *g == base_gen
        && *p == places
        && *r == hdr
    {
        return Some(pic.clone());
    }
    let mut px = base.px.clone();
    fingers(&mut px, base, &s);
    if hdr {
        crate::textbox::to_pq(&mut px, 203.0);
    }
    let n = GENERATION.fetch_add(1, Relaxed) + 1;
    let corner = (dsconfig::theme::CARD_RADIUS * base.scale).round() as u32;
    let pic = Arc::new(Picture { key: (n, frame_h as u64), w: base.w, h: base.h, px: Arc::new(px), corner });
    *d = Some((base_gen, places, hdr, pic.clone()));
    Some(pic)
}

/// A finger's centre in the card's pixels, from its place on the pad (kept inside the pad).
fn finger_at(scale: f32, x: f32, y: f32) -> (f32, f32) {
    let m = FINGER + 3.0;
    let x = PAD.0 + m + (PAD.2 - 2.0 * m) * x.clamp(0.0, 1.0);
    let y = PAD.1 + m + (PAD.3 - 2.0 * m) * y.clamp(0.0, 1.0);
    (x * scale, y * scale)
}

/// The fingers on the card: finger 2 over finger 1, one touching over one that isn't.
fn fingers(px: &mut [u8], b: &Base, s: &State) {
    let mut order = [0usize, 1];
    order.sort_by_key(|&i| s.fingers[i].2);
    let k = b.scale;
    for i in order {
        let (x, y, down) = s.fingers[i];
        let (cx, cy) = finger_at(k, x, y);
        let number = if down {
            disc(px, b.w, b.h, cx, cy, HALO * k, 0.0, ACCENT, 0.28);
            disc(px, b.w, b.h, cx, cy, FINGER * k, 0.0, ACCENT, 1.0);
            INK
        } else {
            // (The pad shows through a hovering finger: only its ring and number.)
            disc(px, b.w, b.h, cx, cy, FINGER * k, (FINGER - RING) * k, MUTED, 1.0);
            MUTED
        };
        let d = b.digit as f32;
        stamp(px, b.w, b.h, &b.digits[i], b.digit, (cx - d / 2.0).round() as i32, (cy - d / 2.0).round() as i32, number);
    }
}

/// The card without the fingers.
fn base(frame_h: u32, words: Words) -> Base {
    let scale = (frame_h as f32 / 1080.0).max(0.6);
    let (w, h) = ((W * scale).round() as u32, (H * scale).round() as u32);
    let mut px = [BACK[2], BACK[1], BACK[0], 255].repeat((w * h) as usize);
    let r = |v: (f32, f32, f32, f32)| (v.0 * scale, v.1 * scale, (v.0 + v.2) * scale, (v.1 + v.3) * scale);
    // The pad: its edge, its surface.
    round_rect(&mut px, w, h, r(PAD), PAD_RADIUS * scale, EDGE);
    round_rect(&mut px, w, h, r((PAD.0 + 2.0, PAD.1 + 2.0, PAD.2 - 4.0, PAD.3 - 4.0)), (PAD_RADIUS - 2.0) * scale, FIELD);
    let mut texts = vec![
        Text { s: "Touch pad".into(), rect: (SIDE, 10.0, 120.0, 28.0), size: 20.0, color: TEXT, place: Place::Left },
        Text { s: words.close.clone(), rect: (SIDE + 120.0, 10.0, W - 2.0 * SIDE - 120.0, 28.0), size: 15.0, color: HINT, place: Place::Right },
    ];
    for (i, line) in words.hints.iter().enumerate() {
        texts.push(Text { s: line.clone(), rect: (SIDE, HINT_TOP + i as f32 * HINT_LINE, W - 2.0 * SIDE, HINT_LINE), size: 15.0, color: HINT, place: Place::Left });
    }
    draw_texts(&mut px, w, h, scale, &texts);
    // The numbers: white on black, read back as coverage.
    let digit = ((FINGER * 1.6) * scale).round().max(4.0) as u32;
    let digits = ["1", "2"].map(|n| {
        let mut m = [0u8, 0, 0, 255].repeat((digit * digit) as usize);
        let d = digit as f32 / scale;
        draw_texts(&mut m, digit, digit, scale, &[Text { s: n.into(), rect: (0.0, 0.0, d, d), size: 15.0, color: INK, place: Place::Centre }]);
        m.chunks_exact(4).map(|p| p[1]).collect()
    });
    Base { frame_h, words, scale, w, h, px, digits, digit }
}

/// A line of text on the card (design units at 1080 lines).
struct Text {
    s: String,
    rect: (f32, f32, f32, f32),
    size: f32,
    color: Rgb,
    place: Place,
}

/// Where a text sits in its rectangle.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Left,
    Centre,
    Right,
}

#[cfg(unix)]
fn draw_texts(px: &mut Vec<u8>, w: u32, h: u32, scale: f32, texts: &[Text]) {
    use crate::platform::text::{Align, Canvas};
    let mut c = Canvas { pixels: std::mem::take(px), w: w as usize, h: h as usize, scale };
    for t in texts {
        let align = match t.place {
            Place::Left => Align::Left,
            Place::Centre => Align::Center,
            Place::Right => Align::Right,
        };
        c.label(&t.s, t.rect, t.size, t.color, align);
    }
    *px = c.pixels;
}

/// The texts drawn with GDI (as the performance overlay's) over the pixels there.
#[cfg(windows)]
fn draw_texts(px: &mut Vec<u8>, w: u32, h: u32, scale: f32, texts: &[Text]) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::*;
    let p = |v: f32| (v * scale).round() as i32;
    let rgb = |c: Rgb| c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16;
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        if dc.is_null() {
            return;
        }
        let mut bmi: BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = w as i32;
        bmi.bmiHeader.biHeight = -(h as i32);
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        if bmp.is_null() || bits.is_null() {
            DeleteDC(dc);
            return;
        }
        std::ptr::copy_nonoverlapping(px.as_ptr(), bits as *mut u8, px.len());
        let old_bmp = SelectObject(dc, bmp as _);
        SetBkMode(dc, TRANSPARENT as _);
        let face: Vec<u16> = "Segoe UI".encode_utf16().chain(std::iter::once(0)).collect();
        for t in texts {
            let weight = if t.size >= 19.0 { 600 } else { 400 };
            let font = CreateFontW(-p(t.size), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET as _, OUT_TT_PRECIS as _, CLIP_DEFAULT_PRECIS as _, ANTIALIASED_QUALITY as _, (VARIABLE_PITCH as u32 | FF_SWISS as u32) as _, face.as_ptr());
            let old_font = SelectObject(dc, font as _);
            SetTextColor(dc, rgb(t.color));
            let mut v: Vec<u16> = t.s.encode_utf16().collect();
            let (x, y, rw, rh) = t.rect;
            let mut r = RECT { left: p(x), top: p(y), right: p(x + rw), bottom: p(y + rh) };
            let align = match t.place {
                Place::Left => DT_LEFT,
                Place::Centre => DT_CENTER,
                Place::Right => DT_RIGHT,
            };
            DrawTextW(dc, v.as_mut_ptr(), v.len() as i32, &mut r, align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS);
            SelectObject(dc, old_font);
            DeleteObject(font as _);
        }
        GdiFlush();
        std::ptr::copy_nonoverlapping(bits as *const u8, px.as_mut_ptr(), px.len());
        for q in px.chunks_exact_mut(4) {
            q[3] = 255;
        }
        SelectObject(dc, old_bmp);
        DeleteObject(bmp as _);
        DeleteDC(dc);
    }
}

/// `color` over the pixel at (x, y) by `a` (0 to 1).
fn blend(px: &mut [u8], w: u32, x: u32, y: u32, color: Rgb, a: f32) {
    let i = ((y * w + x) * 4) as usize;
    for (k, ch) in [color[2], color[1], color[0]].into_iter().enumerate() {
        let old = px[i + k] as f32;
        px[i + k] = (old + (ch as f32 - old) * a).round() as u8;
    }
}

/// A disc of radius `r` (pixels) at (cx, cy) by `alpha`, a ring when `inner` > 0; its edges
/// smoothed.
fn disc(px: &mut [u8], w: u32, h: u32, cx: f32, cy: f32, r: f32, inner: f32, color: Rgb, alpha: f32) {
    let (x0, x1) = ((cx - r - 1.0).max(0.0) as u32, ((cx + r + 1.0).ceil() as u32).min(w));
    let (y0, y1) = ((cy - r - 1.0).max(0.0) as u32, ((cy + r + 1.0).ceil() as u32).min(h));
    for y in y0..y1 {
        for x in x0..x1 {
            let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            let mut a = (r - d + 0.5).clamp(0.0, 1.0);
            if inner > 0.0 {
                a -= (inner - d + 0.5).clamp(0.0, 1.0);
            }
            if a > 0.0 {
                blend(px, w, x, y, color, a * alpha);
            }
        }
    }
}

/// A rectangle (x0, y0, x1, y1 in pixels) with corners of radius `r`, its edges smoothed.
fn round_rect(px: &mut [u8], w: u32, h: u32, rect: (f32, f32, f32, f32), r: f32, color: Rgb) {
    let (x0, y0, x1, y1) = rect;
    let r = r.min((x1 - x0) / 2.0).min((y1 - y0) / 2.0).max(0.0);
    for y in (y0.max(0.0) as u32)..(y1.ceil() as u32).min(h) {
        for x in (x0.max(0.0) as u32)..(x1.ceil() as u32).min(w) {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let dx = (x0 + r - cx).max(cx - (x1 - r)).max(0.0);
            let dy = (y0 + r - cy).max(cy - (y1 - r)).max(0.0);
            let edge = if dx > 0.0 && dy > 0.0 { (dx * dx + dy * dy).sqrt() - r } else { (x0 - cx).max(cx - x1).max(y0 - cy).max(cy - y1) };
            let a = (0.5 - edge).clamp(0.0, 1.0);
            if a > 0.0 {
                blend(px, w, x, y, color, a);
            }
        }
    }
}

/// A coverage mask `n` pixels square put at (x, y) in `color`.
fn stamp(px: &mut [u8], w: u32, h: u32, mask: &[u8], n: u32, x: i32, y: i32, color: Rgb) {
    for my in 0..n {
        for mx in 0..n {
            let (tx, ty) = (x + mx as i32, y + my as i32);
            let a = mask[(my * n + mx) as usize];
            if a > 0 && tx >= 0 && ty >= 0 && (tx as u32) < w && (ty as u32) < h {
                blend(px, w, tx as u32, ty as u32, color, a as f32 / 255.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The colour at a pixel (r, g, b).
    fn at(px: &[u8], w: u32, x: f32, y: f32) -> Rgb {
        let i = ((y as u32 * w + x as u32) * 4) as usize;
        [px[i + 2], px[i + 1], px[i]]
    }

    /// The card shows its pad; a finger touching is the accent, filled, with a halo; one hovering
    /// is a ring with the pad showing inside it; each at its place on the pad.
    #[test]
    fn touching_and_hovering_fingers_differ() {
        let b = base(1080, words(true, dsconfig::combo::Role::Touch.default_combo()));
        assert_eq!((b.w, b.h), (W as u32, H as u32));
        let s = State { open: true, fingers: [(0.2, 0.5, false), (0.8, 0.5, true)] };
        let mut px = b.px.clone();
        fingers(&mut px, &b, &s);
        let (hx, hy) = finger_at(1.0, 0.2, 0.5);
        let (tx, ty) = finger_at(1.0, 0.8, 0.5);
        // Touching: filled with the accent (beside its number), a halo past it.
        assert_eq!(at(&px, b.w, tx - FINGER + 4.0, ty), ACCENT);
        let halo = at(&px, b.w, tx + FINGER + 4.0, ty);
        assert!(halo != FIELD && halo[2] > FIELD[2], "halo {halo:?}");
        // Hovering: its ring, the pad's surface inside it and past it.
        assert_eq!(at(&px, b.w, hx - FINGER + RING / 2.0, hy), MUTED);
        assert_eq!(at(&px, b.w, hx - FINGER + RING + 3.0, hy), FIELD);
        assert_eq!(at(&px, b.w, hx + FINGER + 4.0, hy), FIELD);
        // The corners of the pad are its place: 0 and 1 inside it.
        let (x0, y0) = finger_at(1.0, 0.0, 0.0);
        let (x1, y1) = finger_at(1.0, 1.0, 1.0);
        assert!(x0 - FINGER > PAD.0 && y0 - FINGER > PAD.1 && x1 + FINGER < PAD.0 + PAD.2 && y1 + FINGER < PAD.1 + PAD.3);
    }

    /// The words name the controller's buttons.
    #[test]
    fn hints_name_the_controllers_buttons() {
        let ps = words(true, dsconfig::combo::Role::Touch.default_combo());
        assert_eq!(ps.close, "Let go of Create to close");
        assert!(ps.hints[1].contains("L2 / R2") && ps.hints[1].contains("Cross  Click"));
        let xb = words(false, dsconfig::combo::Role::Touch.default_combo());
        assert_eq!(xb.close, "Let go of View to close");
        assert!(xb.hints[1].contains("LT / RT") && xb.hints[1].contains("A  Click"));
        assert_eq!(words(false, dsconfig::combo::Combo::of(&["l1", "r1"])).close, "Let go of LB + RB to close");
    }

    /// The picture to look at: `DS_TOUCH_VIEW_PPM=<file>` writes the card with a finger hovering
    /// and one touching, at 1080 lines (a PPM image).
    #[test]
    fn write_the_card_when_asked() {
        let Ok(path) = std::env::var("DS_TOUCH_VIEW_PPM") else { return };
        let b = base(1080, words(false, dsconfig::combo::Role::Touch.default_combo()));
        let mut px = b.px.clone();
        fingers(&mut px, &b, &State { open: true, fingers: [(0.25, 0.45, false), (0.7, 0.6, true)] });
        let mut out = format!("P6 {} {} 255\n", b.w, b.h).into_bytes();
        for p in px.chunks_exact(4) {
            out.extend([p[2], p[1], p[0]]);
        }
        std::fs::write(path, out).unwrap();
    }

    /// The demo in motion: `DS_TOUCH_VIEW_FRAMES=<folder>` writes 8 s of it at 30 frames a second
    /// (PPM images, `frame-000.ppm` on), drawn as in a game: only the fingers each frame.
    #[test]
    fn write_the_demo_when_asked() {
        let Ok(dir) = std::env::var("DS_TOUCH_VIEW_FRAMES") else { return };
        std::fs::create_dir_all(&dir).unwrap();
        let b = base(1080, words(false, dsconfig::combo::Role::Touch.default_combo()));
        for i in 0..240 {
            let mut px = b.px.clone();
            fingers(&mut px, &b, &standin::at(i as f32 / 30.0));
            let mut out = format!("P6 {} {} 255\n", b.w, b.h).into_bytes();
            for p in px.chunks_exact(4) {
                out.extend([p[2], p[1], p[0]]);
            }
            std::fs::write(format!("{dir}/frame-{i:03}.ppm"), out).unwrap();
        }
    }
}
