//! Glyph metrics and coverage rasterizing for libSceFont (`font.rs`), with
//! no guest memory: font chains, the system font substitutes, the slant and
//! weight effects, and the character classes the text API needs.
//!
//! Coordinates: font units are y-up; pixel results are y-down from the pen
//! (baseline origin), as the PS5 library's surfaces are.

use ab_glyph::{Font, FontArc, FontRef, GlyphId, OutlineCurve};
use ab_glyph_rasterizer::{Point, Rasterizer, point};
use std::sync::{Arc, OnceLock};

/// One font of a chain. `bold` is a synthetic bold (an emboldening, as the
/// weight effect makes) for a member with no bold face of its own.
#[derive(Clone)]
pub struct Member {
    pub font: FontArc,
    pub bold: f32,
}

/// The fonts a handle draws from, first match wins (a font set's
/// substitutes, or one font the title opened).
#[derive(Clone)]
pub struct Chain {
    pub members: Vec<Member>,
}

/// How a handle draws: the em size in pixels, the slant (x shift per unit
/// of height) and the weight scales (1.0 is the face's own weight).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    pub px_w: f32,
    pub px_h: f32,
    pub slant: f32,
    pub weight_x: f32,
    pub weight_y: f32,
}

impl Default for Style {
    fn default() -> Self {
        Style { px_w: 16.0, px_h: 16.0, slant: 0.0, weight_x: 1.0, weight_y: 1.0 }
    }
}

/// A glyph's metrics in pixels (libSceFont's glyph metrics: bearings up and
/// right from the pen).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    pub width: f32,
    pub height: f32,
    pub bearing_x: f32,
    pub bearing_y: f32,
    pub advance: f32,
    pub v_bearing_x: f32,
    pub v_bearing_y: f32,
    pub v_advance: f32,
}

/// A rendered glyph: `w` x `h` coverage bytes, column 0 at pen x + `left`,
/// row 0 at the baseline minus `top`.
#[derive(Clone, Debug, Default)]
pub struct Bitmap {
    pub w: u32,
    pub h: u32,
    pub left: i32,
    pub top: i32,
    pub data: Vec<u8>,
}

/// A line's vertical metrics in pixels: ascent up, descent down (negative),
/// as the font reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layout {
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
}

/// Synthetic bold of a member with no bold face (em fraction added to the
/// strokes).
const SYNTH_BOLD: f32 = 0.03;
/// Emboldening limit (em fraction), against wild weight scales.
const MAX_BOLD: f32 = 0.2;

// ---------------------------------------------------------------------------
// The bundled system font substitutes (third_party/noto-fonts, OFL-1.1)

macro_rules! noto {
    ($f:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../third_party/noto-fonts/", $f))
    };
}
static SANS: &[u8] = noto!("NotoSans-Regular.ttf");
static SANS_BOLD: &[u8] = noto!("NotoSans-Bold.ttf");
static CJK: &[u8] = noto!("NotoSansCJK-Regular.ttc");
static ARABIC: &[u8] = noto!("NotoSansArabic-Regular.ttf");
static THAI: &[u8] = noto!("NotoSansThai-Regular.ttf");

/// Faces of the CJK collection, by region (Noto Sans CJK's order; the
/// system font sets name no Traditional Chinese).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cjk {
    Japanese = 0,
    Korean = 1,
    SimplifiedChinese = 2,
}

fn face(data: &'static [u8], index: u32) -> FontArc {
    FontArc::new(FontRef::try_from_slice_and_index(data, index).expect("bundled font parses"))
}

/// A system font set's substitute chain: Latin (regular or bold), CJK of
/// the set's region, Arabic, Thai; bold sets embolden the members with no
/// bold face.
pub fn system_chain(bold: bool, cjk: Cjk) -> Arc<Chain> {
    static CHAINS: OnceLock<parking_lot::Mutex<Vec<((bool, Cjk), Arc<Chain>)>>> = OnceLock::new();
    let cache = CHAINS.get_or_init(Default::default);
    let mut cache = cache.lock();
    if let Some((_, c)) = cache.iter().find(|(k, _)| *k == (bold, cjk)) {
        return c.clone();
    }
    let synth = if bold { SYNTH_BOLD } else { 0.0 };
    let chain = Arc::new(Chain {
        members: vec![
            Member { font: face(if bold { SANS_BOLD } else { SANS }, 0), bold: 0.0 },
            Member { font: face(CJK, cjk as u32), bold: synth },
            Member { font: face(ARABIC, 0), bold: synth },
            Member { font: face(THAI, 0), bold: synth },
        ],
    });
    cache.push(((bold, cjk), chain.clone()));
    chain
}

/// What a system font set type asks for (the type's weight digit and its
/// region bits), for the substitutes. Unknown families get the standard
/// chain.
pub fn set_style(set_type: u32) -> (bool, bool, Cjk) {
    let bold = set_type & 0xf >= 6;
    let italic = (set_type >> 16) & 0xf0 == 0x10;
    let lang = (set_type >> 8) & 0xff;
    let primary = (set_type >> 16) & 0x0f;
    let cjk = if primary == 0x0c || lang & 0x80 != 0 {
        Cjk::SimplifiedChinese
    } else if lang & 0x20 != 0 && lang & 0x04 == 0 {
        Cjk::Korean
    } else {
        Cjk::Japanese
    };
    (bold, italic, cjk)
}

/// A title's own font (bytes it loaded), as a one-font chain.
pub fn memory_chain(data: Vec<u8>, index: u32) -> Option<Arc<Chain>> {
    let font = ab_glyph::FontVec::try_from_vec_and_index(data, index).ok()?;
    Some(Arc::new(Chain { members: vec![Member { font: FontArc::new(font), bold: 0.0 }] }))
}

// ---------------------------------------------------------------------------
// Glyphs

impl Chain {
    /// The member and glyph that draw `code`, or None (no font has it).
    pub fn lookup(&self, code: u32) -> Option<(&Member, GlyphId)> {
        let c = char::from_u32(code)?;
        self.members.iter().find_map(|m| {
            let id = m.font.glyph_id(c);
            (id.0 != 0).then_some((m, id))
        })
    }

    /// The chain's line metrics (its first font's).
    pub fn layout(&self, style: &Style) -> Layout {
        let f = &self.members[0].font;
        let s = style.px_h / f.units_per_em().unwrap_or(1000.0);
        Layout { ascent: f.ascent_unscaled() * s, descent: f.descent_unscaled() * s, line_gap: f.line_gap_unscaled() * s }
    }

    pub fn metrics(&self, code: u32, style: &Style) -> Option<Metrics> {
        let (m, id) = self.lookup(code)?;
        Some(glyph(m, id, style, (0.0, 0.0), false).0)
    }

    /// Renders `code` with the pen at the given subpixel offset (0..1).
    pub fn render(&self, code: u32, style: &Style, frac: (f32, f32)) -> Option<(Metrics, Bitmap)> {
        let (m, id) = self.lookup(code)?;
        let (metrics, bitmap) = glyph(m, id, style, frac, true);
        Some((metrics, bitmap.unwrap_or_default()))
    }
}

/// Emboldening in pixels (x, y) for a member under a style.
fn embolden(m: &Member, style: &Style) -> (f32, f32) {
    let e = |w: f32, px: f32| (((w - 1.0) * 0.5).max(0.0) + m.bold).min(MAX_BOLD) * px;
    (e(style.weight_x, style.px_w), e(style.weight_y, style.px_h))
}

fn glyph(m: &Member, id: GlyphId, style: &Style, frac: (f32, f32), draw: bool) -> (Metrics, Option<Bitmap>) {
    let f = &m.font;
    let upem = f.units_per_em().unwrap_or(1000.0);
    let (sx, sy) = (style.px_w / upem, style.px_h / upem);
    let (ex, ey) = embolden(m, style);
    let advance = f.h_advance_unscaled(id) * sx + ex;
    let v_advance = (f.ascent_unscaled() - f.descent_unscaled()) * sy;
    // Font units to pixels, y down from the pen, slanted.
    let tf = |p: &Point| point((p.x + style.slant * p.y) * sx + frac.0, -p.y * sy + frac.1);
    let curves: Vec<OutlineCurve> = f
        .outline(id)
        .map(|o| {
            o.curves
                .iter()
                .map(|c| match c {
                    OutlineCurve::Line(a, b) => OutlineCurve::Line(tf(a), tf(b)),
                    OutlineCurve::Quad(a, b, c) => OutlineCurve::Quad(tf(a), tf(b), tf(c)),
                    OutlineCurve::Cubic(a, b, c, d) => OutlineCurve::Cubic(tf(a), tf(b), tf(c), tf(d)),
                })
                .collect()
        })
        .unwrap_or_default();
    let pts = curves.iter().flat_map(|c| match c {
        OutlineCurve::Line(a, b) => vec![*a, *b],
        OutlineCurve::Quad(a, b, c) => vec![*a, *b, *c],
        OutlineCurve::Cubic(a, b, c, d) => vec![*a, *b, *c, *d],
    });
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in pts {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    if curves.is_empty() || x0 > x1 {
        let m = Metrics { advance, v_advance, v_bearing_x: -advance / 2.0, ..Default::default() };
        return (m, draw.then(Bitmap::default));
    }
    // Emboldening grows right and up.
    let metrics = Metrics {
        width: x1 - x0 + ex,
        height: y1 - y0 + ey,
        bearing_x: x0 - frac.0,
        bearing_y: -(y0 - frac.1) + ey,
        advance,
        v_bearing_x: -(x1 - x0 + ex) / 2.0,
        v_bearing_y: (v_advance - (y1 - y0 + ey)) / 2.0,
        v_advance,
    };
    if !draw {
        return (metrics, None);
    }
    let (left, top) = (x0.floor(), y0.floor());
    let (w, h) = ((x1.ceil() - left).max(1.0) as usize, (y1.ceil() - top).max(1.0) as usize);
    let off = |p: &Point| point(p.x - left, p.y - top);
    let mut r = Rasterizer::new(w, h);
    for c in &curves {
        match c {
            OutlineCurve::Line(a, b) => r.draw_line(off(a), off(b)),
            OutlineCurve::Quad(a, b, c) => r.draw_quad(off(a), off(b), off(c)),
            OutlineCurve::Cubic(a, b, c, d) => r.draw_cubic(off(a), off(b), off(c), off(d)),
        }
    }
    let mut cov = vec![0f32; w * h];
    r.for_each_pixel(|i, v| cov[i] = v.min(1.0));
    let (cov, w, h, grow_up) = dilate(&cov, w, h, ex, ey);
    let bitmap = Bitmap {
        w: w as u32,
        h: h as u32,
        left: left as i32,
        top: -(top as i32) + grow_up as i32,
        data: cov.iter().map(|v| (v * 255.0 + 0.5) as u8).collect(),
    };
    (metrics, Some(bitmap))
}

/// Emboldens coverage: grows strokes `ex` pixels right and `ey` pixels up
/// (a max filter with a fractional last tap). Returns the new coverage,
/// size and the rows added at the top.
pub fn dilate(cov: &[f32], w: usize, h: usize, ex: f32, ey: f32) -> (Vec<f32>, usize, usize, usize) {
    let (gx, gy) = (ex.max(0.0).ceil() as usize, ey.max(0.0).ceil() as usize);
    if gx == 0 && gy == 0 {
        return (cov.to_vec(), w, h, 0);
    }
    let (nw, nh) = (w + gx, h + gy);
    // Source pixel (x, y) moves to (x, y + gy); then each pixel takes the max
    // of the ones left of it (x) and below it (y), to `e` pixels away.
    let tap = |e: f32, k: usize| -> f32 {
        let n = e.max(0.0).floor() as usize;
        if k <= n { 1.0 } else if k == n + 1 { e.max(0.0).fract() } else { 0.0 }
    };
    let mut a = vec![0f32; nw * nh];
    for y in 0..h {
        for x in 0..nw {
            let mut v = 0f32;
            for k in 0..=gx {
                if x >= k && x - k < w {
                    v = v.max(cov[y * w + x - k] * tap(ex, k));
                }
            }
            a[(y + gy) * nw + x] = v;
        }
    }
    let mut b = vec![0f32; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let mut v = 0f32;
            for k in 0..=gy {
                if y + k < nh {
                    v = v.max(a[(y + k) * nw + x] * tap(ey, k));
                }
            }
            b[y * nw + x] = v;
        }
    }
    (b, nw, nh, gy)
}

// ---------------------------------------------------------------------------
// Character classes

/// The PS5 library's white space (what `sceFontCharacterLooksWhiteSpace`
/// reports): Unicode's space separators and the ASCII spacing controls.
pub fn is_white_space(c: u32) -> bool {
    matches!(c, 0x09 | 0x20 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x202f | 0x205f | 0x3000)
}

/// Scripts this library lays out one glyph per character with no bidi
/// reordering or shaping (shaping is deferred until a title needs it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unshaped {
    RightToLeft,
    Complex,
}

/// A character's strong direction by Unicode block: Some(true) right to
/// left, Some(false) left to right (letters), None for weak and neutral
/// characters (digits, punctuation, spaces, marks).
pub fn strong_direction(c: u32) -> Option<bool> {
    if matches!(unshaped(c), Some(Unshaped::RightToLeft)) {
        return Some(true);
    }
    let ch = char::from_u32(c)?;
    ch.is_alphabetic().then_some(false)
}

pub fn unshaped(c: u32) -> Option<Unshaped> {
    match c {
        0x0590..=0x08ff | 0xfb1d..=0xfdff | 0xfe70..=0xfeff | 0x10800..=0x10fff | 0x1e800..=0x1efff => {
            Some(Unshaped::RightToLeft)
        }
        0x0900..=0x109f | 0x1780..=0x18af | 0x1900..=0x1aaf | 0xa8e0..=0xa8ff
        | 0xa980..=0xaadf => Some(Unshaped::Complex),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn style(px: f32) -> Style {
        Style { px_w: px, px_h: px, ..Default::default() }
    }

    fn ink(b: &Bitmap) -> u64 {
        b.data.iter().map(|&v| v as u64).sum()
    }

    #[test]
    fn substitutes_cover_scripts() {
        let c = system_chain(false, Cjk::Japanese);
        for code in ['A' as u32, 'é' as u32, 'Ж' as u32, 'あ' as u32, '漢' as u32, 'ب' as u32, 'ก' as u32] {
            assert!(c.lookup(code).is_some(), "{code:#x}");
        }
        assert!(c.lookup(0xe000).is_none());
        let k = system_chain(false, Cjk::Korean);
        assert!(k.lookup('한' as u32).is_some());
    }

    #[test]
    fn metrics_and_render_agree() {
        let c = system_chain(false, Cjk::Japanese);
        let s = style(32.0);
        let m = c.metrics('H' as u32, &s).unwrap();
        // Noto Sans 'H': cap height about 0.714 em, advance about 0.74 em.
        assert!((m.bearing_y - 22.8).abs() < 1.0, "{m:?}");
        assert!((m.advance - 23.7).abs() < 1.5, "{m:?}");
        assert!(m.bearing_x > 0.0 && m.width > 15.0);
        let (rm, b) = c.render('H' as u32, &s, (0.0, 0.0)).unwrap();
        assert_eq!(rm, m);
        assert_eq!(b.top, m.bearing_y.ceil() as i32);
        assert!(b.w as f32 >= m.width && b.w as f32 <= m.width + 2.0);
        assert!(ink(&b) > 0);
        // A space has an advance and no ink.
        let (sm, sb) = c.render(' ' as u32, &s, (0.0, 0.0)).unwrap();
        assert!(sm.advance > 5.0 && sb.w == 0);
        let l = c.layout(&s);
        assert!(l.ascent > 25.0 && l.descent < -5.0, "{l:?}");
    }

    #[test]
    fn weight_and_synthetic_bold_thicken() {
        let s = style(32.0);
        let reg = system_chain(false, Cjk::Japanese);
        let bold = system_chain(true, Cjk::Japanese);
        let (_, a) = reg.render('漢' as u32, &s, (0.0, 0.0)).unwrap();
        let (bm, b) = bold.render('漢' as u32, &s, (0.0, 0.0)).unwrap();
        assert!(ink(&b) > ink(&a) * 11 / 10, "{} vs {}", ink(&b), ink(&a));
        assert!(b.w > a.w && bm.advance > reg.metrics('漢' as u32, &s).unwrap().advance);
        let heavy = Style { weight_x: 1.1, weight_y: 1.1, ..s };
        let (_, c) = reg.render('漢' as u32, &heavy, (0.0, 0.0)).unwrap();
        assert!(ink(&c) > ink(&a) * 11 / 10);
        // Latin bold is the bold face, not emboldened.
        let (lm, _) = bold.render('H' as u32, &s, (0.0, 0.0)).unwrap();
        let face = &bold.members[0].font;
        let want = face.h_advance_unscaled(bold.lookup('H' as u32).unwrap().1) * 32.0 / face.units_per_em().unwrap();
        assert!((lm.advance - want).abs() < 1e-3, "{} vs {want}", lm.advance);
    }

    #[test]
    fn slant_leans_right() {
        let c = system_chain(false, Cjk::Japanese);
        let s = style(32.0);
        let m = c.metrics('l' as u32, &s).unwrap();
        let it = c.metrics('l' as u32, &Style { slant: 0.25, ..s }).unwrap();
        assert!((it.width - (m.width + 0.25 * m.height)).abs() < 1.0, "{m:?} {it:?}");
        assert_eq!(it.advance, m.advance);
    }

    #[test]
    fn dilate_grows_right_and_up() {
        // One covered pixel at (0, 1) in a 2x2.
        let cov = [0.0, 0.0, 1.0, 0.0];
        let (d, w, h, up) = dilate(&cov, 2, 2, 1.5, 1.0);
        assert_eq!((w, h, up), (4, 3, 1));
        let at = |x: usize, y: usize| d[y * w + x];
        assert_eq!(at(0, 2), 1.0);
        assert_eq!(at(1, 2), 1.0);
        assert_eq!(at(2, 2), 0.5);
        assert_eq!(at(3, 2), 0.0);
        assert_eq!(at(0, 1), 1.0);
        assert_eq!(at(0, 0), 0.0);
    }

    #[test]
    fn set_types() {
        assert_eq!(set_style(0x180700c7), (true, false, Cjk::Japanese));
        assert_eq!(set_style(0x18070044), (false, false, Cjk::Japanese));
        assert_eq!(set_style(0x18170447), (true, true, Cjk::Japanese));
        assert_eq!(set_style(0x180c8044).2, Cjk::SimplifiedChinese);
        assert_eq!(set_style(0x11002004).2, Cjk::Korean);
        assert_eq!(set_style(0x18082444).2, Cjk::Japanese);
        assert_eq!(set_style(0x1a0835d7).0, true);
    }

    #[test]
    fn classes() {
        assert!(is_white_space(0x20) && is_white_space(0x3000) && !is_white_space('a' as u32));
        assert_eq!(unshaped('ب' as u32), Some(Unshaped::RightToLeft));
        assert_eq!(unshaped('ก' as u32), Some(Unshaped::Complex));
        assert_eq!(unshaped('a' as u32), None);
    }
}
