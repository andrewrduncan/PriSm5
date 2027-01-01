//! libSceFont: fonts, glyph metrics and glyph images, and the text API
//! (text sources, strings of text characters, writings and writing lines).
//!
//! Glyphs come from `font_raster` (ab_glyph): the title's own fonts
//! (`sceFontOpenFontMemory`), and for the system font sets the bundled
//! substitutes (Noto Sans, Noto Sans CJK, Arabic, Thai). Text is laid out
//! one glyph per character, left to right (or top to bottom): no bidi
//! reordering or shaping yet, logged when right-to-left or complex-script
//! text comes through.
//!
//! Handles are blocks of guest memory (`guest_pool`) keyed to host state.
//! The structures the title owns keep the library's layouts: the memory
//! descriptor (`OrbisFontMem`: the title calls its allocator through it),
//! text sources (0x60), writings (0x100, our state inside), render
//! surfaces (0x80), render outputs (0x40), glyph metrics (0x20), writing
//! steps (0x48), letter steps (0x40) and writing metrics (0x18).
//!
//! The writing-line API has no public description; its model here comes
//! from how titles drive it: orders (runs of text with their writing
//! metrics) are written into a line, the line reports its ordering space
//! (start and end along the line, so a title can break lines), then hands
//! back a render step per order with its position on the line.

use super::font_raster::{self as fr, Chain, Metrics, Style, Unshaped};
use super::guest_pool::Pool;
use crate::hle::Registry;
use crate::sysv;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const OK: i32 = 0;
const E_INVALID_PARAMETER: i32 = 0x8046_0002u32 as i32;
const E_INVALID_LIBRARY: i32 = 0x8046_0004u32 as i32;
const E_INVALID_FONT_HANDLE: i32 = 0x8046_0005u32 as i32;
const E_INVALID_GLYPH: i32 = 0x8046_0006u32 as i32;
const E_INVALID_RENDERER: i32 = 0x8046_0007u32 as i32;
const E_INVALID_TEXT_SOURCE: i32 = 0x8046_0008u32 as i32;
const E_INVALID_STRING: i32 = 0x8046_0009u32 as i32;
const E_INVALID_WRITING: i32 = 0x8046_000Au32 as i32;
const E_NO_SUPPORT_FORMAT: i32 = 0x8046_0019u32 as i32;
const E_NO_SUPPORT_GLYPH: i32 = 0x8046_0042u32 as i32;
const E_NO_SUPPORT_SURFACE: i32 = 0x8046_0050u32 as i32;

/// Writing forms. All three are horizontal: the pen moves along x on one
/// baseline. 0x10 is the default form: a string made from it takes the
/// direction of its first strong character (0x11 right to left, else 0x12).
const FORM_DEFAULT: u32 = 0x10;
const FORM_RTL: u32 = 0x11;
const FORM_LTR: u32 = 0x12;

/// Text source: start, end (0: NUL-terminated), current, parser, its
/// object, default font; the first word keeps our magic and writing form.
mod src {
    pub const SYS: u64 = 0x00;
    pub const START: u64 = 0x08;
    pub const END: u64 = 0x10;
    pub const CURRENT: u64 = 0x18;
    pub const PARSER: u64 = 0x20;
    pub const FONT: u64 = 0x30;
    pub const MAGIC: u32 = 0x5458_5453; // "STXT"
}

/// Text character: the library's record (0xc8 bytes), of which these
/// fields are filled.
mod ch {
    pub const SIZE: u64 = 0xc8;
    pub const PREV: u64 = 0x00;
    pub const NEXT: u64 = 0x08;
    pub const ORDER: u64 = 0x10;
    pub const FONT: u64 = 0x18;
    pub const CODE: u64 = 0x28;
    pub const SPAN: u64 = 0x30;
}

/// Our state in a title's writing (0x100 bytes).
mod wr {
    pub const MAGIC: u64 = 0x00;
    pub const STR: u64 = 0x08;
    pub const CUR: u64 = 0x10;
    pub const LAST: u64 = 0x18;
    pub const STEP_CHAR: u64 = 0x20;
    pub const PEN: u64 = 0x28;
    pub const METRICS: u64 = 0x30;
    pub const ANY: u64 = 0x48;
    pub const STEP: u64 = 0x50;
    pub const LETTER: u64 = 0xa0;
    pub const MAGIC_VALUE: u32 = 0x5452_5753; // "SWRT"
}

// ---------------------------------------------------------------------------
// State

struct FontObj {
    chain: Arc<Chain>,
    /// Scale and effects of metrics queries (SetScale*, SetEffect*).
    style: Style,
    /// Those of rendering (SetupRender*), where set.
    render_scale: Option<(f32, f32)>,
    render_slant: Option<f32>,
    render_weight: Option<(f32, f32)>,
    renderer: u64,
}

impl FontObj {
    fn render_style(&self) -> Style {
        let mut s = self.style;
        if let Some((w, h)) = self.render_scale {
            (s.px_w, s.px_h) = (w, h);
        }
        if let Some(sl) = self.render_slant {
            s.slant = sl;
        }
        if let Some((x, y)) = self.render_weight {
            (s.weight_x, s.weight_y) = (x, y);
        }
        s
    }
}

struct Char {
    code: u32,
    font: u64,
    order: u64,
}

struct StrObj {
    /// The text characters (`ch::SIZE` each), linked.
    chars: u64,
    count: u32,
    terminate: u32,
    form: u32,
    /// The last render character asked for (`StringRefersRenderCharacters`).
    render_last: u64,
}

#[derive(Clone, Copy, Default)]
struct Order {
    advance: f32,
    top: f32,
    bottom: f32,
    measured: bool,
    user: u64,
}

struct LineObj {
    form: u32,
    orders: Vec<Order>,
    next: usize,
    /// The render step handed back (0x28 bytes).
    step: u64,
}

enum Obj {
    Library,
    Renderer,
    Font(FontObj),
    Str(StrObj),
    Line(LineObj),
    Glyph,
}

#[derive(Default)]
struct State {
    pool: Pool,
    objs: HashMap<u64, Obj>,
    selection: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    f(STATE.lock().get_or_insert_with(State::default))
}

impl State {
    fn add(&mut self, o: Obj) -> u64 {
        let h = self.pool.alloc(0x20);
        unsafe { wr32(h, 0x544e_4f46) }; // "FONT"
        self.objs.insert(h, o);
        h
    }

    fn remove(&mut self, h: u64) -> Option<Obj> {
        let o = self.objs.remove(&h)?;
        match &o {
            Obj::Str(s) => self.pool.release(s.chars),
            Obj::Line(l) => self.pool.release(l.step),
            _ => {}
        }
        self.pool.release(h);
        Some(o)
    }

    fn font(&mut self, h: u64) -> Option<&mut FontObj> {
        match self.objs.get_mut(&h) {
            Some(Obj::Font(f)) => Some(f),
            _ => None,
        }
    }

    fn string(&self, h: u64) -> Option<&StrObj> {
        match self.objs.get(&h) {
            Some(Obj::Str(s)) => Some(s),
            _ => None,
        }
    }

    fn line(&mut self, h: u64) -> Option<&mut LineObj> {
        match self.objs.get_mut(&h) {
            Some(Obj::Line(l)) => Some(l),
            _ => None,
        }
    }
}

unsafe fn rd64(a: u64) -> u64 {
    unsafe { (::platform::guestspace::host(a as u64) as *const u64).read_unaligned() }
}
unsafe fn rd32(a: u64) -> u32 {
    unsafe { (::platform::guestspace::host(a as u64) as *const u32).read_unaligned() }
}
unsafe fn rdf(a: u64) -> f32 {
    unsafe { (::platform::guestspace::host(a as u64) as *const f32).read_unaligned() }
}
unsafe fn wr64(a: u64, v: u64) {
    unsafe { (::platform::guestspace::host(a as u64) as *mut u64).write_unaligned(v) }
}
unsafe fn wr32(a: u64, v: u32) {
    unsafe { (::platform::guestspace::host(a as u64) as *mut u32).write_unaligned(v) }
}
unsafe fn wrf(a: u64, v: f32) {
    unsafe { (::platform::guestspace::host(a as u64) as *mut f32).write_unaligned(v) }
}
unsafe fn wr_out(p: *mut u64, v: u64) {
    if !p.is_null() {
        unsafe { p.write_unaligned(v) }
    }
}

/// Logs a message once per flag.
fn once(flag: &AtomicBool, msg: impl FnOnce() -> String) {
    if !flag.swap(true, Ordering::Relaxed) {
        crate::warn!("libSceFont: {}", msg());
    }
}

// ---------------------------------------------------------------------------
// Glyph helpers

/// Control and format characters: drawn as nothing.
fn invisible(code: u32) -> bool {
    code < 0x20 || (0x7f..0xa0).contains(&code) || matches!(code, 0xad | 0x200b..=0x200f | 0x2028..=0x202e | 0x2060..=0x2064 | 0xfeff)
}

static MISSING: AtomicU32 = AtomicU32::new(0);

/// Metrics of `code` in `font` at its render style (a character no font
/// has takes the place of '_', which titles draw instead).
fn glyph_metrics(f: &FontObj, code: u32) -> Metrics {
    let s = f.render_style();
    if invisible(code) {
        return Metrics::default();
    }
    f.chain.metrics(code, &s).unwrap_or_else(|| {
        if MISSING.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::warn!("libSceFont: no glyph for U+{code:04X}");
        }
        f.chain.metrics('_' as u32, &s).unwrap_or_default()
    })
}

unsafe fn write_metrics(p: u64, m: &Metrics) {
    if p == 0 {
        return;
    }
    unsafe {
        for (i, v) in [m.width, m.height, m.bearing_x, m.bearing_y, m.advance, m.v_bearing_x, m.v_bearing_y, m.v_advance]
            .into_iter()
            .enumerate()
        {
            wrf(p + 4 * i as u64, v);
        }
    }
}

// ---------------------------------------------------------------------------
// Library, renderer, memory

sysv! {
    fn sceFontMemoryInit(mem: u64, region: u64, size: u32, iface: u64, mspace: u64, destroy: u64, ctx: u64) -> i32 {
        if mem == 0 {
            return E_INVALID_PARAMETER;
        }
        std::ptr::write_bytes(::platform::guestspace::host(mem as u64) as *mut u8, 0, 0x40);
        wr32(mem + 4, size);
        wr64(mem + 8, region);
        wr64(mem + 0x10, mspace);
        wr64(mem + 0x18, iface);
        wr64(mem + 0x20, destroy);
        wr64(mem + 0x28, ctx);
        OK
    }

    /// The end of a memory descriptor: cleared (its memory is the title's own).
    fn sceFontMemoryTerm(mem: u64) -> i32 {
        if mem == 0 {
            return E_INVALID_PARAMETER;
        }
        std::ptr::write_bytes(::platform::guestspace::host(mem) as *mut u8, 0, 0x40);
        OK
    }

    fn sceFontSelectLibraryFt(value: i32) -> u64 {
        selection()
    }

    fn sceFontSelectRendererFt(value: i32) -> u64 {
        selection()
    }

    fn sceFontCreateLibraryWithEdition(mem: u64, sel: u64, edition: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        wr_out(out, with(|s| s.add(Obj::Library)));
        OK
    }

    fn sceFontCreateRendererWithEdition(mem: u64, sel: u64, edition: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        wr_out(out, with(|s| s.add(Obj::Renderer)));
        OK
    }

    fn sceFontDestroyRenderer(p: *mut u64) -> i32 {
        if p.is_null() {
            return E_INVALID_PARAMETER;
        }
        let h = p.read_unaligned();
        match with(|s| matches!(s.objs.get(&h), Some(Obj::Renderer)).then(|| s.remove(h))) {
            Some(_) => {
                p.write_unaligned(0);
                OK
            }
            None => E_INVALID_RENDERER,
        }
    }

    /// As the console: the library is gone and its handle zero.
    fn sceFontDestroyLibrary(p: *mut u64) -> i32 {
        if p.is_null() {
            return E_INVALID_PARAMETER;
        }
        let h = p.read_unaligned();
        match with(|s| matches!(s.objs.get(&h), Some(Obj::Library)).then(|| s.remove(h))) {
            Some(_) => {
                p.write_unaligned(0);
                OK
            }
            None => E_INVALID_LIBRARY,
        }
    }

    fn sceFontSupportSystemFonts(lib: u64) -> i32 {
        lib_check(lib)
    }

    fn sceFontSupportExternalFonts(lib: u64, max: u32, formats: u32) -> i32 {
        lib_check(lib)
    }

    fn sceFontAttachDeviceCacheBuffer(lib: u64, buf: u64, size: u32) -> i32 {
        lib_check(lib)
    }
}

fn selection() -> u64 {
    with(|s| {
        if s.selection == 0 {
            s.selection = s.pool.alloc(0x20);
        }
        s.selection
    })
}

fn lib_check(lib: u64) -> i32 {
    if with(|s| matches!(s.objs.get(&lib), Some(Obj::Library))) { OK } else { E_INVALID_LIBRARY }
}

// ---------------------------------------------------------------------------
// Fonts

static SET_TYPES: Mutex<Vec<u32>> = Mutex::new(Vec::new());

fn new_font(chain: Arc<Chain>, slant: f32) -> u64 {
    let style = Style { slant, ..Style::default() };
    with(|s| {
        s.add(Obj::Font(FontObj { chain, style, render_scale: None, render_slant: None, render_weight: None, renderer: 0 }))
    })
}

sysv! {
    fn sceFontOpenFontMemory(lib: u64, addr: u64, size: u32, params: u64, out: *mut u64) -> i32 {
        if out.is_null() || addr == 0 || size == 0 {
            return E_INVALID_PARAMETER;
        }
        if lib_check(lib) != OK {
            return E_INVALID_LIBRARY;
        }
        let index = if params != 0 { rd32(params + 8) } else { 0 };
        let data = std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u8, size as usize).to_vec();
        match fr::memory_chain(data, index) {
            Some(chain) => {
                wr_out(out, new_font(chain, 0.0));
                OK
            }
            None => {
                crate::warn!("libSceFont: font at {addr:#x} ({size} bytes, face {index}) not readable");
                E_NO_SUPPORT_FORMAT
            }
        }
    }

    fn sceFontOpenFontSet(lib: u64, set_type: u32, mode: u32, params: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        if lib_check(lib) != OK {
            return E_INVALID_LIBRARY;
        }
        let (bold, italic, cjk) = fr::set_style(set_type);
        {
            let mut seen = SET_TYPES.lock();
            if !seen.contains(&set_type) {
                seen.push(set_type);
                crate::info!("libSceFont: font set {set_type:#x} -> substitutes (bold {bold}, italic {italic}, CJK {cjk:?})");
            }
        }
        wr_out(out, new_font(fr::system_chain(bold, cjk), if italic { 0.2 } else { 0.0 }));
        OK
    }

    fn sceFontOpenFontInstance(font: u64, template: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        let h = with(|s| {
            let base = s.font(font)?;
            let mut copy = FontObj {
                chain: base.chain.clone(),
                style: base.style,
                render_scale: base.render_scale,
                render_slant: base.render_slant,
                render_weight: base.render_weight,
                renderer: 0,
            };
            if let Some(t) = s.font(template) {
                (copy.style, copy.render_scale, copy.render_slant, copy.render_weight) =
                    (t.style, t.render_scale, t.render_slant, t.render_weight);
            }
            Some(s.add(Obj::Font(copy)))
        });
        match h {
            Some(h) => {
                wr_out(out, h);
                OK
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    fn sceFontCloseFont(font: u64) -> i32 {
        match with(|s| s.font(font).is_some().then(|| s.remove(font))) {
            Some(_) => OK,
            None => E_INVALID_FONT_HANDLE,
        }
    }

    fn sceFontBindRenderer(font: u64, renderer: u64) -> i32 {
        font_set(font, |f| f.renderer = renderer)
    }

    fn sceFontUnbindRenderer(font: u64) -> i32 {
        font_set(font, |f| f.renderer = 0)
    }

    fn sceFontSetScalePixel(font: u64, w: f32, h: f32) -> i32 {
        if !(w > 0.0 && h > 0.0) {
            return E_INVALID_PARAMETER;
        }
        font_set(font, |f| (f.style.px_w, f.style.px_h) = (w, h))
    }

    fn sceFontSetEffectSlant(font: u64, slant: f32) -> i32 {
        font_set(font, |f| f.style.slant = slant)
    }

    fn sceFontSetEffectWeight(font: u64, wx: f32, wy: f32, mode: u32) -> i32 {
        font_set(font, |f| (f.style.weight_x, f.style.weight_y) = (wx, wy))
    }

    fn sceFontSetupRenderScalePixel(font: u64, w: f32, h: f32) -> i32 {
        if !(w > 0.0 && h > 0.0) {
            return E_INVALID_PARAMETER;
        }
        font_set(font, |f| f.render_scale = Some((w, h)))
    }

    fn sceFontSetupRenderEffectSlant(font: u64, slant: f32) -> i32 {
        font_set(font, |f| f.render_slant = Some(slant))
    }

    fn sceFontSetupRenderEffectWeight(font: u64, wx: f32, wy: f32, mode: u32) -> i32 {
        font_set(font, |f| f.render_weight = Some((wx, wy)))
    }

    fn sceFontGetHorizontalLayout(font: u64, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        match with(|s| s.font(font).map(|f| f.chain.layout(&f.style))) {
            Some(l) => {
                wrf(out, l.ascent);
                wrf(out + 4, l.ascent - l.descent + l.line_gap);
                wrf(out + 8, 0.0);
                OK
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    fn sceFontGetVerticalLayout(font: u64, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        match with(|s| s.font(font).map(|f| f.style.px_w)) {
            Some(w) => {
                wrf(out, -w / 2.0);
                wrf(out + 4, w);
                wrf(out + 8, 0.0);
                OK
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    fn sceFontGetRenderCharGlyphMetrics(font: u64, code: u32, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        match with(|s| s.font(font).map(|f| (f.chain.lookup(code).is_some(), glyph_metrics(f, code)))) {
            Some((found, m)) => {
                write_metrics(out, &m);
                if found || invisible(code) { OK } else { E_NO_SUPPORT_GLYPH }
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    /// The character's glyph number in the font (u32); none: the number 0 and an error, as titles
    /// ask with it whether a font has a character.
    fn sceFontGetCharGlyphCode(font: u64, code: u32, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        match with(|s| s.font(font).map(|f| f.chain.lookup(code).map(|(_, id)| id.0 as u32))) {
            Some(id) => {
                wr32(out, id.unwrap_or(0));
                if id.is_some() { OK } else { E_NO_SUPPORT_GLYPH }
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    /// Metrics at the font's own scale and effects (SetScale*, SetEffect*), as the text layout
    /// asks them: the render-time metrics come from GetRenderCharGlyphMetrics.
    fn sceFontGetCharGlyphMetrics(font: u64, code: u32, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        let r = with(|s| s.font(font).map(|f| {
            let found = f.chain.lookup(code).is_some();
            if invisible(code) {
                return (true, Metrics::default());
            }
            let m = f.chain.metrics(code, &f.style).or_else(|| f.chain.metrics('_' as u32, &f.style)).unwrap_or_default();
            (found, m)
        }));
        match r {
            Some((found, m)) => {
                write_metrics(out, &m);
                if found { OK } else { E_NO_SUPPORT_GLYPH }
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    /// Kerning between two characters: the console's from the font's table; none here (the fonts'
    /// kerning tables are not read): success, the four floats of the result zero.
    fn sceFontGetKerning(font: u64, pre: u32, code: u32, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        if with(|s| s.font(font).is_none()) {
            return E_INVALID_FONT_HANDLE;
        }
        std::ptr::write_bytes(::platform::guestspace::host(out) as *mut u8, 0, 16);
        OK
    }

    /// Binds the font's renderer again (after an unbind): rendering here needs no binding.
    fn sceFontRebindRenderer(font: u64) -> i32 {
        font_set(font, |_| ())
    }

    fn sceFontGenerateCharGlyph(font: u64, code: u32, params: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        match with(|s| s.font(font).is_some().then(|| s.add(Obj::Glyph))) {
            Some(g) => {
                wr_out(out, g);
                OK
            }
            None => E_INVALID_FONT_HANDLE,
        }
    }

    fn sceFontGlyphDefineAttribute(glyph: u64, attr: u32, value: u64) -> i32 {
        if with(|s| matches!(s.objs.get(&glyph), Some(Obj::Glyph))) { OK } else { E_INVALID_GLYPH }
    }

    fn sceFontDeleteGlyph(mem: u64, p: *mut u64) -> i32 {
        if p.is_null() {
            return E_INVALID_PARAMETER;
        }
        let g = p.read_unaligned();
        match with(|s| matches!(s.objs.get(&g), Some(Obj::Glyph)).then(|| s.remove(g))) {
            Some(_) => {
                p.write_unaligned(0);
                OK
            }
            None => E_INVALID_GLYPH,
        }
    }
}

fn font_set(font: u64, f: impl FnOnce(&mut FontObj)) -> i32 {
    with(|s| match s.font(font) {
        Some(o) => {
            f(o);
            OK
        }
        None => E_INVALID_FONT_HANDLE,
    })
}

// ---------------------------------------------------------------------------
// Render surfaces and glyph images

static WIDE_SURFACE: AtomicBool = AtomicBool::new(false);

sysv! {
    fn sceFontRenderSurfaceInit(surf: u64, buf: u64, width_byte: i32, pixel_size: i32, w: i32, h: i32) {
        if surf == 0 {
            return;
        }
        std::ptr::write_bytes(::platform::guestspace::host(surf as u64) as *mut u8, 0, 0x80);
        wr64(surf, buf);
        wr32(surf + 8, width_byte as u32);
        *(::platform::guestspace::host(((surf + 0xc)) as u64) as *mut u8) = pixel_size as u8;
        wr32(surf + 0x10, w.max(0) as u32);
        wr32(surf + 0x14, h.max(0) as u32);
        wr32(surf + 0x20, w.max(0) as u32);
        wr32(surf + 0x24, h.max(0) as u32);
    }

    /// The surface's scissor: (x, y, w, h), kept within the surface (bytes 0x18-0x27: x0, y0, x1, y1).
    fn sceFontRenderSurfaceSetScissor(surf: u64, x: i32, y: i32, w: u32, h: u32) {
        if surf == 0 {
            return;
        }
        let (sw, sh) = (rd32(surf + 0x10) as i64, rd32(surf + 0x14) as i64);
        let x0 = (x as i64).clamp(0, sw);
        let y0 = (y as i64).clamp(0, sh);
        let x1 = (x as i64 + w as i64).clamp(x0, sw);
        let y1 = (y as i64 + h as i64).clamp(y0, sh);
        for (i, v) in [x0, y0, x1, y1].into_iter().enumerate() {
            wr32(surf + 0x18 + 4 * i as u64, v as u32);
        }
    }

    fn sceFontRenderCharGlyphImageHorizontal(font: u64, code: u32, surf: u64, x: f32, y: f32, metrics: u64, out: u64) -> i32 {
        render_glyph(font, code, surf, x, y, metrics, out)
    }

    fn sceFontRenderCharGlyphImage(font: u64, code: u32, surf: u64, x: f32, y: f32, metrics: u64, out: u64) -> i32 {
        render_glyph(font, code, surf, x, y, metrics, out)
    }
}

unsafe fn render_glyph(font: u64, code: u32, surf: u64, x: f32, y: f32, metrics: u64, out: u64) -> i32 {
    if surf == 0 {
        return E_INVALID_PARAMETER;
    }
    let (ix, iy) = (x.floor(), y.floor());
    let r = with(|s| {
        let f = s.font(font)?;
        if invisible(code) {
            return Some(Some((Metrics::default(), fr::Bitmap::default())));
        }
        Some(f.chain.render(code, &f.render_style(), (x - ix, y - iy)))
    });
    let (m, b) = match r {
        None => return E_INVALID_FONT_HANDLE,
        Some(None) => {
            unsafe { write_metrics(metrics, &Metrics::default()) };
            return E_NO_SUPPORT_GLYPH;
        }
        Some(Some(r)) => r,
    };
    unsafe {
        write_metrics(metrics, &m);
        let buf = rd64(surf);
        let stride = rd32(surf + 8) as i64;
        let ps = *(::platform::guestspace::host(((surf + 0xc)) as u64) as *const u8) as i64;
        let (sw, sh) = (rd32(surf + 0x10) as i64, rd32(surf + 0x14) as i64);
        let x0 = (rd32(surf + 0x18) as i64).max(0);
        let y0 = (rd32(surf + 0x1c) as i64).max(0);
        let x1 = (rd32(surf + 0x20) as i64).min(sw);
        let y1 = (rd32(surf + 0x24) as i64).min(sh);
        if buf == 0 || !(ps == 1 || ps == 4) {
            return E_NO_SUPPORT_SURFACE;
        }
        if ps == 4 {
            once(&WIDE_SURFACE, || "32-bit render surface: coverage written to every channel".into());
        }
        // The image's place on the surface, clipped to the scissor.
        let gx = ix as i64 + b.left as i64;
        let gy = iy as i64 - b.top as i64;
        let cx0 = gx.max(x0);
        let cy0 = gy.max(y0);
        let cx1 = (gx + b.w as i64).min(x1);
        let cy1 = (gy + b.h as i64).min(y1);
        for py in cy0..cy1.max(cy0) {
            for px in cx0..cx1.max(cx0) {
                let v = b.data[((py - gy) * b.w as i64 + (px - gx)) as usize];
                let d = ::platform::guestspace::host(((buf as i64 + py * stride + px * ps)) as u64) as *mut u8;
                for c in 0..ps as usize {
                    let p = d.add(c);
                    *p = (*p).max(v);
                }
            }
        }
        if out != 0 {
            std::ptr::write_bytes(::platform::guestspace::host(out as u64) as *mut u8, 0, 0x40);
            let (rw, rh) = ((cx1 - cx0).max(0), (cy1 - cy0).max(0));
            let addr = if rw > 0 && rh > 0 { (buf as i64 + cy0 * stride + cx0 * ps) as u64 } else { 0 };
            wr64(out + 8, addr);
            wr32(out + 0x10, stride as u32);
            *(::platform::guestspace::host(((out + 0x14)) as u64) as *mut u8) = ps as u8;
            for (i, v) in [cx0.max(0), cy0.max(0), rw, rh].into_iter().enumerate() {
                wr32(out + 0x18 + 4 * i as u64, v as u32);
            }
            for (i, v) in [b.left as f32, b.top as f32, m.advance, stride as f32].into_iter().enumerate() {
                wrf(out + 0x28 + 4 * i as u64, v);
            }
            wr32(out + 0x38, b.w);
            wr32(out + 0x3c, b.h);
        }
    }
    OK
}

// ---------------------------------------------------------------------------
// Text sources and strings

static RTL: AtomicBool = AtomicBool::new(false);
static COMPLEX: AtomicBool = AtomicBool::new(false);
static PARSE_ERRORS: AtomicU32 = AtomicU32::new(0);

sysv! {
    fn sceFontTextSourceInit(source: u64, text: u64, size: u32, parser: u64, object: u64) -> i32 {
        if source == 0 {
            return E_INVALID_PARAMETER;
        }
        std::ptr::write_bytes(::platform::guestspace::host(source as u64) as *mut u8, 0, 0x60);
        wr64(source + src::SYS, (FORM_DEFAULT as u64) << 32 | src::MAGIC as u64);
        wr64(source + src::START, text);
        wr64(source + src::END, if size != 0 { text + size as u64 } else { 0 });
        wr64(source + src::CURRENT, text);
        wr64(source + src::PARSER, parser);
        wr64(source + 0x28, object);
        OK
    }

    fn sceFontTextSourceRewind(source: u64) -> i32 {
        if !source_ok(source) {
            return E_INVALID_TEXT_SOURCE;
        }
        wr64(source + src::CURRENT, rd64(source + src::START));
        OK
    }

    fn sceFontTextSourceSetDefaultFont(source: u64, font: u64) -> i32 {
        if !source_ok(source) {
            return E_INVALID_TEXT_SOURCE;
        }
        wr64(source + src::FONT, font);
        OK
    }

    fn sceFontTextSourceSetWritingForm(source: u64, form: i32) -> i32 {
        if !source_ok(source) {
            return E_INVALID_TEXT_SOURCE;
        }
        if !matches!(form as u32, FORM_DEFAULT | FORM_RTL | FORM_LTR) {
            return E_INVALID_PARAMETER;
        }
        wr32(source + src::SYS + 4, form as u32);
        OK
    }

    fn sceFontCreateString(mem: u64, source: u64, detail: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        if !source_ok(source) {
            return E_INVALID_TEXT_SOURCE;
        }
        let (chars, terminate) = parse(source);
        for c in &chars {
            match fr::unshaped(c.code) {
                Some(Unshaped::RightToLeft) => once(&RTL, || {
                    format!("right-to-left text (U+{:04X}) laid out left to right, with no bidi reordering or shaping", c.code)
                }),
                Some(Unshaped::Complex) => once(&COMPLEX, || {
                    format!("complex-script text (U+{:04X}) laid out one glyph per character, with no shaping", c.code)
                }),
                None => {}
            }
        }
        let form = string_form(rd32(source + src::SYS + 4), chars.iter().map(|c| c.code));
        let h = with(|s| {
            let n = chars.len() as u64;
            let base = if n > 0 { s.pool.alloc(n * ch::SIZE) } else { 0 };
            for (i, c) in chars.iter().enumerate() {
                let p = base + i as u64 * ch::SIZE;
                wr64(p + ch::PREV, if i > 0 { p - ch::SIZE } else { 0 });
                wr64(p + ch::NEXT, if (i as u64) + 1 < n { p + ch::SIZE } else { 0 });
                wr64(p + ch::ORDER, c.order);
                wr64(p + ch::FONT, c.font);
                wr32(p + ch::CODE, c.code);
                *(::platform::guestspace::host(((p + ch::SPAN)) as u64) as *mut u8) = 1;
            }
            s.add(Obj::Str(StrObj { chars: base, count: n as u32, terminate, form, render_last: 0 }))
        });
        wr_out(out, h);
        OK
    }

    fn sceFontDestroyString(p: *mut u64) -> i32 {
        if p.is_null() {
            return E_INVALID_PARAMETER;
        }
        let h = p.read_unaligned();
        match with(|s| s.string(h).is_some().then(|| s.remove(h))) {
            Some(_) => {
                p.write_unaligned(0);
                OK
            }
            None => E_INVALID_STRING,
        }
    }

    fn sceFontStringGetTerminateCode(h: u64) -> u32 {
        with(|s| s.string(h).map_or(0, |s| s.terminate))
    }

    fn sceFontStringGetWritingForm(h: u64) -> i32 {
        with(|s| s.string(h).map_or(0, |s| s.form as i32))
    }

    fn sceFontStringRefersTextCharacters(h: u64, count: *mut u32) -> u64 {
        let (first, n) = with(|s| s.string(h).map_or((0, 0), |s| (s.chars, s.count)));
        if !count.is_null() {
            count.write_unaligned(n);
        }
        first
    }

    fn sceFontStringRefersRenderCharacters(h: u64, first: u64, last: u64, count: *mut u32) -> u64 {
        let r = with(|s| {
            let Some(Obj::Str(st)) = s.objs.get_mut(&h) else { return None };
            if st.count == 0 {
                return None;
            }
            let end = st.chars + (st.count as u64 - 1) * ch::SIZE;
            let inside = |p: u64| p >= st.chars && p <= end && (p - st.chars) % ch::SIZE == 0;
            let a = if first != 0 && inside(first) { first } else { st.chars };
            let b = if last != 0 && inside(last) && last >= a { last } else { end };
            st.render_last = b;
            Some((a, ((b - a) / ch::SIZE + 1) as u32))
        });
        let (p, n) = r.unwrap_or((0, 0));
        if !count.is_null() {
            count.write_unaligned(n);
        }
        p
    }

    fn sceFontCharacterGetBidiLevel(c: u64, level: *mut i32) -> i32 {
        if c == 0 || level.is_null() {
            return E_INVALID_PARAMETER;
        }
        level.write_unaligned(0);
        OK
    }

    fn sceFontCharacterGetTextFontCode(c: u64, font: *mut u64, code: *mut u32) -> i32 {
        if c == 0 {
            wr_out(font, 0);
            if !code.is_null() {
                code.write_unaligned(0);
            }
            return E_INVALID_PARAMETER;
        }
        wr_out(font, rd64(c + ch::FONT));
        if !code.is_null() {
            code.write_unaligned(rd32(c + ch::CODE));
        }
        OK
    }

    fn sceFontCharacterGetTextOrder(c: u64, order: *mut u64) -> i32 {
        if c == 0 || order.is_null() {
            return E_INVALID_PARAMETER;
        }
        order.write_unaligned(rd64(c + ch::ORDER));
        OK
    }

    fn sceFontCharacterLooksWhiteSpace(c: u64) -> u32 {
        if c == 0 {
            return 0;
        }
        let code = rd32(c + ch::CODE);
        if fr::is_white_space(code) { code } else { 0 }
    }

    fn sceFontCharacterRefersTextNext(c: u64) -> u64 {
        if c == 0 { 0 } else { rd64(c + ch::NEXT) }
    }

    fn sceFontCharacterRefersTextBack(c: u64) -> u64 {
        if c == 0 { 0 } else { rd64(c + ch::PREV) }
    }
}

unsafe fn source_ok(source: u64) -> bool {
    source != 0 && unsafe { rd32(source + src::SYS) } == src::MAGIC
}

/// The form a string takes from its source's form: 0x11 and 0x12 are kept;
/// the default form (0x10) becomes the direction of the first strong
/// character (0x11 right to left, 0x12 left to right, 0x12 with none).
/// LRM and RLM are strong; text inside an isolate (up to its PDI) is
/// skipped; embeddings and overrides are not strong.
fn string_form(source_form: u32, codes: impl Iterator<Item = u32>) -> u32 {
    if source_form != FORM_DEFAULT {
        return source_form;
    }
    let mut isolates = 0u32;
    for c in codes {
        match c {
            0x2066..=0x2068 => isolates += 1,
            0x2069 => isolates = isolates.saturating_sub(1),
            _ if isolates > 0 => {}
            0x200e => return FORM_LTR,
            0x200f => return FORM_RTL,
            _ => match fr::strong_direction(c) {
                Some(true) => return FORM_RTL,
                Some(false) => return FORM_LTR,
                None => {}
            },
        }
    }
    FORM_LTR
}

/// Line and paragraph breaks and the end of text: the parser stops there.
fn terminates(code: u32) -> bool {
    matches!(code, 0 | 0x0a | 0x0d | 0x1c..=0x1e | 0x85 | 0x2028 | 0x2029)
}

/// Runs the source's parser to the next break: the characters and the
/// break's code (0: the end of the text).
///
/// A parser is `int parse(source, const void** text_pos, result*)`: 1 gives
/// a character (result: font at +0, code at +8, its text position in
/// `text_pos`), 0 stops (code at +8: the break, or 0 at the end), negative
/// is an error. With no parser the text is UTF-8.
unsafe fn parse(source: u64) -> (Vec<Char>, u32) {
    unsafe {
        let parser = rd64(source + src::PARSER);
        let default_font = rd64(source + src::FONT);
        let scratch = with(|s| s.pool.alloc(0x40));
        let (pos, res) = (scratch, scratch + 0x10);
        let mut chars = Vec::new();
        let mut terminate = 0;
        loop {
            wr64(pos, 0);
            wr64(res, 0);
            wr64(res + 8, 0);
            let r = if parser != 0 {
                crate::hle::call_guest(parser, &[source, pos, res]) as i32
            } else {
                parse_utf8(source, pos, res)
            };
            if r == 1 {
                let font = rd64(res);
                chars.push(Char { code: rd32(res + 8), font: if font != 0 { font } else { default_font }, order: rd64(pos) });
                if chars.len() >= 1 << 20 {
                    break;
                }
                continue;
            }
            if r == 0 {
                terminate = rd32(res + 8);
            } else if PARSE_ERRORS.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("libSceFont: text parser {parser:#x} error {r:#x} (code {:#x})", rd32(res + 8));
            }
            break;
        }
        with(|s| s.pool.release(scratch));
        (chars, terminate)
    }
}

/// The built-in parser: UTF-8 from `current` to `end` (or a NUL).
unsafe fn parse_utf8(source: u64, pos: u64, res: u64) -> i32 {
    unsafe {
        let cur = rd64(source + src::CURRENT);
        let end = rd64(source + src::END);
        wr64(pos, cur);
        if cur == 0 || (end != 0 && cur >= end) {
            return 0;
        }
        let avail = if end != 0 { (end - cur).min(4) as usize } else { 4 };
        let mut bytes = [0u8; 4];
        let mut n = 0;
        while n < avail {
            bytes[n] = *(::platform::guestspace::host(((cur + n as u64)) as u64) as *const u8);
            if end == 0 && bytes[n] == 0 {
                break;
            }
            n += 1;
        }
        let (code, len) = decode_utf8(&bytes[..n.max(1)]);
        wr64(source + src::CURRENT, cur + len as u64);
        wr32(res + 8, code);
        if terminates(code) {
            if code == 0 {
                wr64(source + src::CURRENT, cur);
            }
            return 0;
        }
        wr64(res, rd64(source + src::FONT));
        1
    }
}

/// One UTF-8 sequence: (code, bytes); a bad byte reads as U+FFFD.
fn decode_utf8(b: &[u8]) -> (u32, usize) {
    let lead = b[0];
    let (len, init) = match lead {
        0x00..=0x7f => return (lead as u32, 1),
        0xc2..=0xdf => (2, (lead & 0x1f) as u32),
        0xe0..=0xef => (3, (lead & 0x0f) as u32),
        0xf0..=0xf4 => (4, (lead & 0x07) as u32),
        _ => return (0xfffd, 1),
    };
    if b.len() < len || b[1..len].iter().any(|&c| c & 0xc0 != 0x80) {
        return (0xfffd, 1);
    }
    let code = b[1..len].iter().fold(init, |a, &c| a << 6 | (c & 0x3f) as u32);
    match std::str::from_utf8(&b[..len]) {
        Ok(_) => (code, len),
        Err(_) => (0xfffd, 1),
    }
}

// ---------------------------------------------------------------------------
// Writings: a string's characters as render steps

sysv! {
    fn sceFontWritingInit(w: u64, h: u64, first: u64) -> i32 {
        if w == 0 || h == 0 || first == 0 {
            return E_INVALID_PARAMETER;
        }
        let Some((last, form)) = with(|s| {
            let st = s.string(h)?;
            let end = st.chars + (st.count as u64).max(1) * ch::SIZE - ch::SIZE;
            if st.count == 0 || first < st.chars || first > end {
                return None;
            }
            let last = if st.render_last >= first && st.render_last <= end { st.render_last } else { end };
            Some((last, st.form))
        }) else {
            return E_INVALID_STRING;
        };
        std::ptr::write_bytes(::platform::guestspace::host(w as u64) as *mut u8, 0, 0x100);
        wr32(w + wr::MAGIC, wr::MAGIC_VALUE);
        wr32(w + wr::MAGIC + 4, form);
        wr64(w + wr::STR, h);
        wr64(w + wr::CUR, first);
        wr64(w + wr::LAST, last);
        OK
    }

    fn sceFontWritingRefersRenderStep(w: u64) -> u64 {
        if w == 0 || rd32(w + wr::MAGIC) != wr::MAGIC_VALUE {
            return 0;
        }
        let cur = rd64(w + wr::CUR);
        let last = rd64(w + wr::LAST);
        if cur == 0 || cur > last {
            wr64(w + wr::STEP_CHAR, 0);
            return 0;
        }
        let (code, font) = (rd32(cur + ch::CODE), rd64(cur + ch::FONT));
        let (m, layout) = with(|s| match s.font(font) {
            Some(f) => (glyph_metrics(f, code), Some(f.chain.layout(&f.render_style()))),
            None => (Metrics::default(), None),
        });
        let (px, py) = (rdf(w + wr::PEN), rdf(w + wr::PEN + 4));
        // Every form is horizontal: the pen moves along x and stays on the
        // baseline; the step keeps the glyph's own metrics.
        let (ax, ay) = (m.advance, 0.0);
        let step = w + wr::STEP;
        std::ptr::write_bytes(::platform::guestspace::host(step as u64) as *mut u8, 0, 0x48);
        wrf(step, px);
        wrf(step + 4, py);
        wrf(step + 8, ax);
        wrf(step + 0xc, ay);
        wr64(step + 0x10, font);
        wr32(step + 0x18, 1 | (invisible(code) as u32) << 8);
        wr32(step + 0x1c, code);
        // Where the glyph is drawn: the pen, y down.
        wrf(step + 0x20, px);
        wrf(step + 0x24, -py);
        write_metrics(step + 0x28, &m);
        // The writing's metrics: advance, and the extent (y down).
        let mt = w + wr::METRICS;
        let any = rd32(w + wr::ANY) != 0;
        wrf(mt, rdf(mt) + ax);
        wrf(mt + 4, rdf(mt + 4) + ay);
        if let Some(l) = layout {
            let (top, bottom) = (-l.ascent, -l.descent);
            let (left, right) = (px.min(px + ax), px.max(px + ax));
            if any {
                wrf(mt + 8, rdf(mt + 8).min(top));
                wrf(mt + 0xc, rdf(mt + 0xc).max(bottom - py));
                wrf(mt + 0x10, rdf(mt + 0x10).min(left));
                wrf(mt + 0x14, rdf(mt + 0x14).max(right));
            } else {
                wrf(mt + 8, top);
                wrf(mt + 0xc, bottom - py);
                wrf(mt + 0x10, left);
                wrf(mt + 0x14, right);
            }
            wr32(w + wr::ANY, 1);
        }
        wrf(w + wr::PEN, px + ax);
        wrf(w + wr::PEN + 4, py + ay);
        wr64(w + wr::STEP_CHAR, cur);
        wr64(w + wr::CUR, if cur == last { 0 } else { rd64(cur + ch::NEXT) });
        step
    }

    /// The step's next text character, and at `letter` the address of its place in the letter
    /// drawn (0x40 bytes, the writing's own), which stays as it was once there is no character
    /// left: titles read it after the last. (Jak and Daxter: The Lost Frontier and Astro Bot both
    /// take an address there. Until 2026-12-30 the letter itself was written in its place.)
    fn sceFontWritingRefersRenderStepCharacter(w: u64, letter: *mut u64) -> u64 {
        if w == 0 || rd32(w + wr::MAGIC) != wr::MAGIC_VALUE {
            return 0;
        }
        let at = w + wr::LETTER;
        wr_out(letter, at);
        // One character per step, handed back once.
        let c = rd64(w + wr::STEP_CHAR);
        if c == 0 {
            return 0;
        }
        wr64(w + wr::STEP_CHAR, 0);
        let host = |a: u64| ::platform::guestspace::host(a) as *mut u8;
        std::ptr::write_bytes(host(at), 0, 0x40);
        for i in 0..4 {
            wrf(at + 4 * i, rdf(w + wr::STEP + 4 * i));
        }
        wr32(at + 0x10, 1); // texts count
        wr32(at + 0x14, 0); // text index in the letter
        wr32(at + 0x18, 1); // glyphs count
        *host(at + 0x20) = 1; // base components
        *host(at + 0x25) = 1; // character texts
        *host(at + 0x26) = 1; // base texts
        c
    }

    fn sceFontWritingGetRenderMetrics(w: u64, out: u64) -> i32 {
        if w == 0 || out == 0 {
            return E_INVALID_PARAMETER;
        }
        if rd32(w + wr::MAGIC) != wr::MAGIC_VALUE {
            return E_INVALID_WRITING;
        }
        std::ptr::copy_nonoverlapping(::platform::guestspace::host(((w + wr::METRICS)) as u64) as *const u8, ::platform::guestspace::host(out as u64) as *mut u8, 0x18);
        OK
    }
}

// ---------------------------------------------------------------------------
// Writing lines: orders placed along a line

sysv! {
    fn sceFontCreateWritingLine(mem: u64, form: i32, detail: u64, out: *mut u64) -> i32 {
        if out.is_null() {
            return E_INVALID_PARAMETER;
        }
        let h = with(|s| {
            let step = s.pool.alloc(0x30);
            s.add(Obj::Line(LineObj { form: form as u32, orders: Vec::new(), next: 0, step }))
        });
        wr_out(out, h);
        OK
    }

    fn sceFontDestroyWritingLine(p: *mut u64) -> i32 {
        if p.is_null() {
            return E_INVALID_PARAMETER;
        }
        let h = p.read_unaligned();
        match with(|s| s.line(h).is_some().then(|| s.remove(h))) {
            Some(_) => {
                p.write_unaligned(0);
                OK
            }
            None => E_INVALID_WRITING,
        }
    }

    fn sceFontWritingLineClear(h: u64) -> i32 {
        line_do(h, |l| {
            l.orders.clear();
            l.next = 0;
        })
    }

    /// Adds an order: `metrics` (writing metrics, or 0 for none) and the
    /// title's `user` pointer, handed back in its render step.
    fn sceFontWritingLineWritesOrder(h: u64, flags: u64, metrics: u64, user: u64) -> i32 {
        let o = if metrics != 0 {
            Order {
                advance: rdf(metrics),
                top: rdf(metrics + 8),
                bottom: rdf(metrics + 0xc),
                measured: true,
                user,
            }
        } else {
            Order { user, ..Order::default() }
        };
        line_do(h, |l| l.orders.push(o))
    }

    /// The line's ordering space: its start and end along the line (end
    /// past start, along x), and the room for adjustment (none).
    fn sceFontWritingLineGetOrderingSpace(h: u64, start: *mut f32, adjust: *mut f32, spaces: *mut f32, end: *mut f32) -> i32 {
        let Some(length) = with(|s| s.line(h).map(|l| l.orders.iter().map(|o| o.advance).sum::<f32>())) else {
            return E_INVALID_WRITING;
        };
        for (p, v) in [(start, 0.0), (adjust, 0.0), (spaces, 0.0), (end, length)] {
            if !p.is_null() {
                p.write_unaligned(v);
            }
        }
        OK
    }

    /// The next order's step: position along the line at +0 (x) and +4 (y,
    /// up), its advance at +8, adjustment weight at +0x10, the title's
    /// pointer at +0x18.
    fn sceFontWritingLineRefersRenderStep(h: u64) -> u64 {
        with(|s| {
            let Some(l) = s.line(h) else { return 0 };
            if l.next >= l.orders.len() {
                return 0;
            }
            let pos: f32 = l.orders[..l.next].iter().map(|o| o.advance).sum();
            let o = l.orders[l.next];
            l.next += 1;
            let step = l.step;
            std::ptr::write_bytes(::platform::guestspace::host(step as u64) as *mut u8, 0, 0x30);
            let (x, y, ax, ay) = (pos, 0.0, o.advance, 0.0);
            wrf(step, x);
            wrf(step + 4, y);
            wrf(step + 8, ax);
            wrf(step + 0xc, ay);
            wr64(step + 0x18, o.user);
            step
        })
    }

    fn sceFontWritingLineGetRenderMetrics(h: u64, out: u64) -> i32 {
        if out == 0 {
            return E_INVALID_PARAMETER;
        }
        let Some(r) = with(|s| s.line(h).map(|l| {
            let length: f32 = l.orders.iter().map(|o| o.advance).sum();
            let measured: Vec<&Order> = l.orders.iter().filter(|o| o.measured).collect();
            let top = measured.iter().map(|o| o.top).fold(f32::MAX, f32::min);
            let bottom = measured.iter().map(|o| o.bottom).fold(f32::MIN, f32::max);
            let (top, bottom) = if measured.is_empty() { (0.0, 0.0) } else { (top, bottom) };
            [length, 0.0, top, bottom, 0.0, length]
        })) else {
            return E_INVALID_WRITING;
        };
        for (i, v) in r.into_iter().enumerate() {
            wrf(out + 4 * i as u64, v);
        }
        OK
    }
}

fn line_do(h: u64, f: impl FnOnce(&mut LineObj)) -> i32 {
    with(|s| match s.line(h) {
        Some(l) => {
            f(l);
            OK
        }
        None => E_INVALID_WRITING,
    })
}

// ---------------------------------------------------------------------------

pub fn register(r: &mut Registry) {
    // The FreeType selections are libSceFontFt's.
    crate::reg!(r, "libSceFontFt", [sceFontSelectLibraryFt, sceFontSelectRendererFt]);
    crate::reg!(r, "libSceFont", [
        sceFontMemoryInit, sceFontMemoryTerm, sceFontGetCharGlyphCode,
        sceFontGetCharGlyphMetrics, sceFontGetKerning, sceFontRebindRenderer, sceFontDestroyLibrary, sceFontRenderSurfaceSetScissor,
        sceFontCreateLibraryWithEdition,
        sceFontCreateRendererWithEdition,
        sceFontDestroyRenderer,
        sceFontSupportSystemFonts,
        sceFontSupportExternalFonts,
        sceFontAttachDeviceCacheBuffer,
        sceFontOpenFontMemory,
        sceFontOpenFontSet,
        sceFontOpenFontInstance,
        sceFontCloseFont,
        sceFontBindRenderer,
        sceFontUnbindRenderer,
        sceFontSetScalePixel,
        sceFontSetEffectSlant,
        sceFontSetEffectWeight,
        sceFontSetupRenderScalePixel,
        sceFontSetupRenderEffectSlant,
        sceFontSetupRenderEffectWeight,
        sceFontGetHorizontalLayout,
        sceFontGetVerticalLayout,
        sceFontGetRenderCharGlyphMetrics,
        sceFontGenerateCharGlyph,
        sceFontGlyphDefineAttribute,
        sceFontDeleteGlyph,
        sceFontRenderSurfaceInit,
        sceFontRenderCharGlyphImageHorizontal,
        sceFontRenderCharGlyphImage,
        sceFontTextSourceInit,
        sceFontTextSourceRewind,
        sceFontTextSourceSetDefaultFont,
        sceFontTextSourceSetWritingForm,
        sceFontCreateString,
        sceFontDestroyString,
        sceFontStringGetTerminateCode,
        sceFontStringGetWritingForm,
        sceFontStringRefersTextCharacters,
        sceFontStringRefersRenderCharacters,
        sceFontCharacterGetBidiLevel,
        sceFontCharacterGetTextFontCode,
        sceFontCharacterGetTextOrder,
        sceFontCharacterLooksWhiteSpace,
        sceFontCharacterRefersTextNext,
        sceFontCharacterRefersTextBack,
        sceFontWritingInit,
        sceFontWritingRefersRenderStep,
        sceFontWritingRefersRenderStepCharacter,
        sceFontWritingGetRenderMetrics,
        sceFontCreateWritingLine,
        sceFontDestroyWritingLine,
        sceFontWritingLineClear,
        sceFontWritingLineWritesOrder,
        sceFontWritingLineGetOrderingSpace,
        sceFontWritingLineRefersRenderStep,
        sceFontWritingLineGetRenderMetrics,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out() -> u64 {
        0
    }

    unsafe fn lib() -> u64 {
        unsafe {
            let mut l = out();
            assert_eq!(sceFontCreateLibraryWithEdition(0, sceFontSelectLibraryFt(0), 0, &mut l), OK);
            l
        }
    }

    guest! {
    /// A title's parser: ASCII, one byte per character, stops at '\n' or
    /// the end.
    unsafe extern "sysv64" fn ascii_parser(source: u64, pos: u64, res: u64) -> i32 {
        unsafe {
            let cur = rd64(source + src::CURRENT);
            wr64(pos, cur);
            if cur >= rd64(source + src::END) {
                wr32(res + 8, 0);
                return 0;
            }
            let b = *(::platform::guestspace::host(cur as u64) as *const u8) as u32;
            wr64(source + src::CURRENT, cur + 1);
            wr32(res + 8, b);
            if b == 0x0a {
                return 0;
            }
            wr64(res, rd64(source + src::FONT));
            1
        }
    }
    }

    #[test]
    fn text_to_lines_and_pixels() {
        unsafe {
            let l = lib();
            let mut f = out();
            assert_eq!(sceFontOpenFontSet(l, 0x18070044, 0, 0, &mut f), OK);
            assert_eq!(sceFontSetScalePixel(f, 20.0, 20.0), OK);
            let mut layout = [0f32; 3];
            assert_eq!(sceFontGetHorizontalLayout(f, layout.as_mut_ptr() as u64), OK);
            assert!(layout[0] > 15.0 && layout[1] > layout[0]);

            // Two lines through the title's parser.
            let text = b"Hi you\nok";
            let mut source = [0u64; 12];
            let sp = source.as_mut_ptr() as u64;
            assert_eq!(sceFontTextSourceInit(sp, text.as_ptr() as u64, text.len() as u32, ascii_parser as *const () as u64, 0), OK);
            assert_eq!(sceFontTextSourceSetWritingForm(sp, 0x11), OK);
            assert_eq!(sceFontTextSourceSetDefaultFont(sp, f), OK);
            let mut st = out();
            assert_eq!(sceFontCreateString(0, sp, 0, &mut st), OK);
            assert_eq!(sceFontStringGetTerminateCode(st), 0x0a);
            assert_eq!(sceFontStringGetWritingForm(st), 0x11);
            let mut n = 0u32;
            let first = sceFontStringRefersTextCharacters(st, &mut n);
            assert_eq!(n, 6);
            let mut c = first;
            let mut codes = Vec::new();
            let mut white = 0;
            while c != 0 {
                let (mut cf, mut code) = (0u64, 0u32);
                assert_eq!(sceFontCharacterGetTextFontCode(c, &mut cf, &mut code), OK);
                assert_eq!(cf, f);
                codes.push(code as u8);
                if sceFontCharacterLooksWhiteSpace(c) != 0 {
                    white += 1;
                }
                let mut order = 0u64;
                sceFontCharacterGetTextOrder(c, &mut order);
                assert_eq!(order, text.as_ptr() as u64 + codes.len() as u64 - 1);
                c = sceFontCharacterRefersTextNext(c);
            }
            assert_eq!(codes, b"Hi you");
            assert_eq!(white, 1);

            // "Hi" as a writing: steps advance the pen.
            let last = first + ch::SIZE;
            let mut rn = 0u32;
            assert_eq!(sceFontStringRefersRenderCharacters(st, first, last, &mut rn), first);
            assert_eq!(rn, 2);
            let mut w = [0u8; 0x100];
            let wp = w.as_mut_ptr() as u64;
            assert_eq!(sceFontWritingInit(wp, st, first), OK);
            let s1 = sceFontWritingRefersRenderStep(wp);
            assert!(s1 != 0);
            assert_eq!(rd32(s1 + 0x1c), 'H' as u32);
            assert_eq!(rd64(s1 + 0x10), f);
            let adv_h = rdf(s1 + 8);
            assert!(adv_h > 10.0);
            let mut letter = 0u64;
            assert_eq!(sceFontWritingRefersRenderStepCharacter(wp, &mut letter), first);
            let texts = |l: u64| *(::platform::guestspace::host(l + 0x25) as *const u8);
            assert_eq!(texts(letter), 1);
            // (None left: the letter stays readable.)
            assert_eq!(sceFontWritingRefersRenderStepCharacter(wp, &mut letter), 0);
            assert_eq!(texts(letter), 1);
            assert_eq!(sceFontWritingRefersRenderStepCharacter(wp, std::ptr::null_mut()), 0);
            let s2 = sceFontWritingRefersRenderStep(wp);
            assert_eq!(rd32(s2 + 0x1c), 'i' as u32);
            assert_eq!(rdf(s2 + 0x20), adv_h);
            assert_eq!(sceFontWritingRefersRenderStep(wp), 0);
            let mut wm = [0f32; 6];
            assert_eq!(sceFontWritingGetRenderMetrics(wp, wm.as_mut_ptr() as u64), OK);
            assert!(wm[0] > adv_h && wm[2] < -15.0 && wm[3] > 3.0, "{wm:?}");

            // A line of two orders.
            let mut line = out();
            assert_eq!(sceFontCreateWritingLine(0, 0x11, 0, &mut line), OK);
            assert_eq!(sceFontWritingLineWritesOrder(line, 0xfa, wm.as_ptr() as u64, 0x1111), OK);
            assert_eq!(sceFontWritingLineWritesOrder(line, 0xfa, wm.as_ptr() as u64, 0x2222), OK);
            let (mut a, mut b, mut cc, mut d) = (1f32, 1f32, 1f32, 0f32);
            assert_eq!(sceFontWritingLineGetOrderingSpace(line, &mut a, &mut b, &mut cc, &mut d), OK);
            assert_eq!((a, b, cc), (0.0, 0.0, 0.0));
            assert_eq!(d, 2.0 * wm[0]);
            let r1 = sceFontWritingLineRefersRenderStep(line);
            assert_eq!((rdf(r1), rd64(r1 + 0x18)), (0.0, 0x1111));
            let r2 = sceFontWritingLineRefersRenderStep(line);
            assert_eq!((rdf(r2), rd64(r2 + 0x18)), (wm[0], 0x2222));
            assert_eq!(sceFontWritingLineRefersRenderStep(line), 0);
            let mut lm = [0f32; 6];
            assert_eq!(sceFontWritingLineGetRenderMetrics(line, lm.as_mut_ptr() as u64), OK);
            assert_eq!((lm[0], lm[2], lm[3]), (2.0 * wm[0], wm[2], wm[3]));
            assert_eq!(sceFontWritingLineClear(line), OK);
            assert_eq!(sceFontWritingLineRefersRenderStep(line), 0);
            assert_eq!(sceFontDestroyWritingLine(&mut line), OK);
            assert_eq!(line, 0);

            // The rest of the text, then the end.
            let mut st2 = out();
            assert_eq!(sceFontCreateString(0, sp, 0, &mut st2), OK);
            assert_eq!(sceFontStringGetTerminateCode(st2), 0);
            let mut n2 = 0;
            sceFontStringRefersTextCharacters(st2, &mut n2);
            assert_eq!(n2, 2);
            assert_eq!(sceFontDestroyString(&mut st), OK);
            assert_eq!(sceFontDestroyString(&mut st2), OK);

            // Pixels: 'H' on an 8-bit surface, the scissor holds.
            let (sw, sh) = (64usize, 32usize);
            let mut pixels = vec![0u8; sw * sh];
            let mut surf = [0u8; 0x80];
            let su = surf.as_mut_ptr() as u64;
            sceFontRenderSurfaceInit(su, pixels.as_mut_ptr() as u64, sw as i32, 1, sw as i32, sh as i32);
            let mut gm = [0f32; 8];
            let mut ro = [0u8; 0x40];
            assert_eq!(sceFontSetupRenderScalePixel(f, 24.0, 24.0), OK);
            let rc = sceFontRenderCharGlyphImageHorizontal(f, 'H' as u32, su, 4.0, 24.0, gm.as_mut_ptr() as u64, ro.as_mut_ptr() as u64);
            assert_eq!(rc, OK);
            assert!(gm[4] > 14.0, "{gm:?}");
            let ink: u32 = pixels.iter().map(|&v| v as u32).sum();
            assert!(ink > 255 * 20);
            // Nothing below the baseline or left of the pen.
            assert!(pixels[25 * sw..].iter().all(|&v| v == 0));
            assert!((0..sh).all(|y| pixels[y * sw..y * sw + 4].iter().all(|&v| v == 0)));
            let rect: Vec<u32> = (0..4).map(|i| rd32(ro.as_ptr() as u64 + 0x18 + 4 * i)).collect();
            assert!(rect[2] > 8 && rect[3] > 12, "{rect:?}");
            assert_eq!(sceFontRenderCharGlyphImageHorizontal(f, 0xe000, su, 4.0, 24.0, 0, 0), E_NO_SUPPORT_GLYPH);

            assert_eq!(sceFontCloseFont(f), OK);
            assert_eq!(sceFontCloseFont(f), E_INVALID_FONT_HANDLE);
        }
    }

    #[test]
    fn writing_forms_are_horizontal() {
        assert_eq!(string_form(FORM_DEFAULT, "Hi".chars().map(|c| c as u32)), FORM_LTR);
        assert_eq!(string_form(FORM_DEFAULT, "12 שלום".chars().map(|c| c as u32)), FORM_RTL);
        assert_eq!(string_form(FORM_DEFAULT, "123 !".chars().map(|c| c as u32)), FORM_LTR);
        assert_eq!(string_form(FORM_DEFAULT, "\u{200f}abc".chars().map(|c| c as u32)), FORM_RTL);
        assert_eq!(string_form(FORM_DEFAULT, "\u{2067}abc\u{2069}ب".chars().map(|c| c as u32)), FORM_RTL);
        assert_eq!(string_form(FORM_RTL, "abc".chars().map(|c| c as u32)), FORM_RTL);
        assert_eq!(string_form(FORM_LTR, "ب".chars().map(|c| c as u32)), FORM_LTR);
        unsafe {
            let l = lib();
            let mut f = out();
            assert_eq!(sceFontOpenFontSet(l, 0x18070044, 0, 0, &mut f), OK);
            assert_eq!(sceFontSetScalePixel(f, 20.0, 20.0), OK);
            let text = b"Ab";
            for form in [None, Some(FORM_DEFAULT), Some(FORM_RTL), Some(FORM_LTR)] {
                let mut source = [0u64; 12];
                let sp = source.as_mut_ptr() as u64;
                assert_eq!(sceFontTextSourceInit(sp, text.as_ptr() as u64, text.len() as u32, 0, 0), OK);
                if let Some(form) = form {
                    assert_eq!(sceFontTextSourceSetWritingForm(sp, form as i32), OK);
                }
                assert_eq!(sceFontTextSourceSetDefaultFont(sp, f), OK);
                let mut st = out();
                assert_eq!(sceFontCreateString(0, sp, 0, &mut st), OK);
                let want = if form == Some(FORM_RTL) { FORM_RTL } else { FORM_LTR };
                assert_eq!(sceFontStringGetWritingForm(st) as u32, want);
                let mut n = 0u32;
                let first = sceFontStringRefersTextCharacters(st, &mut n);
                let mut w = [0u8; 0x100];
                let wp = w.as_mut_ptr() as u64;
                assert_eq!(sceFontWritingInit(wp, st, first), OK);
                // Both glyphs on one baseline, the pen moving right by the advance.
                let s1 = sceFontWritingRefersRenderStep(wp);
                let (x1, y1, ax1, ay1) = (rdf(s1), rdf(s1 + 4), rdf(s1 + 8), rdf(s1 + 0xc));
                assert_eq!((x1, y1, ay1), (0.0, 0.0, 0.0));
                assert!(ax1 > 5.0);
                let s2 = sceFontWritingRefersRenderStep(wp);
                assert_eq!((rdf(s2), rdf(s2 + 4), rdf(s2 + 0xc)), (ax1, 0.0, 0.0));
                assert_eq!((rdf(s2 + 0x20), rdf(s2 + 0x24)), (ax1, 0.0));
                // The step keeps the glyph's own metrics (width, height).
                assert!(rdf(s2 + 0x28) > 1.0 && rdf(s2 + 0x2c) > 1.0);
                assert_eq!(sceFontDestroyString(&mut st), OK);
            }
            let mut source = [0u64; 12];
            let sp = source.as_mut_ptr() as u64;
            assert_eq!(sceFontTextSourceInit(sp, text.as_ptr() as u64, 2, 0, 0), OK);
            assert_eq!(sceFontTextSourceSetWritingForm(sp, 0x13), E_INVALID_PARAMETER);
            // A line in form 0x12 runs along x.
            let mut line = out();
            assert_eq!(sceFontCreateWritingLine(0, FORM_LTR as i32, 0, &mut line), OK);
            let wm = [7.0f32, 0.0, -10.0, 3.0, 0.0, 7.0];
            assert_eq!(sceFontWritingLineWritesOrder(line, 0, wm.as_ptr() as u64, 1), OK);
            assert_eq!(sceFontWritingLineWritesOrder(line, 0, wm.as_ptr() as u64, 2), OK);
            sceFontWritingLineRefersRenderStep(line);
            let r2 = sceFontWritingLineRefersRenderStep(line);
            assert_eq!((rdf(r2), rdf(r2 + 4), rdf(r2 + 8), rdf(r2 + 0xc)), (7.0, 0.0, 7.0, 0.0));
            let mut lm = [0f32; 6];
            assert_eq!(sceFontWritingLineGetRenderMetrics(line, lm.as_mut_ptr() as u64), OK);
            assert_eq!(lm, [14.0, 0.0, -10.0, 3.0, 0.0, 14.0]);
            assert_eq!(sceFontDestroyWritingLine(&mut line), OK);
            assert_eq!(sceFontCloseFont(f), OK);
        }
    }

    #[test]
    fn builtin_utf8_parser() {
        unsafe {
            let text = "aé漢\u{2029}b\0";
            let mut source = [0u64; 12];
            let sp = source.as_mut_ptr() as u64;
            assert_eq!(sceFontTextSourceInit(sp, text.as_ptr() as u64, 0, 0, 0), OK);
            let (chars, t) = parse(sp);
            assert_eq!(chars.iter().map(|c| c.code).collect::<Vec<_>>(), vec!['a' as u32, 'é' as u32, '漢' as u32]);
            assert_eq!(t, 0x2029);
            let (chars, t) = parse(sp);
            assert_eq!((chars.len(), t), (1, 0));
            assert_eq!(decode_utf8(&[0xc3, 0x28]), (0xfffd, 1));
            assert_eq!(decode_utf8(&[0xed, 0xa0, 0x80]), (0xfffd, 1));
        }
    }

    #[test]
    fn memory_descriptor_layout() {
        unsafe {
            let mut mem = [0u8; 0x40];
            let m = mem.as_mut_ptr() as u64;
            assert_eq!(sceFontMemoryInit(m, 0x1000, 0x200, 0xaaaa, 0xbbbb, 0xcccc, 0xdddd), OK);
            assert_eq!((rd64(m + 0x10), rd64(m + 0x18), rd64(m + 0x20), rd64(m + 0x28)), (0xbbbb, 0xaaaa, 0xcccc, 0xdddd));
            assert_eq!((sceFontMemoryTerm(0), sceFontMemoryTerm(m)), (E_INVALID_PARAMETER, OK));
            assert!(mem.iter().all(|&b| b == 0));
            let mut id = 7u32;
            assert_eq!(sceFontGetCharGlyphCode(0xdead_beef, 'a' as u32, &mut id as *mut u32 as u64), E_INVALID_FONT_HANDLE);
            assert_eq!(id, 7);
        }
    }
}
