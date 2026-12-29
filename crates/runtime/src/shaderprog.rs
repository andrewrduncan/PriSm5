//! The shader progress (the advanced setting Shader progress, `dsconfig::advanced::SHADER_PROGRESS`):
//! a small box in the picture's bottom-right corner while the game's shaders are being built,
//! so that the stutters (a draw waiting for its pipeline) and missing graphics (draws left out
//! while theirs is made in the background, `async_gfx`) of those seconds have a reason shown,
//! with how far along it is and about how long is left.
//!
//! The work is what the port's compile queues hold and have done (each queue's `work`): the
//! compile workers' (`gpu::compile`), the precompile's (`gpu::precompile`, which makes the
//! pipelines learned in earlier sessions from the start: then the total is known), the background
//! graphics workers' (`gpu::exec::draw::async_gfx_work`) and the particle programs'
//! (`gpu::exec::async_particles_work`), and the compiles from source running now on any thread
//! (`gpu::pcache::compiling`: one on the command processor is a stall). Sampled four times a
//! second from the overlays (`sample`, `Tracker`):
//! - a spell begins when a shader is compiled from source, and the box shows once they have been
//!   for `SHOW_AFTER` (a short compile or two shows nothing); it ends `HIDE_AFTER` after the last
//!   one. Jobs that only load what an earlier start made don't show it, unless the player
//!   chose "Loading and building": then they do, titled "Loading shaders" while nothing was
//!   compiled for `BUILDING_FOR`, and the count is all the jobs finished and waiting;
//! - the count and the bar are the shaders built in the spell (`pcache::source_builds`) and those
//!   found in no store and not built yet: known as they are queued, but for a compute stage only
//!   scanned so far, whose turn tells; so the total can grow. Where builds aren't counted, the
//!   jobs finished and waiting;
//! - the time left is those waiting over the rate they finish at (averaged over the last
//!   seconds), shown once the spell has run `ESTIMATE_AFTER`;
//! - "Some graphics may be missing" while draws or dispatches were left out in the last
//!   `MISSING_FOR`.
//!
//! The box is a card of the look (`dsconfig::theme`) with round corners, drawn like the
//! performance overlay (Windows: GDI; elsewhere `platform::text`), at 203 nits in an HDR10
//! frame, above that overlay when it shows. Off (the setting, or
//! `DS_SHADER_PROGRESS=0`) costs an atomic load a frame.

use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A spell of work shows once it has lasted this long.
const SHOW_AFTER: Duration = Duration::from_millis(750);
/// The box goes this long after the last compile from source.
const HIDE_AFTER: Duration = Duration::from_secs(3);
/// The time left shows once the spell has run this long (the rate means something then).
const ESTIMATE_AFTER: Duration = Duration::from_secs(3);
/// "Some graphics may be missing" this long after a draw was last left out.
const MISSING_FOR: Duration = Duration::from_secs(2);
/// With loads shown: "Building shaders" this long after a compile last ran, else "Loading shaders".
const BUILDING_FOR: Duration = Duration::from_secs(2);
/// The queues are read this often.
const EVERY: Duration = Duration::from_millis(250);

/// The picture's standstill is named once it lasts this many seconds.
const STILL_FROM: u64 = 3;

static OFF: AtomicBool = AtomicBool::new(false);
/// Jobs that only load show the box too (the setting's "Loading and building").
static LOADS: AtomicBool = AtomicBool::new(false);
/// Seconds since the title's last frame while a compile holds it up (0: it runs).
static STILL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Milliseconds since the title's last frame, as the vblank thread last saw it (`standstill`).
static SINCE_FRAME_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a frame waits for a compile now: none for a quarter second and a compile from source
/// running (not the quiet ones, `pcache::quiet_thread`). Background work for later starts pauses
/// for it (`gpu::precompile::hole_rebuild`).
pub fn frame_waits_for_compile() -> bool {
    SINCE_FRAME_MS.load(Relaxed) >= 250 && crate::gpu::pcache::compiling() > 0
}

/// Asked by the vblank thread at each tick with the time since the title's last frame: whether to
/// show that frame again for the box's sake. The overlays are drawn with a frame, and one that
/// waits for its pipeline on the drawing thread can take minutes (NBA 2K27 on Windows, 2026-12-26):
/// without this the box would be missing, or stand still, just then.
pub fn standstill(since_frame: Duration) -> bool {
    SINCE_FRAME_MS.store(since_frame.as_millis() as u64, Relaxed);
    let still = since_frame >= SHOW_AFTER && !OFF.load(Relaxed) && crate::gpu::pcache::compiling() > 0;
    STILL.store(if still { since_frame.as_secs() } else { 0 }, Relaxed);
    still
}

/// (off, loads shown) by the environment (`0` off, `1` building only, `2` loads too), else the
/// player's choice.
fn shows(env: Option<&str>, chosen: Option<&str>) -> (bool, bool) {
    match env.map(str::trim) {
        Some("0") => (true, false),
        Some("1") => (false, false),
        Some("2") => (false, true),
        _ => (chosen == Some("off"), chosen == Some("all")),
    }
}

/// The setting read again from advanced.txt (at the start, when the panel opens and every 2 s
/// while it is open); true when it changed.
pub fn reload() -> bool {
    crate::gpu::buildfirst::configure();
    let env = std::env::var("DS_SHADER_PROGRESS").ok();
    let chosen = crate::hdr::advanced_file().and_then(|f| dsconfig::advanced::SHADER_PROGRESS.chosen_in(&f).map(str::to_string));
    let (off, loads) = shows(env.as_deref(), chosen.as_deref());
    let changed = (OFF.swap(off, Relaxed) != off) | (LOADS.swap(loads, Relaxed) != loads);
    if changed {
        crate::info!("shaderprog: {}", if off { "off" } else if loads { "loading and building" } else { "building only" });
    }
    // (The pause settings are kept and shown with this one.)
    crate::userpause::reload() || changed
}

/// The queues' work at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    /// Jobs queued or being done.
    pub waiting: u64,
    /// Jobs finished, ever.
    pub done: u64,
    /// Draws and dispatches left out while their pipeline is made, ever.
    pub left_out: u64,
    /// Compiles from source running (the other jobs load what an earlier start made).
    pub building: u64,
    /// Compiles from source finished, ever (None: not counted on this backend).
    pub built: Option<u64>,
    /// Shaders found in no store and not built yet: being compiled, or queued.
    pub to_build: u64,
    /// Actual source completion time, when supplied by the backend.
    pub last_build: Option<Instant>,
}

/// The queues now.
fn sample() -> Sample {
    let (cq, crun, cd) = crate::gpu::compile::work();
    let (pq, pd) = crate::gpu::precompile::work();
    let (gq, gd, gl) = crate::gpu::exec::draw::async_gfx_work();
    let (aq, ad, al) = crate::gpu::exec::async_particles_work();
    // (A compile worker's job compiles from source as a rule: the larger of the two.)
    let building = crate::gpu::pcache::compiling_source();
    let busy = (crun as u64).max(crate::gpu::pcache::compiling());
    Sample { waiting: (cq + pq + gq + aq) as u64 + busy, done: cd + pd + gd + ad, left_out: gl + al, building, built: built(), to_build: building + crate::gpu::compile::queued_builds() + crate::gpu::exec::draw::async_gfx_builds(), last_build: last_build() }
}

#[cfg(gpu_vulkan)]
fn built() -> Option<u64> {
    Some(crate::gpu::pcache::source_builds())
}
#[cfg(not(gpu_vulkan))]
fn built() -> Option<u64> {
    None
}

/// Shader jobs queued or being done now.
pub fn waiting() -> u64 {
    sample().waiting
}

/// What the box says.
#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    /// The spell's shaders built (jobs finished where that isn't counted), and those and the
    /// jobs waiting.
    pub done: u64,
    pub total: u64,
    /// Seconds left, once estimated.
    pub left: Option<u64>,
    pub missing: bool,
    /// Shaders built from source in this spell (None: all the jobs are counted instead, or this
    /// backend doesn't count them).
    pub built: Option<u64>,
    /// The jobs only load what an earlier start made (never without the loads shown).
    pub loading: bool,
    /// Seconds the picture has stood still waiting for a compile (`standstill`), from `STILL_FROM`.
    pub still: Option<u64>,
    /// The title's time stands still meanwhile (`gpu::shaderpause`).
    pub paused: bool,
    /// The startup builder owns the hold; its Go on now button is shown even with progress Off.
    pub preparing: bool,
}

/// A spell of building: when it began, and the jobs finished and shaders built before it.
#[derive(Clone, Copy, Debug)]
struct Spell {
    start: Instant,
    done0: u64,
    built0: Option<u64>,
    /// When a shader was last being built.
    last_busy: Instant,
    /// Only pending build work earns the show delay; the closing tail earns none.
    show_since: Option<Instant>,
    shown: bool,
}

#[cfg(gpu_vulkan)]
fn last_build() -> Option<Instant> { crate::gpu::pcache::last_source_build() }
#[cfg(not(gpu_vulkan))]
fn last_build() -> Option<Instant> { None }

/// The spells, from the samples.
#[derive(Debug, Default)]
pub struct Tracker {
    spell: Option<Spell>,
    last: Option<(Instant, Sample)>,
    /// Jobs finished a second, averaged.
    rate: f64,
    last_missing: Option<Instant>,
    last_building: Option<Instant>,
}

impl Tracker {
    /// The sample `s` at `now`: what the box says, None while it doesn't show. With `loads`, jobs
    /// that only load show it as well.
    pub fn step(&mut self, now: Instant, s: Sample, loads: bool) -> Option<Shown> {
        let mut busy = s.building > 0 || s.to_build > 0;
        let mut build_at = busy.then_some(now);
        let mut built0 = s.built;
        if let Some((t, before)) = self.last {
            // (One that began and ended between two samples is seen by the count.)
            if s.built > before.built {
                let finished = s.last_build.unwrap_or(now).min(now);
                if now - finished < HIDE_AFTER {
                    busy = true;
                    build_at = Some(build_at.map_or(finished, |active| active.max(finished)));
                }
            }
            built0 = before.built;
            let dt = (now - t).as_secs_f64();
            if dt > 0.0 {
                let r = match (loads, s.built, before.built) {
                    (false, Some(n), Some(n0)) => n.saturating_sub(n0),
                    _ => s.done.saturating_sub(before.done),
                } as f64 / dt;
                // (About the last 3 seconds.)
                let k = (dt / 3.0).min(1.0);
                self.rate += (r - self.rate) * k;
            }
            if s.left_out > before.left_out {
                self.last_missing = Some(now);
            }
        }
        if let Some(at) = build_at {
            self.last_building = Some(at);
        }
        self.last = Some((now, s));
        let missing = self.last_missing.is_some_and(|t| now - t < MISSING_FOR);
        let loading_busy = loads && (s.waiting > 0 || missing);
        busy |= loading_busy;
        let busy_at = if loading_busy { now } else { build_at.unwrap_or(now) };
        let loading = loads && self.last_building.is_none_or(|t| now - t >= BUILDING_FOR);
        let pending = s.building > 0 || s.to_build > 0 || loading_busy;
        match &mut self.spell {
            None if pending => {
                self.spell = Some(Spell { start: now, done0: s.done, built0, last_busy: busy_at, show_since: Some(now), shown: false });
                self.rate = 0.0;
            }
            Some(sp) => {
                if pending {
                    let since = sp.show_since.get_or_insert(now);
                    sp.shown |= now - *since >= SHOW_AFTER;
                } else {
                    sp.show_since = None;
                }
                if busy { sp.last_busy = sp.last_busy.max(busy_at); }
                if (!pending && !sp.shown) || now - sp.last_busy >= HIDE_AFTER {
                    self.spell = None;
                }
            }
            _ => {}
        }
        let sp = self.spell?;
        if !sp.shown { return None; }
        let built = s.built.zip(sp.built0).filter(|_| !loads).map(|(n, n0)| n.saturating_sub(n0));
        let done = built.unwrap_or(s.done.saturating_sub(sp.done0));
        let waiting = if built.is_some() { s.to_build } else { s.waiting };
        let left = (now - sp.start >= ESTIMATE_AFTER && waiting > 0 && self.rate > 0.05).then(|| (waiting as f64 / self.rate).ceil() as u64);
        Some(Shown { done, total: done + waiting, left, missing, built, loading, still: None, paused: false, preparing: false })
    }
}

static TRACKER: Mutex<Option<(Instant, Option<Shown>)>> = Mutex::new(None);
static STATE: Mutex<Option<Tracker>> = Mutex::new(None);

/// What the box says now (None: not shown), the queues read at most every `EVERY`.
fn shown() -> Option<Shown> {
    let now = Instant::now();
    let mut g = TRACKER.lock();
    if let Some((t, s)) = g.as_ref()
        && now - *t < EVERY
    {
        return s.clone();
    }
    let mut s = if let Some((done, total, unbuilt)) = crate::gpu::buildfirst::progress() {
        Some(Shown { done, total, left: None, missing: unbuilt > 0, built: Some(done), loading: false, still: None, paused: true, preparing: true })
    } else {
        STATE.lock().get_or_insert_with(Tracker::default).step(now, sample(), LOADS.load(Relaxed))
    };
    if let Some(x) = &mut s {
        let still = STILL.load(Relaxed);
        // (From a second on: shorter ones come and go too fast to read.)
        x.paused = x.preparing || still >= 1 && crate::gpu::shaderpause::paused();
        x.still = Some(still).filter(|&n| n >= STILL_FROM || x.paused);
    }
    let before = g.as_ref().and_then(|(_, s)| s.clone());
    match (&before, &s) {
        (None, Some(x)) => crate::info!("shaderprog: shown: {} built, {} of {} jobs", x.built.unwrap_or(0), x.done, x.total),
        (Some(x), None) => crate::info!("shaderprog: hidden after {} built, {} jobs", x.built.unwrap_or(0), x.total),
        _ => {}
    }
    *g = Some((now, s.clone()));
    s
}

/// The box's lines: the title and the count, the time left, the missing graphics.
pub fn lines(s: &Shown) -> (String, String, String, Option<String>) {
    let left = match s.left {
        _ if s.preparing => "Go on now  (Enter / A)".to_string(),
        _ if s.paused => format!("Waiting for shaders: {} s", s.still.unwrap_or(0)),
        _ if s.still.is_some() => format!("The picture waits for a shader: {} s", s.still.unwrap_or(0)),
        None => "Calculating…".to_string(),
        Some(0..=1) => "Almost done".to_string(),
        Some(n @ 2..=89) => format!("About {n} s left"),
        Some(n) => format!("About {} min left", n.div_ceil(60)),
    };
    let missing = s.missing.then(|| if s.preparing { "Some shaders could not be built yet" } else { "Some graphics may be missing until then" }.to_string());
    let count = format!("{} / {}", s.done, s.total);
    (if s.preparing { "Building before play" } else if s.paused { "Game paused" } else if s.loading { "Loading shaders" } else { "Building shaders" }.into(), count, left, missing)
}

/// The box's picture.
pub struct Picture {
    pub key: (u64, u64),
    pub w: u32,
    pub h: u32,
    pub px: Arc<Vec<u8>>,
    /// Its corners' radius in pixels (`overlay::Layer::corner`).
    pub corner: u32,
}

static DRAWN: Mutex<Option<(Shown, u32, bool, Arc<Picture>)>> = Mutex::new(None);
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The box for a frame `frame_h` lines high (HDR10 values when `hdr`), None while it doesn't
/// show.
pub fn picture(frame_h: u32, hdr: bool) -> Option<Arc<Picture>> {
    if OFF.load(Relaxed) && !crate::gpu::buildfirst::held() {
        return None;
    }
    let s = shown()?;
    let mut d = DRAWN.lock();
    if let Some((was, h, r, p)) = d.as_ref()
        && *was == s
        && *h == frame_h
        && *r == hdr
    {
        return Some(p.clone());
    }
    let (mut px, w, h) = render(&s, frame_h);
    if hdr {
        crate::textbox::to_pq(&mut px, 203.0);
    }
    let g = GENERATION.fetch_add(1, Relaxed) + 1;
    let corner = (dsconfig::theme::RADIUS * (frame_h as f32 / 1080.0).max(0.6)).round() as u32;
    let p = Arc::new(Picture { key: (g, frame_h as u64), w, h, px: Arc::new(px), corner });
    *d = Some((s, frame_h, hdr, p.clone()));
    Some(p)
}

// Window pixels, published only by the overlay which actually placed the box.
static SKIP_RECT: Mutex<Option<(i32, i32, i32, i32)>> = Mutex::new(None);

pub fn placed(x: u32, y: u32, frame_h: u32) {
    let scale = (frame_h as f32 / 1080.0).max(0.6);
    let px = |n: f32| (n * scale).round() as i32;
    *SKIP_RECT.lock() = Some((x as i32 + px(10.0), y as i32 + px(50.0), px(W - 20.0), px(28.0)));
}

pub fn click(x: i32, y: i32) -> bool {
    if !crate::gpu::buildfirst::held() { return false; }
    if SKIP_RECT.lock().is_some_and(|(rx, ry, w, h)| x >= rx && y >= ry && x < rx + w && y < ry + h) {
        return crate::gpu::buildfirst::continue_now();
    }
    false
}

/// The box's colours: the look's (`dsconfig::theme`): a card, the bar in the accent on a rule's
/// grey, a warning in the changed amber.
use dsconfig::theme::{ACCENT as BAR, BACK, CHANGED as WARN, HINT as DIM, INK as TEXT, LINE as TRACK};
/// Its size at 1080 lines: width, and height without and with the missing line.
const W: f32 = 360.0;
const H: f32 = 84.0;
const H_MISSING: f32 = 108.0;

/// The box as top-down BGRA pixels for a frame `frame_h` lines high (designed at 1080).
#[cfg(unix)]
fn render(s: &Shown, frame_h: u32) -> (Vec<u8>, u32, u32) {
    use crate::platform::text::{Align, Canvas};
    let (title, count, left, missing) = lines(s);
    let scale = (frame_h as f32 / 1080.0).max(0.6);
    let dh = if missing.is_some() { H_MISSING } else { H };
    let (w, h) = ((W * scale).round() as u32, (dh * scale).round() as u32);
    let mut c = Canvas { pixels: [BACK[2], BACK[1], BACK[0], 255].repeat((w * h) as usize), w: w as usize, h: h as usize, scale };
    // (The count as wide as it is, five-digit counts included; the title has the rest.)
    if s.preparing {
        c.fill_round((10.0, 50.0, W - 20.0, 28.0), 5.0, TRACK);
    }
    let cw = (c.label_width(&count, 19.0) + 2.0).min(W - 28.0);
    c.label(&count, (W - 14.0 - cw, 8.0, cw, 26.0), 19.0, DIM, Align::Right);
    c.label(&title, (14.0, 8.0, (W - 28.0 - cw - 12.0).max(0.0), 26.0), 19.0, TEXT, Align::Left);
    let bar = (14.0, 40.0, W - 28.0, 6.0);
    c.fill_round(bar, 3.0, TRACK);
    let f = if s.total > 0 { s.done as f32 / s.total as f32 } else { 0.0 };
    c.fill_round((bar.0, bar.1, (bar.2 * f.clamp(0.0, 1.0)).max(6.0), bar.3), 3.0, BAR);
    c.label(&left, (14.0, 52.0, W - 28.0, 24.0), 17.0, DIM, Align::Left);
    if let Some(m) = &missing {
        c.label(m, (14.0, 76.0, W - 28.0, 24.0), 17.0, WARN, Align::Left);
    }
    (c.pixels, w, h)
}

/// The box as top-down BGRA pixels (GDI, as the performance overlay's).
#[cfg(windows)]
fn render(s: &Shown, frame_h: u32) -> (Vec<u8>, u32, u32) {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::*;
    let (title, count, left, missing) = lines(s);
    let scale = (frame_h as f32 / 1080.0).max(0.6);
    let px = |v: f32| (v * scale).round() as i32;
    let rgb = |c: [u8; 3]| c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16;
    let dh = if missing.is_some() { H_MISSING } else { H };
    let (w, h) = (px(W).max(1) as u32, px(dh).max(1) as u32);
    let mut out = vec![0u8; (w * h * 4) as usize];
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        if dc.is_null() {
            return (out, w, h);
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
            return (out, w, h);
        }
        let old_bmp = SelectObject(dc, bmp as _);
        let fill = |r: RECT, c: [u8; 3]| {
            let b = CreateSolidBrush(rgb(c));
            FillRect(dc, &r, b);
            DeleteObject(b as _);
        };
        fill(RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 }, BACK);
        let f = if s.total > 0 { (s.done as f32 / s.total as f32).clamp(0.0, 1.0) } else { 0.0 };
        let (bx, by, bw, bh) = (px(14.0), px(40.0), px(W - 28.0), px(6.0).max(2));
        fill(RECT { left: bx, top: by, right: bx + bw, bottom: by + bh }, TRACK);
        fill(RECT { left: bx, top: by, right: bx + ((bw as f32 * f) as i32).max(2), bottom: by + bh }, BAR);
        let face: Vec<u16> = "Segoe UI".encode_utf16().chain(std::iter::once(0)).collect();
        let font = |size: f32, weight: i32| CreateFontW(-px(size), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET as _, OUT_TT_PRECIS as _, CLIP_DEFAULT_PRECIS as _, ANTIALIASED_QUALITY as _, (VARIABLE_PITCH as u32 | FF_SWISS as u32) as _, face.as_ptr());
        if s.preparing {
            fill(RECT { left: px(10.0), top: px(50.0), right: px(W - 10.0), bottom: px(78.0) }, TRACK);
        }
        SetBkMode(dc, TRANSPARENT as _);
        let text = |t: &str, r: RECT, c: [u8; 3], flags: u32| {
            let mut v: Vec<u16> = t.encode_utf16().collect();
            let mut r = r;
            SetTextColor(dc, rgb(c));
            DrawTextW(dc, v.as_mut_ptr(), v.len() as i32, &mut r, flags | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS);
        };
        let big = font(19.0, 600);
        let old_font = SelectObject(dc, big as _);
        // (The count as wide as it is, five-digit counts included; the title has the rest.)
        let wide: Vec<u16> = count.encode_utf16().collect();
        let mut size = windows_sys::Win32::Foundation::SIZE { cx: 0, cy: 0 };
        GetTextExtentPoint32W(dc, wide.as_ptr(), wide.len() as i32, &mut size);
        let cw = (size.cx + px(2.0)).min(px(W - 28.0));
        let count_left = px(W - 14.0) - cw;
        text(&count, RECT { left: count_left, top: px(8.0), right: px(W - 14.0), bottom: px(34.0) }, DIM, DT_RIGHT);
        text(&title, RECT { left: px(14.0), top: px(8.0), right: (count_left - px(12.0)).max(px(14.0)), bottom: px(34.0) }, TEXT, DT_LEFT);
        let small = font(17.0, 400);
        SelectObject(dc, small as _);
        text(&left, RECT { left: px(14.0), top: px(52.0), right: px(W - 14.0), bottom: px(76.0) }, DIM, DT_LEFT);
        if let Some(m) = &missing {
            text(m, RECT { left: px(14.0), top: px(76.0), right: px(W - 14.0), bottom: px(100.0) }, WARN, DT_LEFT);
        }
        GdiFlush();
        std::ptr::copy_nonoverlapping(bits as *const u8, out.as_mut_ptr(), out.len());
        for p in out.chunks_exact_mut(4) {
            p[3] = 255;
        }
        SelectObject(dc, old_font);
        DeleteObject(big as _);
        DeleteObject(small as _);
        SelectObject(dc, old_bmp);
        DeleteObject(bmp as _);
        DeleteDC(dc);
    }
    (out, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t0: Instant, ms: u64) -> Instant {
        t0 + Duration::from_millis(ms)
    }

    /// A spell shows once shaders were built for `SHOW_AFTER`, counts them, estimates once it has
    /// run `ESTIMATE_AFTER`, and goes `HIDE_AFTER` after the last one.
    #[test]
    fn a_spell_shows_counts_estimates_and_hides() {
        let t0 = Instant::now();
        let mut t = Tracker::default();
        let s = |waiting, done, building| Sample { waiting, done, left_out: 0, building, built: Some(done), to_build: if building > 0 { waiting } else { 0 }, last_build: None };
        assert_eq!(t.step(t0, s(0, 100, 0), false), None, "idle");
        assert_eq!(t.step(at(t0, 250), s(40, 100, 1), false), None, "too soon");
        let shown = t.step(at(t0, 1000), s(36, 104, 1), false).expect("shown after SHOW_AFTER");
        assert_eq!((shown.done, shown.total, shown.left, shown.built), (4, 40, None, Some(4)));
        // Four jobs a second: 20 left take about 5 s.
        let mut done = 104;
        let mut waiting = 36;
        let mut last = None;
        for i in 1..=16 {
            done += 1;
            waiting -= 1;
            last = t.step(at(t0, 1000 + i * 250), s(waiting, done, 1), false);
        }
        let last = last.unwrap();
        assert_eq!((last.done, last.total), (20, 40));
        let left = last.left.expect("estimated after ESTIMATE_AFTER");
        assert!((4..=7).contains(&left), "{left}");
        // Nothing built since 5 s: still shown until HIDE_AFTER has passed, loads or not.
        assert!(t.step(at(t0, 5250), s(9, 120, 0), false).is_some());
        assert!(t.step(at(t0, 7750), s(9, 120, 0), false).is_some());
        assert_eq!(t.step(at(t0, 8100), s(9, 120, 0), false), None);
    }

    /// Shaders an earlier start built only load: however many, the box stays away, graphics left
    /// out meanwhile or not.
    #[test]
    fn loading_shows_nothing() {
        let t0 = Instant::now();
        let mut t = Tracker::default();
        for i in 0..40 {
            assert_eq!(t.step(at(t0, i * 250), Sample { waiting: 1543 - i, done: i, left_out: i, building: 0, built: Some(7), to_build: 0, last_build: None }, false), None);
        }
    }

    /// Several simultaneous slow binary loads completed before the first source call. Their
    /// completion timestamps may coincide; none starts a building-only spell.
    #[test]
    fn slow_binary_loads_before_the_first_source_build_show_no_notice() {
        let t0 = Instant::now();
        let mut t = Tracker::default();
        for (ms, done, waiting) in [(0, 0, 5), (332, 5, 0), (1000, 643, 2400), (10000, 2100, 900)] {
            assert_eq!(t.step(at(t0, ms), Sample { waiting, done, left_out: 0, building: 0, built: Some(0), to_build: 0, last_build: None }, false), None);
        }
    }

    /// "Loading and building": loads show the box with all the jobs counted, titled by whether
    /// something was compiled lately.
    #[test]
    fn loads_show_when_chosen() {
        let t0 = Instant::now();
        let mut t = Tracker::default();
        let mut said = |ms, building| {
            let s = Sample { waiting: 9, done: ms / 250, left_out: 0, building, built: Some(0), to_build: building, last_build: None };
            t.step(at(t0, ms), s, true).map(|s| (lines(&s).0, lines(&s).1))
        };
        assert_eq!(said(0, 0), None);
        assert_eq!(said(1000, 0), Some(("Loading shaders".into(), "4 / 13".into())));
        assert_eq!(said(1250, 1).unwrap().0, "Building shaders");
        assert_eq!(said(2500, 0).unwrap().0, "Building shaders");
        assert_eq!(said(3500, 0).unwrap().0, "Loading shaders");
    }

    #[test]
    fn delayed_sampling_does_not_restart_the_last_builds_hide_deadline() {
        let t0 = Instant::now();
        let sample = |building, built, last_build| Sample { building, built: Some(built), last_build, ..Sample::default() };
        let begin = || {
            let mut tracker = Tracker::default();
            assert!(tracker.step(t0, sample(1, 0, None), false).is_none());
            assert!(tracker.step(at(t0, 1000), sample(1, 0, None), false).is_some());
            tracker
        };
        // The unchanged fallback records completion at its next sample, extending the notice.
        assert!(begin().step(at(t0, 6000), sample(0, 1, None), false).is_some());
        // The actual compile ended while no overlay frame was sampled.
        let ended = at(t0, 1500);
        assert!(begin().step(at(t0, 6000), sample(0, 1, Some(ended)), false).is_none());
        let mut tracker = begin();
        assert!(tracker.step(at(t0, 4000), sample(0, 1, Some(ended)), false).is_some());
        assert!(tracker.step(at(t0, 4500), sample(0, 1, Some(ended)), false).is_none());
        // Subsequent binary loads do not change the source completion or reopen the notice.
        assert!(tracker.step(at(t0, 9000), Sample { waiting: 4, done: 100, ..sample(0, 1, Some(ended)) }, false).is_none());
    }

    #[test]
    fn four_short_builds_from_the_prepared_run_never_open_the_box() {
        let t0 = Instant::now();
        let mut tracker = Tracker::default();
        let mut built = 2;
        // Completion counter changes observed at these millisecond timestamps in open-1
        // after full preparation; each driver's duration is rounded up to a millisecond.
        for (finished, duration) in [(158703, 85), (161704, 166), (164701, 31), (167701, 31)] {
            let active = Sample { building: 1, to_build: 1, built: Some(built), ..Sample::default() };
            assert!(tracker.step(at(t0, finished - duration), active, false).is_none());
            built += 1;
            let idle = Sample { built: Some(built), last_build: Some(at(t0, finished)), ..Sample::default() };
            for ms in [finished, finished + 1000, finished + 2000] {
                assert!(tracker.step(at(t0, ms), idle, false).is_none(), "short source work showed at {ms}");
            }
        }
    }

    #[test]
    fn the_unprepared_runs_continuous_work_opens_with_its_build_count() {
        let t0 = Instant::now();
        let mut tracker = Tracker::default();
        // One-second open-1 telemetry: [time ms, source creates completed, active creates].
        for (ms, built, active) in [(34945, 15, 0), (35945, 27, 4)] {
            assert!(tracker.step(at(t0, ms), Sample { building: active, to_build: active, built: Some(built), ..Sample::default() }, false).is_none());
        }
        let shown = tracker.step(at(t0, 36943), Sample { building: 5, to_build: 5, built: Some(74), ..Sample::default() }, false).unwrap();
        assert_eq!((shown.built, shown.done, shown.total), (Some(59), 59, 64));
    }

    #[test]
    fn the_setting_picks_what_shows() {
        assert_eq!(shows(None, None), (false, false), "building only by itself");
        assert_eq!(shows(None, Some("auto")), (false, false));
        assert_eq!(shows(None, Some("all")), (false, true));
        assert_eq!(shows(None, Some("off")), (true, false));
        assert_eq!((shows(Some("0"), Some("all")), shows(Some("1"), Some("off")), shows(Some("2"), None)), ((true, false), (false, false), (false, true)));
    }

    /// One short compile shows nothing, not even later; a draw left out while shaders are built
    /// says graphics may be missing.
    #[test]
    fn short_work_hides_and_missing_shows() {
        let t0 = Instant::now();
        let s = |waiting, done, left_out, building| Sample { waiting, done, left_out, building, built: Some(done), to_build: waiting, last_build: None };
        let mut t = Tracker::default();
        assert_eq!(t.step(t0, s(1, 0, 0, 1), false), None);
        for i in 1..20 {
            assert_eq!(t.step(at(t0, i * 250), s(0, 1, 0, 0), false), None);
        }
        let mut t = Tracker::default();
        t.step(t0, s(5, 0, 0, 1), false);
        let x = t.step(at(t0, 1000), s(4, 1, 3, 1), false).unwrap();
        assert!(x.missing);
        let (title, count, left, missing) = lines(&x);
        assert_eq!((title.as_str(), count.as_str(), left.as_str()), ("Building shaders", "1 / 5", "Calculating…"));
        assert_eq!(missing.as_deref(), Some("Some graphics may be missing until then"));
        let x = t.step(at(t0, 3500), s(3, 2, 3, 1), false).unwrap();
        assert!(!x.missing, "no draw left out for MISSING_FOR");
    }

    /// Jobs that only load are in neither the count nor the total, and the time left is that of
    /// the builds alone.
    #[test]
    fn loads_beside_builds_are_not_counted() {
        let t0 = Instant::now();
        let mut t = Tracker::default();
        t.step(t0, Sample { waiting: 100, done: 0, left_out: 0, building: 1, built: Some(0), to_build: 5, last_build: None }, false);
        let x = t.step(at(t0, 1000), Sample { waiting: 8, done: 92, left_out: 0, building: 1, built: Some(2), to_build: 3, last_build: None }, false).unwrap();
        assert_eq!((x.done, x.total, lines(&x).1), (2, 5, "2 / 5".to_string()));
        let x = t.step(at(t0, 4000), Sample { waiting: 900, done: 5000, left_out: 0, building: 1, built: Some(3), to_build: 2, last_build: None }, false).unwrap();
        assert!(x.left.is_some_and(|n| n >= 4), "loads finishing don't shorten it: {:?}", x.left);
    }

    /// Compiles shorter than a sample are seen by their count, the first one included; where
    /// none is kept, the jobs are shown.
    #[test]
    fn short_completions_between_samples_do_not_accumulate_show_time() {
        let t0 = Instant::now();
        let mut t = Tracker::default();
        let mut x = None;
        for i in 0..5 {
            x = t.step(at(t0, i * 250), Sample { waiting: 3, done: i, left_out: 0, building: 0, built: Some(i), to_build: 0, last_build: None }, false);
        }
        assert!(x.is_none(), "idle closing tails cannot earn the show delay");
        let mut t = Tracker::default();
        let mut x = None;
        for i in 0..5 {
            x = t.step(at(t0, i * 250), Sample { waiting: 3, done: i, left_out: 0, building: 1, built: None, to_build: 1, last_build: None }, false);
        }
        assert_eq!(lines(&x.unwrap()).1, "4 / 7");
    }

    #[test]
    fn a_paused_title_is_named_with_its_seconds() {
        let (title, _, left, _) = lines(&Shown { done: 1, total: 2, left: Some(5), missing: false, built: None, loading: false, still: Some(4), paused: true, preparing: false });
        assert_eq!((title.as_str(), left.as_str()), ("Game paused", "Waiting for shaders: 4 s"));
    }

    #[test]
    fn startup_hold_has_progress_and_an_immediate_continue_action() {
        let (title, count, action, missing) = lines(&Shown { done: 19, total: 3800, left: None, missing: false, built: Some(19), loading: false, still: None, paused: true, preparing: true });
        assert_eq!(title, "Building before play");
        assert_eq!(count, "19 / 3800");
        assert_eq!(action, "Go on now  (Enter / A)");
        assert_eq!(missing, None);
    }

    #[test]
    fn time_left_reads_as_people_say_it() {
        let s = |left| lines(&Shown { done: 1, total: 2, left: Some(left), missing: false, built: None, loading: false, still: None, paused: false, preparing: false }).2;
        assert_eq!((s(1), s(40), s(89), s(90), s(150)), ("Almost done".into(), "About 40 s left".into(), "About 89 s left".into(), "About 2 min left".into(), "About 3 min left".into()));
    }
}
