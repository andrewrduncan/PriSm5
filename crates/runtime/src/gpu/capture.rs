//! Frame capture: the GPU state of every draw and dispatch submitted between
//! two flips, written to `<run dir>/capture-<flip>.txt`, plus each distinct
//! shader program to `<run dir>/shaders/<address>.bin`. Armed with the
//! `capture` control command or `DS_CAPTURE=<flip number>`.

use crate::gpu::hal;
use super::cp::{Cp, Space};
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// Flip number at which to start capturing (u64::MAX = not armed).
static ARMED: AtomicU64 = AtomicU64::new(u64::MAX);
static SCENE_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static COMPLETED: AtomicU64 = AtomicU64::new(0);

pub fn completed_flip() -> u64 { COMPLETED.load(Ordering::Acquire) }

/// Async flips ordinarily leave batches queued. A diagnostic frame's boundaries must
/// complete before target readbacks, otherwise the snapshot can precede its GPU writes.
pub fn needs_boundary_sync(flip: u64) -> bool {
    CAPTURE_ON.load(Ordering::Acquire) || flip >= ARMED.load(Ordering::Acquire)
}

struct Capture {
    flip: u64,
    text: String,
    shaders: BTreeSet<u64>,
    events: u64,
    /// Textures referenced in the frame (dumped as PNG when viewable).
    textures: std::collections::BTreeMap<u64, super::desc::Tsharp>,
    targets: BTreeSet<u64>,
    /// `DS_CAPTURE_REGS=1`: each distinct register state a draw ran with (nonzero context, SH and
    /// UCONFIG registers), written to `regsets-<flip>.txt`; the draw lines name theirs.
    regsets: Vec<String>,
    regset_ids: std::collections::HashMap<u64, usize>,
    /// What the guest's memory held for each T# when the frame first used it, with that event.
    looked_at: LookedAt<super::desc::Tsharp>,
    /// The same for what the card's image held (`zero_stats`).
    read_back: LookedAt<super::desc::Tsharp>,
    /// Where the capture's own time goes: all of it, images described, draws written.
    began: std::time::Instant,
    images: std::time::Duration,
    draws: std::time::Duration,
}

impl Capture {
    fn new(flip: u64) -> Self {
        Self {
            flip,
            text: format!("# frame after flip {flip}\n"),
            shaders: BTreeSet::new(),
            events: 0,
            textures: Default::default(),
            targets: Default::default(),
            regsets: Vec::new(),
            regset_ids: Default::default(),
            looked_at: Default::default(),
            read_back: Default::default(),
            began: std::time::Instant::now(),
            images: Default::default(),
            draws: Default::default(),
        }
    }
}

/// Texts that cost a walk over guest memory or a read from the card, made at their first use in a frame. A frame names the
/// same few hundred textures in thousands of draws: made again for each, a capture of an Unreal frame
/// took 30 ms a draw, minutes in all, and the game stood still meanwhile (SILENT HILL, 2026-12-30).
struct LookedAt<K>(std::collections::HashMap<K, (u64, String)>);
impl<K> Default for LookedAt<K> {
    fn default() -> Self { Self(Default::default()) }
}
impl<K: std::hash::Hash + Eq> LookedAt<K> {
    /// The text of `k`; a repeated one says at which event it was made.
    fn text(&mut self, k: K, event: u64, look: impl FnOnce() -> String) -> String {
        use std::collections::hash_map::Entry;
        match self.0.entry(k) {
            Entry::Occupied(e) if e.get().0 != event && !e.get().1.is_empty() => format!("{} (as at #{})", e.get().1, e.get().0),
            Entry::Occupied(e) => e.get().1.clone(),
            Entry::Vacant(v) => v.insert((event, look())).1.clone(),
        }
    }
}

static ACTIVE: Mutex<Option<Capture>> = Mutex::new(None);

pub fn init_from_env() {
    if let Some(n) = std::env::var("DS_CAPTURE").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        ARMED.store(n, Ordering::SeqCst);
        crate::info!("capture armed for flip {n}");
        // (`DS_CAPTURE_UNTIL_NEW=1`: as `capture at=<n> until-new-targets`.)
        if std::env::var("DS_CAPTURE_UNTIL_NEW").is_ok_and(|v| v == "1") {
            until_new_targets();
        }
    }
}

/// Arms a capture of the frame after the next flip.
pub fn arm_next() {
    ARMED.store(super::FRAMES.load(Ordering::SeqCst) + 1, Ordering::SeqCst);
}

/// Arms a capture of the frame after flip `n` (control `capture at=<n>`): a frame that goes
/// wrong at a known period, taken on purpose.
pub fn arm_at(n: u64) {
    ARMED.store(n, Ordering::SeqCst);
    crate::info!("capture armed for flip {n}");
}

/// Control `capture until-new-targets`: frames are captured (text only) until one in which the
/// title makes several full-size render targets, as when its transient heap moves; that one is
/// the last, with its images.
static UNTIL_NEW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NEW_TARGETS: AtomicU64 = AtomicU64::new(0);

pub fn until_new_targets() {
    NEW_TARGETS.store(0, Ordering::SeqCst);
    UNTIL_NEW.store(true, Ordering::SeqCst);
}

/// A render target was made (`Images::surface_image`).
pub fn note_new_target(width: u32) {
    if width >= 1920 && capturing() && UNTIL_NEW.load(Ordering::Acquire) && NEW_TARGETS.fetch_add(1, Ordering::SeqCst) >= 2 {
        UNTIL_NEW.store(false, Ordering::SeqCst);
        MORE.store(0, Ordering::SeqCst);
        crate::info!("capture: this frame makes new targets: the last");
    }
}

#[cfg(unix)]
pub fn scene_probe_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SCENE_PROBE").ok().as_deref() == Some("1"))
}

/// Explicit player diagnostic at the current camera angle; never armed by normal play.
#[cfg(unix)]
pub fn arm_scene_probe() {
    if CAPTURE_ON.load(Ordering::Acquire) || SCENE_PROBE.swap(true, Ordering::AcqRel) { return; }
    crate::info!("scene probe: capture requested at the current camera angle (F9); readback can stall this frame");
    *crate::hle::libs::videoout::SHOT_REQUEST.lock() = Some(format!("scene-probe-{}", super::FRAMES.load(Ordering::Relaxed)));
    arm_next();
}

/// (Not by trying `ACTIVE`'s lock: it failed while another queue wrote its part of the record, and
/// the command asking then went unrecorded, as work the GPU reads the arguments of.)
pub fn capturing() -> bool {
    CAPTURE_ON.load(Ordering::Acquire)
}

/// A frame is being captured (set and cleared with `ACTIVE`'s capture):
/// the lock-free form for translation-time checks, where `capturing`'s
/// try_lock fails whenever another thread writes the capture's record.
static CAPTURE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Called by the graphics queue for each flip packet (`flip` = flips so far).
/// Frames still to capture after the current one (DS_CAPTURE_COUNT).
static MORE: AtomicU64 = AtomicU64::new(0);

/// Flips so far (graphics queue).
static FLIPS: AtomicU64 = AtomicU64::new(0);

pub fn flips() -> u64 {
    FLIPS.load(Ordering::Relaxed)
}

pub fn on_flip(flip: u64) {
    FLIPS.store(flip, Ordering::Relaxed);
    let mut g = ACTIVE.lock();
    if let Some(c) = g.take() {
        // Consecutive captures: text only (no texture, target or draw dumps).
        NEW_TARGETS.store(0, Ordering::SeqCst);
        let more = MORE.load(Ordering::SeqCst);
        let last = more == 0;
        CAPTURE_ON.store(!last, Ordering::SeqCst);
        finish(c, last);
        if !last {
            MORE.store(more - 1, Ordering::SeqCst);
            watch_reset();
            *g = Some(Capture::new(flip));
        }
        return;
    }
    let armed = ARMED.load(Ordering::SeqCst);
    if armed != u64::MAX && flip >= armed {
        ARMED.store(u64::MAX, Ordering::SeqCst);
        MORE.store(if SCENE_PROBE.load(Ordering::Acquire) { 0 } else if UNTIL_NEW.load(Ordering::Acquire) { 120 } else { std::env::var("DS_CAPTURE_COUNT").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1).saturating_sub(1) }, Ordering::SeqCst);
        watch_reset();
        *g = Some(Capture::new(flip));
        CAPTURE_ON.store(true, Ordering::SeqCst);
        crate::info!("capture: recording the frame after flip {flip}");
    }
}

/// `--conformance`: records the work submitted from now as a captured frame with the pixel
/// `(x, y)` watched, without flips; `test_end` gives its text back instead of writing it.
pub fn test_begin(x: u32, y: u32) {
    set_watch_pixel(Some((x, y)));
    *ACTIVE.lock() = Some(Capture { text: String::new(), ..Capture::new(0) });
    CAPTURE_ON.store(true, Ordering::SeqCst);
}

/// Ends `test_begin`'s capture: its text.
pub fn test_end() -> String {
    CAPTURE_ON.store(false, Ordering::SeqCst);
    let text = ACTIVE.lock().take().map(|c| c.text).unwrap_or_default();
    set_watch_pixel(None);
    text
}

fn finish(c: Capture, dumps: bool) {
    crate::info!("capture: the frame took {:.1} s; {:.1} s of it writing down its draws, {:.1} s of that on their images", c.began.elapsed().as_secs_f64(), c.draws.as_secs_f64(), c.images.as_secs_f64());
    let Some(dir) = crate::run_dir() else { return };
    let path = dir.join(format!("capture-{}.txt", c.flip));
    let _ = std::fs::write(&path, &c.text);
    if !c.regsets.is_empty() {
        let _ = std::fs::write(dir.join(format!("regsets-{}.txt", c.flip)), c.regsets.concat());
    }
    let dumped = c.shaders.iter().filter(|&&a| save_program(a).is_some()).count();
    let scene_probe = SCENE_PROBE.swap(false, Ordering::AcqRel);
    let texture_dir = if scene_probe { dir.join(format!("scene-{}", c.flip)) } else { dir.to_path_buf() };
    let tex = if dumps { dump_textures(&texture_dir, &c.textures) } else { 0 };
    // Render targets as rendered (GPU execution): the graphics queue's work
    // of the frame completed before its flip.
    let frame_targets = scene_probe || std::env::var("DS_CAPTURE_TARGETS_FRAME").ok().as_deref() == Some("1");
    let target_dir = if frame_targets { dir.join(format!("targets-{}", c.flip)) } else { dir.join("targets") };
    let rts = if dumps && super::exec::enabled() {
        super::images::with(|im| if frame_targets { im.dump_frame_targets(&target_dir, &c.targets) } else { im.dump_targets(&target_dir) })
    } else { 0 };
    crate::info!("capture: {} event(s) -> {} ({dumped} shader binaries in shaders/, {tex} texture(s) in textures/, {rts} color render target(s) plus depth/stencil in {})", c.events, path.display(), target_dir.display());
    COMPLETED.store(c.flip, Ordering::Release);
}

/// Writes viewable textures (RGBA8/R8/RG8 in standard swizzles) of the frame
/// as PNG files, detiled with `tiling` (mip 0, slice 0): a visual check of
/// the swizzle implementation.
fn dump_textures(dir: &std::path::Path, textures: &std::collections::BTreeMap<u64, super::desc::Tsharp>) -> usize {
    let tdir = dir.join("textures");
    let mut n = 0;
    for (base, t) in textures {
        if n >= 48 || t.width < 16 || t.height < 16 || !matches!(t.sw_mode, 1 | 5 | 9) {
            continue;
        }
        let (elem_log2, expand): (u32, fn(&[u8]) -> [u8; 4]) = match t.format {
            56 | 130 => (2, |p| [p[0], p[1], p[2], p[3]]),
            1 => (0, |p| [p[0], p[0], p[0], 255]),
            14 => (1, |p| [p[0], p[1], 0, 255]),
            _ => continue,
        };
        let levels = if t.max_mip > 0 { t.max_mip + 1 } else { (t.last_level + 1).max(1) };
        let Some(l) = super::tiling::layout(t.sw_mode, elem_log2, t.width, t.height, levels, false) else { continue };
        let size = l.size(1);
        if !crate::gpu::cp::guest_readable(*base, size) {
            continue;
        }
        let src = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(*base) as *const u8, size as usize) };
        let mut lin = Vec::new();
        l.detile(src, 0, 0, &mut lin);
        let e = 1usize << elem_log2;
        let mut rgba = Vec::with_capacity(lin.len() / e * 4);
        for px in lin.chunks_exact(e) {
            rgba.extend_from_slice(&expand(px));
        }
        let _ = std::fs::create_dir_all(&tdir);
        let name = format!("{base:010x}_{}x{}_f{}_sw{}_l{levels}.png", t.width, t.height, t.format, t.sw_mode);
        if std::fs::write(tdir.join(name), super::png::encode(t.width, t.height, &rgba)).is_ok() {
            n += 1;
        }
    }
    n
}

/// Fallback size: up to the first s_endpgm (gfx10 0xBF810000), at most 64 KiB.
/// Writes the shader program at `a` to `<run dir>/shaders/<address>.bin`.
pub fn save_program(a: u64) -> Option<std::path::PathBuf> {
    // Standalone GPU fixtures can report a fault without setting up a run directory.
    let run_dir = crate::run_dir()?;
    // (Development checkouts only: a player's log folder is what they attach to a public report,
    // and the programs are the game's own code.)
    if crate::paths().layout != dsconfig::paths::Layout::Dev && std::env::var("DS_CAPTURE_CODE").ok().as_deref() != Some("1") {
        return None;
    }
    let size = crate::hle::libs::agc::shader_code_size(a).unwrap_or_else(|| scan_to_endpgm(a));
    if size == 0 || !crate::gpu::cp::guest_readable(a, size as u64) {
        return None;
    }
    let sdir = run_dir.join("shaders");
    let _ = std::fs::create_dir_all(&sdir);
    let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, size) };
    let path = sdir.join(format!("{a:012x}.bin"));
    std::fs::write(&path, bytes).ok().map(|_| path)
}

/// `DS_CAPTURE_INDICES=1`: a captured indexed draw's indices (`buffers/<addr>.bin`).
pub fn save_indices(a: u64, n: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DS_CAPTURE_INDICES").ok().as_deref() == Some("1")) && n > 0 && n <= 1 << 24 {
        let _ = save_buffer(a, n);
    }
}

/// Whether `n` bytes at `a` are more than was saved of that address before; notes them if so.
fn more_than_saved(saved: &mut std::collections::HashMap<u64, u64>, a: u64, n: u64) -> bool {
    let had = saved.entry(a).or_insert(0);
    let more = n > *had;
    *had = n.max(*had);
    more
}

/// Saves `n` guest bytes at `a` as `buffers/<address>.bin` in the run folder, once per address, and
/// again for more bytes of it (`DS_CAPTURE_BUFFERS`).
fn save_buffer(a: u64, n: u64) -> Option<std::path::PathBuf> {
    static SAVED: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
    if !crate::gpu::cp::guest_readable(a, n) || !more_than_saved(SAVED.lock().get_or_insert_with(Default::default), a, n) {
        return None;
    }
    let dir = crate::run_dir()?.join("buffers");
    let _ = std::fs::create_dir_all(&dir);
    let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, n as usize) };
    let path = dir.join(format!("{a:012x}.bin"));
    std::fs::write(&path, bytes).ok().map(|_| path)
}

pub(crate) fn scan_to_endpgm(a: u64) -> usize {
    for i in 0..0x4000u64 {
        if !crate::gpu::cp::guest_readable(a + 4 * i, 4) {
            return 0;
        }
        if unsafe { *(::platform::guestspace::host(((a + 4 * i)) as u64) as *const u32) } == 0xBF81_0000 {
            return 4 * (i as usize + 1);
        }
    }
    0x10000
}

fn sh_addr(cp: &Cp, lo: u32) -> u64 {
    ((cp.reg(Space::Sh, lo) as u64) << 8) | (((cp.reg(Space::Sh, lo + 1) & 0xFF) as u64) << 40)
}

/// Program, resources and user data of one hardware stage.
fn stage(cp: &Cp, out: &mut String, shaders: &mut BTreeSet<u64>, name: &str, lo: u32, rsrc: u32, user: u32) {
    let a = sh_addr(cp, lo);
    if a == 0 {
        return;
    }
    shaders.insert(a);
    let rsrc1 = cp.reg(Space::Sh, rsrc);
    let rsrc2 = cp.reg(Space::Sh, rsrc + 1);
    let n = (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32);
    let ud: Vec<String> = (0..n).map(|i| format!("{:08x}", cp.reg(Space::Sh, user + i))).collect();
    let _ = writeln!(out, "    {name} {a:#x} rsrc1 {rsrc1:#010x} rsrc2 {rsrc2:#010x} user[{n}] {}", ud.join(" "));
}

/// First records of the vertex stage's formatted buffers (vertex data).
fn vertex_data(out: &mut String, p: &super::shaders::Prepared) {
    for (i, r) in p.resources.iter().enumerate() {
        let super::shaders::Resolved::Buffer(v) = r else { continue };
        if v.stride == 0 || v.stride > 64 || v.format == 0 {
            continue;
        }
        let n = v.num_records.min(6) as u64;
        if !crate::gpu::cp::guest_readable(v.base, n * v.stride as u64) {
            continue;
        }
        let mut recs = Vec::new();
        for k in 0..n {
            let a = v.base + k * v.stride as u64;
            let words: Vec<u32> = (0..(v.stride as u64 / 4).min(4)).map(|j| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * j)) as u64) as *const u32) }).collect();
            recs.push(match v.format {
                // 32-bit float components.
                64 | 74 | 77 | 22 => format!("({})", words.iter().map(|w| format!("{}", f32::from_bits(*w))).collect::<Vec<_>>().join(", ")),
                _ => format!("[{}]", words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")),
            });
        }
        let _ = writeln!(out, "      es {i} data: {}", recs.join(" "));
    }
}

fn note_textures(map: &mut std::collections::BTreeMap<u64, super::desc::Tsharp>, p: &super::shaders::Prepared) {
    for r in p.resources.iter() {
        if let super::shaders::Resolved::Image(t) = r {
            map.entry(t.base).or_insert(*t);
        }
        if let super::shaders::Resolved::ImageTable(e) = r {
            for t in e.iter().flatten() {
                map.entry(t.base).or_insert(*t);
            }
        }
    }
}

fn f(v: u32) -> f32 {
    f32::from_bits(v)
}

/// `DS_CAPTURE_DRAWS=1` (every draw) or `=<from>-<to>` (capture events):
/// after each such draw, the pixels of its first color target and of its
/// stencil that changed (and the nonzero stencil count) are reported, and
/// the color target is written to draws/<event>_<address>.png.
pub fn draw_dumps() -> bool {
    let Some((lo, hi)) = dumps_env() else { return false };
    let next = ACTIVE.try_lock().and_then(|g| g.as_ref().map(|c| c.events + 1));
    next.is_some_and(|e| e >= lo && e <= hi)
}

/// A frame capture with a watched pixel (`capture pixel=x,y`): each draw
/// completes before its texel is read back.
pub fn watching() -> bool {
    WATCH_PIXEL.lock().is_some() && capturing()
}

/// `DS_CAPTURE_DISPATCHES=1` or `capture dispatches` (control command, from
/// then on): also dump the images each captured dispatch writes, after it
/// (dispatches/<flip>_<event>_<shader>_<image>.png, with statistics).
pub fn dispatch_dumps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    (*ON.get_or_init(|| std::env::var("DS_CAPTURE_DISPATCHES").ok().as_deref() == Some("1")) || DISPATCH_DUMPS.load(Ordering::Relaxed)) && capturing()
}

static DISPATCH_DUMPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_dispatch_dumps(on: bool) {
    DISPATCH_DUMPS.store(on, Ordering::Relaxed);
}

/// Compute shaders whose bound buffers a capture with dispatch dumps writes
/// to dispatches/ after each of their dispatches (`capture buffers=<shader>[,..]`;
/// buffers up to 64 MiB for one shader, 4 MiB each for several).
static BUFFER_DUMPS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub fn set_buffer_dumps(cs: Vec<u64>) {
    *BUFFER_DUMPS.lock() = cs;
}

fn buffer_dump_limit(cs: u64) -> Option<u64> {
    let g = BUFFER_DUMPS.lock();
    g.contains(&cs).then(|| if g.len() > 1 { 4 << 20 } else { 64 << 20 })
}

/// Images whose contents a capture with dispatch dumps writes (PNG and raw
/// texels) after each dispatch that writes them (`capture images=<hex
/// base>[,..]`); empty: every image dispatches write (PNG only).
static IMAGE_DUMPS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub fn set_image_dumps(bases: Vec<u64>) {
    *IMAGE_DUMPS.lock() = bases;
}

/// Per-draw report range set by the `capture <from>-<to>` control command
/// (overrides `DS_CAPTURE_DRAWS`).
static DRAW_RANGE: Mutex<Option<(u64, u64)>> = Mutex::new(None);

pub fn set_draw_range(r: (u64, u64)) {
    *DRAW_RANGE.lock() = Some(r);
}

/// Pixel shaders whose draws get target reports in every captured frame
/// (`capture ps=<hex>[,<hex>...]`), wherever they fall in the frame.
static DRAW_PS: Mutex<Option<Vec<u64>>> = Mutex::new(None);

pub fn set_draw_ps(list: Vec<u64>) {
    *DRAW_PS.lock() = Some(list);
}

fn ps_listed(cp: &Cp) -> bool {
    // `DS_CAPTURE_PS=<hex>[,<hex>...]`: the same list from the start (batch runs).
    static ENV: std::sync::Once = std::sync::Once::new();
    ENV.call_once(|| {
        if let Ok(v) = std::env::var("DS_CAPTURE_PS") {
            let l: Vec<u64> = v.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect();
            if !l.is_empty() && DRAW_PS.lock().is_none() {
                set_draw_ps(l);
            }
        }
    });
    DRAW_PS.lock().as_ref().is_some_and(|l| l.contains(&super::shaders::ps_addr(cp)))
}

/// Vertex programs whose draws get target reports and, with `DS_VS_DUMP`,
/// register dumps in every captured frame (`capture vs=<hex>[,<hex>...]`),
/// wherever they fall in the frame (event numbers move from run to run).
static DRAW_VS: Mutex<Option<Vec<u64>>> = Mutex::new(None);

pub fn set_draw_vs(list: Vec<u64>) {
    *DRAW_VS.lock() = Some(list);
}

fn vs_listed(cp: &Cp) -> bool {
    DRAW_VS.lock().as_ref().is_some_and(|l| l.contains(&super::shaders::ngg_addr(cp)))
}

/// Programs (pixel or compute) whose inputs a capture writes to inputs/ as they read them
/// (`capture inputs=<sel>[,..]`): the images bound for reading, PNG and raw texels (mip 0,
/// layer 0; every mip of an integer texture: a virtual texture's page table; a wide atlas as
/// each of its cached images holds it), at the first draw or dispatch of each program in the
/// frame. Targets a frame uses again for something else are gone by its end. A selector is a
/// hex address, `=<hex>` for the hash of its first 256 bytes (`emucheck`'s), or
/// `#<hex>` for its whole code hash (the shader store's).
#[derive(Default)]
struct InputSelectors {
    addresses: Vec<u64>,
    heads: Vec<u64>,
    codes: Vec<u64>,
}

impl InputSelectors {
    fn parse(list: &str) -> Self {
        let mut selectors = Self::default();
        for token in list.split([',', ';']).map(str::trim) {
            let (out, hex) = if let Some(hex) = token.strip_prefix('#') {
                (&mut selectors.codes, hex)
            } else if let Some(hex) = token.strip_prefix('=') {
                (&mut selectors.heads, hex)
            } else {
                (&mut selectors.addresses, token)
            };
            if let Ok(n) = u64::from_str_radix(hex.trim_start_matches("0x"), 16) {
                out.push(n);
            }
        }
        selectors
    }

    fn matches(&self, addr: u64, code: Option<u64>, head_matches: bool) -> bool {
        self.addresses.contains(&addr) || head_matches || code.is_some_and(|h| self.codes.contains(&h))
    }

}

static INPUTS: Mutex<InputSelectors> = Mutex::new(InputSelectors { addresses: Vec::new(), heads: Vec::new(), codes: Vec::new() });
/// Programs whose inputs the frame being captured has written.
static INPUTS_DONE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

pub fn set_input_dumps(list: &str) {
    *INPUTS.lock() = InputSelectors::parse(list);
}

fn inputs_listed(addr: u64) -> bool {
    let g = INPUTS.lock();
    let address_matches = g.addresses.contains(&addr);
    let head_matches = !address_matches && super::emucheck::starts_with_code(addr, &g.heads);
    // Whole-code hashes are needed only for this requested capture. A short
    // shared prologue can otherwise select several different material programs.
    let code = if !g.codes.is_empty() && !address_matches && !head_matches {
        super::shaders::program_code(addr).ok().map(|(_, hash)| hash)
    } else {
        None
    };
    g.matches(addr, code, head_matches)
}

/// The program of a dispatch or draw about to be captured is on the `capture inputs=` list (the
/// GPU's work up to it completes first).
pub fn wants_inputs(addr: u64) -> bool {
    CAPTURE_ON.load(Ordering::Relaxed) && inputs_listed(addr)
}

fn input_buffer_bytes(base: u64, n: u64, mirrored: bool) -> Result<Vec<u8>, String> {
    if mirrored {
        // Live slots and the main span use the same placement lookup. Never
        // back or upload a range while measuring it, or substitute guest bytes
        // when its card readback fails.
        let aligned = base & !3;
        let bias = base - aligned;
        let size = (bias + n).next_multiple_of(4);
        if !super::resident::backed_now(aligned, size) {
            return Err("mirror range is not backed".into());
        }
        let (src, _) = super::resident::mirror_buffer().ok_or("no mirror")?;
        let offset = super::resident::mirror_at(aligned);
        let (dst, mem, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_DST)?;
        let read = super::resident::one_off_now(|raw| {
            let cmd = hal::Cmd::raw(raw);
            cmd.barrier(hal::Stages::ALL, hal::Stages::TRANSFER,
                &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ)], &[]);
            cmd.copy_buffer(src, dst, &[hal::BufferCopy { src_offset: offset, dst_offset: 0, size }]);
            cmd.barrier(hal::Stages::TRANSFER, hal::Stages::HOST,
                &[hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ)], &[]);
        });
        let bytes = read.map(|_| unsafe { std::slice::from_raw_parts(ptr.add(bias as usize), n as usize) }.to_vec());
        hal::free_buffer(dst, mem);
        return bytes;
    }
    if !super::cp::guest_readable(base, n) {
        return Err("guest range is not readable".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(base) as *const u8, n as usize) }.to_vec())
}

fn input_buffer_len(base: u64, declared: u64) -> Option<u64> {
    if declared == 0 || declared > 128 << 20 || !super::cp::guest_readable(base, 1) {
        return None;
    }
    if super::cp::guest_readable(base, declared) {
        return Some(declared);
    }
    // Whole-prefix readability is monotone: stop at the first hole rather
    // than touching the declared tail or skipping over an unreadable range.
    let (mut readable, mut unreadable) = (1, declared);
    while unreadable - readable > 1 {
        let mid = readable + (unreadable - readable) / 2;
        if super::cp::guest_readable(base, mid) {
            readable = mid;
        } else {
            unreadable = mid;
        }
    }
    Some(readable)
}

fn write_input_buffer(dir: &std::path::Path, name: &str, base: u64, declared: u64, saved: u64, mirrored: bool) -> Result<String, String> {
    let guest = input_buffer_bytes(base, saved, false)?;
    let lengths = format!("declared {declared} saved {saved} bytes");
    if mirrored {
        let guest_name = name.replace(".bin", "_guest.bin");
        std::fs::write(dir.join(&guest_name), &guest).map_err(|e| e.to_string())?;
        let bytes = input_buffer_bytes(base, saved, true)?;
        let different = bytes.iter().zip(&guest).filter(|(a, b)| a != b).count();
        std::fs::write(dir.join(name), bytes).map_err(|e| e.to_string())?;
        Ok(format!("{lengths}; guest beside it: {guest_name}; {different}/{saved} bytes differ"))
    } else {
        std::fs::write(dir.join(name), guest).map_err(|e| e.to_string())?;
        Ok(lengths)
    }
}

/// An array `dump_inputs` saves whole: more than the 8 layers saved one by one, 4 Mi texels at most.
fn small_array(ty: u32, width: u32, height: u32, depth: u32) -> bool {
    ty == 13 && depth > 8 && width as u64 * height as u64 * depth as u64 <= 4 << 20
}

fn dump_inputs(flip: u64, event: u64, addr: u64, p: &super::shaders::Prepared, s: &mut String) {
    if !super::exec::enabled() || !inputs_listed(addr) {
        return;
    }
    let mut done = INPUTS_DONE.lock();
    if done.contains(&(flip, addr)) {
        return;
    }
    done.push((flip, addr));
    let Some(dir) = crate::run_dir().map(|d| d.join("inputs")) else { return };
    let _ = std::fs::create_dir_all(&dir);
    // (With `DS_DUMP` on this program: the registers its last dispatch dumped.)
    if super::shaders::dump_for(addr).is_some() {
        let bytes: Vec<u8> = super::exec::debug_dump(false).iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(dir.join(format!("{flip}_{event:04}_regs.bin")), bytes);
    }
    for (i, r) in p.resources.iter().enumerate() {
        // (Buffers as the program found or left them, for lists as the images name them: a
        // visibility buffer's cluster numbers.)
        if let super::shaders::Resolved::Buffer(v) = r {
            if let Some(declared) = v.byte_size() {
                let name = format!("{flip}_{event:04}_{i:02}_{:010x}_s{}.bin", v.base, v.stride);
                let Some(saved) = input_buffer_len(v.base, declared) else {
                    let _ = writeln!(s, "      input: {name} not saved; declared {declared} saved 0 bytes; no verified prefix or over 128 MiB; V# {:08x?}", v.raw);
                    continue;
                };
                // Classification belongs to the original view, not to a shorter export.
                let mirrored = super::fe2::on() && super::fe2::placed(v.base, declared);
                let source = if mirrored { "fe2 mirror" } else { "guest memory" };
                let result = write_input_buffer(&dir, &name, v.base, declared, saved, mirrored);
                match result {
                    Ok(note) => { let _ = writeln!(s, "      input: {name} from {source}; {note}; V# {:08x?}", v.raw); }
                    Err(e) => { let _ = writeln!(s, "      input: {name} from {source}; declared {declared} saved 0 bytes; verified prefix {saved}; failed: {e}; V# {:08x?}", v.raw); }
                }
            }
            continue;
        }
        let super::shaders::Resolved::Image(t) = r else { continue };
        // (A shadow map's page pool takes minutes; a texture atlas once a frame.)
        if t.width > 12288 || p.tr.plan.resources[i].written || (t.width > 4096 && done.contains(&(flip, t.base))) {
            continue;
        }
        if t.width > 4096 {
            done.push((flip, t.base));
            for (n, data) in super::images::with(|im| im.raw_incarnations(t.base)) {
                let _ = std::fs::write(dir.join(format!("{flip}_{event:04}_{i:02}_{:010x}_at_{n}.raw", t.base)), data);
            }
        }
        let name = format!("{flip}_{event:04}_{i:02}_{:010x}_f{}", t.base, t.format);
        // (An array's layers, as the view names them: a temporal upscaler's history is one of a
        // few, another each frame.)
        if matches!(t.ty, 13) && t.depth <= 8 {
            for l in t.base_array as u32..t.depth as u32 {
                match super::images::with(|im| im.snapshot_layer(t, l)) {
                    Ok((k, raw)) => {
                        let _ = std::fs::write(dir.join(format!("{name}_l{l}_{}x{}x{}.raw", k.width, k.height, super::images::texel_bytes(k.format))), raw);
                        let _ = writeln!(s, "      input: {name}_l{l} from its {}-layer {}-level {:?} image", k.layers, k.levels, k.format);
                    }
                    Err(e) => {
                        let _ = writeln!(s, "      input: {name}_l{l} failed: {e}");
                    }
                }
            }
            continue;
        }
        // (An array of many small pictures in one file, layer after layer: a light's map of shadow
        // tiles is one of 256.)
        if small_array(t.ty, t.width, t.height, t.depth) {
            let layers: Result<Vec<_>, String> = super::images::with(|im| (t.base_array as u32..t.depth as u32).map(|l| im.snapshot_layer(t, l)).collect());
            match layers {
                Ok(all) if !all.is_empty() => {
                    let k = &all[0].0;
                    let _ = std::fs::write(dir.join(format!("{name}_a{}_{}x{}x{}.raw", all.len(), k.width, k.height, super::images::texel_bytes(k.format))), all.iter().flat_map(|(_, raw)| raw.iter().copied()).collect::<Vec<u8>>());
                    let _ = writeln!(s, "      input: {name} from all {} layers of its {:?} image", all.len(), k.format);
                }
                Ok(_) => {}
                Err(e) => {
                    let _ = writeln!(s, "      input: {name} failed: {e}");
                }
            }
            continue;
        }
        // (A volume whole: light and fog differ by slice.)
        if t.ty == 10 {
            match super::images::with(|im| im.snapshot_volume(t)) {
                Ok((k, raw)) => {
                    let _ = std::fs::write(dir.join(format!("{name}_v{}_{}x{}x{}.raw", k.layers, k.width, k.height, super::images::texel_bytes(k.format))), raw);
                    let _ = writeln!(s, "      input: {name} from its {}x{}x{} {:?} volume", k.width, k.height, k.layers, k.format);
                }
                Err(e) => {
                    let _ = writeln!(s, "      input: {name} failed: {e}");
                }
            }
            continue;
        }
        if let Ok((raw, w, h, texel)) = super::images::with(|im| im.snapshot_raw(t)) {
            let _ = std::fs::write(dir.join(format!("{name}_{w}x{h}x{texel}.raw")), raw);
        }
        for l in (1..=t.last_level).filter(|_| matches!(t.format, 5 | 11 | 20 | 36 | 71)) {
            if let Ok((raw, w, h, texel)) = super::images::with(|im| im.snapshot_raw_level(t, l)) {
                let _ = std::fs::write(dir.join(format!("{name}_m{l}_{w}x{h}x{texel}.raw")), raw);
            }
        }
        let note = match super::images::with(|im| im.snapshot(t)) {
            Ok((rgba, w, h, stats)) => {
                let _ = std::fs::write(dir.join(format!("{name}.png")), super::png::encode(w, h, &rgba));
                stats.map(|x| format!(" ({x})")).unwrap_or_default()
            }
            Err(e) => format!(" failed: {e}"),
        };
        let _ = writeln!(s, "      input: {name}{note}");
    }
}

/// A draw on the `capture ps=` / `vs=` lists while a frame is captured: its
/// report reads its targets (and vertex dumps) after it, so it completes
/// first.
pub fn listed_draw(cp: &Cp) -> bool {
    CAPTURE_ON.load(Ordering::Relaxed) && (ps_listed(cp) || vs_listed(cp) || inputs_listed(super::shaders::ps_addr(cp)))
}

/// `vs_dump` for the vertex program at `addr`: also while a frame is
/// captured when the program is on the `capture vs=` list.
pub fn vs_dump_for(addr: u64) -> Option<(u32, u32, u32)> {
    let v = vs_dump_env()?;
    (draw_dumps() || (CAPTURE_ON.load(Ordering::Relaxed) && DRAW_VS.lock().as_ref().is_some_and(|l| l.contains(&addr)))).then_some(v)
}

fn dumps_env() -> Option<(u64, u64)> {
    if let Some(r) = *DRAW_RANGE.lock() {
        return Some(r);
    }
    static ON: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("DS_CAPTURE_DRAWS").ok()?;
        if v == "1" {
            return Some((0, u64::MAX));
        }
        let (a, b) = v.split_once('-')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    })
}

/// `DS_VS_DUMP=<first vertex index>[:<instance>[:<instances>]]` with
/// per-draw reports (`DS_CAPTURE_DRAWS=<from>-<to>`): the vertex shaders of
/// those draws store their registers at their position export for 8192
/// vertex indices from the first one (instance 0 unless given); with an
/// instance count n above 1 the 8192 slots go to n instances from the given
/// one, 8192 / n vertex indices each (`0:0:8192`: vertex 0 of 8192
/// instances). `DS_VS_DUMP_PC=<hex>`: after that instruction instead (any
/// vertex program with an instruction there). The report writes each dumped
/// vertex's exported position to draws/<event>_vs.txt (at the export) and
/// all registers to draws/<event>_vs.bin (per vertex: instance, vertex
/// index, then `DUMP_STRIDE` dwords: VGPRs, SGPRs at 256, SCC at 384).
pub fn vs_dump() -> Option<(u32, u32, u32)> {
    let v = vs_dump_env()?;
    draw_dumps().then_some(v)
}

/// `DS_VS_DUMP` parsed (whether or not a draw is being dumped now: the
/// report runs while the capture's lock is held, which `draw_dumps` tries).
fn vs_dump_env() -> Option<(u32, u32, u32)> {
    static V: std::sync::OnceLock<Option<(u32, u32, u32)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let s = std::env::var("DS_VS_DUMP").ok()?;
        let mut it = s.split(':');
        let first = it.next()?.trim().parse().ok()?;
        let inst = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0);
        let count = it.next().and_then(|x| x.trim().parse::<u32>().ok()).unwrap_or(1);
        // `:pos`: positions only (64 vertex slots per instance, up to 16384
        // instances; draws/<event>_pos.txt).
        let pos = it.next().is_some_and(|x| x.trim() == "pos");
        let count = if pos {
            count.clamp(1, rdna::translate::DUMP_DWORDS / 4 / rdna::translate::DUMP_POS_VERTICES) | rdna::translate::DUMP_POS
        } else {
            count.clamp(1, rdna::translate::DUMP_DWORDS / rdna::translate::DUMP_STRIDE)
        };
        Some((first, inst, count))
    })
}

/// `DS_VS_DUMP_PC`, when set: the instruction vertex dumps follow.
pub fn vs_dump_pc() -> Option<u32> {
    static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| u32::from_str_radix(std::env::var("DS_VS_DUMP_PC").ok()?.trim().trim_start_matches("0x"), 16).ok())
}

fn vs_dump_report(cp: &Cp, event: u64) -> Option<String> {
    let (first, inst0, count) = vs_dump_env()?;
    if count & rdna::translate::DUMP_POS != 0 {
        // Positions only: slots of four dwords, 64 per instance; empty ones zero.
        let regs = super::exec::debug_dump(true);
        let per = rdna::translate::DUMP_POS_VERTICES as usize;
        let mut out = String::new();
        let mut n = 0;
        for (slot, p) in regs.chunks_exact(4).enumerate() {
            if p.iter().all(|&w| w == 0) {
                continue;
            }
            n += 1;
            let f: Vec<f32> = p.iter().map(|&w| f32::from_bits(w)).collect();
            let _ = writeln!(out, "{} {} {} {} {} {}", inst0 as usize + slot / per, first as usize + slot % per, f[0], f[1], f[2], f[3]);
        }
        if n == 0 {
            return None;
        }
        let dir = crate::run_dir()?.join("draws");
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(format!("{event:04}_pos.txt")), out);
        return Some(format!("{n} vertex positions dumped"));
    }
    let per = (rdna::translate::DUMP_DWORDS / rdna::translate::DUMP_STRIDE / count) as usize;
    let addr = super::shaders::ngg_addr(cp);
    let (insts, _) = super::shaders::program(addr).ok()?;
    let exp = super::shaders::pos_export(&insts)?;
    let at_export = vs_dump_pc().is_none_or(|pc| pc == exp.pc || !insts.iter().any(|i| i.pc == pc));
    let regs = super::exec::debug_dump(true);
    let stride = rdna::translate::DUMP_STRIDE as usize;
    let mut out = String::new();
    let mut bin: Vec<u8> = Vec::new();
    let mut n = 0;
    for (slot, r) in regs.chunks_exact(stride).enumerate() {
        if r[385] == 0 {
            continue;
        }
        n += 1;
        let (inst, vtx) = (inst0 as usize + slot / per, first as usize + slot % per);
        if at_export {
            let pos: Vec<String> = (0..4).map(|k| format!("{}", f32::from_bits(r[exp.exp_src(k) as usize]))).collect();
            let _ = writeln!(out, "{inst} {vtx} {}", pos.join(" "));
        }
        bin.extend_from_slice(&(inst as u32).to_le_bytes());
        bin.extend_from_slice(&(vtx as u32).to_le_bytes());
        for w in r {
            bin.extend_from_slice(&w.to_le_bytes());
        }
    }
    let dir = crate::run_dir()?.join("draws");
    let _ = std::fs::create_dir_all(&dir);
    if at_export {
        let _ = std::fs::write(dir.join(format!("{event:04}_vs.txt")), out);
    }
    let _ = std::fs::write(dir.join(format!("{event:04}_vs.bin")), bin);
    let pc = if at_export { exp.pc } else { vs_dump_pc().unwrap_or(exp.pc) };
    Some(format!("vs {addr:#x}: {n} vertices dumped (registers after {pc:#x}{})", if at_export { ", the position export" } else { "" }))
}

/// Pixel whose cb0 value per-draw reports follow (`capture ... pixel=x,y`),
/// in the presented image's coordinates (`DISPLAY`).
static WATCH_PIXEL: Mutex<Option<(u32, u32)>> = Mutex::new(None);

/// Size of the presented image (width << 32 | height), noted at each flip:
/// a watched pixel is scaled to images of other sizes.
static DISPLAY: AtomicU64 = AtomicU64::new(0);

pub fn note_display_size(w: u32, h: u32) {
    DISPLAY.store((w as u64) << 32 | h as u64, Ordering::Relaxed);
}

/// The watched pixel's position in a `w` x `h` image.
fn scaled(x: u32, y: u32, w: u32, h: u32) -> (u32, u32) {
    let d = DISPLAY.load(Ordering::Relaxed);
    let (dw, dh) = ((d >> 32) as u32, d as u32);
    if dw == 0 || dh == 0 || (w == dw && h == dh) {
        return (x, y);
    }
    ((x as u64 * w as u64 / dw as u64) as u32, (y as u64 * h as u64 / dh as u64) as u32)
}

/// Hex of a texel, with the channels of 8-byte (four f16) and 16-byte (four
/// f32) texels decoded.
fn texel_hex(b: &[u8]) -> String {
    let h = b.iter().rev().map(|x| format!("{x:02x}")).collect::<String>();
    let dec: Option<Vec<f32>> = match b.len() {
        8 => Some(b.chunks_exact(2).map(|c| super::images::half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        16 => Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        _ => None,
    };
    match dec {
        Some(v) => format!("{h} ({})", v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", ")),
        None => h,
    }
}

/// The watched pixel of an image a dispatch bound, against its value at the
/// same pixel after the previous dispatch of this capture that bound it:
/// " px(x,y) before -> after" (None when unchanged and `only_changes`; the
/// first sighting in a capture says so instead of naming a before-value).
fn watch_image(t: &super::desc::Tsharp, x: u32, y: u32, only_changes: bool) -> Option<String> {
    let (sx, sy) = scaled(x, y, t.width, t.height);
    let (now, w, h, fmt) = super::images::with(|im| im.texel_of(t, sx, sy)).ok()?;
    match previous_texel(t.base, sx, sy, &now) {
        Some(b) if b != now => Some(format!(" px({sx},{sy}) of {w}x{h} {fmt:?} {} -> {}", texel_hex(&b), texel_hex(&now))),
        Some(_) if only_changes => None,
        Some(_) => Some(format!(" px({sx},{sy}) unchanged {}", texel_hex(&now))),
        None => Some(format!(" px({sx},{sy}) of {w}x{h} {fmt:?} {} (first seen in this capture)", texel_hex(&now))),
    }
}

/// Remembers `now` as the texel at (`base`, `x`, `y`) and returns the one
/// remembered before, if this capture saw that pixel of that image already.
fn previous_texel(base: u64, x: u32, y: u32, now: &[u8]) -> Option<Vec<u8>> {
    LAST_PIXEL.lock().get_or_insert_with(Default::default).insert((base, x, y), now.to_vec())
}

/// Forgets the remembered texels: a new capture, or another watched pixel,
/// compares only with what it saw itself.
fn watch_reset() {
    *LAST_PIXEL.lock() = None;
}

pub fn set_watch_pixel(p: Option<(u32, u32)>) {
    *WATCH_PIXEL.lock() = p;
    watch_reset();
    *WATCH_TEXELS.lock() = None;
}

/// Watched-pixel value per (image base, pixel) seen by the current capture's dispatches.
static LAST_PIXEL: Mutex<Option<std::collections::HashMap<(u64, u32, u32), Vec<u8>>>> = Mutex::new(None);

/// Previous contents of dumped images (changed-pixel counts).
static LAST_DUMP: Mutex<Option<std::collections::HashMap<(u64, bool), Vec<u8>>>> = Mutex::new(None);

fn changed(key: (u64, bool), raw: &[u8], texel: usize) -> Option<usize> {
    let mut g = LAST_DUMP.lock();
    let m = g.get_or_insert_with(Default::default);
    let n = m.get(&key).filter(|p| p.len() == raw.len()).map(|p| p.chunks_exact(texel).zip(raw.chunks_exact(texel)).filter(|(a, b)| a != b).count());
    m.insert(key, raw.to_vec());
    n
}

/// The watched pixel's color-target-0 texel and depth after the previous
/// draws that wrote them (watch-only captures).
static WATCH_TEXELS: Mutex<Option<std::collections::HashMap<(u64, bool), Vec<u8>>>> = Mutex::new(None);

/// `capture pixel=<x>,<y>` without a draw range: the draws that change the
/// watched pixel of their color target 0 or depth, with the values, from a
/// one-texel read back after each draw (whole-target dumps of a frame's
/// thousands of draws take far too long).
fn watch_texels(cp: &Cp, x: u32, y: u32) -> Option<String> {
    let hex = |b: &[u8]| b.iter().rev().map(|v| format!("{v:02x}")).collect::<String>();
    let mut out = Vec::new();
    let mut note = |key: (u64, bool), now: Vec<u8>, what: String| {
        let mut g = WATCH_TEXELS.lock();
        let before = g.get_or_insert_with(Default::default).insert(key, now.clone());
        if before.as_ref() != Some(&now) {
            out.push(match before {
                Some(b) => format!("{what} {} -> {}", hex(&b), hex(&now)),
                None => format!("{what} {}", hex(&now)),
            });
        }
    };
    let mut failed = Vec::new();
    for slot in 0..8 {
        let s = match super::exec::color_surface(cp, slot) {
            Ok(Some(s)) => s,
            Ok(None) => continue,
            Err(e) => {
                failed.push(format!("cb{slot} not read: {e}"));
                continue;
            }
        };
        let (x, y) = scaled(x, y, s.width, s.height);
        if x < s.width && y < s.height {
            match super::images::with(|im| -> Result<(Vec<u8>, hal::Format), String> {
                let t = im.target(&s)?;
                Ok((im.read_back_texel(t.image, t.key.format, super::hal::Aspects::COLOR, x, y)?, t.key.format))
            }) {
                Ok((raw, fmt)) => note((s.base, false), raw, format!("cb{slot} {:#x} {}x{} {fmt:?} px({x},{y})", s.base, s.width, s.height)),
                Err(e) => failed.push(format!("cb{slot} {:#x} not read: {e}", s.base)),
            }
        }
    }
    if let Some(d) = super::exec::depth_surface(cp).filter(|d| super::images::aspects(d.format).contains(super::hal::Aspects::DEPTH)) {
        let (x, y) = scaled(x, y, d.width, d.height);
        if x < d.width && y < d.height {
            match super::images::with(|im| -> Result<Vec<u8>, String> {
                let t = im.target(&d)?;
                im.read_back_texel(t.image, t.key.format, super::hal::Aspects::DEPTH, x, y)
            }) {
                Ok(raw) => {
                    let z = (raw.len() == 4).then(|| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                    note((d.base, true), raw, format!("depth {:#x} z({x},{y}){}", d.base, z.map(|z| format!(" = {z}")).unwrap_or_default()));
                }
                Err(e) => failed.push(format!("depth {:#x} not read: {e}", d.base)),
            }
        }
    }
    out.append(&mut failed);
    (!out.is_empty()).then(|| out.join("; "))
}

fn dump_draw_target(cp: &Cp, event: u64) -> Option<String> {
    let listed = ps_listed(cp);
    if dumps_env().is_none() && !listed {
        if let Some((x, y)) = *WATCH_PIXEL.lock() {
            return watch_texels(cp, x, y);
        }
    }
    let (lo, hi) = match dumps_env() {
        Some(r) => r,
        None if listed => (u64::MAX, u64::MAX),
        None => return None,
    };
    if !listed && (event < lo || event > hi) {
        return None;
    }
    let mut out = Vec::new();
    if let Some(s) = super::exec::color_surface(cp, 0).ok().flatten() {
        let dir = crate::run_dir()?.join("draws");
        let _ = std::fs::create_dir_all(&dir);
        let r = super::images::with(|im| -> Result<(Vec<u8>, u32, u32, hal::Format), String> {
            let t = im.target(&s)?;
            let raw = im.read_back(t.image, t.key.format, t.key.width, t.key.height)?;
            Ok((raw, t.key.width, t.key.height, t.key.format))
        });
        match r {
            Ok((raw, w, h, format)) => {
                let texel = (raw.len() / (w as usize * h as usize).max(1)).max(1);
                // The watched pixel before and after this draw.
                let watch = (*WATCH_PIXEL.lock()).filter(|&(x, y)| x < w && y < h).map(|(x, y)| {
                    let o = (y as usize * w as usize + x as usize) * texel;
                    let before = LAST_DUMP.lock().as_ref().and_then(|m| m.get(&(s.base, false)).and_then(|p| p.get(o..o + texel).map(|b| b.to_vec())));
                    (x, y, before, raw[o..o + texel].to_vec())
                });
                let ch = changed((s.base, false), &raw, texel).map(|n| format!("{n} px changed")).unwrap_or_else(|| "first dump".into());
                let hex = |b: &[u8]| b.iter().rev().map(|x| format!("{x:02x}")).collect::<String>();
                let ch = match watch {
                    Some((x, y, Some(b), a)) if b != a => format!("{ch}; px({x},{y}) {} -> {}", hex(&b), hex(&a)),
                    Some((x, y, None, a)) => format!("{ch}; px({x},{y}) {}", hex(&a)),
                    _ => ch,
                };
                let ch = match (listed, super::images::float_stats(format, &raw)) {
                    (true, Some(st)) => format!("{ch}; {st}"),
                    _ => ch,
                };
                let name = format!("{event:04}_{:010x}.png", s.base);
                // PNGs only on request (DS_CAPTURE_DRAWS_PNG=1): a range of
                // full-size targets is gigabytes.
                static PNG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let png = *PNG.get_or_init(|| std::env::var("DS_CAPTURE_DRAWS_PNG").ok().as_deref() == Some("1")) || lo == 0;
                if png {
                    if let Some(rgba) = super::images::to_rgba8(format, &raw) {
                        let _ = std::fs::write(dir.join(&name), super::png::encode(w, h, &rgba));
                    }
                }
                out.push(format!("cb0 {name} ({ch})"));
            }
            Err(e) => out.push(format!("cb0 dump failed: {e}")),
        }
    }
    // The other colour targets of the draw, as pictures (DS_CAPTURE_DRAWS_CBS=1): a material's
    // properties are spread over them, and later passes may take their memory before the frame ends.
    if std::env::var("DS_CAPTURE_DRAWS_CBS").ok().as_deref() == Some("1") {
        for slot in 1..8 {
            let Some(s) = super::exec::color_surface(cp, slot).ok().flatten() else { continue };
            let r = super::images::with(|im| -> Result<(Vec<u8>, u32, u32, hal::Format), String> {
                let t = im.target(&s)?;
                let raw = im.read_back(t.image, t.key.format, t.key.width, t.key.height)?;
                Ok((raw, t.key.width, t.key.height, t.key.format))
            });
            match r {
                Ok((raw, w, h, format)) => {
                    let texel = (raw.len() / (w as usize * h as usize).max(1)).max(1);
                    let ch = changed((s.base, false), &raw, texel).map(|n| format!("{n} px changed")).unwrap_or_else(|| "first dump".into());
                    let name = format!("{event:04}_cb{slot}_{:010x}.png", s.base);
                    if let (Some(dir), Some(rgba)) = (crate::run_dir(), super::images::to_rgba8(format, &raw)) {
                        let _ = std::fs::write(dir.join("draws").join(&name), super::png::encode(w, h, &rgba));
                    }
                    out.push(format!("cb{slot} {name} ({ch})"));
                }
                Err(e) => out.push(format!("cb{slot} dump failed: {e}")),
            }
        }
    }
    if let Some(d) = super::exec::depth_surface(cp).filter(|d| super::images::aspects(d.format).contains(super::hal::Aspects::DEPTH)) {
        let r = super::images::with(|im| -> Result<Vec<u8>, String> {
            let t = im.target(&d)?;
            im.read_back_aspect(t.image, t.key.format, super::hal::Aspects::DEPTH, t.key.width, t.key.height)
        });
        match r {
            Ok(raw) => {
                let texel = (raw.len() / (d.width as usize * d.height as usize).max(1)).max(1);
                // The watched pixel's depth before and after this draw.
                let watch = (*WATCH_PIXEL.lock()).filter(|&(x, y)| x < d.width && y < d.height && texel == 4).map(|(x, y)| {
                    let o = (y as usize * d.width as usize + x as usize) * 4;
                    let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let before = LAST_DUMP.lock().as_ref().and_then(|m| m.get(&(d.base, false)).and_then(|p| p.get(o..o + 4).map(f)));
                    (x, y, before, f(&raw[o..o + 4]))
                });
                let ch = changed((d.base, false), &raw, texel).map(|n| format!("{n} changed")).unwrap_or_else(|| "first dump".into());
                let ch = match watch {
                    Some((x, y, Some(b), a)) if b != a => format!("{ch}; z({x},{y}) {b} -> {a}"),
                    Some((x, y, None, a)) => format!("{ch}; z({x},{y}) {a}"),
                    _ => ch,
                };
                // 32-bit depth: how many texels hold exactly 1.0 (a cleared far plane), the
                // range, and the top-middle texel's bits; with DS_CAPTURE_DRAWS_PNG the raw
                // floats as draws/<event>_<base>_depth.f32.
                let ch = if texel == 4 {
                    let zs = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    let (mut ones, mut lo, mut hi) = (0usize, f32::INFINITY, f32::NEG_INFINITY);
                    for z in zs {
                        ones += (z == 1.0) as usize;
                        lo = lo.min(z);
                        hi = hi.max(z);
                    }
                    let o = (d.width as usize / 2) * 4 + (d.height as usize / 10) * d.width as usize * 4;
                    let top = raw.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(0);
                    if std::env::var("DS_CAPTURE_DRAWS_PNG").ok().as_deref() == Some("1") {
                        if let Some(dir) = crate::run_dir().map(|r| r.join("draws")) {
                            let _ = std::fs::write(dir.join(format!("{event:04}_{:010x}_depth.f32", d.base)), &raw);
                        }
                    }
                    format!("{ch}; z == 1.0 at {ones} px, z {lo}..{hi}, top-middle {top:#010x}")
                } else {
                    ch
                };
                out.push(format!("depth {ch}"));
            }
            Err(e) => out.push(format!("depth dump failed: {e}")),
        }
    }
    if let Some(d) = super::exec::depth_surface(cp).filter(|d| super::images::has_stencil(d.format)) {
        let r = super::images::with(|im| -> Result<Vec<u8>, String> {
            let t = im.target(&d)?;
            im.read_back_aspect(t.image, t.key.format, super::hal::Aspects::STENCIL, t.key.width, t.key.height)
        });
        match r {
            Ok(raw) => {
                let nz = raw.iter().filter(|&&v| v != 0).count();
                let ch = changed((d.base, true), &raw, 1).map(|n| format!(", {n} changed")).unwrap_or_default();
                out.push(format!("stencil {nz} nonzero{ch}"));
                if std::env::var("DS_CAPTURE_DRAWS_PNG").ok().as_deref() == Some("1") {
                    if let Some(dir) = crate::run_dir().map(|r| r.join("draws")) {
                        let gray: Vec<u8> = raw.iter().flat_map(|&v| [v, v, v, 255]).collect();
                        let _ = std::fs::write(dir.join(format!("{event:04}_{:010x}_stencil.png", d.base)), super::png::encode(d.width, d.height, &gray));
                    }
                }
            }
            Err(e) => out.push(format!("stencil dump failed: {e}")),
        }
    }
    (!out.is_empty()).then(|| out.join("; "))
}

/// Records one draw (`what` names the packet and its arguments).
fn regs_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CAPTURE_REGS").is_ok_and(|v| v == "1"))
}

/// The id of the draw's register state in `c.regsets` (added when new): nonzero context
/// (0x28000+), SH (0xB000+) and UCONFIG (0x30000+) registers by byte address.
fn regset(c: &mut Capture, cp: &Cp) -> usize {
    let mut words: Vec<(u32, u32)> = Vec::new();
    for (space, base, n) in [(Space::Ctx, 0x28000u32, 0x2000u32), (Space::Sh, 0xB000, 0x400), (Space::Uc, 0x30000, 0x4000)] {
        for i in 0..n {
            let v = cp.reg(space, i);
            if v != 0 {
                words.push((base + 4 * i, v));
            }
        }
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&words, &mut h);
    let key = std::hash::Hasher::finish(&h);
    if let Some(&id) = c.regset_ids.get(&key) {
        return id;
    }
    let id = c.regsets.len();
    let mut t = format!("regset {id} ({} registers)\n", words.len());
    for (a, v) in words {
        let _ = writeln!(t, "  {a:#07x} {v:#010x}");
    }
    c.regsets.push(t);
    c.regset_ids.insert(key, id);
    id
}

pub fn draw(cp: &Cp, what: &str) {
    let mut g = ACTIVE.lock();
    let Some(c) = g.as_mut() else { return };
    c.events += 1;
    let begun = std::time::Instant::now();
    let mut s = String::new();
    let ctx = |a: u32| cp.reg(Space::Ctx, (a - 0x28000) / 4);
    let _ = writeln!(
        s,
        "draw #{} [{}] {what} prim {} stages {:#x} ge_cntl {:#x} -> {}",
        c.events,
        cp.name,
        cp.reg(Space::Uc, 0x242),
        ctx(0x28B54),
        cp.reg(Space::Uc, 0x25B),
        cp.last_draw
    );
    let _ = writeln!(s, "  packet address {:#x}", cp.packet_address());
    if regs_env() {
        let id = regset(c, cp);
        let _ = writeln!(s, "  regset {id}");
    }
    if dumps_env().is_some() || ps_listed(cp) || vs_listed(cp) || WATCH_PIXEL.lock().is_some() {
        if let Some(n) = dump_draw_target(cp, c.events) {
            let _ = writeln!(s, "    target after draw: {n}");
        }
        if std::env::var("DS_VS_DUMP").is_ok() {
            if let Some(n) = vs_dump_report(cp, c.events) {
                let _ = writeln!(s, "    {n}");
            }
        }
    }
    // NGG primitive shaders: program in the ES registers, resources and user
    // data in the GS ones (gfx10.3 register database: RSRC1/2_GS 0x8A/0x8B,
    // USER_DATA_GS_0 0x8C).
    for (name, lo, rsrc, user) in [("ps", 0x08, 0x0A, 0x0C), ("vs", 0x48, 0x4A, 0x4C), ("gs", 0x88, 0x8A, 0x8C), ("es", 0xC8, 0x8A, 0x8C), ("hs", 0x108, 0x10A, 0x10C), ("ls", 0x148, 0x14A, 0x14C)] {
        stage(cp, &mut s, &mut c.shaders, name, lo, rsrc, user);
    }
    if let Some(d) = super::exec::depth_surface(cp) { c.targets.insert(d.base); }
    let mask = ctx(0x28238);
    for i in 0..8u32 {
        let info = ctx(0x28C70 + 0x3C * i);
        if (info >> 2) & 0x1F == 0 || (mask >> (4 * i)) & 0xF == 0 {
            continue;
        }
        let base = ((ctx(0x28C60 + 0x3C * i) as u64) << 8) | ((ctx(0x28E40 + 4 * i) as u64 & 0xFF) << 40);
        c.targets.insert(base);
        let a2 = ctx(0x28EC0 + 4 * i);
        let a3 = ctx(0x28EE0 + 4 * i);
        // Metadata: DCC (INFO bit 28) and CMASK surfaces, fast-clear color.
        let dcc = ((ctx(0x28C94 + 0x3C * i) as u64) << 8) | ((ctx(0x28EA0 + 4 * i) as u64 & 0xFF) << 40);
        let cmask = ((ctx(0x28C7C + 0x3C * i) as u64) << 8) | ((ctx(0x28E60 + 4 * i) as u64 & 0xFF) << 40);
        let _ = writeln!(
            s,
            "    cb{i} {base:#x} info {info:#010x} view {:#x} attrib {:#x} {}x{} sw_mode {} type {} mask {:x} dcc {dcc:#x} ctl {:#x} cmask {cmask:#x} clear {:#x} {:#x}",
            ctx(0x28C6C + 0x3C * i),
            ctx(0x28C74 + 0x3C * i),
            ((a2 >> 14) & 0x3FFF) + 1,
            (a2 & 0x3FFF) + 1,
            (a3 >> 14) & 0x1F,
            (a3 >> 24) & 3,
            (mask >> (4 * i)) & 0xF,
            ctx(0x28C78 + 0x3C * i),
            ctx(0x28C8C + 0x3C * i),
            ctx(0x28C90 + 0x3C * i)
        );
    }
    // Depth state: DB_DEPTH_CONTROL (stencil, z test, z write, zfunc), the
    // depth clear value, PA_SU_SC_MODE_CNTL polygon offset enables and the
    // PA_SU_POLY_OFFSET registers (DB_FMT_CNTL, clamp, front/back scale and
    // offset).
    let f = |a: u32| f32::from_bits(ctx(a));
    let dctl = ctx(0x28800);
    let _ = writeln!(
        s,
        "    depth control {dctl:#x} (z test {} write {} func {}, stencil {}), clear {}, poly offset {}{} fmt {:#x} clamp {} front {} x16 + {} back {} x16 + {}",
        (dctl >> 1) & 1,
        (dctl >> 2) & 1,
        (dctl >> 4) & 7,
        dctl & 1,
        f(0x2802C),
        if ctx(0x28814) & (1 << 11) != 0 { "front" } else { "" },
        if ctx(0x28814) & (1 << 12) != 0 { " back" } else { "" },
        ctx(0x28B78),
        f(0x28B7C),
        f(0x28B80),
        f(0x28B84),
        f(0x28B88),
        f(0x28B8C)
    );
    // (A mesh stage only where the draw takes one: point and line lists, `exec::draw::mesh_vpp`.)
    let prim = cp.reg(Space::Uc, 0x242);
    let es = if super::shaders::merged_lines(cp, prim) { super::shaders::with_merged_lines(|| super::shaders::prepare_ngg(cp)) } else if super::exec::draw::mesh_vpp(prim, super::shaders::draws_fused(cp)).is_some() { super::shaders::prepare_ngg(cp) } else { super::shaders::without_mesh(|| super::shaders::prepare_ngg(cp)) };
    for (name, r) in [("es", es), ("ps", super::shaders::prepare_ps(cp))] {
        match r {
            Ok(p) => {
                for l in super::shaders::describe_resources(&p) {
                    let _ = writeln!(s, "      {name} {l}");
                }
                if super::exec::enabled() {
                    let tables = dumps_env().is_some_and(|(a, b)| table_images() && (a..=b).contains(&c.events));
                    for r in p.resources.iter() {
                        if let (super::shaders::Resolved::ImageTable(e), true) = (r, tables) {
                            for t in e.iter().flatten() {
                                let d = super::images::with(|im| {
                                    let guest = c.looked_at.text(*t, c.events, || im.describe_guest(t));
                                    let card = c.read_back.text(*t, c.events, || im.gpu_zero_stats(t).map_or(String::new(), |z| format!("; {z}")));
                                    im.describe_cached(t) + &guest + &card
                                });
                                let _ = writeln!(s, "      {name} table image {:#x} {}x{} f{} levels {}..{} min_lod {:.2} {:08x?}: {d}", t.base, t.width, t.height, t.format, t.base_level, t.last_level, t.min_lod as f32 / 256.0, t.raw);
                            }
                        }
                        if let super::shaders::Resolved::Image(t) = r {
                            let begun = std::time::Instant::now();
                            let d = super::images::with(|im| {
                                let guest = c.looked_at.text(*t, c.events, || im.describe_guest(t));
                                let mut zeros = || im.gpu_zero_stats(t).map_or(String::new(), |z| format!("; {z}"));
                                let card = match zero_stats() {
                                    Zeros::Off => String::new(),
                                    Zeros::Once => c.read_back.text(*t, c.events, zeros),
                                    Zeros::EveryDraw => zeros(),
                                };
                                im.describe_cached(t) + &guest + &card
                            });
                            c.images += begun.elapsed();
                            let _ = writeln!(s, "      {name} image {:#x}: {d}", t.base);
                        }
                    }
                }
                // Pixel watch: images the stage writes through image stores
                // (e.g. decals updating the G-buffer), where they changed.
                if let (Some((x, y)), true) = (*WATCH_PIXEL.lock(), super::exec::enabled()) {
                    for (i, r) in p.resources.iter().enumerate() {
                        let super::shaders::Resolved::Image(t) = r else { continue };
                        if !p.tr.plan.resources.get(i).is_some_and(|x| x.written) {
                            continue;
                        }
                        if let Some(w) = watch_image(t, x, y, true) {
                            let _ = writeln!(s, "      {name} image after draw: {:#x}{w}", t.base);
                        }
                    }
                }
                // Small constant buffers (per-draw data such as a decal's
                // transform), as floats.
                for (i, r) in p.resources.iter().enumerate() {
                    let super::shaders::Resolved::Buffer(v) = r else { continue };
                    let Some(n) = v.byte_size().filter(|&n| n > 0 && n <= 256) else { continue };
                    if !crate::gpu::cp::guest_readable(v.base, n) {
                        continue;
                    }
                    let words: Vec<String> = (0..n / 4).map(|k| f32::from_bits(unsafe { std::ptr::read_volatile(::platform::guestspace::host(((v.base + 4 * k)) as u64) as *const u32) })).map(|x| format!("{x}")).collect();
                    let _ = writeln!(s, "      {name} {i} constants @{:#x}: {}", v.base, words.join(" "));
                }
                // `DS_CAPTURE_BUFFERS=1`: larger buffers (up to 2 MiB, such as a
                // frame's constants) saved once each as `buffers/<address>.bin`,
                // guest memory as the capture reads it. Of what the vertex stage reads
                // through a plain pointer, whose size is not known, the first 4 KiB (an
                // interface's transforms: where its draws land).
                if std::env::var("DS_CAPTURE_BUFFERS").ok().as_deref() == Some("1") {
                    for (i, r) in p.resources.iter().enumerate() {
                        if let (super::shaders::Resolved::Global(a, _), "es") = (r, name) {
                            // (Less where the mapping ends before.)
                            let n = (4..=12).rev().map(|k| 1u64 << k).find(|&n| crate::gpu::cp::guest_readable(*a, n));
                            if let Some((n, path)) = n.and_then(|n| Some((n, save_buffer(*a, n)?))) {
                                let _ = writeln!(s, "      {name} {i} global {a:#x} ({n} bytes) saved: {}", path.display());
                            }
                            continue;
                        }
                        let super::shaders::Resolved::Buffer(v) = r else { continue };
                        let Some(n) = v.byte_size().filter(|&n| n > 256 && n <= 2 << 20) else { continue };
                        if let Some(path) = save_buffer(v.base, n) {
                            let _ = writeln!(s, "      {name} {i} buffer {:#x} ({n} bytes) saved: {}", v.base, path.display());
                        }
                    }
                }
                if name == "es" {
                    vertex_data(&mut s, &p);
                }
                for l in super::shaders::describe_loads(&p) {
                    let _ = writeln!(s, "      {name} {l}");
                }
                let _ = writeln!(s, "      {name} {}", super::shaders::describe_read_owners(&p));
                // The SPIR-V used at run time (specialized to this draw).
                if let Some(dir) = crate::run_dir() {
                    let sdir = dir.join("shaders");
                    let _ = std::fs::create_dir_all(&sdir);
                    let path = sdir.join(format!("{:012x}-{:016x}.spv", p.addr, p.tr.key));
                    if !path.exists() {
                        let bytes: Vec<u8> = p.tr.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(&path, bytes);
                    }
                    let _ = writeln!(s, "      {name} spirv {}", path.file_name().unwrap().to_string_lossy());
                }
                note_textures(&mut c.textures, &p);
                dump_inputs(c.flip, c.events, p.addr, &p, &mut s);
            }
            Err(e) => {
                let _ = writeln!(s, "      {name} resources unresolved: {e}");
            }
        }
    }
    let zinfo = ctx(0x28040);
    if zinfo & 3 != 0 {
        // HTILE (Z_INFO bit 29), fast-clear values.
        let htile = ((ctx(0x28014) as u64) << 8) | ((ctx(0x28078) as u64 & 0xFF) << 40);
        let _ = writeln!(
            s,
            "    depth {:#x} z_info {zinfo:#010x} stencil {:#x} s_info {:#x} size {:#x} control {:#x} htile {htile:#x} clear z {} s {:#x}",
            (ctx(0x28048) as u64) << 8,
            ((ctx(0x2804C) as u64) << 8) | ((ctx(0x2806C) as u64 & 0xFF) << 40),
            ctx(0x28044),
            ctx(0x2801C),
            ctx(0x28800),
            f32::from_bits(ctx(0x2802C)),
            ctx(0x28028)
        );
    }
    let _ = writeln!(
        s,
        "    viewport scale ({}, {}, {}) offset ({}, {}, {}) scissor {:#x}..{:#x} col_format {:#x} shader_mask {:#x} cb_control {:#x} blend0 {:#x} ps_input {:#x}/{:#x}",
        f(0x2843C),
        f(0x28444),
        f(0x2844C),
        f(0x28440),
        f(0x28448),
        f(0x28450),
        ctx(0x28204),
        ctx(0x28208),
        ctx(0x28714),
        ctx(0x2823C),
        ctx(0x28808),
        ctx(0x28780),
        ctx(0x286CC),
        ctx(0x286D0)
    );
    let inputs: Vec<String> = (0..(ctx(0x286D8) & 0x3F).min(8)).map(|n| format!("{:#x}", ctx(0x28644 + 4 * n))).collect();
    let _ = writeln!(s, "    ps_in_control {:#x} input_cntl [{}] z_format {:#x}", ctx(0x286D8), inputs.join(" "), ctx(0x28710));
    if ctx(0x28BE0) & 7 != 0 {
        let _ = writeln!(s, "    samples: mode1 {:#x} eqaa {:#x} locs {:#010x}", ctx(0x28A4C), ctx(0x28804), ctx(0x28BF8));
    }
    // Raster, depth/stencil and blend state.
    let blends: Vec<String> = (0..8u32).filter(|i| (mask >> (4 * i)) & 0xF != 0).map(|i| format!("{i}:{:#x}", ctx(0x28780 + 4 * i))).collect();
    let _ = writeln!(
        s,
        "    state vte {:#x} clip {:#x} su_sc_mode {:#x} sc_mode0 {:#x} aa {:#x} win_off {:#x} | screen_sc {:#x}..{:#x} generic_sc {:#x}..{:#x} vport_sc {:#x}..{:#x} zrange {}..{} | db_render {:#x} db_shader {:#x} alpha_to_mask {:#x} depth_ctl {:#x} stencil_ctl {:#x} ref {:#x}/{:#x} z_read {:#x} z_write {:#x} s_info {:#x} | target_mask {mask:#x} blend [{}] blend_color ({}, {}, {}, {}) | index_type {:#x} instances {} reset_en {:#x} ge_reset_en {:#x} reset_index {:#x} indx_offset {:#x} ge_indx_offset {:#x} gb_clip {}/{} vs_out {:#x}",
        ctx(0x28818),
        ctx(0x28810),
        ctx(0x28814),
        ctx(0x28A48),
        ctx(0x28BE0),
        ctx(0x28200),
        ctx(0x28030),
        ctx(0x28034),
        ctx(0x28240),
        ctx(0x28244),
        ctx(0x28250),
        ctx(0x28254),
        f(0x282D0),
        f(0x282D4),
        ctx(0x28000),
        ctx(0x2880C),
        ctx(0x28B70),
        ctx(0x28800),
        ctx(0x2842C),
        ctx(0x28430),
        ctx(0x28434),
        ((ctx(0x28048) as u64) << 8) | ((ctx(0x28068) as u64 & 0xFF) << 40),
        ((ctx(0x28050) as u64) << 8) | ((ctx(0x28070) as u64 & 0xFF) << 40),
        ctx(0x28044),
        blends.join(" "),
        f(0x28414),
        f(0x28418),
        f(0x2841C),
        f(0x28420),
        cp.reg(Space::Uc, 0x243),
        cp.num_instances(),
        ctx(0x28A94),
        cp.reg(Space::Uc, 0x24B),
        ctx(0x2840C),
        ctx(0x28408),
        cp.reg(Space::Uc, 0x24A),
        f(0x28BE8),
        f(0x28BF0),
        ctx(0x2881C)
    );
    c.text.push_str(&s);
    c.draws += begun.elapsed();
}

/// Records a synchronization or memory packet.
pub fn packet(cp: &Cp, what: &str) {
    let mut g = ACTIVE.lock();
    let Some(c) = g.as_mut() else { return };
    let _ = writeln!(c.text, "packet [{}] {what}", cp.name);
}

/// `DS_CAPTURE_ZEROS=0`: no share of zero bytes per image of a draw. Each is the whole image read
/// back at that draw: a GTA VI frame of 14,000 events did not finish in five minutes.
/// Since 2026-12-30 once a frame for each image unless `DS_CAPTURE_ZEROS=all`: read at every draw, a
/// SILENT HILL frame took 30 ms a draw and the game stood still for minutes.
fn zero_stats() -> Zeros {
    static ON: std::sync::OnceLock<Zeros> = std::sync::OnceLock::new();
    *ON.get_or_init(|| zeros_of(std::env::var("DS_CAPTURE_ZEROS").ok().as_deref()))
}

/// `DS_CAPTURE_ARGS=1`: indirect draws list the arguments of all their draws, not the first eight
/// (their memory is another list's by the end of the frame).
pub fn all_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CAPTURE_ARGS").ok().as_deref() == Some("1"))
}

/// `DS_CAPTURE_TABLES=1`: the draws of `DS_CAPTURE_DRAWS` tell of each image of their image tables
/// what they tell of the images bound one by one (its image here, its guest data, whether the two
/// are equal), with its T#: a table's entries were only listed.
fn table_images() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CAPTURE_TABLES").ok().as_deref() == Some("1"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Zeros { Off, Once, EveryDraw }

fn zeros_of(v: Option<&str>) -> Zeros {
    match v {
        Some("0") => Zeros::Off,
        Some("all") => Zeros::EveryDraw,
        _ => Zeros::Once,
    }
}

/// Records one dispatch.
pub fn dispatch(cp: &Cp, what: &str) {
    let mut g = ACTIVE.lock();
    let Some(c) = g.as_mut() else { return };
    c.events += 1;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "dispatch #{} [{}] {what} threads {}x{}x{}",
        c.events,
        cp.name,
        cp.reg(Space::Sh, 0x207) & 0xFFFF,
        cp.reg(Space::Sh, 0x208) & 0xFFFF,
        cp.reg(Space::Sh, 0x209) & 0xFFFF
    );
    let _ = writeln!(s, "  packet address {:#x}", cp.packet_address());
    stage(cp, &mut s, &mut c.shaders, "cs", 0x20C, 0x212, 0x240);
    let dumps = DISPATCH_DUMPS.load(Ordering::Relaxed) || std::env::var("DS_CAPTURE_DISPATCHES").ok().as_deref() == Some("1");
    match super::shaders::prepare_compute(cp, true) {
        Ok(p) => {
            for l in super::shaders::describe_resources(&p) {
                let _ = writeln!(s, "      {l}");
            }
            note_textures(&mut c.textures, &p);
            dump_inputs(c.flip, c.events, p.addr, &p, &mut s);
            for (i, r) in p.resources.iter().enumerate() {
                if p.tr.plan.resources[i].written {
                    if let super::shaders::Resolved::Image(t) = r { c.targets.insert(t.base); }
                }
            }
            if let Some(limit) = buffer_dump_limit(p.addr).filter(|_| dumps) {
                // The buffers as the completed dispatch left them.
                let dir = crate::run_dir().map(|d| d.join("dispatches"));
                for (i, r) in p.resources.iter().enumerate() {
                    let (super::shaders::Resolved::Buffer(v), Some(dir)) = (r, &dir) else { continue };
                    let Some(n) = v.byte_size().filter(|&n| n > 0 && n <= limit) else { continue };
                    if !super::cp::guest_readable(v.base, n) {
                        continue;
                    }
                    let _ = std::fs::create_dir_all(dir);
                    let name = format!("{}_{:04}_{:010x}_{i}_{:010x}.bin", c.flip, c.events, p.addr, v.base);
                    let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(v.base as u64) as *const u8, n as usize) };
                    let nz = bytes.iter().filter(|&&b| b != 0).count();
                    let _ = std::fs::write(dir.join(&name), bytes);
                    let _ = writeln!(s, "      buffer after dispatch: {name} ({n} bytes, {nz} non-zero)");
                }
                // The user-data table the program loads its constants from through s[0:1] (not a V#).
                let rsrc2 = cp.reg(Space::Sh, 0x213);
                let n = ((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5);
                if let (Some(at), Some(dir)) = (user_table(n, cp.reg(Space::Sh, 0x240), cp.reg(Space::Sh, 0x241)), &dir) {
                    if let Some(len) = [4096u64, 2048, 1024, 512, 256].into_iter().find(|&l| super::cp::guest_readable(at, l)) {
                        let _ = std::fs::create_dir_all(dir);
                        let name = format!("{}_{:04}_{:010x}_user_{at:010x}.bin", c.flip, c.events, p.addr);
                        let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(at) as *const u8, len as usize) };
                        let _ = std::fs::write(dir.join(&name), bytes);
                        let _ = writeln!(s, "      user table: {name} ({len} bytes)");
                    }
                }
            }
            let watched = *WATCH_PIXEL.lock();
            if !dumps && super::exec::enabled() {
                // Watch-only capture: the watched pixel of each image the
                // dispatch writes or reads, where it changed since the last
                // dispatch that bound the image (one texel read back).
                if let Some((x, y)) = watched {
                    for (i, r) in p.resources.iter().enumerate() {
                        let super::shaders::Resolved::Image(t) = r else { continue };
                        let written = p.tr.plan.resources[i].written;
                        if let Some(w) = watch_image(t, x, y, true) {
                            let _ = writeln!(s, "      image {} dispatch: {:#x}{w}", if written { "after" } else { "read by" }, t.base);
                        }
                    }
                }
            }
            if dumps && super::exec::enabled() {
                let only = IMAGE_DUMPS.lock().clone();
                for (i, r) in p.resources.iter().enumerate() {
                    let super::shaders::Resolved::Image(t) = r else { continue };
                    if !p.tr.plan.resources[i].written {
                        continue;
                    }
                    // (`DS_CAPTURE_DISPATCH_MAXW=<texels>`: wider images left out, a shadow map's page
                    // pool that takes minutes a dump.)
                    static MAXW: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                    if t.width > *MAXW.get_or_init(|| std::env::var("DS_CAPTURE_DISPATCH_MAXW").ok().and_then(|v| v.parse().ok()).unwrap_or(u32::MAX)) {
                        continue;
                    }
                    if !only.is_empty() && !only.contains(&t.base) {
                        if let Some(w) = watched.and_then(|(x, y)| watch_image(t, x, y, true)) {
                            let _ = writeln!(s, "      image after dispatch: {:#x}{w}", t.base);
                        }
                        continue;
                    }
                    let Some(dir) = crate::run_dir().map(|d| d.join("dispatches")) else { continue };
                    let _ = std::fs::create_dir_all(&dir);
                    let name = format!("{}_{:04}_{:010x}_{:010x}.png", c.flip, c.events, p.addr, t.base);
                    if buffer_dump_limit(p.addr).is_some() || !only.is_empty() {
                        // Raw texels as well (mip 0; a volume with every slice; e.g. probed values).
                        if let Ok((suffix, raw)) = raw_dump(t) {
                            let _ = std::fs::write(dir.join(name.replace(".png", &suffix)), raw);
                        }
                    }
                    // The watched pixel (scaled from the presented image's size).
                    let watch = watched.and_then(|(x, y)| watch_image(t, x, y, false));
                    let r = super::images::with(|im| im.snapshot(t));
                    match r {
                        Ok((rgba, w, h, stats)) => {
                            let _ = std::fs::write(dir.join(&name), super::png::encode(w, h, &rgba));
                            let _ = writeln!(s, "      image after dispatch: {name}{}{}", stats.map(|x| format!(" ({x})")).unwrap_or_default(), watch.unwrap_or_default());
                        }
                        Err(e) => {
                            let _ = writeln!(s, "      image after dispatch: {name} failed: {e}");
                        }
                    }
                }
            }
        }
        Err(e) => {
            let _ = writeln!(s, "      resources unresolved: {e}");
        }
    }
    c.text.push_str(&s);
}

/// The address of a compute program's user-data table: user SGPRs 0 and 1 hold it (low, high), when
/// the program has at least two.
fn user_table(user_sgprs: u32, lo: u32, hi: u32) -> Option<u64> {
    let at = (hi as u64) << 32 | lo as u64;
    (user_sgprs >= 2 && at != 0).then_some(at)
}

/// The raw texels of the image a T# resolves to after a dispatch, with the file name's ending: mip 0
/// of layer 0 as `_<w>x<h>x<bytes per texel>.raw`, or a volume (3D) with all its slices in order as
/// `_v<slices>_<w>x<h>x<bytes per texel>.raw`, as the inputs' dumps name theirs.
pub(crate) fn raw_dump(t: &super::desc::Tsharp) -> Result<(String, Vec<u8>), String> {
    if t.ty == 10 {
        let (k, raw) = super::images::with(|im| im.snapshot_volume(t))?;
        return Ok((format!("_v{}_{}x{}x{}.raw", k.layers, k.width, k.height, super::images::texel_bytes(k.format)), raw));
    }
    let (raw, w, h, texel) = super::images::with(|im| im.snapshot_raw(t))?;
    Ok((format!("_{w}x{h}x{texel}.raw"), raw))
}

#[cfg(test)]
mod saved_tests {
    #[test]
    fn watched_texels_compare_per_pixel_and_per_capture() {
        super::watch_reset();
        // Another pixel of the same image has no before-value of its own yet.
        assert_eq!(super::previous_texel(0xabc0000, 3, 4, &[1]), None);
        assert_eq!(super::previous_texel(0xabc0000, 5, 6, &[2]), None);
        assert_eq!(super::previous_texel(0xabc0000, 3, 4, &[7]), Some(vec![1]));
        // A new capture (or watched pixel) starts without before-values.
        super::watch_reset();
        assert_eq!(super::previous_texel(0xabc0000, 3, 4, &[9]), None);
    }

    #[test]
    fn shader_capture_without_a_run_directory_is_skipped() {
        assert!(crate::run_dir().is_none());
        assert!(super::save_program(0x1000).is_none());
    }

    #[test]
    fn the_user_table_is_the_first_two_user_registers() {
        assert_eq!(super::user_table(2, 0x106b_ac60, 0x20), Some(0x20_106b_ac60));
        assert_eq!(super::user_table(1, 0x106b_ac60, 0x20), None, "one register: no pointer");
        assert_eq!(super::user_table(4, 0, 0), None);
    }

    /// A pointer's few bytes do not keep the buffer at the same address from being saved.
    #[test]
    fn a_larger_piece_of_an_address_is_saved_again() {
        let mut saved = Default::default();
        assert!(super::more_than_saved(&mut saved, 0x1000, 4096));
        assert!(!super::more_than_saved(&mut saved, 0x1000, 4096));
        assert!(super::more_than_saved(&mut saved, 0x1000, 1 << 20));
        assert!(!super::more_than_saved(&mut saved, 0x1000, 4096));
        assert!(super::more_than_saved(&mut saved, 0x2000, 16));
    }

    /// A volume written after a dispatch is dumped whole: every slice in order, with its slice count
    /// and bytes per texel in the name (before, only slice 0 was written).
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a Vulkan GPU; run under the GPU lock"]
    fn a_volume_is_dumped_with_every_slice() {
        use super::super::{desc::Tsharp, hal, images};
        const W: u32 = 8;
        const H: u32 = 8;
        const D: u32 = 4;
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        crate::mem::reserve_guest_range().unwrap();
        let base = crate::mem::GUEST_BASE + 0x0400_0000;
        let mut t = Tsharp::decode(&[0; 8]);
        (t.base, t.format, t.ty, t.width, t.height, t.depth, t.sw_mode, t.dst_sel) = (base, 75, 10, W, H, D, 0, 0xfac);
        let k = images::Images::key_of(&t).unwrap();
        assert!(k.ty3d);
        assert_eq!((k.layers, images::texel_bytes(k.format)), (D, 16));
        let len = images::guest_size(&t).unwrap().next_multiple_of(crate::mem::PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::MEM.lock().map(base, len, crate::mem::VmaKind::Internal, prot, 0, 0, "volume dump test").unwrap();
        // Slice z holds 100 + z in every texel, stored as a dispatch would (a storage view).
        let n = (W * H * 4) as usize;
        let size = (n * 4 * D as usize) as u64;
        let (src, _m, at) = hal::host_buffer(size, hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST).unwrap();
        let words = unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(at as u64) as *mut u32, n * D as usize) };
        for z in 0..D as usize {
            words[z * n..(z + 1) * n].fill(100 + z as u32);
        }
        images::with(|im| {
            let (_, image) = im.view_as(&t, true, 1, None).unwrap();
            im.one_shot(|cmd| {
                let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                let region = hal::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: hal::Offset3D::default(),
                    image_extent: hal::Extent3D { width: W, height: H, depth: D },
                };
                hal::Cmd::raw(cmd).copy_buffer_to_image(src, image, hal::Layout::General, &[region]);
                let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
            });
        });
        let (suffix, raw) = super::raw_dump(&t).unwrap();
        assert_eq!(suffix, format!("_v{D}_{W}x{H}x16.raw"));
        assert_eq!(raw.len(), (W * H * D * 16) as usize, "every slice");
        let got: Vec<u32> = raw.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        for z in 0..D as usize {
            assert!(got[z * n..(z + 1) * n].iter().all(|&v| v == 100 + z as u32), "slice {z} holds {}", got[z * n]);
        }
        // A flat image keeps its old name: mip 0, layer 0.
        let flat = Tsharp { ty: 9, depth: 0, base: base + 0x10_0000, ..t };
        crate::mem::MEM.lock().map(flat.base, images::guest_size(&flat).unwrap().next_multiple_of(crate::mem::PAGE), crate::mem::VmaKind::Internal, prot, 0, 0, "flat dump test").unwrap();
        images::with(|im| im.view_as(&flat, true, 1, None).unwrap());
        let (suffix, raw) = super::raw_dump(&flat).unwrap();
        assert_eq!((suffix.as_str(), raw.len()), (format!("_{W}x{H}x16.raw").as_str(), (W * H * 16) as usize));
    }
}

#[cfg(test)]
mod input_selector_tests {
    use super::InputSelectors;

    #[test]
    fn a_full_code_selector_distinguishes_programs_with_the_same_start() {
        let common = vec![0xBF80_0000u32; 64];
        let programs: Vec<Vec<u32>> = [0u32, 1, 2].into_iter().map(|word| {
            let mut p = common.clone();
            p.extend([word, 0xBF81_0000]);
            p
        }).collect();
        assert!(programs.iter().all(|p| p[..64] == common));
        let hashes: Vec<u64> = programs.iter().map(|p| crate::gpu::shaders::hash_words(p)).collect();
        assert!(hashes.iter().enumerate().all(|(i, h)| hashes[..i].iter().all(|k| h != k)));
        let selectors = InputSelectors::parse(&format!("#{:016x}", hashes[1]));
        let selected: Vec<bool> = hashes.into_iter().enumerate().map(|(i, h)| selectors.matches(0x1000 + i as u64, Some(h), false)).collect();
        assert_eq!(selected, [false, true, false], "a shared 256-byte start must not select sibling programs");
    }

    #[test]
    fn addresses_and_code_starts_keep_their_existing_meaning() {
        let selectors = InputSelectors::parse("0x1234; =abcdef, ignored");
        assert!(selectors.matches(0x1234, None, false));
        assert!(selectors.matches(0x5678, None, true));
        assert!(!selectors.matches(0x5678, Some(0xabcdef), false));
        assert!(!InputSelectors::parse("").matches(0x5678, Some(7), false));
    }
}

#[cfg(all(test, gpu_vulkan))]
mod buffer_input_tests;

#[cfg(test)]
mod cost_tests {
    use super::*;

    #[test]
    fn a_frame_looks_at_each_texture_once() {
        let mut seen = LookedAt::default();
        let mut looks = 0;
        let mut at = |k: u32, event: u64, text: &str| seen.text(k, event, || { looks += 1; text.to_string() });
        assert_eq!(at(1, 5, "; 40% zero"), "; 40% zero");
        assert_eq!(at(1, 5, "x"), "; 40% zero", "the same draw's second stage");
        assert_eq!(at(1, 9, "x"), "; 40% zero (as at #5)", "a later draw says from when it is");
        assert_eq!(at(2, 9, "; 7% zero"), "; 7% zero");
        assert_eq!((at(3, 9, ""), at(3, 10, "x")), (String::new(), String::new()));
        assert_eq!(looks, 3);
        assert_eq!([None, Some("1"), Some("0"), Some("all")].map(zeros_of), [Zeros::Once, Zeros::Once, Zeros::Off, Zeros::EveryDraw]);
    }
}

#[cfg(test)]
mod small_array_tests {
    /// A light's map of shadow tiles is saved whole; an array of full pictures, or one whose layers
    /// are saved one by one, is not.
    #[test]
    fn only_arrays_of_small_pictures_are_saved_whole() {
        assert!(super::small_array(13, 96, 54, 256));
        assert!(!super::small_array(13, 3840, 2176, 8));
        assert!(!super::small_array(13, 768, 768, 128));
        assert!(!super::small_array(10, 96, 54, 256), "a volume has its own way");
    }
}
