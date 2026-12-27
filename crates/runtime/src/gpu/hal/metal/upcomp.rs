//! (Metal's: the Vulkan one, gpu/upcomp.rs, with its images made through the HAL.)
//!
//! The upscalers' output through the title's composite at the screen's size: real upscaling,
//! stage B (2026-11-26 evening; FINDINGS.md 2026-11-26 ~18:50, the pass map). The title's TAA,
//! depth of field, bloom and composite run at the render size, and its output pass scales the
//! composite to the 3840x2160 output with a bicubic of its own. While an upscaler runs above the
//! render size (`dispmode::upscale_output`), its output at the screen's size (the TAA's alpha laid
//! in, `upmerge::record_up`) is composited at that size too: right after the title's composite
//! draw the same draw is recorded again into an image of ours (`Exec::composite_up`), with the
//! upscaler's output in the TAA output's place and the depth of field's tiles (read at the pixel's
//! position / 16) enlarged to match. The output pass then reads that image in the composite's
//! place, its size constants given for it (`Exec::output_up`). The title's own composite at the
//! render size is left as it drew it, for whatever else reads it. Each frame hands over twice, each
//! taken once: the TAA's replacement to the composite (`note_plan`, `take_plan`: only a frame whose
//! upscaler ran gets the composite drawn again), the composite to the output pass (`note_done`,
//! `take_done`). While this runs a parallel worker stops at the composite and at the output pass,
//! so the command processor records each after the chunks before it (`par`): the handovers follow
//! program order. (Until the evening's second check the composite took the upscaler's image
//! whenever one of its size existed: right after the render size shrank the title's TAA ran alone
//! for ~3 s, its smaller view taken for a menu's, and the composite drawn from an older frame's
//! image without the TAA's exposure flashed bright and dark, 115-300 frames a session.)

use crate::gpu::hal::{self, Backend as _};
use ash::vk;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The title's composite at the render size (01.007.000): the TAA output, the depth of field's
/// layers and bloom into the scene image its output pass (`uiscale::COMPOSITE_PS`) scales.
pub const SCENE_COMPOSITE_PS: u64 = crate::gpu::title_va(0x1008890d00);

/// What this frame's TAA replacement left for its composite: the TAA output's T# base, the render
/// size, the upscaler's size and its output (the TAA's alpha laid in, `upmerge::record_up`).
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub taa_base: u64,
    pub r: (u32, u32),
    pub o: (u32, u32),
    pub up_view: hal::ImageView,
}

static PLAN: Mutex<Option<Plan>> = Mutex::new(None);

pub fn note_plan(p: Plan) {
    *PLAN.lock() = Some(p);
}

/// The plan of the TAA replacement before this composite (taken once).
pub fn take_plan() -> Option<Plan> {
    PLAN.lock().take()
}

/// The upscaler's output size when it is larger than the render size `r` (the screen's), while
/// an upscaler runs and stage B has not failed: the TAA's replacement writes that size.
pub fn size_for(r: (u32, u32)) -> Option<(u32, u32)> {
    if !super::upscale::active() || FAILED.load(Relaxed) != 0 {
        return None;
    }
    let o = crate::dispmode::upscale_output()?;
    (o.0 >= r.0 && o.1 >= r.1 && o != r).then_some(o)
}

/// Whether this frame's composite is drawn again at the upscaler's size: `size_for`, and the
/// upscaler's last evaluation went through (else its image holds an older frame).
pub fn wanted(r: (u32, u32)) -> Option<(u32, u32)> {
    if !super::upscale::last_eval_ok() {
        return None;
    }
    size_for(r)
}

/// The composite drawn again: what the output pass after it reads.
#[derive(Clone, Copy, Debug)]
pub struct Done {
    /// The title's composite target (its T# base where the output pass reads it).
    pub base: u64,
    pub view: hal::ImageView,
    pub r: (u32, u32),
    pub o: (u32, u32),
}

static DONE: Mutex<Option<Done>> = Mutex::new(None);

pub fn note_done(d: Done) {
    *DONE.lock() = Some(d);
}

/// The composite drawn again before this output pass (taken once).
pub fn take_done() -> Option<Done> {
    DONE.lock().take()
}

/// Stage B stopped for the session (a reason's number, 0: running) after a frame it could not
/// draw: the output pass then goes on reading the title's own composite.
static FAILED: AtomicU64 = AtomicU64::new(0);

pub fn fail(why: &str) {
    if FAILED.swap(1, Relaxed) == 0 {
        crate::warn!("upscaler: the composite at the upscaler's size is off for this session ({why}): the title's own bicubic scales its composite");
    }
}

struct Img {
    image: hal::Image,
    memory: hal::ImageMemory,
    view: hal::ImageView,
    format: vk::Format,
    w: u32,
    h: u32,
}

unsafe impl Send for Img {}

/// An image slot: the current one and those of earlier sizes, freed once no frame in flight can
/// use them (sizes change rarely: a window resized, the Upscaling mode changed).
struct Slot {
    cur: Option<Img>,
    retired: Vec<(Img, u64)>,
}

const RETIRE_FLIPS: u64 = 240;

static COMPOSITE: Mutex<Slot> = Mutex::new(Slot { cur: None, retired: Vec::new() });
static TILES: Mutex<Slot> = Mutex::new(Slot { cur: None, retired: Vec::new() });
/// Images made (the status line).
pub static MADE: AtomicU64 = AtomicU64::new(0);

fn destroy(i: Img) {
    hal::B::destroy_view(i.view);
    hal::B::destroy_image(i.image, i.memory);
}

fn make(format: vk::Format, w: u32, h: u32, usage: hal::ImageUsage) -> Result<Img, String> {
    let f = hal::Format::from_raw(format.as_raw());
    let d = hal::ImageDesc { format: f, dim: hal::ImageDim::D2, width: w, height: h, depth_or_layers: 1, levels: 1, usage, cube: false, mutable_format: false, block_views: false, samples: 1 };
    let (image, memory, _) = hal::B::create_image(&d, false)?;
    let vd = hal::ViewDesc {
        format: f,
        dim: hal::ViewDim::D2,
        swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
        range: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 },
        usage: hal::ViewUsage::Any,
        min_lod: 0.0,
    };
    match hal::B::create_view(image, &vd) {
        Ok(view) => Ok(Img { image, memory, view, format, w, h }),
        Err(e) => {
            hal::B::destroy_image(image, memory);
            Err(e)
        }
    }
}

fn get(slot: &Mutex<Slot>, what: &str, format: vk::Format, w: u32, h: u32, usage: hal::ImageUsage) -> Result<(hal::Image, hal::ImageView), String> {
    let frame = super::FRAMES.load(Relaxed);
    let mut g = slot.lock();
    let mut keep = Vec::with_capacity(g.retired.len());
    for (img, at) in g.retired.drain(..) {
        if frame > at + RETIRE_FLIPS {
            destroy(img);
        } else {
            keep.push((img, at));
        }
    }
    g.retired = keep;
    if let Some(i) = g.cur.as_ref().filter(|i| (i.format, i.w, i.h) == (format, w, h)) {
        return Ok((i.image, i.view));
    }
    let img = make(format, w, h, usage)?;
    MADE.fetch_add(1, Relaxed);
    crate::info!("upscaler: {what} image {w}x{h} {format:?} made (the composite at the upscaler's size)");
    let r = (img.image, img.view);
    if let Some(old) = g.cur.replace(img) {
        g.retired.push((old, frame));
    }
    Ok(r)
}

/// The composite drawn at the upscaler's size (`format`, a colour target the output pass samples).
pub fn composite_image(format: vk::Format, w: u32, h: u32) -> Result<(hal::Image, hal::ImageView), String> {
    get(&COMPOSITE, "composite", format, w, h, hal::ImageUsage::COLOR_TARGET | hal::ImageUsage::SAMPLED | hal::ImageUsage::TRANSFER_SRC | hal::ImageUsage::TRANSFER_DST)
}

/// The depth of field's tiles at the upscaler's size / 16 (blitted from the title's, nearest: on
/// Metal a blit is a draw, so the format must be a colour target), sampled and stored.
pub fn tile_image(format: vk::Format, w: u32, h: u32) -> Result<(hal::Image, hal::ImageView), String> {
    let caps = hal::B::format_caps(hal::Format::from_raw(format.as_raw()));
    if !caps.contains(hal::FormatCaps::COLOR_TARGET) || format.as_raw() == 0 {
        return Err(format!("{format:?} cannot be blitted here"));
    }
    let usage = hal::ImageUsage::TRANSFER_DST | hal::ImageUsage::SAMPLED | hal::ImageUsage::STORAGE | hal::ImageUsage::COLOR_TARGET;
    get(&TILES, "tile", format, w, h, usage)
}

/// The status line (none before stage B ran).
pub fn status_line() -> String {
    let made = MADE.load(Relaxed);
    let drawn = DRAWN.load(Relaxed);
    if made == 0 && drawn == 0 {
        return String::new();
    }
    format!("    upscaler composites at the upscaler's size: {drawn} drawn, {} read by the output pass, {made} images made{}\n", READ.load(Relaxed), if FAILED.load(Relaxed) != 0 { " (off: see the warning)" } else { "" })
}

/// Composites drawn again, and read by the output pass.
pub static DRAWN: AtomicU64 = AtomicU64::new(0);
pub static READ: AtomicU64 = AtomicU64::new(0);
