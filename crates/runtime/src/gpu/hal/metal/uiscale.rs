//! (Metal's: the Vulkan one, gpu/uiscale.rs, with the image and the blit through the HAL; Metal's
//! blit is a draw, so the layer's format must be a colour target.)
//!
//! Menu and HUD size (the PC tab's): the title draws its interface into a layer of its own
//! (3840x2160 RGBA16F, mostly transparent) that its last draw of a frame composites over the
//! scaled-up scene (ps 0x100888d100, the layer its resource 0). Before that draw the layer is
//! blitted smaller around its centre into an image of ours, and the composite samples that image
//! in the layer's place (`Exec::scale_ui_layer`), so the whole interface (menus and HUD alike)
//! shrinks toward the middle. The layer itself is left as the title drew it: recording this twice
//! (a parallel chunk that stops at the composite, a held batch dropped and recorded again) gives
//! the same picture. The pointer maps through the same scale (`pcsettings::pointer`).

use crate::gpu::hal::{self, Backend as _};
use ash::vk;
use parking_lot::Mutex;

/// The title's composite of the interface layer over the scene (its last draw of a frame).
pub const COMPOSITE_PS: u64 = crate::gpu::title_va(0x100888d100);

struct Img {
    image: hal::Image,
    memory: hal::ImageMemory,
    view: hal::ImageView,
    format: vk::Format,
    w: u32,
    h: u32,
}

unsafe impl Send for Img {}

/// Our image, and those of earlier sizes with the flip they were put aside at.
static CUR: Mutex<Option<Img>> = Mutex::new(None);
static RETIRED: Mutex<Vec<(Img, u64)>> = Mutex::new(Vec::new());
const RETIRE_FLIPS: u64 = 240;

fn spare(format: vk::Format, w: u32, h: u32) -> Result<(hal::Image, hal::ImageView, hal::Filter), String> {
    let frame = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    {
        let mut r = RETIRED.lock();
        let (old, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut *r).into_iter().partition(|(_, at)| frame > at + RETIRE_FLIPS);
        *r = keep;
        for (i, _) in old {
            hal::B::destroy_view(i.view);
            hal::B::destroy_image(i.image, i.memory);
        }
    }
    let f = hal::Format::from_raw(format.as_raw());
    let caps = hal::B::format_caps(f);
    let filter = if caps.contains(hal::FormatCaps::FILTER_LINEAR) { hal::Filter::Linear } else { hal::Filter::Nearest };
    let mut g = CUR.lock();
    if let Some(i) = g.as_ref().filter(|i| (i.format, i.w, i.h) == (format, w, h)) {
        return Ok((i.image, i.view, filter));
    }
    if !caps.contains(hal::FormatCaps::COLOR_TARGET) {
        return Err(format!("{format:?} is not a colour target here (Metal's blit draws)"));
    }
    let usage = hal::ImageUsage::TRANSFER_DST | hal::ImageUsage::TRANSFER_SRC | hal::ImageUsage::SAMPLED | hal::ImageUsage::COLOR_TARGET;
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
    let view = match hal::B::create_view(image, &vd) {
        Ok(v) => v,
        Err(e) => {
            hal::B::destroy_image(image, memory);
            return Err(e);
        }
    };
    if let Some(old) = g.replace(Img { image, memory, view, format, w, h }) {
        RETIRED.lock().push((old, frame));
    }
    crate::info!("ui scale: image {w}x{h} {format:?} made ({filter:?} filter)");
    Ok((image, view, filter))
}

/// A scaled copy to record (`prepare`, then `record`).
#[derive(Clone, Copy)]
pub struct Job {
    layer: hal::Image,
    tmp: hal::Image,
    /// Our image's view, which the composite binds in the layer's place.
    pub view: hal::ImageView,
    w: u32,
    h: u32,
    s: f32,
    filter: hal::Filter,
}

/// The copy of `layer` (`w`x`h`) scaled by `s` into our image (made when needed); nothing
/// recorded yet. None when no image could be made (the interface keeps its size).
pub fn prepare(layer: hal::Image, format: vk::Format, w: u32, h: u32, s: f32) -> Option<Job> {
    match spare(format, w, h) {
        Ok((tmp, view, filter)) => Some(Job { layer, tmp, view, w, h, s, filter }),
        Err(e) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::warn!("ui scale: no image ({e}): the interface keeps its size"));
            None
        }
    }
}

/// Records the copy into `cb` (outside rendering): the layer scaled around its centre into our
/// image, its edges stretched across the rest (a full-screen fade still covers the screen, a
/// full-width bar still reaches its sides, transparent edges leave the margins transparent).
pub fn record(cb: hal::CmdBuffer, j: Job) {
    let (w, h, s) = (j.w, j.h, j.s);
    let (dw, dh) = (((w as f32) * s).round().max(1.0) as i32, ((h as f32) * s).round().max(1.0) as i32);
    let (dx, dy) = ((w as i32 - dw) / 2, (h as i32 - dh) / 2);
    let xs = [(0, 1, 0, dx), (0, w as i32, dx, dx + dw), (w as i32 - 1, w as i32, dx + dw, w as i32)];
    let ys = [(0, 1, 0, dy), (0, h as i32, dy, dy + dh), (h as i32 - 1, h as i32, dy + dh, h as i32)];
    let sub = hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let mut blits = Vec::with_capacity(9);
    for &(sx0, sx1, dx0, dx1) in &xs {
        for &(sy0, sy1, dy0, dy1) in &ys {
            if dx1 > dx0 && dy1 > dy0 {
                blits.push(hal::ImageBlit {
                    src_subresource: sub,
                    src_offsets: [hal::Offset3D { x: sx0, y: sy0, z: 0 }, hal::Offset3D { x: sx1, y: sy1, z: 1 }],
                    dst_subresource: sub,
                    dst_offsets: [hal::Offset3D { x: dx0, y: dy0, z: 0 }, hal::Offset3D { x: dx1, y: dy1, z: 1 }],
                });
            }
        }
    }
    let c = hal::Cmd::raw(cb);
    let all = hal::Stages::ALL;
    let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
    // The layer's draws (and the last frame's reads of our image) done; the composite after.
    c.barrier(all, all, &[mb], &[]);
    c.blit_image(j.layer, hal::Layout::General, j.tmp, hal::Layout::General, &blits, j.filter);
    c.barrier(all, all, &[mb], &[]);
}

/// The scale now (1.0: the original's).
pub fn scale() -> f32 {
    crate::pcsettings::ui_size()
}
