//! MetalFX in place of Unreal Engine 5's Temporal Super Resolution (TSR), the upscaler some titles
//! run in five compute programs. A title's pack names the programs by their code
//! (`DS_TSR_METALFX=<dilate>,<decimate>,<reject>,<antialias>,<update>`, hashes in hex): nothing
//! happens in a title that names none. The first still runs, it makes the motion MetalFX takes; in
//! the third's place its inputs are blended (the scene and the layer of see-through surfaces, which
//! TSR blends itself); in the last's they are upscaled into the history image the title reads on
//! from, its half-size level too. `tsrswap 0|1` changes over while a title runs
//! (`DS_TSR_SWAP=0` starts with the title's own).

use crate::gpu::hal::metal::backend::{self as mb, view_object};
use crate::gpu::desc::Tsharp;
use crate::gpu::hal::{self, Backend as _};
use crate::gpu::upscale::{Inputs, Tex};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandBuffer, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLSize, MTLStages, MTLTexture, MTLTextureType,
};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Dilate,
    Decimate,
    Reject,
    AntiAlias,
    Update,
}

const STEPS: [Step; 5] = [Step::Dilate, Step::Decimate, Step::Reject, Step::AntiAlias, Step::Update];

fn parse(list: &str) -> Option<[u64; 5]> {
    let v: Vec<u64> = list.split(',').map(|h| u64::from_str_radix(h.trim(), 16)).collect::<Result<_, _>>().ok()?;
    v.try_into().ok()
}

/// The step of TSR program `hash` is in this title.
pub fn step(hash: u64) -> Option<Step> {
    static PROGRAMS: std::sync::OnceLock<Option<[u64; 5]>> = std::sync::OnceLock::new();
    let programs = PROGRAMS
        .get_or_init(|| {
            let list = std::env::var("DS_TSR_METALFX").ok().filter(|v| !matches!(v.trim(), "" | "0"))?;
            let programs = parse(&list);
            if programs.is_none() {
                crate::warn!("upscaler: DS_TSR_METALFX={list} is not five hashes: the title's own runs");
            }
            programs
        })
        .as_ref()?;
    programs.iter().position(|h| *h == hash).map(|i| STEPS[i])
}

/// MetalFX runs (1), the title's own (0), not read yet (`u8::MAX`).
static ON: AtomicU8 = AtomicU8::new(u8::MAX);
pub fn on() -> bool {
    let v = ON.load(Relaxed);
    if v != u8::MAX {
        return v != 0;
    }
    let on = std::env::var("DS_TSR_SWAP").map_or(true, |v| v.trim() != "0");
    ON.store(on as u8, Relaxed);
    on
}
pub fn set(on: bool) {
    ON.store(on as u8, Relaxed);
    crate::info!("upscaler: {}", if on { "MetalFX in place of the title's TSR" } else { "the title's TSR" });
}

/// Frames upscaled, and frames that fell back to the title's own.
pub static FRAMES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Default)]
struct Flow {
    /// The last frame's upscaling worked: this frame's steps are left out from its first on.
    armed: bool,
    skipping: bool,
    /// This frame's inputs are blended.
    done: bool,
    depth: Option<Tsharp>,
    motion: Option<Tsharp>,
    last_flip: u64,
    sequence: u64,
}
static FLOW: Mutex<Option<Flow>> = Mutex::new(None);

/// What to do in a step's place.
pub enum Act {
    Run,
    Skip,
    /// Blend with (depth, motion); then `blended`.
    Blend(Box<(Tsharp, Tsharp)>),
    /// Upscale into the history image; then `upscaled`.
    Upscale,
}

/// The first step: its depth.
pub fn begin(depth: Option<Tsharp>) {
    let mut g = FLOW.lock();
    let f = g.get_or_insert_default();
    (f.depth, f.motion, f.done, f.skipping) = (depth, None, false, on() && f.armed);
}

/// The second step: the motion the first wrote, as the second reads it (one layer of its image).
pub fn motion(motion: Option<Tsharp>) {
    FLOW.lock().get_or_insert_default().motion = motion;
}

pub fn act(step: Step) -> Act {
    let mut g = FLOW.lock();
    let f = g.get_or_insert_default();
    match step {
        Step::Dilate => Act::Run,
        Step::Decimate if f.skipping => Act::Skip,
        Step::Reject if on() => match (f.depth.take(), f.motion.take()) {
            (Some(d), Some(m)) => Act::Blend(Box::new((d, m))),
            _ => Act::Run,
        },
        Step::AntiAlias if f.skipping && f.done => Act::Skip,
        Step::Update if f.done => Act::Upscale,
        _ => Act::Run,
    }
}

/// The blend was recorded or not. True: the step it stands in for is left out.
pub fn blended(ok: bool) -> bool {
    let mut g = FLOW.lock();
    let f = g.get_or_insert_default();
    f.done = ok;
    f.armed &= ok;
    ok && f.skipping
}

/// The upscaling was recorded or not. True: the step it stands in for is left out. (The first
/// time the title's own steps ran too: its last one writes its own result over ours.)
pub fn upscaled(ok: bool) -> bool {
    let mut g = FLOW.lock();
    let f = g.get_or_insert_default();
    f.armed = ok;
    FRAMES[!ok as usize].fetch_add(1, Relaxed);
    ok && f.skipping
}

/// The frame's number for MetalFX's history: a gap in the title's frames leaves one in it.
pub fn sequence(flip: u64) -> u64 {
    let mut g = FLOW.lock();
    let f = g.get_or_insert_default();
    f.sequence += if flip.saturating_sub(f.last_flip) > 4 { 2 } else { 1 };
    f.last_flip = flip;
    f.sequence
}

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// TSR's inputs as MetalFX takes them: the see-through layer over the scene, the depth, and the
// motion since the last frame as a part of the picture (stored as the root of its size, 16 bits
// each way, in clip space).
kernel void compose(texture2d<float, access::read> scene [[texture(0)]],
                    texture2d<float, access::read> layer [[texture(1)]],
                    texture2d<float, access::read> depth [[texture(2)]],
                    texture2d_array<uint, access::read> motion [[texture(3)]],
                    texture2d<float, access::write> out_color [[texture(4)]],
                    texture2d<float, access::write> out_depth [[texture(5)]],
                    texture2d<float, access::write> out_motion [[texture(6)]],
                    uint2 p [[thread_position_in_grid]]) {
    float4 l = layer.read(p);
    float3 c = scene.read(p).rgb * l.a + l.rgb;
    out_color.write(float4(clamp(c, 0.0, 16376.0), 1.0), p);
    out_depth.write(float4(depth.read(p).r), p);
    uint m = motion.read(p, 0).r;
    float2 v = float2(m & 0xffff, m >> 16) * (4.008 / 65535.0) - 2.004;
    out_motion.write(float4(v * abs(v) * float2(0.25, -0.25), 0.0, 0.0), p);
}

kernel void store_half(texture2d<float, access::read> src [[texture(0)]],
                       texture2d_array<float, access::write> out [[texture(1)]],
                       uint2 p [[thread_position_in_grid]]) {
    uint2 q = p * 2;
    out.write((src.read(q) + src.read(q + uint2(1, 0)) + src.read(q + uint2(0, 1)) + src.read(q + uint2(1, 1))) * 0.25, p, 0);
}
"#;

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct Kernels {
    compose: Pipeline,
    store_half: Pipeline,
    table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
}

struct Img {
    image: hal::Image,
    memory: hal::ImageMemory,
    view: hal::ImageView,
}

/// The upscaler's inputs: colour, depth, motion.
struct Set {
    size: (u32, u32),
    images: [Img; 3],
}

struct State {
    kernels: Option<Kernels>,
    set: Option<Set>,
    retired: Vec<(Set, u64)>,
    /// The last blend: the part of the images drawn and its offset in pixels.
    blended: Option<((u32, u32), (f32, f32))>,
    /// The history layers as MetalFX writes them, kept while frames in flight may use them.
    layers: Vec<(Retained<ProtocolObject<dyn MTLTexture>>, u64)>,
}
unsafe impl Send for State {}
static STATE: Mutex<State> = Mutex::new(State { kernels: None, set: None, retired: Vec::new(), blended: None, layers: Vec::new() });

/// Flips after which no frame in flight uses a retired image.
const RETIRE_FLIPS: u64 = 240;
/// The same for a history layer's view, made every frame.
const LAYER_FLIPS: u64 = 16;

const FORMATS: [hal::Format; 3] = [hal::Format::R16G16B16A16_SFLOAT, hal::Format::R32_SFLOAT, hal::Format::R16G16_SFLOAT];

fn kernels() -> Result<Kernels, String> {
    let d = mb::device();
    let lib = d.dev.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).map_err(|e| format!("TSR kernels: {}", e.localizedDescription()))?;
    let pipe = |name: &str| -> Result<Pipeline, String> {
        let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or(format!("no {name}"))?;
        d.dev.newComputePipelineStateWithFunction_error(&f).map_err(|e| format!("{name}: {}", e.localizedDescription()))
    };
    let atd = MTL4ArgumentTableDescriptor::new();
    atd.setMaxTextureBindCount(7);
    let table = d.dev.newArgumentTableWithDescriptor_error(&atd).map_err(|e| format!("TSR argument table: {}", e.localizedDescription()))?;
    Ok(Kernels { compose: pipe("compose")?, store_half: pipe("store_half")?, table })
}

fn destroy(i: Img) {
    hal::B::destroy_view(i.view);
    hal::B::destroy_image(i.image, i.memory);
}

fn make(format: hal::Format, (width, height): (u32, u32)) -> Result<Img, String> {
    let usage = hal::ImageUsage::SAMPLED | hal::ImageUsage::STORAGE | hal::ImageUsage::COLOR_TARGET | hal::ImageUsage::TRANSFER_SRC | hal::ImageUsage::TRANSFER_DST;
    let d = hal::ImageDesc { format, dim: hal::ImageDim::D2, width, height, depth_or_layers: 1, levels: 1, usage, cube: false, mutable_format: false, block_views: false, samples: 1 };
    let (image, memory, _) = hal::B::create_image(&d, false)?;
    let vd = hal::ViewDesc {
        format,
        dim: hal::ViewDim::D2,
        swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
        range: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 },
        usage: hal::ViewUsage::Any,
        min_lod: 0.0,
    };
    match hal::B::create_view(image, &vd) {
        Ok(view) => Ok(Img { image, memory, view }),
        Err(e) => {
            hal::B::destroy_image(image, memory);
            Err(e)
        }
    }
}

fn make_set(size: (u32, u32)) -> Result<Set, String> {
    let mut made = Vec::new();
    for f in FORMATS {
        match make(f, size) {
            Ok(i) => made.push(i),
            Err(e) => {
                made.into_iter().for_each(destroy);
                return Err(e);
            }
        }
    }
    Ok(Set { size, images: made.try_into().ok().unwrap() })
}

fn tex(i: &Img, format: hal::Format, size: (u32, u32)) -> Tex {
    use ash::vk;
    Tex {
        image: i.image,
        view: i.view,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format: vk::Format::from_raw(format.as_raw()),
        size,
        usage: vk::ImageUsageFlags::empty(),
        layout: vk::ImageLayout::GENERAL,
    }
}

/// One of our kernels over `grid`, after everything recorded before it.
fn run(cb: hal::CmdBuffer, k: &Kernels, pipeline: &Pipeline, textures: &[&ProtocolObject<dyn MTLTexture>], grid: (u32, u32)) {
    mb::encode_external(cb, |mcb: &ProtocolObject<dyn MTL4CommandBuffer>, _| {
        let Some(e) = objc2::rc::autoreleasepool(|_| mcb.computeCommandEncoder()) else { return };
        let before = MTLStages::Dispatch | MTLStages::Blit | MTLStages::Fragment | MTLStages::Vertex;
        e.barrierAfterQueueStages_beforeStages_visibilityOptions(before, MTLStages::Dispatch, MTL4VisibilityOptions::Device);
        for (i, t) in textures.iter().enumerate() {
            unsafe { k.table.setTexture_atIndex(t.gpuResourceID(), i) };
        }
        e.setArgumentTable(Some(&k.table));
        e.setComputePipelineState(pipeline);
        e.dispatchThreads_threadsPerThreadgroup(MTLSize { width: grid.0 as usize, height: grid.1 as usize, depth: 1 }, MTLSize { width: 8, height: 8, depth: 1 });
        e.endEncoding();
    });
}

fn viewed(v: hal::ImageView, what: &str, kind: MTLTextureType) -> Result<&'static ProtocolObject<dyn MTLTexture>, String> {
    // SAFETY: the views live while commands using them are recorded (the core's, and ours).
    let t = unsafe { view_object(v) }.ok_or_else(|| format!("the {what} view has no texture"))?;
    if t.textureType() != kind {
        return Err(format!("the {what} view is a {:?}, not a {kind:?}", t.textureType()));
    }
    Ok(t)
}

/// Blends one frame's inputs for MetalFX. `inputs`: TSR's scene, see-through layer, depth and
/// motion; `size`: the part of them drawn; `jitter`: the frame's offset in its pixels.
pub fn blend(cmd: hal::CmdBuffer, inputs: [&Tex; 4], size: (u32, u32), jitter: (f32, f32), flip: u64) -> Result<(), String> {
    let mut g = STATE.lock();
    let g = &mut *g;
    if g.kernels.is_none() {
        g.kernels = Some(kernels()?);
    }
    let (keep, old): (Vec<_>, Vec<_>) = std::mem::take(&mut g.retired).into_iter().partition(|(_, at)| flip <= at + RETIRE_FLIPS);
    old.into_iter().for_each(|(s, _)| s.images.into_iter().for_each(destroy));
    g.retired = keep;
    if g.set.as_ref().is_none_or(|s| s.size != size) {
        let new = make_set(size)?;
        if let Some(old) = g.set.replace(new) {
            g.retired.push((old, flip));
        }
    }
    let (k, s) = (g.kernels.as_ref().unwrap(), g.set.as_ref().unwrap());
    let mut t = Vec::with_capacity(7);
    let (flat, array) = (MTLTextureType::Type2D, MTLTextureType::Type2DArray);
    for (i, (what, kind)) in inputs.iter().zip([("scene", flat), ("see-through layer", flat), ("depth", flat), ("motion", array)]) {
        t.push(viewed(i.view, what, kind)?);
    }
    for i in &s.images {
        t.push(viewed(i.view, "input", flat)?);
    }
    if FRAMES[0].load(Relaxed) == 0 {
        crate::info!("upscaler: TSR's inputs {:?}, {size:?} of them", t[..4].iter().map(|t| (t.pixelFormat(), t.width(), t.height())).collect::<Vec<_>>());
    }
    run(cmd, k, &k.compose, &t, size);
    g.blended = Some((size, jitter));
    Ok(())
}

/// Upscales the blended frame into the title's history image (`full`, the layer its view starts
/// at) and fills that layer's half-size level.
pub fn upscale(cmd: hal::CmdBuffer, full: Tex, half: Option<hal::ImageView>, out: (u32, u32), flip: u64) -> Result<(), String> {
    let mut g = STATE.lock();
    let g = &mut *g;
    let (size, jitter) = g.blended.take().ok_or("nothing was blended")?;
    let (k, s) = g.kernels.as_ref().zip(g.set.as_ref()).ok_or("nothing was blended")?;
    if out.0 < size.0 || out.1 < size.1 {
        return Err(format!("{size:?} to {out:?}"));
    }
    let history = viewed(full.view, "history", MTLTextureType::Type2DArray)?;
    let half = half.map(|h| viewed(h, "half-size history", MTLTextureType::Type2DArray)).transpose()?;
    // SAFETY: the first level and layer of a view exist.
    let layer = unsafe { history.newTextureViewWithPixelFormat_textureType_levels_slices(history.pixelFormat(), MTLTextureType::Type2D, NSRange::new(0, 1), NSRange::new(0, 1)) }.ok_or("no view of the history layer")?;
    let inp = Inputs {
        color: tex(&s.images[0], FORMATS[0], size),
        depth: tex(&s.images[1], FORMATS[1], size),
        velocity: tex(&s.images[2], FORMATS[2], size),
        output: full,
        in_width: size.0,
        in_height: size.1,
        width: out.0,
        height: out.1,
        ldr: false,
        // (In pixels already; `upscale` scales the clip-space offsets of the titles it was made
        // for by half, its y flipped.)
        jitter_x: jitter.0 * 2.0,
        jitter_y: jitter.1 * -2.0,
        frame: Some(sequence(flip)),
    };
    if !crate::gpu::upscale::record_into(cmd, &inp, Some(&layer)) {
        return Err("MetalFX did not run".into());
    }
    if let Some(h) = half {
        run(cmd, k, &k.store_half, &[&layer, h], (out.0 / 2, out.1 / 2));
    }
    g.layers.retain(|(_, at)| flip <= at + LAYER_FLIPS);
    g.layers.push((layer, flip));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_names_all_five_programs_or_none() {
        assert_eq!(parse("1, a,B,4,ff"), Some([1, 10, 11, 4, 255]));
        assert!(parse("1,2,3,4").is_none() && parse("1,2,3,4,x").is_none() && parse("").is_none());
    }

    /// The first frame runs the title's own steps beside the upscaler, the next ones leave them
    /// out, and a failure gives them back.
    #[test]
    fn steps_are_left_out_only_after_a_frame_that_worked() {
        let t = || Some(Tsharp::decode(&[0; 8]));
        ON.store(1, Relaxed);
        // One frame, its blend and its upscaling working or not: the steps left out.
        let frame = |blend: bool, up: bool| {
            begin(t());
            let decimate = matches!(act(Step::Decimate), Act::Skip);
            motion(t());
            assert!(matches!(act(Step::Reject), Act::Blend(_)));
            let reject = blended(blend);
            let alias = matches!(act(Step::AntiAlias), Act::Skip);
            let update = matches!(act(Step::Update), Act::Upscale) && upscaled(up);
            [decimate, reject, alias, update]
        };
        assert_eq!(frame(true, true), [false; 4]);
        assert_eq!(frame(true, true), [true; 4]);
        assert_eq!(frame(true, false), [true, true, true, false]);
        assert_eq!(frame(true, true), [false; 4]);
        assert_eq!(frame(false, true), [true, false, false, false]);
        assert_eq!(frame(true, true), [false; 4]);
        begin(None);
        assert!(matches!(act(Step::Reject), Act::Run));
    }
}
