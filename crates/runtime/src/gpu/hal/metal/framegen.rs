//! Frame generation on the Metal backend (`gpu::framegen`): MetalFX frame interpolation
//! (`MTL4FXFrameInterpolator`, macOS 26) between the title's real frames.
//!
//! The inputs are the Linux FSR3 path's (docs/linux-frame-generation.md), captured at the same
//! hooks in the core: at the main view's TAA dispatch its depth and motion vectors and the
//! camera constants (`capture_taa`), and at the SDR UI composite a HUDless copy of the scene,
//! made by running the title's composite once more with a transparent UI (`transparent_ui`,
//! `capture_hudless`). The snapshots are copies in this module's own images, recorded in the
//! command buffers in guest order, so the main queue's order makes them ready when the frame
//! is shown.
//!
//! At present (`present`), with the frame before it captured too, MetalFX gets the two HUDless
//! frames as the colour pair, the current depth and motion, and the title's final image (scene
//! and UI) as a precomposited UI texture (`uiTextureComposited`): MetalFX separates the UI and
//! draws it over the generated frame unmoved. The generated frame is shown first, the real one
//! half a real interval later (the presenter runs on the vblank thread; the title's flips and
//! clocks are unchanged).
//!
//! Off by default; PC settings or `DS_FRAME_GENERATION=1` turn it on. Movies are never
//! interpolated.

use crate::gpu::hal::{self, AsRaw};
use crate::gpu::{images, upscale::Tex};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_metal::{
    MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandQueue, MTL4CompilerDescriptor, MTLDevice, MTLEvent, MTLPixelFormat, MTLSharedEvent, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[path = "../../../platform/unix/framegen_constants.rs"]
mod constants;
pub use constants::FrameConstants;

use crate::gpu::hal::metal::backend::{self as mb, device, image_object, resident_add, resident_remove};
type Mtl<P> = Retained<ProtocolObject<P>>;

#[link(name = "MetalFX", kind = "framework")]
unsafe extern "C" {}

/// The setting: u32::MAX until `set_choice` or the environment decided.
static CHOICE: AtomicU32 = AtomicU32::new(u32::MAX);
/// MetalFX refused (no interpolator for the inputs' formats, or the device): off until restart.
static FAILED: AtomicBool = AtomicBool::new(false);
/// Bumped when TAA's inputs were rejected or the setting changed: the next frame starts over.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static ENCODE_NS: AtomicU64 = AtomicU64::new(0);
static PACE_NS: AtomicU64 = AtomicU64::new(0);
/// Set while the presenter shows a generated frame (`timing`).
static PRESENTING_GENERATED: AtomicBool = AtomicBool::new(false);

fn env_choice() -> Option<u32> {
    std::env::var("DS_FRAME_GENERATION").ok().map(|v| u32::from(matches!(v.as_str(), "metalfx" | "1" | "fsr3" | "on")))
}

/// Off unless the player chooses it (PC settings) or `DS_FRAME_GENERATION=1`.
const DEFAULT_ON: u32 = 0;

pub fn wanted(value: u32) -> bool {
    env_choice().map_or(value != 0, |v| v != 0)
}

pub fn set_choice(value: u32) {
    let value = env_choice().unwrap_or(value.min(1));
    if CHOICE.swap(value, Relaxed) != value {
        EPOCH.fetch_add(1, Relaxed);
        if let Some(s) = STATE.lock().0.as_mut() {
            s.current = None;
            s.ready.clear();
        }
        crate::info!("Metal frame generation: {}", if value == 0 { "off" } else { "MetalFX interpolation (experimental)" });
    }
}

pub fn enabled() -> bool {
    let mut c = CHOICE.load(Relaxed);
    if c == u32::MAX {
        c = env_choice().unwrap_or(DEFAULT_ON);
        if CHOICE.compare_exchange(u32::MAX, c, Relaxed, Relaxed).is_ok() && c != 0 {
            crate::info!("Metal frame generation: MetalFX interpolation (experimental; DS_FRAME_GENERATION)");
        }
    }
    c == 1 && !FAILED.load(Relaxed) && !crate::thread::movie_playing()
}

pub fn adaptive_mode() -> bool {
    false
}
pub fn presenting() -> bool {
    false
}
pub fn bypass_present_hook() -> bool {
    false
}
pub fn request_dump() {}
pub fn stop_presenter() {}
pub fn apply_features(_supported: &ash::vk::PhysicalDeviceFeatures, _enabled: &mut ash::vk::PhysicalDeviceFeatures) {}
pub fn adaptive_present<S>(_src: &S) -> Option<bool> {
    None
}
pub fn present_pair<S>(_src: &S) -> bool {
    false
}
pub fn adaptive_counters() -> [u64; 7] {
    [0; 7]
}
/// [generated, interpolations, ns encoding them, ns pacing, 0, skipped, failed].
pub fn telemetry() -> [u64; 7] {
    [GENERATED.load(Relaxed), GENERATED.load(Relaxed), ENCODE_NS.load(Relaxed), PACE_NS.load(Relaxed), 0, SKIPPED.load(Relaxed), FAILED.load(Relaxed) as u64]
}
/// (generated, age, compute) of the frame presented now.
pub fn timing() -> (bool, f64, f64) {
    (PRESENTING_GENERATED.load(Relaxed), 0.0, 0.0)
}

static NOTES: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
/// Bounded diagnostics by stage: the first few of each, then one in 600.
pub fn note(stage: &'static str, detail: impl std::fmt::Display) {
    let n = {
        let mut notes = NOTES.lock();
        let n = notes.entry(stage).or_default();
        *n += 1;
        *n
    };
    if n <= 4 || n % 600 == 0 {
        crate::info!("FG {stage} [{n}]: {detail}");
    }
}

/// The SDR UI composites (`shaderuicompose`), by decoded-code hash (as on Linux).
pub fn composite(addr: u64) -> bool {
    if !enabled() || addr == 0 {
        return false;
    }
    match crate::gpu::shaders::program_hash(addr) {
        Ok(hash) if matches!(hash, 0xb72a4daf3c99cae3 | 0x4eca1d1844c8d0c1) => {
            note("composite recognized", format_args!("ps {addr:#x}, code {hash:#x}"));
            true
        }
        Ok(_) => false,
        Err(e) => {
            note("composite identification failed", e);
            false
        }
    }
}

/// The TAA pass's pointer table: the globals and TAA constants, copied now (the CPU recycles
/// them).
pub fn read_constants(user: u64, size: (u32, u32)) -> Result<FrameConstants, String> {
    let words = |addr: u64, bytes: u64| -> Result<Vec<u32>, String> {
        if addr == 0 || addr & 3 != 0 || !crate::gpu::cp::guest_readable(addr, bytes) {
            return Err(format!("unreadable FG constants {addr:#x}+{bytes:#x}"));
        }
        Ok((0..bytes / 4).map(|i| unsafe { (::platform::guestspace::host(((addr + 4 * i)) as u64) as *const u32).read_volatile() }).collect())
    };
    let table = words(user, 16)?;
    let ptr = |i: usize| table[i] as u64 | (table[i + 1] as u64) << 32;
    let c = FrameConstants::decode(words(ptr(0), 0x2b0)?, words(ptr(2), 0x64)?, size)?;
    note("title camera", format_args!("near {}, far {}, infinite {}, vertical FOV {} rad, jitter {:?}, history {}", c.near, c.far, c.infinite, c.fov, c.jitter, c.history));
    Ok(c)
}

pub fn reject_taa(reason: &str) {
    if let Some(s) = STATE.lock().0.as_mut() {
        s.current = None;
    }
    EPOCH.fetch_add(1, Relaxed);
    note("TAA constants rejected", reason);
}

/// One of this module's images (a snapshot), with its texture.
struct Img {
    image: hal::Image,
    format: hal::Format,
    size: (u32, u32),
}

impl Img {
    fn new(format: hal::Format, size: (u32, u32), depth: bool) -> Result<Img, String> {
        use hal::Backend;
        let mut usage = hal::ImageUsage::SAMPLED | hal::ImageUsage::TRANSFER_DST | hal::ImageUsage::TRANSFER_SRC;
        if depth {
            usage |= hal::ImageUsage::DEPTH_TARGET;
        }
        let d = hal::ImageDesc { format, dim: hal::ImageDim::D2, width: size.0, height: size.1, depth_or_layers: 1, levels: 1, usage, cube: false, mutable_format: false, block_views: false, samples: 1 };
        let (image, _, _) = hal::B::create_image(&d, false)?;
        Ok(Img { image, format, size })
    }

    fn fits(&self, format: hal::Format, size: (u32, u32)) -> bool {
        self.format == format && self.size == size
    }

    fn texture(&self) -> Option<&'static ProtocolObject<dyn MTLTexture>> {
        // SAFETY: the image lives as long as the pool (never destroyed while in use).
        unsafe { image_object(self.image) }
    }
}

/// The copies one real frame's interpolation reads.
#[derive(Default)]
struct Snap {
    depth: Option<Img>,
    motion: Option<Img>,
    hudless: Option<Img>,
}

/// A real frame's inputs: TAA's (then the HUDless colour) in snapshot `snap`.
struct Captured {
    snap: usize,
    id: u64,
    epoch: u64,
    constants: FrameConstants,
}

/// The real frame last shown, the previous colour of the next interpolation.
struct Last {
    snap: usize,
    id: u64,
    at: Instant,
}

/// MetalFX's interpolator for one set of formats and sizes.
struct Gen {
    key: (MTLPixelFormat, MTLPixelFormat, MTLPixelFormat, MTLPixelFormat, (u32, u32), (u32, u32)),
    fi: Retained<AnyObject>,
    output: Mtl<dyn MTLTexture>,
    cbs: Vec<(Mtl<dyn MTL4CommandAllocator>, Mtl<dyn MTL4CommandBuffer>)>,
    done: Mtl<dyn MTLSharedEvent>,
    n: u64,
}

/// Snapshot sets: one per frame between capture and the interpolation that last reads it.
const POOL: usize = 8;

struct State {
    pool: Vec<Snap>,
    next: usize,
    id: u64,
    current: Option<Captured>,
    /// Captured frames by the image their composite drew into (the display buffer shown).
    ready: HashMap<u64, Captured>,
    last: Option<Last>,
    fi_gen: Option<Gen>,
    reset: bool,
    /// The real frames' interval (smoothed, ms).
    interval: f64,
    ui: Option<(hal::Image, hal::ImageView, bool)>,
}

/// (The Metal objects in it are used under the lock only.)
struct Shared(Option<State>);
unsafe impl Send for Shared {}
static STATE: Mutex<Shared> = Mutex::new(Shared(None));

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock();
    let s = g.0.get_or_insert_with(|| State {
        pool: (0..POOL).map(|_| Snap::default()).collect(),
        next: 0,
        id: 0,
        current: None,
        ready: HashMap::new(),
        last: None,
        fi_gen: None,
        reset: true,
        interval: 33.0,
        ui: None,
    });
    f(s)
}

fn copy(cmd: hal::CmdBuffer, src: hal::Image, dst: hal::Image, aspects: hal::Aspects, size: (u32, u32)) {
    let c = hal::Cmd::raw(cmd);
    let all = hal::MemoryBarrier::new(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ | hal::Access::TRANSFER_WRITE);
    c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[all], &[]);
    let layers = hal::ImageLayers { aspect_mask: aspects, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let region = hal::ImageCopy {
        src_subresource: layers,
        src_offset: Default::default(),
        dst_subresource: layers,
        dst_offset: Default::default(),
        extent: hal::Extent3D { width: size.0, height: size.1, depth: 1 },
    };
    c.copy_image(src, hal::Layout::General, dst, hal::Layout::General, &[region]);
    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_READ | hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
    c.barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
}

/// A free snapshot set: none that a captured, shown or about-to-be-shown frame still holds.
fn free_snap(s: &State) -> Option<usize> {
    let held = |k: usize| s.current.as_ref().is_some_and(|c| c.snap == k) || s.ready.values().any(|c| c.snap == k) || s.last.as_ref().is_some_and(|l| l.snap == k);
    (0..POOL).map(|i| (s.next + i) % POOL).find(|&k| !held(k))
}

/// At the TAA dispatch (after it is recorded): its depth and motion copied into a free set.
pub fn capture_taa(cmd: hal::CmdBuffer, depth: Tex, motion: Tex, constants: FrameConstants) {
    if !enabled() {
        return;
    }
    let r = with_state(|s| -> Result<(), String> {
        // (Frames captured but never shown: the oldest go.)
        while s.ready.len() >= POOL - 3 {
            let oldest = *s.ready.iter().min_by_key(|(_, c)| c.id).map(|(k, _)| k).unwrap();
            s.ready.remove(&oldest);
        }
        let Some(k) = free_snap(s) else {
            SKIPPED.fetch_add(1, Relaxed);
            return Err("no free snapshot set".into());
        };
        s.next = (k + 1) % POOL;
        let dfmt = hal::Format::from_raw(depth.format.as_raw());
        let mfmt = hal::Format::from_raw(motion.format.as_raw());
        let snap = &mut s.pool[k];
        if !snap.depth.as_ref().is_some_and(|i| i.fits(dfmt, depth.size)) {
            snap.depth = Some(Img::new(dfmt, depth.size, true)?);
        }
        if !snap.motion.as_ref().is_some_and(|i| i.fits(mfmt, motion.size)) {
            snap.motion = Some(Img::new(mfmt, motion.size, false)?);
        }
        copy(cmd, depth.image, snap.depth.as_ref().unwrap().image, hal::Aspects::DEPTH, depth.size);
        copy(cmd, motion.image, snap.motion.as_ref().unwrap().image, hal::Aspects::COLOR, motion.size);
        s.id += 1;
        s.current = Some(Captured { snap: k, id: s.id, epoch: EPOCH.load(Relaxed), constants });
        Ok(())
    });
    if let Err(e) = r {
        note("TAA capture skipped", e);
    }
}

/// After the HUDless run of the composite: its target copied, the frame ready for its present.
pub fn capture_hudless(cmd: hal::CmdBuffer, target: images::Target) {
    if !enabled() {
        return;
    }
    let r = with_state(|s| -> Result<(), String> {
        let cap = s.current.take().ok_or("no TAA capture before the composite")?;
        let size = (target.width, target.height);
        let snap = &mut s.pool[cap.snap];
        if !snap.hudless.as_ref().is_some_and(|i| i.fits(target.format, size)) {
            snap.hudless = Some(Img::new(target.format, size, false)?);
        }
        copy(cmd, target.image, snap.hudless.as_ref().unwrap().image, hal::Aspects::COLOR, size);
        s.ready.insert(target.image.as_raw(), cap);
        Ok(())
    });
    if let Err(e) = r {
        note("HUDless capture skipped", e);
    }
}

/// A transparent 1x1 image for the HUDless run of the composite (bound as its UI).
pub fn transparent_ui(cmd: hal::CmdBuffer) -> Result<hal::ImageView, String> {
    with_state(|s| -> Result<hal::ImageView, String> {
        if s.ui.is_none() {
            use hal::Backend;
            let img = Img::new(hal::Format::R16G16B16A16_SFLOAT, (1, 1), false)?;
            let d = hal::ViewDesc {
                format: img.format,
                dim: hal::ViewDim::D2,
                swizzle: [hal::Swizzle::R, hal::Swizzle::G, hal::Swizzle::B, hal::Swizzle::A],
                range: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 },
                usage: hal::ViewUsage::Any,
                min_lod: 0.0,
            };
            let view = hal::B::create_view(img.image, &d)?;
            s.ui = Some((img.image, view, false));
        }
        let (image, view, cleared) = s.ui.as_mut().unwrap();
        if !*cleared {
            let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
            hal::Cmd::raw(cmd).clear_color_image(*image, hal::Layout::General, hal::ClearColor::Float([0.0; 4]), &[range]);
            let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
            *cleared = true;
        }
        Ok(*view)
    })
}

fn cls(name: &std::ffi::CStr) -> Result<&'static AnyClass, String> {
    AnyClass::get(name).ok_or_else(|| format!("MetalFX: no class {name:?}"))
}

fn make_gen(key: (MTLPixelFormat, MTLPixelFormat, MTLPixelFormat, MTLPixelFormat, (u32, u32), (u32, u32))) -> Result<Gen, String> {
    let (color, ui, depth, motion, input, output) = key;
    let d = device();
    let desc_cls = cls(c"MTLFXFrameInterpolatorDescriptor")?;
    let supported: bool = unsafe { msg_send![desc_cls, supportsDevice: &*d.dev] };
    if !supported {
        return Err("MetalFX frame interpolation is not supported on this device".into());
    }
    let desc: Retained<AnyObject> = unsafe { msg_send![desc_cls, new] };
    unsafe {
        let _: () = msg_send![&*desc, setColorTextureFormat: color];
        let _: () = msg_send![&*desc, setOutputTextureFormat: color];
        let _: () = msg_send![&*desc, setDepthTextureFormat: depth];
        let _: () = msg_send![&*desc, setMotionTextureFormat: motion];
        let _: () = msg_send![&*desc, setUITextureFormat: ui];
        let _: () = msg_send![&*desc, setInputWidth: input.0 as usize];
        let _: () = msg_send![&*desc, setInputHeight: input.1 as usize];
        let _: () = msg_send![&*desc, setOutputWidth: output.0 as usize];
        let _: () = msg_send![&*desc, setOutputHeight: output.1 as usize];
    }
    let compiler = d.dev.newCompilerWithDescriptor_error(&MTL4CompilerDescriptor::new()).map_err(|e| format!("MetalFX: compiler: {}", e.localizedDescription()))?;
    let fi: Option<Retained<AnyObject>> = unsafe { msg_send![&*desc, newFrameInterpolatorWithDevice: &*d.dev, compiler: &*compiler] };
    let fi = fi.ok_or_else(|| format!("MetalFX refused an interpolator for colour {color:?}, UI {ui:?}, depth {depth:?}, motion {motion:?}, {input:?} -> {output:?}"))?;
    let out_usage: MTLTextureUsage = unsafe { msg_send![&*fi, outputTextureUsage] };
    let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(color, output.0 as usize, output.1 as usize, false) };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(out_usage | MTLTextureUsage::ShaderRead);
    let out = d.dev.newTextureWithDescriptor(&td).ok_or("MetalFX: output texture")?;
    resident_add(out.as_ref());
    mb::commit_residency();
    let cbs = (0..3)
        .map(|_| Ok((d.dev.newCommandAllocator().ok_or("MetalFX: allocator")?, d.dev.newCommandBuffer().ok_or("MetalFX: command buffer")?)))
        .collect::<Result<Vec<_>, String>>()?;
    crate::info!("FG: MetalFX interpolator for colour {color:?}, UI {ui:?}, depth {depth:?}, motion {motion:?}, {input:?} -> {output:?}");
    Ok(Gen { key, fi, output: out, cbs, done: d.dev.newSharedEvent().ok_or("MetalFX: event")?, n: 0 })
}

fn pf(f: hal::Format) -> Result<MTLPixelFormat, String> {
    crate::gpu::hal::metal::format::pixel_format(f).map(|p| p.0).ok_or_else(|| format!("no Metal format for {f:?}"))
}

/// Interpolates between the frame last shown and `image`'s (when both were captured) and shows
/// the result; then waits until the real frame is due. False when nothing was generated (the
/// caller shows the real frame either way).
pub fn present(image: hal::Image, show: impl FnOnce(&ProtocolObject<dyn MTLTexture>)) -> bool {
    if !enabled() {
        return false;
    }
    autoreleasepool(|_| {
        let mut g = STATE.lock();
        let Some(s) = g.0.as_mut() else { return false };
        let now = Instant::now();
        let Some(cap) = s.ready.remove(&image.as_raw()) else {
            note("real frame without captured inputs", format_args!("image {:#x}", image.as_raw()));
            s.last = None;
            return false;
        };
        let prev = s.last.take();
        if let Some(p) = &prev {
            let ms = now.duration_since(p.at).as_secs_f64() * 1e3;
            s.interval = if ms < 150.0 { s.interval * 0.8 + ms * 0.2 } else { s.interval };
        }
        let reset_now = match &prev {
            None => true,
            Some(p) => cap.id != p.id + 1 || !cap.constants.history || cap.epoch != EPOCH.load(Relaxed) || now.duration_since(p.at) > Duration::from_millis(150),
        };
        s.last = Some(Last { snap: cap.snap, id: cap.id, at: now });
        if reset_now {
            s.reset = true;
            note("history reset", format_args!("frame {}", cap.id));
            return false;
        }
        let prev = prev.unwrap();
        let t0 = Instant::now();
        match interpolate(s, image, &cap, prev.snap) {
            Ok(()) => {}
            Err(e) => {
                crate::warn!("FG: {e}; frame generation off");
                FAILED.store(true, Relaxed);
                return false;
            }
        }
        ENCODE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        let half = Duration::from_secs_f64(s.interval * 0.5e-3);
        let out = s.fi_gen.as_ref().unwrap().output.clone();
        drop(g);
        PRESENTING_GENERATED.store(true, Relaxed);
        show(&out);
        PRESENTING_GENERATED.store(false, Relaxed);
        GENERATED.fetch_add(1, Relaxed);
        // The real frame half a real interval after the generated one.
        let due = now + half;
        let t = Instant::now();
        if due > t {
            std::thread::sleep(due - t);
            PACE_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        true
    })
}

fn interpolate(s: &mut State, image: hal::Image, cap: &Captured, prev: usize) -> Result<(), String> {
    // SAFETY: videoout keeps the display buffer's image alive while it is shown.
    let ui = unsafe { image_object(image) }.ok_or("the shown image has no texture")?;
    let cur = &s.pool[cap.snap];
    let (Some(color), Some(depth), Some(motion)) = (cur.hudless.as_ref(), cur.depth.as_ref(), cur.motion.as_ref()) else {
        return Err("incomplete snapshot".into());
    };
    let Some(prev_color) = s.pool[prev].hudless.as_ref() else { return Err("no previous HUDless colour".into()) };
    if prev_color.format != color.format || prev_color.size != color.size {
        s.reset = true;
    }
    let key = (pf(color.format)?, ui.pixelFormat(), pf(depth.format)?, pf(motion.format)?, depth.size, color.size);
    if s.fi_gen.as_ref().is_none_or(|g| g.key != key) {
        if let Some(old) = s.fi_gen.take() {
            resident_remove(ProtocolObject::from_retained(old.output));
        }
        s.fi_gen = Some(make_gen(key)?);
        s.reset = true;
    }
    let reset = std::mem::take(&mut s.reset);
    let c = &cap.constants;
    let g = s.fi_gen.as_mut().unwrap();
    let tex = |i: &Img| i.texture().ok_or_else(|| "a snapshot has no texture".to_string());
    let (color_t, prev_t, depth_t, motion_t) = (tex(color)?, tex(prev_color)?, tex(depth)?, tex(motion)?);
    let fi = &*g.fi;
    unsafe {
        let _: () = msg_send![fi, setColorTexture: color_t];
        let _: () = msg_send![fi, setPrevColorTexture: prev_t];
        let _: () = msg_send![fi, setDepthTexture: depth_t];
        let _: () = msg_send![fi, setMotionTexture: motion_t];
        let _: () = msg_send![fi, setUITexture: ui];
        let _: () = msg_send![fi, setIsUITextureComposited: true];
        let _: () = msg_send![fi, setOutputTexture: &*g.output];
        // TAA's motion is current minus previous, in UV: MetalFX wants pixels toward the previous frame.
        let _: () = msg_send![fi, setMotionVectorScaleX: -(motion.size.0 as f32)];
        let _: () = msg_send![fi, setMotionVectorScaleY: -(motion.size.1 as f32)];
        let _: () = msg_send![fi, setDeltaTime: (s.interval * 1e-3) as f32];
        let _: () = msg_send![fi, setNearPlane: c.near];
        let _: () = msg_send![fi, setFarPlane: if c.infinite { 1.0e6f32 } else { c.far }];
        let _: () = msg_send![fi, setFieldOfView: c.fov.to_degrees()];
        let _: () = msg_send![fi, setAspectRatio: depth.size.0 as f32 / depth.size.1.max(1) as f32];
        let _: () = msg_send![fi, setJitterOffsetX: c.jitter[0]];
        let _: () = msg_send![fi, setJitterOffsetY: c.jitter[1]];
        let _: () = msg_send![fi, setDepthReversed: true];
        let _: () = msg_send![fi, setShouldResetHistory: reset];
    }
    // A command buffer whose last use the GPU finished (three in rotation).
    g.n += 1;
    let n = g.n;
    if n > g.cbs.len() as u64 && !g.done.waitUntilSignaledValue_timeoutMS(n - g.cbs.len() as u64, 1000) {
        return Err("MetalFX work did not complete in a second".into());
    }
    let i = (n % g.cbs.len() as u64) as usize;
    let (alloc, old_cb) = &g.cbs[i];
    // (A fresh command buffer before the allocator's reset: see `Rec::reset_storage`.)
    let cb = device().dev.newCommandBuffer().unwrap_or_else(|| old_cb.clone());
    alloc.reset();
    cb.beginCommandBufferWithAllocator(alloc);
    unsafe {
        let _: () = msg_send![fi, encodeToCommandBuffer: &*cb];
    }
    cb.endCommandBuffer();
    mb::flush_new_images();
    mb::commit(std::slice::from_ref(&cb), 0, " frame generation");
    device().queue.signalEvent_value(g.done.as_ref() as &ProtocolObject<dyn MTLEvent>, n);
    g.cbs[i].1 = cb;
    let _ = sel!(encodeToCommandBuffer:);
    Ok(())
}
