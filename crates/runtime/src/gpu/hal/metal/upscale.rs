//! MetalFX's temporal upscaler in the title's TAA's place (`gpu::upscale` on Metal; Windows' is
//! `gpu/upscale.rs` with DLSS, FSR and XeSS, Linux's the stub in platform/unix). The same shared
//! plumbing runs as on Windows: the TAA's colour, depth and motion vectors in at the render size
//! (`Exec::taa_upscale`), our output image out (`gpu::upmerge`, Metal's kernels in
//! hal/metal/upmerge.rs), the composite drawn again at the screen's size (`gpu::upcomp`) and the
//! Upscaling mode's render size (`dispmode`). MetalFX is Apple's own and part of the OS: no
//! library to load, ready wherever `MTLFXTemporalScalerDescriptor supportsDevice:` says so.
//!
//! Its work goes straight into the core's command buffer (`backend::encode_external`): after
//! everything recorded before it (the scaler's `fence`), before everything after it (a queue
//! barrier). The conventions are FSR's (MetalFX takes the same): motion vectors in pixels toward
//! the previous frame (the title's are screen fractions, current minus previous), the jitter as
//! the image's shift in pixels (half the title's clip-space offset, y flipped; `DS_UPSCALE_JITTER`
//! / `upjitter` to try others), reversed depth.
use ash::vk;
use crate::gpu::hal;
use crate::gpu::hal::metal::backend::{self as mb, image_object};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2::msg_send;
use objc2_metal::{MTL4CompilerDescriptor, MTLDevice, MTLPixelFormat, MTLTexture, MTLTextureUsage};
use parking_lot::Mutex;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, Ordering::Relaxed};

#[link(name = "MetalFX", kind = "framework")]
unsafe extern "C" {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Off = 0,
    Xess = 1,
    Dlss = 2,
    Fsr = 3,
    MetalFx = 4,
}

impl Kind {
    fn parse(v: &str) -> Kind {
        match v.trim() {
            "metalfx" | "mfx" => Kind::MetalFx,
            _ => Kind::Off,
        }
    }
    fn from_u8(v: u8) -> Kind {
        if v == Kind::MetalFx as u8 { Kind::MetalFx } else { Kind::Off }
    }
}

pub struct Tex {
    pub image: hal::Image,
    pub view: hal::ImageView,
    pub range: vk::ImageSubresourceRange,
    pub format: vk::Format,
    /// The image's own size (the render size may be a part of it).
    pub size: (u32, u32),
    pub usage: vk::ImageUsageFlags,
    /// Its layout while the upscaler runs.
    pub layout: vk::ImageLayout,
}

/// The inputs of one replacement: the scene colour, depth and motion vectors
/// sampled (at the render size), the output written (at the output size:
/// the same in the native anti-aliasing modes).
pub struct Inputs {
    pub color: Tex,
    pub depth: Tex,
    pub velocity: Tex,
    pub output: Tex,
    /// The render size (the inputs').
    pub in_width: u32,
    pub in_height: u32,
    /// The output size.
    pub width: u32,
    pub height: u32,
    /// The colour is tone-mapped (sRGB-encoded) rather than the HDR scene.
    pub ldr: bool,
    /// The frame's jitter, in pixels of the render size (the title's, `crate::jitter`).
    pub jitter_x: f32,
    pub jitter_y: f32,
    /// The title's frame (as on Windows).
    pub frame: Option<u64>,
}

#[derive(Default)]
pub struct DeviceNeeds { pub extensions: Vec<CString>, pub mutable_descriptor: bool, pub features: Vec<String>, pub sl_graphics_queues: u32, pub sl_compute_queues: u32 }

/// The upscaler chosen now (`Kind` as u8; u8::MAX until read from `DS_UPSCALER` or the settings).
static CHOICE: AtomicU8 = AtomicU8::new(u8::MAX);
static PINNED_TAA: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
/// MetalFX failed for the session (the title's TAA runs).
static FAILED: AtomicBool = AtomicBool::new(false);
static EVAL_OK: AtomicBool = AtomicBool::new(false);
static MIP_BIAS16: AtomicI32 = AtomicI32::new(0);
static JITTER_SCALE: AtomicU64 = AtomicU64::new(0);
/// Test switches (`mfxflags`, `DS_MFX_FLAGS` at the start): 1 depth not reversed, 4 motion vectors zeroed, 8 motion vectors' sign flipped, 16 no input content
/// size, 32 a new history every frame.
pub static FLAGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
fn flags() -> u32 {
    let f = FLAGS.load(Relaxed);
    if f != u32::MAX {
        return f;
    }
    let f = std::env::var("DS_MFX_FLAGS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    FLAGS.store(f, Relaxed);
    f
}
/// Evaluations recorded, and history resets among them (the status line).
pub static EVALS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn choice() -> Kind {
    let v = CHOICE.load(Relaxed);
    if v != u8::MAX {
        return Kind::from_u8(v);
    }
    let k = Kind::parse(&std::env::var("DS_UPSCALER").ok().unwrap_or_default());
    CHOICE.store(k as u8, Relaxed);
    k
}

pub fn set_choice(v: &str) {
    let k = Kind::parse(v);
    if let Some(why) = PINNED_TAA.get() {
        if k != Kind::Off {
            crate::info!("upscaler: MetalFX chosen in the settings, the game's TAA for this run ({why})");
        }
        return;
    }
    if CHOICE.swap(k as u8, Relaxed) != k as u8 {
        crate::info!("upscaler: {}", if k == Kind::Off { "the game's TAA" } else if ready() { "MetalFX" } else { "MetalFX chosen, not available here: the game's TAA" });
    }
}

pub fn pin_taa(why: &'static str) {
    let _ = PINNED_TAA.set(why);
    CHOICE.store(Kind::Off as u8, Relaxed);
}

/// MetalFX's temporal scaler exists on this Mac (and has not failed).
fn ready() -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !FAILED.load(Relaxed)
        && *SUPPORTED.get_or_init(|| {
            let Some(c) = AnyClass::get(c"MTLFXTemporalScalerDescriptor") else { return false };
            let d = mb::device();
            unsafe { msg_send![c, supportsDevice: &*d.dev] }
        })
}

pub fn active() -> bool {
    choice() == Kind::MetalFx && ready()
}
pub fn last_eval_ok() -> bool {
    EVAL_OK.load(Relaxed)
}
pub fn note_sl_present() {}
pub fn offered(name: &str) -> bool {
    Kind::parse(name) == Kind::MetalFx && ready()
}
pub fn choices() -> Vec<(String, String)> {
    let mut v = vec![("off".to_string(), "TAA (the game's)".to_string())];
    if ready() {
        v.push(("metalfx".into(), "MetalFX".into()));
    }
    v
}
pub fn render_scale() -> f32 { 1.0 }
pub fn mip_bias() -> f32 { MIP_BIAS16.load(Relaxed) as f32 / 16.0 }
pub fn mip_bias16() -> i32 { MIP_BIAS16.load(Relaxed) }

/// The textures' level-of-detail bias for the render size against the upscaler's output (as on
/// Windows: the upscaler fills in the detail of the larger size).
pub fn note_sizes(render: (u32, u32), out: (u32, u32)) {
    let b = if active() && render.1 > 0 && render.1 < out.1 { ((render.1 as f32 / out.1 as f32).log2() * 16.0).round() as i32 } else { 0 };
    if MIP_BIAS16.swap(b, Relaxed) != b {
        crate::info!("upscaler: texture bias {:+.2} for {}x{} to {}x{}", b as f32 / 16.0, render.0, render.1, out.0, out.1);
    }
}

pub fn instance_extensions(_avail: &[vk::ExtensionProperties]) -> Vec<CString> { Vec::new() }
pub fn device_needs(_instance: &ash::Instance, _pdev: vk::PhysicalDevice) -> DeviceNeeds { DeviceNeeds::default() }
pub fn apply_features(_f10: &mut vk::PhysicalDeviceFeatures, _f11: &mut vk::PhysicalDeviceVulkan11Features<'_>, _f12: &mut vk::PhysicalDeviceVulkan12Features<'_>, _f13: &mut vk::PhysicalDeviceVulkan13Features<'_>, _n: &DeviceNeeds) {}
pub fn device_created(_instance: &ash::Instance, _pdev: vk::PhysicalDevice, _device: &ash::Device, _qf: u32, _queues: u32) {}
pub fn present_hook() -> Option<vk::PFN_vkQueuePresentKHR> { None }

fn env_pair(name: &str) -> Option<(f32, f32)> {
    let v = std::env::var(name).ok()?;
    let (a, b) = v.split_once([',', ';'])?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// The jitter's scale (multiplied with the title's offset in pixels): `upjitter`, else
/// `DS_UPSCALE_JITTER`, else FSR's (half the title's offset, y flipped).
fn jitter_scale() -> (f32, f32) {
    let live = JITTER_SCALE.load(Relaxed);
    if live != 0 {
        return (f32::from_bits((live >> 32) as u32), f32::from_bits(live as u32));
    }
    static V: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_pair("DS_UPSCALE_JITTER").unwrap_or((0.5, -0.5)))
}

/// Tests: the jitter's scale from now on (`upjitter <x> <y>`).
pub fn set_jitter_scale(x: f32, y: f32) {
    JITTER_SCALE.store(((x.to_bits() as u64) << 32 | y.to_bits() as u64).max(1), Relaxed);
}

fn mv_scale() -> (f32, f32) {
    static V: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_pair("DS_UPSCALE_MV").unwrap_or((1.0, 1.0)))
}

type Key = (MTLPixelFormat, MTLPixelFormat, MTLPixelFormat, MTLPixelFormat, (u32, u32), (u32, u32), bool);

struct Scaler {
    key: Key,
    obj: Retained<AnyObject>,
}

struct State {
    cur: Option<Scaler>,
    /// Scalers of earlier formats or sizes, dropped once no frame in flight can use them.
    retired: Vec<(Scaler, u64)>,
    /// The title's frame of the last evaluation (a gap resets the history).
    last_frame: Option<u64>,
}

struct Shared(State);
unsafe impl Send for Shared {}
static STATE: Mutex<Shared> = Mutex::new(Shared(State { cur: None, retired: Vec::new(), last_frame: None }));

fn fail(msg: impl std::fmt::Display) {
    if !FAILED.swap(true, Relaxed) {
        crate::warn!("upscaler: MetalFX unavailable: {msg} (the game's TAA runs)");
    }
}

fn make(key: Key) -> Result<Retained<AnyObject>, String> {
    let (color, depth, motion, output, input, out, auto_exposure) = key;
    let d = mb::device();
    let c = AnyClass::get(c"MTLFXTemporalScalerDescriptor").ok_or("no MTLFXTemporalScalerDescriptor")?;
    let desc: Retained<AnyObject> = unsafe { msg_send![c, new] };
    unsafe {
        let _: () = msg_send![&*desc, setColorTextureFormat: color];
        let _: () = msg_send![&*desc, setDepthTextureFormat: depth];
        let _: () = msg_send![&*desc, setMotionTextureFormat: motion];
        let _: () = msg_send![&*desc, setOutputTextureFormat: output];
        let _: () = msg_send![&*desc, setInputWidth: input.0 as usize];
        let _: () = msg_send![&*desc, setInputHeight: input.1 as usize];
        let _: () = msg_send![&*desc, setOutputWidth: out.0 as usize];
        let _: () = msg_send![&*desc, setOutputHeight: out.1 as usize];
        // (HDR scene colour, no exposure texture of the title's: MetalFX finds its own. Without
        // auto-exposure MetalFX (macOS 26) asserts in its own pipeline creation,
        // `computeFunction must not be nil`.)
        let _: () = msg_send![&*desc, setAutoExposureEnabled: auto_exposure];
    }
    let compiler = d.dev.newCompilerWithDescriptor_error(&MTL4CompilerDescriptor::new()).map_err(|e| format!("compiler: {}", e.localizedDescription()))?;
    let s: Option<Retained<AnyObject>> = unsafe { msg_send![&*desc, newTemporalScalerWithDevice: &*d.dev, compiler: &*compiler] };
    let s = s.ok_or_else(|| format!("no temporal scaler for colour {color:?}, depth {depth:?}, motion {motion:?}, output {output:?}, {input:?} -> {out:?}"))?;
    crate::info!("upscaler: MetalFX temporal scaler for colour {color:?}, depth {depth:?}, motion {motion:?}, output {output:?}, {}x{} -> {}x{}", input.0, input.1, out.0, out.1);
    Ok(s)
}

const RETIRE_FLIPS: u64 = 240;

/// Encodes MetalFX's evaluation for `inp` into `cmd`. False (the title's TAA output stays) when it
/// could not.
pub fn record(cmd: hal::CmdBuffer, inp: &Inputs) -> bool {
    EVAL_OK.store(false, Relaxed);
    active() && record_into(cmd, inp, None)
}

/// `record` whatever upscaler the settings name (`gpu::tsr`: the title's pack asks for it), into
/// `into` instead of `inp.output`'s image where given.
pub fn record_into(cmd: hal::CmdBuffer, inp: &Inputs, into: Option<&ProtocolObject<dyn MTLTexture>>) -> bool {
    EVAL_OK.store(false, Relaxed);
    if !ready() {
        return false;
    }
    autoreleasepool(|_| match eval(cmd, inp, into) {
        Ok(()) => {
            EVAL_OK.store(true, Relaxed);
            true
        }
        Err(e) => {
            fail(e);
            false
        }
    })
}

fn eval(cmd: hal::CmdBuffer, inp: &Inputs, into: Option<&ProtocolObject<dyn MTLTexture>>) -> Result<(), String> {
    // SAFETY: the images live while commands using them are recorded (the cache's, and ours).
    let tex = |i: hal::Image, what: &str| unsafe { image_object(i) }.ok_or_else(|| format!("the {what} image has no texture"));
    let output = match into {
        Some(t) => t,
        None => tex(inp.output.image, "output")?,
    };
    let (color, depth, motion) = (tex(inp.color.image, "colour")?, tex(inp.depth.image, "depth")?, tex(inp.velocity.image, "motion")?);
    let key: Key = (color.pixelFormat(), depth.pixelFormat(), motion.pixelFormat(), output.pixelFormat(), (inp.in_width, inp.in_height), (inp.width, inp.height), true);
    let frame = crate::gpu::FRAMES.load(Relaxed);
    let mut g = STATE.lock();
    let s = &mut g.0;
    s.retired.retain(|(_, at)| frame <= at + RETIRE_FLIPS);
    let mut reset = false;
    if s.cur.as_ref().is_none_or(|c| c.key != key) {
        let obj = make(key)?;
        let usage = |sel: &str| -> MTLTextureUsage {
            unsafe {
                match sel {
                    "color" => msg_send![&*obj, colorTextureUsage],
                    "depth" => msg_send![&*obj, depthTextureUsage],
                    "motion" => msg_send![&*obj, motionTextureUsage],
                    _ => msg_send![&*obj, outputTextureUsage],
                }
            }
        };
        for (what, t) in [("color", color), ("depth", depth), ("motion", motion), ("output", output)] {
            let need = usage(what);
            if !t.usage().contains(need) {
                return Err(format!("the {what} texture's usage {:?} lacks MetalFX's {need:?}", t.usage()));
            }
        }
        if let Some(old) = s.cur.replace(Scaler { key, obj }) {
            s.retired.push((old, frame));
        }
        reset = true;
    }
    // (A gap in the title's frames, a cut or a load: a new history.)
    if let Some(f) = inp.frame {
        reset |= s.last_frame.is_none_or(|l| f != l + 1);
        s.last_frame = Some(f);
    }
    let fl = flags();
    reset |= fl & 32 != 0;
    let (sx, sy) = jitter_scale();
    let (mx, my) = mv_scale();
    let mv = if fl & 4 != 0 { 0.0 } else if fl & 8 != 0 { -1.0 } else { 1.0 };
    let n = EVALS[0].load(Relaxed);
    if n < 8 || n % 600 == 0 {
        crate::info!("upscaler: MetalFX frame {:?} jitter ({:+.3}, {:+.3}) px, scaled ({:+.3}, {:+.3}); flags {fl}", inp.frame, inp.jitter_x, inp.jitter_y, inp.jitter_x * sx, inp.jitter_y * sy);
    }
    let obj = &*s.cur.as_ref().unwrap().obj;
    unsafe {
        let _: () = msg_send![obj, setColorTexture: color];
        let _: () = msg_send![obj, setDepthTexture: depth];
        let _: () = msg_send![obj, setMotionTexture: motion];
        let _: () = msg_send![obj, setOutputTexture: output];
        if fl & 16 == 0 {
            let _: () = msg_send![obj, setInputContentWidth: inp.in_width as usize];
            let _: () = msg_send![obj, setInputContentHeight: inp.in_height as usize];
        }
        let _: () = msg_send![obj, setJitterOffsetX: inp.jitter_x * sx];
        let _: () = msg_send![obj, setJitterOffsetY: inp.jitter_y * sy];
        let _: () = msg_send![obj, setMotionVectorScaleX: -(inp.in_width as f32) * mx * mv];
        let _: () = msg_send![obj, setMotionVectorScaleY: -(inp.in_height as f32) * my * mv];
        let _: () = msg_send![obj, setDepthReversed: fl & 1 == 0];
        let _: () = msg_send![obj, setReset: reset];
    }
    EVALS[0].fetch_add(1, Relaxed);
    EVALS[1].fetch_add(reset as u64, Relaxed);
    mb::encode_external(cmd, |cb, fence| unsafe {
        let _: () = msg_send![obj, setFence: fence];
        let _: () = msg_send![obj, encodeToCommandBuffer: cb];
    });
    Ok(())
}

/// The status line (none before MetalFX ran).
pub fn status_line() -> String {
    let n = EVALS[0].load(Relaxed);
    if n == 0 {
        return String::new();
    }
    format!("    MetalFX upscaler: {n} evaluations, {} history resets{}\n", EVALS[1].load(Relaxed), if FAILED.load(Relaxed) { " (off: see the warning)" } else { "" })
}

#[allow(dead_code)]
fn _protocol_is_used(_t: &ProtocolObject<dyn MTLTexture>) {}

#[path = "../../upscale_view.rs"]
mod view;
pub use view::main_view;
#[cfg(gpu_vulkan)]
pub use view::SMALL_VIEWS;

// Streamline (DLSS upscaling and DLSS frame generation, `gpu::upscale` and
// `gpu::upscale::framegen` on Windows) is not loaded on Linux yet: these are the same entry
// points, answering "not loaded / off", so the shared code runs unchanged. Linux's own frame
// generation is FSR3's (`gpu::framegen`, platform/unix/framegen.rs).


/// A helper process (shader preparation, checks): loads no Streamline (as on Windows).
pub static HELPER: AtomicBool = AtomicBool::new(false);
pub fn device_call() -> impl Drop { Nothing }
pub fn sl_present_call() -> impl Drop { Nothing }
pub struct Nothing;
impl Drop for Nothing { fn drop(&mut self) {} }
pub fn frame_generation_queues(_graphics: u32, _compute: u32) {}
pub fn frame_generation_queues_missing(_have: u32, _want: u32) {}
pub fn free_retired() {}
pub fn streamline_loaded() -> bool { false }
pub fn streamline_settled(_why: &str) {}
pub fn streamline_trial_end() {}

/// DLSS frame generation through Streamline: off on Linux (see above).
pub mod framegen {
    use crate::gpu::hal;
    use super::Tex;
    use ash::vk;

    /// Streamline's swapchain functions (as on Windows; never given on Linux).
    #[derive(Clone, Copy)]
    pub struct SwapFns {
        pub create: vk::PFN_vkCreateSwapchainKHR,
        pub destroy: vk::PFN_vkDestroySwapchainKHR,
        pub images: vk::PFN_vkGetSwapchainImagesKHR,
        pub acquire: vk::PFN_vkAcquireNextImageKHR,
        pub destroy_surface: vk::PFN_vkDestroySurfaceKHR,
    }
    pub fn active() -> bool { false }
    pub fn enabled() -> bool { false }
    pub fn ready() -> bool { false }
    pub fn wants_proxy() -> bool { false }
    pub fn swap_fns() -> Option<SwapFns> { None }
    pub fn leave_out(_why: &str) {}
    pub fn note_proxied(_on: bool) {}
    pub fn note_camera(_frame: u64, _vc: u64) {}
    pub fn set_player_choice(_n: u32) {}
    pub fn set_test_choice(_n: u32) {}
    pub fn scene(_cmd: hal::CmdBuffer, _frame: u64, _depth: Tex, _mvec: Tex, _extent: (u32, u32), _jitter: (f32, f32)) {}
    pub fn scene_frame() -> Option<u64> { None }
    pub fn frame_of(_buffer: u64) -> Option<u64> { None }
    pub fn output(_buffer: u64) {}
    pub fn swapchain_changing() {}
    pub fn present_begin(_buffer: Option<u64>) -> Option<u64> { None }
    pub fn present_end(_frame: Option<u64>) {}
    pub fn present_ui(_cmd: vk::CommandBuffer, _frame: u64, _bw: u32, _bh: u32, _format: vk::Format, _rect: (u32, u32, u32, u32), _ui: &[(u32, u32, u32, u32)]) -> bool { false }
    pub fn shot(_name: &str) {}
    /// The output pass's targets (never made on Linux).
    pub struct OutputTargets {
        pub hudless_image: hal::Image,
        pub hudless_view: hal::ImageView,
        pub empty_view: hal::ImageView,
    }
    pub fn output_targets(_cmd: hal::CmdBuffer, _frame: u64, _format: vk::Format, _w: u32, _h: u32) -> Option<OutputTargets> { None }
    pub fn capture_alpha(_cmd: hal::CmdBuffer, _t: &OutputTargets, _layer: hal::ImageView, _bound: hal::ImageBinding) {}
    pub fn finish_shot(_fence: vk::Fence) {}
}
