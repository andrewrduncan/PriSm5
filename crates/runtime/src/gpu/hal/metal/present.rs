//! Presenting frames in the window's `CAMetalLayer` (`gpu::present_metal` is the core's door).
//!
//! **Layer.** Set up on the first frame: the backend's device, three drawables at most, display
//! sync on, frame-buffer-only drawables, and the layer's residency set added to the queue (Metal 4
//! makes drawables resident through it). The drawable size follows the layer's pixel size
//! (bounds x contentsScale), checked every frame (window resizes).
//!
//! **Formats.** SDR frames go to a BGRA8Unorm drawable in the sRGB colour space with the values
//! the display buffer stores, as the console's display scans them out: a UNORM source unchanged,
//! an sRGB-format source decoded by the sampler and encoded again (the format of the image the
//! title rendered through does not change what the buffer holds). HDR frames (PQ-encoded BT.2020) go to an
//! extended-dynamic-range layer: RGB10A2Unorm in the ITU-R 2100 PQ colour space, values as they
//! are. The layer switches when the title switches.
//!
//! **Fit.** The frame keeps its aspect, centred, black bars only where the window's aspect differs
//! by 1% or more (`fit`, as the Vulkan presenter), against the layer's size read at each frame. A
//! drawable the layer shows at another size (after a resize, before the next frame) is fitted by
//! the layer itself (`resizeAspect`); a layer that stops following the window is logged. One draw scales it: bilinear up to 2:1 down,
//! beyond that `ceil(ratio)` x `ceil(ratio)` bilinear taps over each pixel's footprint (a box
//! filter: no texels skipped, where one bilinear tap would alias).
//!
//! **Ordering and pacing.** The present command buffer goes on the backend's queue after the
//! batches that rendered the frame, and starts with a queue barrier after all their stages; the
//! queue waits for the drawable and signals it, then the drawable is presented. Up to three
//! frames are in flight (an event counts them); a frame waits at most a second for a free slot,
//! and `nextDrawable` times out after a second (the layer's default): either drops the frame
//! (counted) rather than blocking the flip thread for good.
//!
//! **No layer** (no window, or a hidden one): frames are counted. A window out of view gets no
//! drawables; its frames are counted and skipped (as on Vulkan, `DS_PRESENT_OCCLUDED=1` presents
//! anyway).

use super::backend::{device, flush_new_images, image_object, resident_add, resident_remove, Image};
use super::format::pixel_format;
use crate::gpu::hal::Format;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{Encode, Encoding, msg_send, sel};
use objc2_foundation::{NSRect, NSSize, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueue, MTL4ComputeCommandEncoder, MTL4RenderCommandEncoder, MTL4RenderPassDescriptor,
    MTL4VisibilityOptions, MTLBuffer, MTLClearColor, MTLCompileOptions, MTLDevice, MTLDrawable, MTLEvent, MTLLanguageVersion, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRegion, MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLRenderStages, MTLResidencySet, MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerState, MTLScissorRect, MTLSharedEvent, MTLStages, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

type Mtl<P> = Retained<ProtocolObject<P>>;

/// Frames presented, dropped (no free slot or drawable in time), shown nowhere (no layer), and
/// skipped while the window was out of view.
pub static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const PRESENTED: usize = 0;
const DROPPED: usize = 1;
const HEADLESS: usize = 2;
const OCCLUDED: usize = 3;

/// Frames in flight (and drawables at most).
const SLOTS: usize = 3;

/// Frames presented from a queue of their own (`DS_PRESENT_QUEUE`, default on; 0: on the main
/// queue): its wait for a drawable (until the display lets go of one, up to a refresh) then holds
/// up only the present, not the next frame's work behind it on the main queue (2026-12-08: a
/// ~16 ms stall of the main queue every frame at ~12.5 fps).
fn present_queue() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PRESENT_QUEUE").ok().as_deref() != Some("0"))
}
const WAIT_MS: u64 = 1000;

/// Where a `sw`x`sh` frame goes in a `dw`x`dh` drawable (x, y, width, height): as large as fits
/// with its aspect kept, centred; the whole drawable when the aspects differ by under 1% (the
/// Vulkan presenter's `fit`).
pub fn fit(sw: u32, sh: u32, dw: u32, dh: u32) -> (u32, u32, u32, u32) {
    let (a, b) = (sw as u64 * dh as u64, dw as u64 * sh as u64);
    if sw == 0 || sh == 0 || a.abs_diff(b) * 100 < a.max(b) {
        return (0, 0, dw, dh);
    }
    if a > b {
        let h = ((dw as u64 * sh as u64 + sw as u64 / 2) / sw as u64).clamp(1, dh as u64) as u32;
        (0, (dh - h) / 2, dw, h)
    } else {
        let w = ((dh as u64 * sw as u64 + sh as u64 / 2) / sh as u64).clamp(1, dw as u64) as u32;
        ((dw - w) / 2, 0, w, dh)
    }
}

// ---- CoreGraphics colour spaces -----------------------------------------------------------------

#[repr(C)]
struct CGColorSpaceOpaque {
    _p: [u8; 0],
}

/// A `CGColorSpaceRef` (its Objective-C encoding, for the layer's setter).
#[repr(transparent)]
#[derive(Clone, Copy)]
struct ColorSpace(*mut CGColorSpaceOpaque);
unsafe impl Encode for ColorSpace {
    const ENCODING: Encoding = Encoding::Pointer(&Encoding::Struct("CGColorSpace", &[]));
}
unsafe impl Send for ColorSpace {}
unsafe impl Sync for ColorSpace {}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGColorSpaceCreateWithName(name: *const c_void) -> *mut CGColorSpaceOpaque;
    static kCGColorSpaceSRGB: *const c_void;
    static kCGColorSpaceITUR_2100_PQ: *const c_void;
}

#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}

fn colorspace(hdr: bool) -> ColorSpace {
    static CS: std::sync::OnceLock<[ColorSpace; 2]> = std::sync::OnceLock::new();
    let cs = CS.get_or_init(|| unsafe { [ColorSpace(CGColorSpaceCreateWithName(kCGColorSpaceSRGB)), ColorSpace(CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ))] });
    cs[hdr as usize]
}

// ---- the scaling draw ------------------------------------------------------------------------------

/// The draw's arguments (fragment and vertex buffer 1).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Args {
    /// Source texels per destination pixel (x, y).
    footprint: [f32; 2],
    /// Bilinear taps per pixel and axis.
    taps: [u32; 2],
    /// Re-encode to sRGB (an sRGB source sampled with decode).
    srgb: u32,
    /// The PC tab's Sharpness (`present::SHARPEN`; 0: off), at the size shown.
    sharpen: f32,
    pad: [u32; 2],
}

const SHADERS: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
struct Args { float2 footprint; uint2 taps; uint srgb; float sharpen; };\n\
struct VOut { float4 pos [[position]]; float2 uv; };\n\
vertex VOut present_vs(uint vid [[vertex_id]]) {\n\
    float2 p = float2((vid << 1) & 2, vid & 2);\n\
    VOut o; o.pos = float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0); o.uv = p; return o;\n\
}\n\
static float3 encode_srgb(float3 c) {\n\
    c = saturate(c);\n\
    return select(1.055 * pow(c, 1.0 / 2.4) - 0.055, c * 12.92, c <= 0.0031308);\n\
}\n\
fragment float4 present_fs(VOut i [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], constant Args& a [[buffer(1)]]) {\n\
    float4 c;\n\
    if (a.taps.x <= 1u && a.taps.y <= 1u) {\n\
        c = t.sample(s, i.uv);\n\
    } else {\n\
        // A box over the pixel's footprint: taps x taps bilinear samples at even spacing.\n\
        float2 size = float2(t.get_width(), t.get_height());\n\
        float2 step = a.footprint / float2(a.taps) / size;\n\
        float2 start = i.uv - a.footprint / size * 0.5 + step * 0.5;\n\
        c = float4(0.0);\n\
        for (uint y = 0; y < a.taps.y; y++)\n\
            for (uint x = 0; x < a.taps.x; x++)\n\
                c += t.sample(s, start + step * float2(x, y));\n\
        c /= float(a.taps.x * a.taps.y);\n\
    }\n\
    if (a.sharpen > 0.0 && a.taps.x <= 1u && a.taps.y <= 1u) {\n\
        // The PC tab's Sharpness at the size shown (as the Vulkan presenter's pass): the pixel\n\
        // moved from its four neighbours' mean, within its 3x3 neighbourhood's range.\n\
        float2 d = a.footprint / float2(t.get_width(), t.get_height());\n\
        float3 lo = c.rgb, hi = c.rgb, sum = 0.0;\n\
        for (int y = -1; y <= 1; y++)\n\
            for (int x = -1; x <= 1; x++) {\n\
                if (x == 0 && y == 0) continue;\n\
                float3 v = t.sample(s, i.uv + d * float2(x, y)).rgb;\n\
                lo = min(lo, v); hi = max(hi, v);\n\
                if (x == 0 || y == 0) sum += v;\n\
            }\n\
        c.rgb = clamp(c.rgb + a.sharpen * (c.rgb - sum * 0.25), lo, hi);\n\
    }\n\
    if (a.srgb != 0u) c.rgb = encode_srgb(c.rgb);\n\
    return c;\n\
}\n";

struct Shared<T>(T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// The scaling pipeline drawing into `pf`.
fn pipeline(pf: MTLPixelFormat) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
    static LIB: std::sync::OnceLock<Result<Shared<Mtl<dyn MTLLibrary>>, String>> = std::sync::OnceLock::new();
    static P: Mutex<Option<HashMap<usize, Shared<Mtl<dyn MTLRenderPipelineState>>>>> = Mutex::new(None);
    if let Some(p) = P.lock().unwrap().get_or_insert_with(HashMap::new).get(&pf.0) {
        return Ok(p.0.clone());
    }
    let dev = &device().dev;
    let lib = LIB
        .get_or_init(|| {
            let o = MTLCompileOptions::new();
            o.setLanguageVersion(MTLLanguageVersion::Version3_1);
            dev.newLibraryWithSource_options_error(&NSString::from_str(SHADERS), Some(&o)).map(Shared).map_err(|e| format!("present shaders: {}", e.localizedDescription()))
        })
        .as_ref()
        .map_err(|e| e.clone())?;
    let f = |n: &str| lib.0.newFunctionWithName(&NSString::from_str(n)).ok_or(format!("present shaders: no {n}"));
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(Some(&*f("present_vs")?));
    d.setFragmentFunction(Some(&*f("present_fs")?));
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(pf);
    let p = dev.newRenderPipelineStateWithDescriptor_error(&d).map_err(|e| format!("present pipeline: {}", e.localizedDescription()))?;
    P.lock().unwrap().get_or_insert_with(HashMap::new).insert(pf.0, Shared(p.clone()));
    Ok(p)
}

fn linear_sampler() -> &'static Mtl<dyn MTLSamplerState> {
    static S: std::sync::OnceLock<Shared<Mtl<dyn MTLSamplerState>>> = std::sync::OnceLock::new();
    &S.get_or_init(|| {
        let d = MTLSamplerDescriptor::new();
        d.setMinFilter(MTLSamplerMinMagFilter::Linear);
        d.setMagFilter(MTLSamplerMinMagFilter::Linear);
        d.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
        d.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
        d.setSupportArgumentBuffers(true);
        Shared(device().dev.newSamplerStateWithDescriptor(&d).expect("Metal: present sampler"))
    })
    .0
}

/// The arguments drawing a `sw`x`sh` source into a `w`x`h` rectangle.
fn args(sw: u32, sh: u32, w: u32, h: u32, srgb: bool) -> Args {
    let fp = [sw as f32 / w.max(1) as f32, sh as f32 / h.max(1) as f32];
    // Bilinear up to 2:1 down; beyond, enough taps that none is more than a texel apart.
    let taps = fp.map(|r| if r <= 2.0 { 1 } else { (r.ceil() as u32).min(16) });
    let sharpen = f32::from_bits(crate::gpu::present::SHARPEN.load(std::sync::atomic::Ordering::Relaxed));
    let sharpen = if sharpen.is_finite() { sharpen.clamp(0.0, 4.0) } else { 0.0 };
    Args { footprint: fp, taps, srgb: srgb as u32, sharpen, pad: [0; 2] }
}

/// Records, in `cb`, `src` scaled into `dst` at `rect` (x, y, w, h) with black around it, after
/// all work earlier on the queue. `args_at`: 32 bytes of shared memory for the arguments, `table`
/// the argument table to bind them with.
fn encode(cb: &ProtocolObject<dyn MTL4CommandBuffer>, table: &ProtocolObject<dyn MTL4ArgumentTable>, args_at: (&ProtocolObject<dyn MTLBuffer>, usize), src: &ProtocolObject<dyn MTLTexture>, srgb: bool, dst: &ProtocolObject<dyn MTLTexture>, rect: (u32, u32, u32, u32), overlays: &[(&ProtocolObject<dyn MTLTexture>, (u32, u32, u32, u32), Vec<(u32, u32, u32, u32)>)]) -> Result<(), String> {
    let p = pipeline(dst.pixelFormat())?;
    let a = args(src.width() as u32, src.height() as u32, rect.2, rect.3, srgb);
    unsafe { args_at.0.contents().as_ptr().cast::<u8>().add(args_at.1).cast::<Args>().write_unaligned(a) };
    let rp = MTL4RenderPassDescriptor::new();
    let att = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
    att.setTexture(Some(dst));
    att.setLoadAction(MTLLoadAction::Clear);
    att.setClearColor(MTLClearColor { red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0 });
    att.setStoreAction(MTLStoreAction::Store);
    let e = cb.renderCommandEncoderWithDescriptor(&rp).ok_or("Metal: present render encoder")?;
    // (The frame was rendered by batches committed before: wait for all their stages.)
    let all = MTLStages::Vertex | MTLStages::Fragment | MTLStages::Object | MTLStages::Mesh | MTLStages::Dispatch | MTLStages::Blit;
    e.barrierAfterQueueStages_beforeStages_visibilityOptions(all, MTLStages::Vertex | MTLStages::Fragment, MTL4VisibilityOptions::Device);
    unsafe {
        table.setTexture_atIndex(src.gpuResourceID(), 0);
        table.setSamplerState_atIndex(linear_sampler().gpuResourceID(), 0);
        table.setAddress_atIndex(args_at.0.gpuAddress() + args_at.1 as u64, 1);
    }
    e.setRenderPipelineState(&p);
    e.setArgumentTable_atStages(table, MTLRenderStages::Vertex | MTLRenderStages::Fragment);
    e.setViewport(MTLViewport { originX: rect.0 as f64, originY: rect.1 as f64, width: rect.2 as f64, height: rect.3 as f64, znear: 0.0, zfar: 1.0 });
    unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
    // The overlays (`crate::overlay`) over it at 1:1, each with arguments of its own after the
    // frame's (32 bytes apiece in the slot's 256); the table's bindings are taken at each draw.
    let one = Args { footprint: [1.0, 1.0], taps: [1, 1], srgb: 0, sharpen: 0.0, pad: [0; 2] };
    for (k, (tex, (x, y, w, h), spans)) in overlays.iter().enumerate().take(OVERLAY_MAX) {
        let at = args_at.1 + 32 * (k + 1);
        unsafe {
            args_at.0.contents().as_ptr().cast::<u8>().add(at).cast::<Args>().write_unaligned(one);
            table.setTexture_atIndex(tex.gpuResourceID(), 0);
            table.setAddress_atIndex(args_at.0.gpuAddress() + at as u64, 1);
        }
        e.setViewport(MTLViewport { originX: *x as f64, originY: *y as f64, width: *w as f64, height: *h as f64, znear: 0.0, zfar: 1.0 });
        // (A layer with round corners: drawn clipped to each of its spans, `overlay::spans`.)
        for &(sx, sy, sw, sh) in spans {
            e.setScissorRect(MTLScissorRect { x: (x + sx) as usize, y: (y + sy) as usize, width: sw as usize, height: sh as usize });
            unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
        }
    }
    e.endEncoding();
    Ok(())
}

/// The overlays drawn at most (their arguments share the slot's 256 bytes with the frame's).
const OVERLAY_MAX: usize = 7;

/// A texture holding an overlay's pixels (top-down BGRA8, `w`x`h`).
fn overlay_texture(px: &[u8], w: u32, h: u32) -> Option<Mtl<dyn MTLTexture>> {
    if w == 0 || h == 0 || px.len() < (w * h * 4) as usize {
        return None;
    }
    let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::BGRA8Unorm, w as usize, h as usize, false) };
    td.setUsage(MTLTextureUsage::ShaderRead);
    td.setStorageMode(MTLStorageMode::Shared);
    let tex = device().dev.newTextureWithDescriptor(&td)?;
    let region = MTLRegion { origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 }, size: objc2_metal::MTLSize { width: w as usize, height: h as usize, depth: 1 } };
    unsafe { tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::new(px.as_ptr() as *mut c_void).unwrap(), w as usize * 4) };
    resident_add(tex.as_ref());
    Some(tex)
}

// ---- the presenter -------------------------------------------------------------------------------

struct Slot {
    alloc: Mtl<dyn MTL4CommandAllocator>,
    cb: Mtl<dyn MTL4CommandBuffer>,
    /// The frame's copy for the present queue (`present_queue`), and the main queue's command
    /// buffer making it.
    copy: Option<Mtl<dyn MTLTexture>>,
    calloc: Mtl<dyn MTL4CommandAllocator>,
    ccb: Mtl<dyn MTL4CommandBuffer>,
    /// An uploaded frame (`pixels`), kept until the slot's frame is done.
    upload: Option<Mtl<dyn MTLTexture>>,
    /// Overlay textures replaced at this slot's frame (`Presenter::overlays`): earlier frames
    /// may still read them, so they are released when the slot comes round again.
    retired: Vec<Mtl<dyn MTLTexture>>,
}

struct Presenter {
    layer: usize,
    slots: Vec<Slot>,
    table: Mtl<dyn MTL4ArgumentTable>,
    args: Mtl<dyn MTLBuffer>,
    /// Signalled with each frame's number when its work is done.
    done: Mtl<dyn MTLSharedEvent>,
    /// The present queue (`present_queue`) and the event the main queue signals with each
    /// frame's number once its copy is made.
    pq: Option<Mtl<dyn MTL4CommandQueue>>,
    ready: Mtl<dyn MTLSharedEvent>,
    frame: u64,
    hdr: Option<bool>,
    size: (f64, f64),
    /// Frames in a row whose layer size differed from the window's (`track_size`).
    mismatch: u32,
    /// The overlays' textures (`crate::overlay`), by name, with the key of the pixels they hold.
    overlays: HashMap<&'static str, ((u64, u64), Mtl<dyn MTLTexture>)>,
}
unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

impl Presenter {
    fn new(layer: *mut c_void) -> Result<Presenter, String> {
        let d = device();
        let l = unsafe { &*(::platform::guestspace::host(layer as u64) as *const AnyObject) };
        let mut layer_rs: Option<Mtl<dyn MTLResidencySet>> = None;
        unsafe {
            let _: () = msg_send![l, setDevice: &*d.dev];
            let _: () = msg_send![l, setFramebufferOnly: true];
            let _: () = msg_send![l, setMaximumDrawableCount: SLOTS];
            // (A drawable shown in a layer of another size, between a resize and the next frame
            // or while no frames come (loading, out of view): scaled to fit with its aspect kept,
            // not cropped or stretched.)
            let _: () = msg_send![l, setContentsGravity: &*NSString::from_str("resizeAspect")];
            let _: () = msg_send![l, setDisplaySyncEnabled: std::env::var("DS_DISPLAY_SYNC").ok().as_deref() != Some("0")];
            let responds: bool = msg_send![l, respondsToSelector: sel!(residencySet)];
            if responds {
                let rs: Option<Mtl<dyn MTLResidencySet>> = msg_send![l, residencySet];
                if let Some(rs) = rs {
                    d.queue.addResidencySet(&rs);
                    layer_rs = Some(rs);
                }
            }
        }
        let mut slots = Vec::new();
        for _ in 0..SLOTS {
            slots.push(Slot {
                alloc: d.dev.newCommandAllocator().ok_or("no command allocator")?,
                cb: d.dev.newCommandBuffer().ok_or("no command buffer")?,
                upload: None,
                retired: Vec::new(),
                copy: None,
                calloc: d.dev.newCommandAllocator().ok_or("no command allocator")?,
                ccb: d.dev.newCommandBuffer().ok_or("no command buffer")?,
            });
        }
        let atd = MTL4ArgumentTableDescriptor::new();
        atd.setMaxBufferBindCount(2);
        atd.setMaxTextureBindCount(1);
        atd.setMaxSamplerStateBindCount(1);
        let table = d.dev.newArgumentTableWithDescriptor_error(&atd).map_err(|e| format!("argument table: {}", e.localizedDescription()))?;
        let args = d.dev.newBufferWithLength_options(SLOTS * 256, MTLResourceOptions::StorageModeShared).ok_or("present arguments buffer")?;
        resident_add(args.as_ref());
        let done = d.dev.newSharedEvent().ok_or("no shared event")?;
        let ready = d.dev.newSharedEvent().ok_or("no shared event")?;
        let pq = if present_queue() {
            let q = d.dev.newMTL4CommandQueue().ok_or("no Metal 4 command queue for presenting")?;
            q.addResidencySet(&d.residency);
            if let Some(rs) = &layer_rs {
                q.addResidencySet(rs);
            }
            crate::info!("present: frames presented from a queue of their own (a copy made on the main queue)");
            Some(q)
        } else {
            None
        };
        Ok(Presenter { layer: layer as usize, slots, table, args, done, pq, ready, frame: 0, hdr: None, size: (0.0, 0.0), mismatch: 0, overlays: HashMap::new() })
    }

    fn layer(&self) -> &'static AnyObject {
        unsafe { &*(::platform::guestspace::host(self.layer as u64) as *const AnyObject) }
    }

    /// The layer in the format for SDR or HDR frames.
    fn set_hdr(&mut self, hdr: bool) {
        if self.hdr == Some(hdr) {
            return;
        }
        self.hdr = Some(hdr);
        let l = self.layer();
        let pf = if hdr { MTLPixelFormat::RGB10A2Unorm } else { MTLPixelFormat::BGRA8Unorm };
        unsafe {
            let _: () = msg_send![l, setPixelFormat: pf];
            let _: () = msg_send![l, setColorspace: colorspace(hdr)];
            let _: () = msg_send![l, setWantsExtendedDynamicRangeContent: hdr];
        }
        crate::info!("present: the title's frames are {}", if hdr { "HDR (PQ BT.2020, EDR layer)" } else { "SDR" });
    }

    /// The drawable size: the layer's pixel size (bounds x contentsScale).
    fn track_size(&mut self) -> (u32, u32) {
        let l = self.layer();
        let (b, scale): (NSRect, f64) = unsafe { (msg_send![l, bounds], msg_send![l, contentsScale]) };
        let size = ((b.size.width * scale).round().max(1.0), (b.size.height * scale).round().max(1.0));
        if size != self.size {
            crate::info!("present: drawable {}x{} (the layer's bounds {}x{} points x {scale}; was {}x{})", size.0, size.1, b.size.width, b.size.height, self.size.0, self.size.1);
            self.size = size;
            unsafe {
                let _: () = msg_send![l, setDrawableSize: NSSize::new(size.0, size.1)];
            }
        }
        // (The layer follows the window's view: a layer of another size than the window's pixels
        // for a second shows the frame cropped or stretched there. Logged once per pair of sizes.)
        #[cfg(gpu_metal)]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let win = (crate::gpu::window::CLIENT_W.load(Relaxed) as f64, crate::gpu::window::CLIENT_H.load(Relaxed) as f64);
            if win.0 > 0.0 && ((win.0 - size.0).abs() > 2.0 || (win.1 - size.1).abs() > 2.0) {
                self.mismatch += 1;
                if self.mismatch == 30 {
                    static LAST: Mutex<Option<((u64, u64), (u64, u64))>> = Mutex::new(None);
                    let pair = ((size.0 as u64, size.1 as u64), (win.0 as u64, win.1 as u64));
                    if LAST.lock().unwrap().replace(pair) != Some(pair) {
                        crate::warn!("present: the layer is {}x{} pixels but the window {}x{} for 30 frames: the frame fits the layer, which no longer follows the window", size.0, size.1, win.0, win.1);
                    }
                }
            } else {
                self.mismatch = 0;
            }
        }
        (size.0 as u32, size.1 as u32)
    }

    /// Shows `src` (already rendered on the queue): one frame, or none when no slot or drawable
    /// comes in time.
    fn present(&mut self, src: &ProtocolObject<dyn MTLTexture>, srgb: bool, hdr: bool, upload: Option<Mtl<dyn MTLTexture>>, swap_rb: bool) -> Result<bool, String> {
        self.set_hdr(hdr);
        let (dw, dh) = self.track_size();
        let n = self.frame + 1;
        // The slot's previous frame done (at most a second).
        if n > SLOTS as u64 && !self.done.waitUntilSignaledValue_timeoutMS(n - SLOTS as u64, WAIT_MS) {
            return Ok(false);
        }
        let l = self.layer();
        let drawable: Option<Mtl<dyn MTLDrawable>> = unsafe { msg_send![l, nextDrawable] };
        let Some(drawable) = drawable else { return Ok(false) };
        let target: Mtl<dyn MTLTexture> = unsafe { msg_send![&*drawable, texture] };
        self.frame = n;
        let i = (n % SLOTS as u64) as usize;
        let s = &mut self.slots[i];
        if let Some(old) = std::mem::replace(&mut s.upload, upload) {
            resident_remove(ProtocolObject::from_retained(old));
        }
        for old in s.retired.drain(..) {
            resident_remove(ProtocolObject::from_retained(old));
        }
        let d = device();
        // With a present queue: the frame copied on the main queue (after the batches that
        // rendered it) into the slot's own texture, which the present queue then reads; the
        // title may render into its display buffer again before the present runs.
        let src: &ProtocolObject<dyn MTLTexture> = match &self.pq {
            Some(_) => {
                let fits = s.copy.as_ref().is_some_and(|c| c.width() == src.width() && c.height() == src.height() && c.pixelFormat() == src.pixelFormat());
                if !fits {
                    if let Some(old) = s.copy.take() {
                        resident_remove(ProtocolObject::from_retained(old));
                    }
                    let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(src.pixelFormat(), src.width(), src.height(), false) };
                    td.setStorageMode(MTLStorageMode::Private);
                    td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView);
                    let c = d.dev.newTextureWithDescriptor(&td).ok_or("present: the frame's copy")?;
                    resident_add(c.as_ref());
                    super::backend::commit_residency();
                    s.copy = Some(c);
                }
                let copy = s.copy.as_ref().unwrap();
                s.calloc.reset();
                s.ccb.beginCommandBufferWithAllocator(&s.calloc);
                let e = s.ccb.computeCommandEncoder().ok_or("Metal: present copy encoder")?;
                let all = MTLStages::Vertex | MTLStages::Fragment | MTLStages::Object | MTLStages::Mesh | MTLStages::Dispatch | MTLStages::Blit;
                e.barrierAfterQueueStages_beforeStages_visibilityOptions(all, MTLStages::Blit, MTL4VisibilityOptions::Device);
                unsafe { e.copyFromTexture_toTexture(src, copy) };
                e.endEncoding();
                s.ccb.endCommandBuffer();
                flush_new_images();
                // (In the main queue's order with the batches; timed with them on the timeline.)
                super::backend::commit(std::slice::from_ref(&s.ccb), 0, " present copy");
                d.queue.signalEvent_value(self.ready.as_ref() as &ProtocolObject<dyn MTLEvent>, n);
                copy
            }
            None => src,
        };
        // Red and blue from each other's channel (the display buffer's channel order): a
        // swizzled view of what is drawn, after the copy above (a copy keeps no view's swizzle).
        let swapped = if swap_rb {
            let v = swapped_view(src);
            if v.is_none() {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("present: no swizzled view of the frame ({:?}): red and blue shown swapped", src.pixelFormat()));
            }
            v
        } else {
            None
        };
        let src: &ProtocolObject<dyn MTLTexture> = swapped.as_deref().unwrap_or(src);
        s.alloc.reset();
        s.cb.beginCommandBufferWithAllocator(&s.alloc);
        let rect = fit(src.width() as u32, src.height() as u32, dw.min(target.width() as u32), dh.min(target.height() as u32));
        // The overlays' textures, made again when their pixels change (the one replaced retired
        // with this slot: frames before this one may still read it).
        let layers = crate::overlay::layers(rect, hdr);
        let mut added = false;
        let mut retire = Vec::new();
        for l in &layers {
            if self.overlays.get(l.name).is_some_and(|(k, _)| *k == l.key) {
                continue;
            }
            let first = !self.overlays.contains_key(l.name);
            let Some(tex) = overlay_texture(l.px(), l.w, l.h) else {
                crate::warn!("present: no texture of {}x{} for the {}", l.w, l.h, l.name);
                continue;
            };
            if first {
                crate::info!("present: the {} shown, {}x{} at {},{} over the picture at {rect:?}", l.name, l.w, l.h, l.x, l.y);
            }
            added = true;
            if let Some((_, old)) = self.overlays.insert(l.name, (l.key, tex)) {
                retire.push(old);
            }
        }
        // (An overlay gone: its texture retired too.)
        let gone: Vec<&'static str> = self.overlays.keys().copied().filter(|n| !layers.iter().any(|l| l.name == *n)).collect();
        for n in gone {
            if let Some((_, old)) = self.overlays.remove(n) {
                retire.push(old);
            }
        }
        if added {
            super::backend::commit_residency();
        }
        let draws: Vec<(&ProtocolObject<dyn MTLTexture>, (u32, u32, u32, u32), Vec<(u32, u32, u32, u32)>)> = layers
            .iter()
            .filter_map(|l| self.overlays.get(l.name).filter(|(k, _)| *k == l.key).map(|(_, t)| (&**t, (l.x, l.y, l.w, l.h), l.spans())))
            .collect();
        let r = encode(&s.cb, &self.table, (&self.args, i * 256), src, srgb, &target, rect, &draws);
        drop(draws);
        s.retired.extend(retire);
        s.cb.endCommandBuffer();
        r?;
        if let Some(pq) = &self.pq {
            pq.waitForEvent_value(self.ready.as_ref() as &ProtocolObject<dyn MTLEvent>, n);
            pq.waitForDrawable(&drawable);
            let cbs = [NonNull::from(&*s.cb)];
            unsafe { pq.commit_count(NonNull::new(cbs.as_ptr() as *mut _).unwrap(), 1) };
            pq.signalDrawable(&drawable);
            drawable.present();
            pq.signalEvent_value(self.done.as_ref() as &ProtocolObject<dyn MTLEvent>, n);
            return Ok(true);
        }
        // (New images' clears first: nothing reads one before it is zero.)
        flush_new_images();
        d.queue.waitForDrawable(&drawable);
        let cbs = [NonNull::from(&*s.cb)];
        unsafe { d.queue.commit_count(NonNull::new(cbs.as_ptr() as *mut _).unwrap(), 1) };
        d.queue.signalDrawable(&drawable);
        drawable.present();
        d.queue.signalEvent_value(self.done.as_ref() as &ProtocolObject<dyn MTLEvent>, n);
        Ok(true)
    }
}

/// Presents `src` in `layer` (made the presenter's on first use).
fn show(layer: *mut c_void, src: &ProtocolObject<dyn MTLTexture>, srgb: bool, hdr: bool, upload: Option<Mtl<dyn MTLTexture>>, swap_rb: bool) {
    autoreleasepool(|_| {
        let mut g = PRESENTER.lock().unwrap();
        if g.as_ref().is_some_and(|p| p.layer != layer as usize) {
            *g = None;
        }
        if g.is_none() {
            match Presenter::new(layer) {
                Ok(p) => *g = Some(p),
                Err(e) => {
                    crate::error!("present: {e}");
                    STATS[DROPPED].fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
        }
        match g.as_mut().unwrap().present(src, srgb, hdr, upload, swap_rb) {
            Ok(true) => STATS[PRESENTED].fetch_add(1, Ordering::Relaxed),
            Ok(false) => STATS[DROPPED].fetch_add(1, Ordering::Relaxed),
            Err(e) => {
                crate::error!("present: {e}");
                STATS[DROPPED].fetch_add(1, Ordering::Relaxed)
            }
        };
    });
}

/// The layer to present in, or None (counted) without one or while the window is out of view.
fn target() -> Option<*mut c_void> {
    #[cfg(gpu_metal)]
    let layer = crate::gpu::window::metal_layer_now();
    // (The Vulkan build on macOS has no Metal view on its window.)
    #[cfg(not(gpu_metal))]
    let layer: Option<*mut c_void> = None;
    let Some(layer) = layer else {
        STATS[HEADLESS].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if crate::gpu::window::OCCLUDED.load(Ordering::Acquire) && std::env::var("DS_PRESENT_OCCLUDED").ok().as_deref() != Some("1") {
        STATS[OCCLUDED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some(layer)
}

fn is_srgb(f: Format) -> bool {
    f.name().is_some_and(|n| n.contains("SRGB"))
}

/// Whether a frame in `format` is encoded again after sampling: an sRGB source, so the display
/// shows the values the buffer stores (as the console's scan-out does), not the decoded ones.
fn reencode(format: Format) -> bool {
    is_srgb(format) && pixel_format(format).is_some()
}

/// Shows `image` (rendered by batches already submitted); `hdr`: PQ-encoded BT.2020; `swap_rb`:
/// red and blue shown from each other's channel (the display buffer's channel order,
/// `gpu::present::swapped_order`).
pub fn image(image: Image, format: Format, _width: u32, _height: u32, hdr: bool, swap_rb: bool) {
    let Some(layer) = target() else { return };
    // SAFETY: the core keeps the display buffer's image alive while it is shown.
    let Some(tex) = (unsafe { image_object(image) }) else {
        STATS[DROPPED].fetch_add(1, Ordering::Relaxed);
        return;
    };

    let srgb = reencode(format);
    // Frame generation (`gpu::framegen`): the frame interpolated from the last one and this one
    // first, then this one half a real interval later.
    #[cfg(gpu_metal)]
    if !hdr && crate::gpu::framegen::enabled() {
        crate::gpu::framegen::present(image, |t| show(layer, t, srgb, false, None, swap_rb));
    }
    show(layer, tex, srgb, hdr, None, swap_rb);
}

/// A view of `tex` with red and blue traded (kept per texture: one per display buffer).
fn swapped_view(tex: &ProtocolObject<dyn MTLTexture>) -> Option<Mtl<dyn MTLTexture>> {
    use objc2_foundation::NSRange;
    use objc2_metal::{MTLTextureSwizzle as S, MTLTextureSwizzleChannels};
    struct View(Mtl<dyn MTLTexture>);
    // SAFETY: Metal textures may be used from any thread.
    unsafe impl Send for View {}
    static VIEWS: parking_lot::Mutex<Vec<(usize, View)>> = parking_lot::Mutex::new(Vec::new());
    let key = tex as *const _ as *const () as usize;
    let mut views = VIEWS.lock();
    if let Some((_, v)) = views.iter().find(|(k, _)| *k == key) {
        return Some(v.0.clone());
    }
    let sw = MTLTextureSwizzleChannels { red: S::Blue, green: S::Green, blue: S::Red, alpha: S::Alpha };
    let v = unsafe { tex.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(tex.pixelFormat(), tex.textureType(), NSRange::new(0, 1), NSRange::new(0, 1), sw) }?;
    resident_add(v.as_ref());
    // (Display buffers are few; a texture gone and its address reused would find a stale view,
    // so the list is bounded and the oldest dropped.)
    if views.len() >= 16 {
        views.remove(0);
    }
    views.push((key, View(v.clone())));
    Some(v)
}

/// Shows RGBA8 `data` (`width`x`height`).
pub fn pixels(data: &[u8], width: u32, height: u32) {
    let Some(layer) = target() else { return };
    let Some(tex) = upload(data, width, height) else {
        STATS[DROPPED].fetch_add(1, Ordering::Relaxed);
        return;
    };
    show(layer, &tex.clone(), false, false, Some(tex), false);
}

/// RGBA8 pixels as a shared texture.
fn upload(data: &[u8], width: u32, height: u32) -> Option<Mtl<dyn MTLTexture>> {
    if width == 0 || height == 0 || data.len() < (width * height * 4) as usize {
        return None;
    }
    let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::RGBA8Unorm, width as usize, height as usize, false) };
    td.setUsage(MTLTextureUsage::ShaderRead);
    td.setStorageMode(MTLStorageMode::Shared);
    let d = device();
    let tex = d.dev.newTextureWithDescriptor(&td)?;
    let region = MTLRegion { origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 }, size: objc2_metal::MTLSize { width: width as usize, height: height as usize, depth: 1 } };
    unsafe { tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::new(data.as_ptr() as *mut c_void).unwrap(), width as usize * 4) };
    // (Resident while its frame is in flight: out of the set when its slot is reused.)
    resident_add(tex.as_ref());
    Some(tex)
}

#[cfg(test)]
mod tests;
