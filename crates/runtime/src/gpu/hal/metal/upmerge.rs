//! The upscaler's output beside the title's TAA on Metal (`gpu::upmerge`'s counterpart; the
//! Vulkan one is `gpu/upmerge.rs`). The title's TAA runs as before: its output's alpha packs
//! per-pixel data later passes read, which no upscaler writes. MetalFX writes an image of ours at
//! the output's size, and a kernel then copies its colour into the TAA's output (or, above the
//! render size, makes it ready for the composite drawn at that size, `gpu::upcomp`), keeping that
//! alpha and applying the exposure the TAA applies to its input (the first float of the TAA's own
//! constant buffer). The kernels are Metal's own (no SPIR-V), encoded straight into the command
//! buffer (`backend::encode_external`).

use crate::gpu::hal::metal::backend::{self as mb, view_object};
use crate::gpu::hal::{self, Backend as _};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandBuffer, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLComputePipelineState,
    MTLBuffer, MTLDevice, MTLLibrary, MTLSize, MTLStages, MTLTexture,
};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const FORMAT: hal::Format = hal::Format::R16G16B16A16_SFLOAT;

/// Images made and freed (the status line).
pub static IMAGES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// The pixel at `p` moved away from its four neighbours' mean by `amount` times the difference,
// kept within its 3x3 neighbourhood's range (no halos): MetalFX does not sharpen, the title's TAA
// does (and the PC tab's Sharpness adds to it).
template <typename T>
float3 sharpened(T t, int2 p, float amount) {
    int2 m = int2(t.get_width(), t.get_height()) - 1;
    auto at = [&](int x, int y) { return t.read(uint2(clamp(p + int2(x, y), int2(0), m))).rgb; };
    float3 c = at(0, 0);
    if (amount <= 0.0) return c;
    float3 lo = c, hi = c, sum = 0.0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        if (x == 0 && y == 0) continue;
        float3 v = at(x, y);
        lo = min(lo, v); hi = max(hi, v);
        if (x == 0 || y == 0) sum += v;
    }
    return clamp(c + amount * (c - sum * 0.25), lo, hi);
}

struct Params { float amount; };

// Each pixel of the TAA's output takes the upscaler's colour times the exposure and keeps its
// own alpha; the upscaler's output is read pixel for pixel at the same size (sharpened), else
// sampled.
kernel void merge(texture2d<float> src [[texture(0)]],
                  texture2d<float, access::read_write> out [[texture(1)]],
                  device const float *exposure [[buffer(0)]],
                  constant Params &k [[buffer(1)]],
                  uint2 gid [[thread_position_in_grid]]) {
    uint w = out.get_width(), h = out.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float3 c;
    if (src.get_width() == w && src.get_height() == h) {
        c = sharpened(src, int2(gid), k.amount);
    } else {
        constexpr sampler lin(filter::linear, address::clamp_to_edge);
        c = src.sample(lin, (float2(gid) + 0.5) / float2(w, h), level(0)).rgb;
    }
    out.write(float4(c * exposure[0], out.read(gid).a), gid);
}

// The upscaler's output (the screen's size) sharpened into the scratch image, times the
// exposure, with the alpha of the TAA output's pixel under it (the render size)...
kernel void merge_up(texture2d<float, access::read> io [[texture(0)]],
                     texture2d<float, access::read> taa [[texture(1)]],
                     texture2d<float, access::write> tmp [[texture(2)]],
                     device const float *exposure [[buffer(0)]],
                     constant Params &k [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint ow = io.get_width(), oh = io.get_height();
    if (gid.x >= ow || gid.y >= oh) return;
    uint2 r = uint2(taa.get_width(), taa.get_height());
    uint2 p = min(uint2((float2(gid) + 0.5) * float2(r) / float2(ow, oh)), r - 1);
    tmp.write(float4(sharpened(io, int2(gid), k.amount) * exposure[0], taa.read(p).a), gid);
}

// ...and copied back (the composite drawn again reads the upscaler's output image).
kernel void copy_back(texture2d<float, access::write> io [[texture(0)]],
                      texture2d<float, access::read> tmp [[texture(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= io.get_width() || gid.y >= io.get_height()) return;
    io.write(tmp.read(gid), gid);
}
"#;

struct Kernels {
    merge: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    merge_up: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    copy_back: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The kernels' constants (the sharpening amount), shared memory.
    params: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
}

struct Img {
    image: hal::Image,
    memory: hal::ImageMemory,
    view: hal::ImageView,
    w: u32,
    h: u32,
}

/// Images of other sizes than the current one and the flip they were put aside at: freed
/// `RETIRE_FLIPS` later, when no frame in flight can use them.
struct State {
    kernels: Option<Kernels>,
    target: Option<Img>,
    /// The merge-up's scratch image (the target's size).
    scratch: Option<Img>,
    retired: Vec<(Img, u64)>,
}

unsafe impl Send for State {}

const RETIRE_FLIPS: u64 = 240;

static STATE: Mutex<State> = Mutex::new(State { kernels: None, target: None, scratch: None, retired: Vec::new() });

fn kernels() -> Result<Kernels, String> {
    let d = mb::device();
    let lib = d.dev.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).map_err(|e| format!("upscaler merge kernels: {}", e.localizedDescription()))?;
    let pipe = |name: &str| -> Result<_, String> {
        let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or(format!("no {name}"))?;
        d.dev.newComputePipelineStateWithFunction_error(&f).map_err(|e| format!("{name}: {}", e.localizedDescription()))
    };
    let atd = MTL4ArgumentTableDescriptor::new();
    atd.setMaxBufferBindCount(2);
    atd.setMaxTextureBindCount(3);
    let table = d.dev.newArgumentTableWithDescriptor_error(&atd).map_err(|e| format!("merge argument table: {}", e.localizedDescription()))?;
    let params = d.dev.newBufferWithLength_options(16, objc2_metal::MTLResourceOptions::StorageModeShared).ok_or("merge constants buffer")?;
    mb::resident_add(params.as_ref());
    mb::commit_residency();
    Ok(Kernels { merge: pipe("merge")?, merge_up: pipe("merge_up")?, copy_back: pipe("copy_back")?, params, table })
}

fn make(w: u32, h: u32) -> Result<Img, String> {
    let usage = hal::ImageUsage::SAMPLED | hal::ImageUsage::STORAGE | hal::ImageUsage::COLOR_TARGET | hal::ImageUsage::TRANSFER_SRC | hal::ImageUsage::TRANSFER_DST;
    let d = hal::ImageDesc { format: FORMAT, dim: hal::ImageDim::D2, width: w, height: h, depth_or_layers: 1, levels: 1, usage, cube: false, mutable_format: false };
    let (image, memory, _) = hal::B::create_image(&d, false)?;
    let vd = hal::ViewDesc {
        format: FORMAT,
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
    Ok(Img { image, memory, view, w, h })
}

fn destroy(i: Img) {
    hal::B::destroy_view(i.view);
    hal::B::destroy_image(i.image, i.memory);
    IMAGES[1].fetch_add(1, Relaxed);
}

/// The status line of the upscaler's output images (none when no upscaler ran).
pub fn status_line() -> String {
    let made = IMAGES[0].load(Relaxed);
    if made == 0 {
        return String::new();
    }
    format!("    upscaler output images: {made} made, {} freed\n", IMAGES[1].load(Relaxed)) + &crate::gpu::upscale::status_line()
}

/// The upscaler's output image at `w`x`h` (made, or taken back from the images of other sizes).
pub fn target(w: u32, h: u32) -> Result<crate::gpu::upscale::Tex, String> {
    use ash::vk;
    let mut g = STATE.lock();
    if g.kernels.is_none() {
        g.kernels = Some(kernels()?);
    }
    let frame = crate::gpu::FRAMES.load(Relaxed);
    let (keep, old): (Vec<_>, Vec<_>) = std::mem::take(&mut g.retired).into_iter().partition(|(i, at)| (i.w, i.h) == (w, h) || frame <= at + RETIRE_FLIPS);
    old.into_iter().for_each(|(i, _)| destroy(i));
    g.retired = keep;
    if g.target.as_ref().is_none_or(|t| (t.w, t.h) != (w, h)) {
        let img = match g.retired.iter().position(|(i, _)| (i.w, i.h) == (w, h)) {
            Some(n) => g.retired.swap_remove(n).0,
            None => {
                let img = make(w, h)?;
                IMAGES[0].fetch_add(1, Relaxed);
                crate::info!("upscaler: output image {w}x{h} made");
                img
            }
        };
        if let Some(old) = g.target.replace(img) {
            g.retired.push((old, frame));
        }
    }
    let t = g.target.as_ref().unwrap();
    Ok(crate::gpu::upscale::Tex {
        image: t.image,
        view: t.view,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format: vk::Format::R16G16B16A16_SFLOAT,
        size: (w, h),
        usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        layout: vk::ImageLayout::GENERAL,
    })
}

/// The upscaler's output image when it is the current one at `w`x`h` (made by `target`).
pub fn current_view(w: u32, h: u32) -> Option<hal::ImageView> {
    STATE.lock().target.as_ref().filter(|t| (t.w, t.h) == (w, h)).map(|t| t.view)
}

/// (Metal has no layouts; the upscaler's encoding orders itself after the TAA.)
pub fn begin(_cb: hal::CmdBuffer, _image: hal::Image) {}

/// MetalFX's sharpening: `DS_MFX_SHARPEN` / `mfxsharpen`, else 0.4 (at the native size the title's TAA's sharpness, measured), plus the PC tab's
/// Sharpness (the presenter's amount: Metal's presenter has no pass of its own).
pub static SHARPEN: AtomicU64 = AtomicU64::new(u64::MAX);
fn sharpen_amount() -> f32 {
    let mut v = SHARPEN.load(Relaxed);
    if v == u64::MAX {
        v = std::env::var("DS_MFX_SHARPEN").ok().and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(0.4).to_bits() as u64;
        SHARPEN.store(v, Relaxed);
    }
    let pc = f32::from_bits(crate::gpu::present::SHARPEN.load(Relaxed));
    (f32::from_bits(v as u32) + if pc.is_finite() { pc } else { 0.0 }).clamp(0.0, 4.0)
}

/// The merge kernels over `grid`: the upscaler's output `t0`, the TAA's output `t1`, the
/// exposure (merge-up: through the scratch image and back).
fn run(cb: hal::CmdBuffer, up: bool, t0: hal::ImageView, t1: hal::ImageView, exposure: hal::BufferRange, grid: (u32, u32)) {
    if !crate::gpu::upscale::last_eval_ok() {
        return;
    }
    let mut g = STATE.lock();
    if up && g.scratch.as_ref().is_none_or(|s| (s.w, s.h) != grid) {
        match make(grid.0, grid.1) {
            Ok(img) => {
                let frame = crate::gpu::FRAMES.load(Relaxed);
                if let Some(old) = g.scratch.replace(img) {
                    g.retired.push((old, frame));
                }
            }
            Err(e) => {
                crate::warn!("upscaler: no scratch image for the merge ({e})");
                return;
            }
        }
    }
    let Some(k) = g.kernels.as_ref() else { return };
    // SAFETY: the views live while commands using them are recorded (the core's, and ours).
    let (Some(a), Some(b)) = (unsafe { view_object(t0) }, unsafe { view_object(t1) }) else { return };
    let tmp = if up {
        match g.scratch.as_ref().and_then(|s| unsafe { view_object(s.view) }) {
            Some(t) => Some(t),
            None => return,
        }
    } else {
        None
    };
    let addr = mb::buffer_gpu_address(exposure.buffer) + exposure.offset;
    let amount = sharpen_amount();
    // (The amount changes only with the settings: one frame in flight may see the new one.)
    unsafe { (k.params.contents().as_ptr() as *mut f32).write(amount) };
    let size = MTLSize { width: grid.0 as usize, height: grid.1 as usize, depth: 1 };
    let tg = MTLSize { width: 8, height: 8, depth: 1 };
    mb::encode_external(cb, |mcb: &ProtocolObject<dyn MTL4CommandBuffer>, _| {
        let Some(e) = mcb.computeCommandEncoder() else { return };
        e.barrierAfterQueueStages_beforeStages_visibilityOptions(MTLStages::Dispatch | MTLStages::Blit | MTLStages::Fragment | MTLStages::Vertex, MTLStages::Dispatch, MTL4VisibilityOptions::Device);
        unsafe {
            k.table.setTexture_atIndex(a.gpuResourceID(), 0);
            k.table.setTexture_atIndex(b.gpuResourceID(), 1);
            if let Some(t) = tmp {
                k.table.setTexture_atIndex(t.gpuResourceID(), 2);
            }
            k.table.setAddress_atIndex(addr, 0);
        }
        unsafe { k.table.setAddress_atIndex(k.params.gpuAddress(), 1) };
        e.setArgumentTable(Some(&k.table));
        e.setComputePipelineState(if up { &k.merge_up } else { &k.merge });
        e.dispatchThreads_threadsPerThreadgroup(size, tg);
        if up {
            e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Dispatch, MTLStages::Dispatch, MTL4VisibilityOptions::Device);
            e.setComputePipelineState(&k.copy_back);
            e.dispatchThreads_threadsPerThreadgroup(size, tg);
        }
        e.endEncoding();
    });
}

/// The merge of the upscaler's output (`src_view`) into the TAA's (`out_view`, `w`x`h`).
#[allow(clippy::too_many_arguments)]
pub fn record(cb: hal::CmdBuffer, src_view: hal::ImageView, _sw: u32, _sh: u32, out_view: hal::ImageView, w: u32, h: u32, exposure: hal::BufferRange) {
    run(cb, false, src_view, out_view, exposure, (w, h));
}

/// The merge-up: the upscaler's output (`io_view`, `ow`x`oh`) made ready for the composite drawn
/// at that size, the TAA's alpha (`taa_view`) laid in.
#[allow(clippy::too_many_arguments)]
pub fn record_up(cb: hal::CmdBuffer, io_view: hal::ImageView, ow: u32, oh: u32, taa_view: hal::ImageView, _rw: u32, _rh: u32, exposure: hal::BufferRange) {
    run(cb, true, io_view, taa_view, exposure, (ow, oh));
}

#[allow(dead_code)]
fn _texture_is_used(_t: &ProtocolObject<dyn MTLTexture>, _l: &ProtocolObject<dyn MTLLibrary>) {}
