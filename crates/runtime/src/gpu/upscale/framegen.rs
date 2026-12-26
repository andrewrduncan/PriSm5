//! Frame generation: NVIDIA's DLSS Frame Generation through Streamline's sl.dlss_g, with
//! sl.reflex and sl.pcl, on cards that have it (RTX 40 and 50; docs/FRAMEGEN.md). Left out of
//! 0.1.10 (the user's word of 2026-12-02): in the game only with `DS_FRAMEGEN=<n>` (`enabled`),
//! its plugins not in the package and NVIDIA's nvngx_dlssg.dll not offered by the launcher; when
//! it ships, the plugins go beside sl.dlss.dll and nvngx_dlssg.dll is the player's own, as
//! nvngx_dlss.dll is.
//!
//! One title frame `f` (the title's own frame counter, `crate::jitter`) goes through:
//! - the jitter hook (the title's thread): `note_camera` keeps f's camera, read from the view
//!   constants the title builds for the GPU (`[rdi+0x40]`, FINDINGS.md 2026-12-01 "The camera for
//!   frame generation");
//! - the TAA dispatch's recording (`scene`): f's constants, once (the camera, the jitter, the
//!   motion vectors' scale: `fill_camera`, also for DLSS's evaluation), and f's depth and motion
//!   vectors tagged for Streamline, which copies them in that command buffer (`eOnlyValidNow`: the
//!   title's next frame reuses them before f is shown); the simulation and render-submit markers;
//! - the output pass's recording (`output`): the display buffer it draws tied to f;
//! - the present of that buffer (`present`, the vblank thread): f's present markers around
//!   Streamline's present, which shows the generated frames before f.
//! The swapchain goes through Streamline's proxies while frame generation is chosen
//! (`swap_fns`), and is made again without them when it is not (Streamline's guide, section 18).

use crate::gpu::vk::FreeTracked as _;
use super::*;

const SL_FEATURE_DLSS_G: u32 = 1000;
const SL_FEATURE_REFLEX: u32 = 3;
const SL_FEATURE_PCL: u32 = 4;
/// The features frame generation loads beside DLSS.
pub(super) const FEATURES: [u32; 3] = [SL_FEATURE_DLSS_G, SL_FEATURE_REFLEX, SL_FEATURE_PCL];
/// PreferenceFlags::eUseFrameBasedResourceTagging (slSetTagForFrame).
pub(super) const SL_FRAME_BASED_TAGGING: u64 = 1 << 7;

const SL_DLSSG_OPTIONS: SlType = SlType(0xfac5f1cb, 0x2dfd, 0x4f36, [0xa1, 0xe6, 0x3a, 0x9e, 0x86, 0x52, 0x56, 0xc5]);
const SL_DLSSG_STATE: SlType = SlType(0xcc8ac8e1, 0xa179, 0x44f5, [0x97, 0xfa, 0xe7, 0x41, 0x12, 0xf9, 0xbc, 0x61]);
const SL_REFLEX_OPTIONS: SlType = SlType(0xf03af81a, 0x6d0b, 0x4902, [0xa6, 0x51, 0xc4, 0x96, 0x5e, 0x21, 0x54, 0x34]);
/// ResourceLifecycle::eOnlyValidNow.
const SL_ONLY_VALID_NOW: u32 = 0;
// PCLMarker.
const PCL_SIM_START: u32 = 0;
const PCL_SIM_END: u32 = 1;
const PCL_SUBMIT_START: u32 = 2;
const PCL_SUBMIT_END: u32 = 3;
const PCL_PRESENT_START: u32 = 4;
const PCL_PRESENT_END: u32 = 5;
// DLSSGMode.
const DLSSG_OFF: u32 = 0;
const DLSSG_ON: u32 = 1;
// DLSSGFlags.
const DLSSG_SHOW_ONLY_INTERPOLATED: u32 = 1 << 0;
const DLSSG_RETAIN_WHEN_OFF: u32 = 1 << 3;
/// ReflexMode::eLowLatency.
const REFLEX_LOW_LATENCY: u32 = 1;

/// sl::DLSSGOptions (version 5).
#[repr(C)]
struct SlDlssgOptions {
    base: SlBase,
    mode: u32,
    num_frames_to_generate: u32,
    flags: u32,
    dynamic_res_width: u32,
    dynamic_res_height: u32,
    num_back_buffers: u32,
    mvec_depth_width: u32,
    mvec_depth_height: u32,
    color_width: u32,
    color_height: u32,
    color_buffer_format: u32,
    mvec_buffer_format: u32,
    depth_buffer_format: u32,
    hudless_buffer_format: u32,
    ui_buffer_format: u32,
    on_error_callback: *const c_void,
    reserved15: u8,
    queue_parallelism_mode: u32,
    ui_recomposition: u8,
    dynamic_target_frame_rate: f32,
}

/// sl::DLSSGState (version 4).
#[repr(C)]
struct SlDlssgState {
    base: SlBase,
    vram: u64,
    status: u32,
    min_width_or_height: u32,
    frames_presented: u32,
    max_frames_to_generate: u32,
    reserved4: u8,
    vsync_available: u8,
    fence: *const c_void,
    fence_value: u64,
    dynamic_mfg: u8,
}

/// sl::ReflexOptions (version 1).
#[repr(C)]
struct SlReflexOptions {
    base: SlBase,
    mode: u32,
    frame_limit_us: u32,
    use_markers_to_optimize: bool,
    virtual_key: u16,
    id_thread: u32,
}

/// What frame generation asks of the instance and device (its three features' requirements).
#[derive(Default)]
pub(super) struct FgReqs {
    pub instance_ext: Vec<CString>,
    pub device_ext: Vec<CString>,
    pub features12: Vec<String>,
    pub features13: Vec<String>,
    pub graphics_queues: u32,
    pub compute_queues: u32,
    pub optical_flow_queues: u32,
}

/// Frame generation's files in Streamline's folder: its plugins and NVIDIA's runtime.
pub(super) fn files_present(dir: &Path) -> bool {
    ["sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll", "nvngx_dlssg.dll"].iter().all(|f| dir.join(f).is_file())
}

/// The three features' requirements, merged (slGetFeatureRequirements after slInit).
pub(super) unsafe fn requirements(get: unsafe extern "C" fn(u32, *mut SlFeatureRequirements) -> i32) -> Result<FgReqs, String> {
    let mut out = FgReqs::default();
    for f in FEATURES {
        let mut r: SlFeatureRequirements = unsafe { std::mem::zeroed() };
        r.base = SlBase::new(SL_FEATURE_REQUIREMENTS, 2);
        let res = unsafe { get(f, &mut r) };
        if res != SL_OK {
            return Err(format!("feature {f}'s requirements: Streamline result {res}"));
        }
        // (FeatureRequirementFlags::eVulkanSupported.)
        if f == SL_FEATURE_DLSS_G && r.flags & 4 == 0 {
            return Err("frame generation does not support Vulkan here".into());
        }
        let push = |v: &mut Vec<CString>, n: u32, p: *const *const c_char| {
            for e in unsafe { names(n, p) } {
                if !v.contains(&e) {
                    v.push(e);
                }
            }
        };
        push(&mut out.instance_ext, r.vk_num_instance_extensions, r.vk_instance_extensions);
        push(&mut out.device_ext, r.vk_num_device_extensions, r.vk_device_extensions);
        for (dst, n, p) in [(&mut out.features12, r.vk_num_features12, r.vk_features12), (&mut out.features13, r.vk_num_features13, r.vk_features13)] {
            for e in unsafe { names(n, p) } {
                let s = e.to_string_lossy().into_owned();
                if !dst.contains(&s) {
                    dst.push(s);
                }
            }
        }
        out.graphics_queues += r.vk_graphics_queues;
        out.compute_queues += r.vk_compute_queues;
        out.optical_flow_queues += r.vk_optical_flow_queues;
    }
    Ok(out)
}

/// Frame generation's support on this card (slIsFeatureSupported for DLSS-G), before the device.
pub(super) fn supported(s: &SlLib, pdev: vk::PhysicalDevice) -> Result<(), String> {
    let info = SlAdapterInfo { base: SlBase::new(SL_ADAPTER_INFO, 1), luid: std::ptr::null(), luid_size: 0, vk_physical_device: pdev };
    let r = {
        let _call = sl_call();
        unsafe { (s.is_supported)(SL_FEATURE_DLSS_G, &info) }
    };
    if r != SL_OK {
        return Err(format!("not supported on this GPU or driver (Streamline result {r}: it needs an RTX 40 or 50 card)"));
    }
    Ok(())
}

/// Streamline's swapchain functions (its proxies while frame generation is chosen).
#[derive(Clone, Copy)]
pub struct SwapFns {
    pub create: vk::PFN_vkCreateSwapchainKHR,
    pub destroy: vk::PFN_vkDestroySwapchainKHR,
    pub images: vk::PFN_vkGetSwapchainImagesKHR,
    pub acquire: vk::PFN_vkAcquireNextImageKHR,
    /// The window's surface: Streamline learns the window from a surface made through its proxy
    /// ("could not find a window corresponding to this application" otherwise).
    pub create_surface: vk::PFN_vkCreateWin32SurfaceKHR,
    pub destroy_surface: vk::PFN_vkDestroySurfaceKHR,
}

struct Fns {
    set_options: unsafe extern "C" fn(*const SlViewport, *const SlDlssgOptions) -> i32,
    get_state: unsafe extern "C" fn(*const SlViewport, *mut SlDlssgState, *const SlDlssgOptions) -> i32,
    reflex_options: unsafe extern "C" fn(*const SlReflexOptions) -> i32,
    marker: unsafe extern "C" fn(u32, *const c_void) -> i32,
    set_tag: unsafe extern "C" fn(*const c_void, *const SlViewport, *const SlResourceTag, u32, vk::CommandBuffer) -> i32,
    swap: SwapFns,
}

// SAFETY: plain function pointers into libraries that stay loaded.
unsafe impl Send for Fns {}
unsafe impl Sync for Fns {}

static FNS: std::sync::OnceLock<Fns> = std::sync::OnceLock::new();
/// Frame generation can run (`device_ready` went through).
static READY: AtomicBool = AtomicBool::new(false);
/// Its frames to generate at most (DLSSGState::numFramesToGenerateMax) and the least swapchain
/// side it runs at.
static MAX_GENERATED: AtomicU32 = AtomicU32::new(1);
static MIN_SIDE: AtomicU32 = AtomicU32::new(0);
/// Why it is not offered (for the PC menu's note and the log), when it is not.
static WHY_NOT: Mutex<String> = Mutex::new(String::new());

/// Frame generation was left out for `why` (logged once per reason).
pub(super) fn left_out(why: &str) {
    let mut w = WHY_NOT.lock();
    if *w != why {
        crate::info!("upscaler: frame generation is not offered: {why}");
        *w = why.to_string();
    }
}

/// Why frame generation is not offered ("" while it is, or before the device).
pub fn why_not() -> String {
    WHY_NOT.lock().clone()
}

/// Frame generation can run on this device.
pub fn ready() -> bool {
    READY.load(Relaxed)
}

/// The largest multiplier this card offers (2: one generated frame a frame; 3, 4 with more).
pub fn max_multiplier() -> u32 {
    MAX_GENERATED.load(Relaxed) + 1
}

/// After slSetVulkanInfo (the dlss-init thread): Streamline's frame generation, Reflex and PCL
/// functions, its swapchain proxies, Reflex's low-latency mode, the first state.
pub(super) fn device_ready(s: &SlLib, instance: vk::Instance, device: vk::Device) {
    let Some(set_tag) = s.set_tag else {
        left_out("Streamline lacks slSetTagForFrame");
        return;
    };
    let feature = |f: u32, name: &CStr| -> Option<*const c_void> {
        let mut p: *const c_void = std::ptr::null();
        let r = unsafe { (s.feature_function)(f, name.as_ptr(), &mut p) };
        (r == SL_OK && !p.is_null()).then_some(p)
    };
    // SAFETY: Streamline's loader functions, valid for this instance and device.
    let inst_fn = |name: &CStr| -> Option<unsafe extern "system" fn()> { unsafe { (s.gipa)(instance, name.as_ptr()) } };
    let dev_fn = |name: &CStr| -> Option<unsafe extern "system" fn()> {
        unsafe {
            let gdpa: Option<vk::PFN_vkGetDeviceProcAddr> = std::mem::transmute((s.gipa)(instance, c"vkGetDeviceProcAddr".as_ptr()));
            gdpa.and_then(|g| g(device, name.as_ptr()))
        }
    };
    let fns = (|| -> Option<Fns> {
        // SAFETY: the signatures of sl_dlss_g.h, sl_reflex.h, sl_pcl.h and Vulkan's.
        unsafe {
            Some(Fns {
                set_options: std::mem::transmute(feature(SL_FEATURE_DLSS_G, c"slDLSSGSetOptions")?),
                get_state: std::mem::transmute(feature(SL_FEATURE_DLSS_G, c"slDLSSGGetState")?),
                reflex_options: std::mem::transmute(feature(SL_FEATURE_REFLEX, c"slReflexSetOptions")?),
                marker: std::mem::transmute(feature(SL_FEATURE_PCL, c"slPCLSetMarker")?),
                set_tag,
                swap: SwapFns {
                    create: std::mem::transmute(dev_fn(c"vkCreateSwapchainKHR")?),
                    destroy: std::mem::transmute(dev_fn(c"vkDestroySwapchainKHR")?),
                    images: std::mem::transmute(dev_fn(c"vkGetSwapchainImagesKHR")?),
                    acquire: std::mem::transmute(dev_fn(c"vkAcquireNextImageKHR")?),
                    create_surface: std::mem::transmute(inst_fn(c"vkCreateWin32SurfaceKHR")?),
                    destroy_surface: std::mem::transmute(inst_fn(c"vkDestroySurfaceKHR")?),
                },
            })
        }
    })();
    let Some(fns) = fns else {
        left_out("Streamline's frame generation functions are missing");
        return;
    };
    let reflex = SlReflexOptions { base: SlBase::new(SL_REFLEX_OPTIONS, 1), mode: REFLEX_LOW_LATENCY, frame_limit_us: 0, use_markers_to_optimize: false, virtual_key: 0, id_thread: 0 };
    let r = unsafe { (fns.reflex_options)(&reflex) };
    if r != SL_OK {
        left_out(&format!("Reflex's low-latency mode was refused (Streamline result {r})"));
        return;
    }
    let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
    let mut st: SlDlssgState = unsafe { std::mem::zeroed() };
    st.base = SlBase::new(SL_DLSSG_STATE, 4);
    let r = unsafe { (fns.get_state)(&viewport, &mut st, std::ptr::null()) };
    if r != SL_OK {
        left_out(&format!("its state could not be read (Streamline result {r})"));
        return;
    }
    MAX_GENERATED.store(st.max_frames_to_generate.max(1), Relaxed);
    MIN_SIDE.store(st.min_width_or_height, Relaxed);
    crate::info!(
        "upscaler: frame generation ready (up to {} generated frames a frame: {}x at most; swapchain sides of {} or more; VSync with it {})",
        st.max_frames_to_generate,
        st.max_frames_to_generate + 1,
        st.min_width_or_height,
        if st.vsync_available == SL_TRUE { "available" } else { "not available on Vulkan" }
    );
    let _ = FNS.set(fns);
    WHY_NOT.lock().clear();
    READY.store(true, Relaxed);
    // (A swapchain made before this was made without Streamline's proxies.)
    if wanted() > 1 {
        crate::gpu::window::RESIZED.store(true, SeqCst);
    }
}

// ---------------------------------------------------------------------------
// The player's choice.

/// The multiplier chosen for tests (`framegen <n>`, control; `DS_FRAMEGEN=<n>`), 0 unset.
static TEST_CHOICE: AtomicU32 = AtomicU32::new(0);
/// The player's: the PC settings' Frame Generation (1 Off, 2 to 4 the multiplier).
static PLAYER_CHOICE: AtomicU32 = AtomicU32::new(1);

/// The PC settings' Frame Generation (`pcsettings`, at each application of the settings).
pub fn set_player_choice(n: u32) {
    let n = n.clamp(1, 4);
    if PLAYER_CHOICE.swap(n, Relaxed) != n {
        crate::info!("upscaler: frame generation {} chosen in the settings{}", if n == 1 { "off".to_string() } else { format!("{n}x") }, match () {
            _ if n == 1 => String::new(),
            _ if !ready() => format!(" (not running here: {})", { let w = why_not(); if w.is_empty() { "not ready yet".to_string() } else { w } }),
            _ if n > max_multiplier() => format!(" (this card runs {}x at most)", max_multiplier()),
            _ => String::new(),
        });
        crate::gpu::window::RESIZED.store(true, SeqCst);
    }
}
/// `DS_FRAMEGEN_ONLY_GENERATED=1` (diagnosis): Streamline shows only the generated frames, so a
/// screenshot of the window shows one (DLSSGFlags::eShowOnlyInterpolatedFrame).
static ONLY_GENERATED: AtomicU8 = AtomicU8::new(2);

/// The multiplier chosen (1: off): a test's (`framegen <n>`, `DS_FRAMEGEN`) over the player's.
pub fn wanted() -> u32 {
    let t = TEST_CHOICE.load(Relaxed);
    let n = if t != 0 { t } else { std::env::var("DS_FRAMEGEN").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or_else(|| PLAYER_CHOICE.load(Relaxed)) };
    n.clamp(1, 4)
}

/// `framegen <n>` (control, tests): the multiplier from now on (only where the game has frame
/// generation, `enabled`: else nothing to choose, and no swapchain made again for it).
pub fn set_test_choice(n: u32) {
    if !enabled() {
        crate::info!("upscaler: frame generation {}x asked for (control): not in this version (DS_FRAMEGEN=<n> from the start)", n.clamp(1, 4));
        return;
    }
    TEST_CHOICE.store(n.clamp(1, 4), Relaxed);
    crate::info!("upscaler: frame generation {}x chosen (control)", n.clamp(1, 4));
    crate::gpu::window::RESIZED.store(true, SeqCst);
}

fn only_generated() -> bool {
    let v = ONLY_GENERATED.load(Relaxed);
    if v != 2 {
        return v == 1;
    }
    let on = std::env::var("DS_FRAMEGEN_ONLY_GENERATED").is_ok_and(|v| v == "1");
    ONLY_GENERATED.store(on as u8, Relaxed);
    on
}

/// Frame generation is in this build's game: only with `DS_FRAMEGEN=<n>` (development; n the
/// multiplier from the start, 1 off, `wanted`). Left out of 0.1.10 by the user's word of
/// 2026-12-02 (on the screen it was shaky, its generated frames did not reach a borderless
/// window, and the game's own rate fell 47.5 -> 40.8 fps: FINDINGS.md): without it Streamline
/// starts with DLSS alone, as in 0.1.9, and the PC tab has no row for it.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FRAMEGEN").ok().and_then(|v| v.trim().parse::<u32>().ok()).is_some())
}

/// The swapchain goes through Streamline's proxies: frame generation can run and is chosen.
pub fn wants_proxy() -> bool {
    ready() && wanted() > 1 && !LEFT_OUT.load(Relaxed)
}

/// Frame generation left out for the session (`leave_out`).
static LEFT_OUT: AtomicBool = AtomicBool::new(false);

/// Streamline's surface or swapchain could not be made (`present::create_swapchain`): frame
/// generation is left out for the session and the window's surface and swapchain are made
/// natively at once. Until the review of 2026-12-02 the same failing call was made again at each
/// frame and at each start, the picture frozen, and a failed surface left none at all.
pub fn leave_out(why: &str) {
    if !LEFT_OUT.swap(true, Relaxed) {
        crate::warn!("upscaler: frame generation left out for this session: Streamline's swapchain could not be made ({why})");
    }
}

/// Streamline's swapchain functions (`wants_proxy`).
pub fn swap_fns() -> Option<SwapFns> {
    FNS.get().map(|f| f.swap)
}

// ---------------------------------------------------------------------------
// The camera.

/// One title frame's camera: its projection without jitter and its world-to-view matrix (row
/// major, for row vectors: the title's and Streamline's convention), its place and axes.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub frame: u64,
    pub proj: SlMatrix,
    pub view: SlMatrix,
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fwd: [f32; 3],
    pub near: f32,
    pub far: f32,
}

static CAMERAS: Mutex<std::collections::VecDeque<Camera>> = Mutex::new(std::collections::VecDeque::new());
static CAMERA_BAD: AtomicU64 = AtomicU64::new(0);

/// The main camera of title frame `frame`, read from the view constants the title builds for it
/// (`vc`: `[rdi+0x40]` at the jitter function, two buffers taking turns): the unjittered
/// projection at +0x0c, the camera's frame (right, up, back, place) at +0x94, the world-to-view
/// rotation and translation at +0xc4, near and far at +0xf4. Left out when they do not look like
/// a camera (counted: `camera_report`).
pub fn note_camera(frame: u64, vc: u64) {
    if !crate::mem::readable(vc, 0x100) {
        CAMERA_BAD.fetch_add(1, Relaxed);
        return;
    }
    // SAFETY: readable guest memory (checked above).
    let f = |o: u64| unsafe { (::platform::guestspace::host(((vc + o)) as u64) as *const f32).read_unaligned() };
    let mut proj = IDENTITY;
    for (i, row) in proj.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = f(0x0c + 4 * (4 * i + j) as u64);
        }
    }
    let v3 = |o: u64| [f(o), f(o + 4), f(o + 8)];
    let (right, up, back, pos) = (v3(0x94), v3(0xa0), v3(0xac), v3(0xb8));
    let mut view = IDENTITY;
    for (i, row) in view.iter_mut().enumerate() {
        let r = v3(0xc4 + 12 * i as u64);
        row[..3].copy_from_slice(&r);
        row[3] = if i == 3 { 1.0 } else { 0.0 };
    }
    let (near, far) = (f(0xf4), f(0xf8));
    let unit = |v: [f32; 3]| ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.0).abs() < 1e-2;
    let finite = proj.iter().chain(view.iter()).flatten().all(|v| v.is_finite());
    let looks = finite && unit(right) && unit(up) && unit(back) && proj[2][3] == 1.0 && proj[3][3] == 0.0 && proj[0][0] > 0.0 && proj[1][1] > 0.0 && near > 0.0 && far > near;
    if !looks {
        CAMERA_BAD.fetch_add(1, Relaxed);
        return;
    }
    let cam = Camera { frame, proj, view, pos, right, up, fwd: [-back[0], -back[1], -back[2]], near, far };
    let mut q = CAMERAS.lock();
    if q.back().is_some_and(|c| c.frame == frame) {
        q.pop_back();
    }
    q.push_back(cam);
    while q.len() > 16 {
        q.pop_front();
    }
}

fn camera(frame: u64) -> Option<Camera> {
    CAMERAS.lock().iter().rev().find(|c| c.frame == frame).copied()
}

fn mul(a: &SlMatrix, b: &SlMatrix) -> SlMatrix {
    let mut m = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = (0..4).map(|k| a[i][k] as f64 * b[k][j] as f64).sum::<f64>() as f32;
        }
    }
    m
}

/// A 4x4 inverse (Gauss-Jordan with partial pivoting; None: singular).
fn inverse(m: &SlMatrix) -> Option<SlMatrix> {
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] = m[i][j] as f64;
        }
        a[i][4 + i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-20 {
            return None;
        }
        a.swap(c, p);
        let d = a[c][c];
        for v in a[c].iter_mut() {
            *v /= d;
        }
        for r in 0..4 {
            if r != c {
                let k = a[r][c];
                if k != 0.0 {
                    let row = a[c];
                    for (x, y) in a[r].iter_mut().zip(row.iter()) {
                        *x -= k * y;
                    }
                }
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][4 + j] as f32;
        }
    }
    Some(out)
}

/// A cut between two cameras: a jump of more than 4 m or a turn of more than 45 degrees in one
/// frame (the history of the frames before says nothing of this one).
fn cut(a: &Camera, b: &Camera) -> bool {
    let d = (0..3).map(|i| (a.pos[i] - b.pos[i]).powi(2)).sum::<f32>().sqrt();
    let cos = (0..3).map(|i| a.fwd[i] * b.fwd[i]).sum::<f32>();
    d > 4.0 || cos < std::f32::consts::FRAC_1_SQRT_2
}

/// Frame `frame`'s camera into Streamline's constants (frame generation reads them; DLSS's
/// upscaling only the jitter and the motion vectors): the projection, the reprojection to the
/// frame before when that one's camera is known (else a reset), the camera's place and axes,
/// its planes, field of view and aspect. False: no camera for this frame (the neutral values
/// stay, frame generation is off for it).
pub(super) fn fill_camera(c: &mut SlConstants, frame: u64) -> bool {
    let Some(cam) = camera(frame) else { return false };
    let Some(clip_to_view) = inverse(&cam.proj) else { return false };
    c.camera_view_to_clip = cam.proj;
    c.clip_to_camera_view = clip_to_view;
    let prev = frame.checked_sub(1).and_then(camera);
    let reproj = prev.filter(|p| !cut(p, &cam)).and_then(|p| {
        let view_to_world = inverse(&cam.view)?;
        let m = mul(&mul(&clip_to_view, &view_to_world), &mul(&p.view, &p.proj));
        Some((m, inverse(&m)?))
    });
    match reproj {
        Some((to_prev, from_prev)) => {
            c.clip_to_prev_clip = to_prev;
            c.prev_clip_to_clip = from_prev;
        }
        None => {
            c.clip_to_prev_clip = IDENTITY;
            c.prev_clip_to_clip = IDENTITY;
            c.reset = SL_TRUE;
        }
    }
    c.clip_to_lens_clip = IDENTITY;
    c.camera_pos = cam.pos;
    c.camera_up = cam.up;
    c.camera_right = cam.right;
    c.camera_fwd = cam.fwd;
    c.camera_near = cam.near;
    c.camera_far = cam.far;
    c.camera_fov = 2.0 * (1.0 / cam.proj[1][1]).atan();
    c.camera_aspect_ratio = cam.proj[1][1] / cam.proj[0][0];
    true
}

/// Cameras left out since the start (`note_camera`), for the end-of-run report.
pub fn camera_report() -> String {
    format!("{} kept, {} left out", CAMERAS.lock().len(), CAMERA_BAD.load(Relaxed))
}

// ---------------------------------------------------------------------------
// Per frame.

/// The last frame whose constants were set (Streamline: once a frame).
static CONSTANTS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The last frame whose scene was tagged, and whether its camera was known.
static SCENE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static SCENE_CAMERA: AtomicBool = AtomicBool::new(false);
/// The display buffers' frames: (buffer address, title frame, its camera known) of the output
/// passes recorded.
static BUFFERS: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());
/// The scene frame the last output pass was given (`output`), and the frame the output pass
/// recorded last shows (u64::MAX: none, no scene tagged since the one before it).
static LAST_OUTPUT_SCENE: AtomicU64 = AtomicU64::new(u64::MAX);
static OUTPUT_MAPPED: AtomicU64 = AtomicU64::new(u64::MAX);

/// Streamline's token of title frame `frame` (the same index for every call of a frame).
pub(super) fn token(s: &SlLib, frame: u64) -> Option<*const c_void> {
    let mut t: *const c_void = std::ptr::null();
    let index = frame as u32;
    let r = unsafe { (s.frame_token)(&mut t, &index) };
    (r == SL_OK && !t.is_null()).then_some(t)
}

/// Streamline's constants for `frame`, once a frame (true: set now or before).
pub(super) fn set_constants_once(set: unsafe extern "C" fn(*const SlConstants, *const c_void, *const SlViewport) -> i32, consts: &SlConstants, t: *const c_void, frame: u64) -> bool {
    static N: AtomicU32 = AtomicU32::new(0);
    if CONSTANTS_FRAME.swap(frame, Relaxed) == frame {
        return true;
    }
    let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
    let r = unsafe { set(consts, t, &viewport) };
    if r != SL_OK {
        warn_some(&N, "slSetConstants", r);
        return false;
    }
    true
}

/// Frame generation runs on the frames now (chosen, ready, the swapchain through Streamline).
pub fn active() -> bool {
    wants_proxy() && PROXIED.load(Relaxed)
}

/// The swapchain shown now went through Streamline's proxies (`present`).
static PROXIED: AtomicBool = AtomicBool::new(false);

/// `present`'s note: the swapchain made now went through the proxies or not.
pub fn note_proxied(on: bool) {
    PROXIED.store(on, Relaxed);
}

/// The TAA dispatch of title frame `frame` (recorded into `cmd`): its constants (the jitter in
/// pixels of the render size `extent`, the camera) set once, its depth and motion vectors tagged for Streamline (copied
/// by it in that command buffer), and the simulation and render-submit markers.
pub fn scene(cmd: vk::CommandBuffer, frame: u64, depth: Tex, mvec: Tex, extent: (u32, u32), jitter: (f32, f32)) {
    if !active() {
        return;
    }
    let Some(s) = sl() else { return };
    let Some(fns) = FNS.get() else { return };
    let mut consts = base_constants(jitter, extent, false);
    let has_camera = fill_camera(&mut consts, frame);
    SCENE_FRAME.store(frame, Relaxed);
    SCENE_CAMERA.store(has_camera, Relaxed);
    let (set_tag, marker) = (fns.set_tag, fns.marker);
    let res = [sl_resource(&depth), sl_resource(&mvec)];
    let ext = SlExtent { top: 0, left: 0, width: extent.0, height: extent.1 };
    // SAFETY: recorded where the deferred list plays (`defer::external`), as DLSS's evaluation is.
    unsafe {
        super::super::vk::defer::external(cmd, Box::new(move |cb| {
            static N_TOKEN: AtomicU32 = AtomicU32::new(0);
            static N_TAG: AtomicU32 = AtomicU32::new(0);
            let Some(t) = token(s, frame) else {
                warn_some(&N_TOKEN, "slGetNewFrameToken (frame generation)", -1);
                return;
            };
            for m in [PCL_SIM_START, PCL_SIM_END, PCL_SUBMIT_START] {
                marker(m, t);
            }
            set_constants_once(s.set_constants, &consts, t, frame);
            let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
            let tag = |i: usize, ty: u32| SlResourceTag { base: SlBase::new(SL_RESOURCE_TAG, 1), resource: &res[i], ty, lifecycle: SL_ONLY_VALID_NOW, extent: ext };
            let tags = [tag(0, SL_DEPTH), tag(1, SL_MOTION_VECTORS)];
            let r = set_tag(t, &viewport, tags.as_ptr(), tags.len() as u32, cb);
            if r != SL_OK {
                warn_some(&N_TAG, "slSetTagForFrame (depth, motion vectors)", r);
            }
        }));
    }
}

/// The frame the output pass recorded last shows (`output`): its frame without the HUD is made
/// (`Exec::output_hudless`). None when no scene was tagged since the output pass before it.
pub fn scene_frame() -> Option<u64> {
    let f = OUTPUT_MAPPED.load(Relaxed);
    (f != u64::MAX).then_some(f)
}

/// The frame display buffer `buffer` shows (its output pass's, `output`).
pub fn frame_of(buffer: u64) -> Option<u64> {
    BUFFERS.lock().iter().rev().find(|(b, _, _)| *b == buffer).map(|(_, f, _)| *f)
}

/// The output pass drawing display buffer `buffer`: its present is the frame tagged since the
/// output pass before it (`scene`, the command processor records them in order while frame
/// generation runs), or no frame of frame generation's when none was tagged (loading screens,
/// menus and videos after play), which turns it off for that present. Until the review of
/// 2026-12-02 every later output pass was given the last scene's frame, so frame generation
/// stayed on through loading screens and videos with a stale frame.
pub fn output(buffer: u64) {
    if !active() {
        return;
    }
    let frame = SCENE_FRAME.load(Relaxed);
    let mut b = BUFFERS.lock();
    b.retain(|(a, _, _)| *a != buffer);
    let fresh = frame != u64::MAX && LAST_OUTPUT_SCENE.swap(frame, Relaxed) != frame;
    OUTPUT_MAPPED.store(if fresh { frame } else { u64::MAX }, Relaxed);
    if !fresh {
        return;
    }
    b.push((buffer, frame, SCENE_CAMERA.load(Relaxed)));
    while b.len() > 8 {
        b.remove(0);
    }
}

/// Frame generation no longer runs (`present_begin`): the frames' state cleared and its images
/// put aside, freed once the frames that may use them are done (finding 3 of the review of
/// 2026-12-02: about 250 MiB at 4K were kept until the game ended).
fn wind_down() {
    BUFFERS.lock().clear();
    SCENE_FRAME.store(u64::MAX, Relaxed);
    LAST_OUTPUT_SCENE.store(u64::MAX, Relaxed);
    OUTPUT_MAPPED.store(u64::MAX, Relaxed);
    for k in CAPTURES.lock().drain(..).flatten() {
        retire(k.hudless);
        retire(k.alpha);
    }
    if let Some((h, a, one, _)) = BACK.lock().take() {
        retire(h);
        retire(a);
        retire(one);
    }
    if let Some((e, _)) = EMPTY.lock().take() {
        retire(e);
    }
}

/// Whether frame generation ran at the last present (`present_begin`).
static WAS_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Before the swapchain changes (a new size, mode or API: Streamline's guide, section 17): frame
/// generation off, as a window change with it on may deadlock.
pub fn swapchain_changing() {
    let Some(fns) = FNS.get() else { return };
    let mut last = LAST_OPTIONS.lock();
    if last.0 != DLSSG_ON {
        return;
    }
    let mut o: SlDlssgOptions = unsafe { std::mem::zeroed() };
    o.base = SlBase::new(SL_DLSSG_OPTIONS, 5);
    o.mode = DLSSG_OFF;
    o.num_frames_to_generate = 1;
    o.flags = DLSSG_RETAIN_WHEN_OFF;
    let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
    if unsafe { (fns.set_options)(&viewport, &o) } == SL_OK {
        *last = (DLSSG_OFF, 0, DLSSG_RETAIN_WHEN_OFF);
        crate::info!("upscaler: frame generation off while the swapchain changes");
    }
}

/// The options set last: (mode, generated frames a frame, flags), u32::MAX before the first.
static LAST_OPTIONS: Mutex<(u32, u32, u32)> = Mutex::new((u32::MAX, 0, 0));
/// Presents with frame generation on, and the frames Streamline showed for them (logged).
static PRESENTS_ON: AtomicU64 = AtomicU64::new(0);

/// The present of display buffer `buffer` (the vblank thread, before Streamline's present): its
/// frame's options and present marker. The returned frame goes to `present_end`.
pub fn present_begin(buffer: Option<u64>) -> Option<u64> {
    let fns = FNS.get()?;
    let s = sl()?;
    // (Off, or turned off: no frame of its own and no markers; its images put aside once.)
    let running = active();
    if WAS_ACTIVE.swap(running, Relaxed) && !running {
        wind_down();
    }
    if !running {
        free_retired();
    }
    let found = if running { buffer.and_then(|a| BUFFERS.lock().iter().rev().find(|(b, _, _)| *b == a).map(|(_, f, cam)| (*f, *cam))) } else { None };
    let frame = found.map(|(f, _)| f);
    let on = running && found.is_some_and(|(_, cam)| cam);
    let (mode, generated) = if on { (DLSSG_ON, wanted() - 1) } else { (DLSSG_OFF, 0) };
    let flags = DLSSG_RETAIN_WHEN_OFF | if only_generated() { DLSSG_SHOW_ONLY_INTERPOLATED } else { 0 };
    {
        let mut last = LAST_OPTIONS.lock();
        if *last != (mode, generated.min(MAX_GENERATED.load(Relaxed)), flags) && (ready() || last.0 != u32::MAX) {
            let generated = generated.min(MAX_GENERATED.load(Relaxed));
            let mut o: SlDlssgOptions = unsafe { std::mem::zeroed() };
            o.base = SlBase::new(SL_DLSSG_OPTIONS, 5);
            o.mode = mode;
            o.num_frames_to_generate = generated.max(1);
            o.flags = flags;
            let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
            let r = unsafe { (fns.set_options)(&viewport, &o) };
            if r == SL_OK {
                crate::info!("upscaler: frame generation {}", if mode == DLSSG_ON { format!("on: {}x ({generated} generated a frame)", generated + 1) } else { "off".into() });
                *last = (mode, generated, flags);
            } else {
                static N: AtomicU32 = AtomicU32::new(0);
                warn_some(&N, "slDLSSGSetOptions", r);
            }
        }
    }
    let frame = frame?;
    let t = token(s, frame)?;
    unsafe { (fns.marker)(PCL_SUBMIT_END, t) };
    unsafe { (fns.marker)(PCL_PRESENT_START, t) };
    if on {
        PRESENTS_ON.fetch_add(1, Relaxed);
    }
    Some(frame)
}

/// After Streamline's present of `frame` (`present_begin`): its present-end marker, and now and
/// then Streamline's state in the log.
pub fn present_end(frame: Option<u64>) {
    let (Some(frame), Some(fns), Some(s)) = (frame, FNS.get(), sl()) else { return };
    if let Some(t) = token(s, frame) {
        unsafe { (fns.marker)(PCL_PRESENT_END, t) };
    }
    let n = PRESENTS_ON.load(Relaxed);
    if n > 0 && (n == 120 || n % 3600 == 0) {
        let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
        let mut st: SlDlssgState = unsafe { std::mem::zeroed() };
        st.base = SlBase::new(SL_DLSSG_STATE, 4);
        if unsafe { (fns.get_state)(&viewport, &mut st, std::ptr::null()) } == SL_OK {
            crate::info!(
                "upscaler: frame generation state after {n} presents with it on: status {:#x}{}, {} frames shown for the last present; cameras {}",
                st.status,
                if st.status == 0 { " (ok)" } else { " (see Streamline's DLSSGStatus)" },
                st.frames_presented,
                camera_report()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The frame without the HUD and the HUD's alpha (Streamline's guide, section 5.1: "critical" for
// the HUD's look in the generated frames). At a frame's output pass its draw is made again into
// an image of ours with an empty interface layer (`Exec::output_hudless`), and the layer's alpha
// is copied (`rdna::kernels::fg_ui_alpha`): the layer is premultiplied colour the pass blends in
// linear light (scene times one minus alpha, plus the HUD) before encoding, so Streamline is
// given the alpha alone (its UI alpha). At the frame's present both are scaled into images of the
// window's size by the blit the frame itself gets (`present_ui`), the port's own boxes marked as
// UI, and tagged.

const BUFFER_HUDLESS: u32 = 2;
const BUFFER_UI_ALPHA: u32 = 69;
const ALPHA_FORMAT: vk::Format = vk::Format::R32_SFLOAT;

struct Img {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    format: vk::Format,
    w: u32,
    h: u32,
}

// SAFETY: Vulkan handles, used under their locks.
unsafe impl Send for Img {}

const COLOR: vk::ImageSubresourceRange = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };

unsafe fn make_img(format: vk::Format, w: u32, h: u32, usage: vk::ImageUsageFlags) -> Result<Img, String> {
    let c = crate::gpu::vk::ctx();
    unsafe {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        let image = c.device.create_image(&ici, None).map_err(|e| format!("{format:?} {w}x{h}: {e}"))?;
        let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        if let Err(e) = c.device.bind_image_memory(image, memory, 0) {
            c.device.destroy_image(image, None);
            c.device.free_tracked(memory, None);
            return Err(e.to_string());
        }
        match c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(COLOR), None) {
            Ok(view) => Ok(Img { image, memory, view, format, w, h }),
            Err(e) => {
                c.device.destroy_image(image, None);
                c.device.free_tracked(memory, None);
                Err(e.to_string())
            }
        }
    }
}

/// Images put aside (another size or format), freed once the frames that may use them are done.
static RETIRED_IMGS: Mutex<Vec<(Img, u64)>> = Mutex::new(Vec::new());

fn retire(i: Img) {
    RETIRED_IMGS.lock().push((i, crate::gpu::FRAMES.load(Relaxed) + 8));
}

/// Frees the images put aside whose frames are done (the present's thread, at each present).
fn free_retired() {
    let now = crate::gpu::FRAMES.load(Relaxed);
    let c = crate::gpu::vk::ctx();
    RETIRED_IMGS.lock().retain(|(i, at)| {
        if *at > now {
            return true;
        }
        unsafe {
            c.device.destroy_image_view(i.view, None);
            c.device.destroy_image(i.image, None);
            c.device.free_tracked(i.memory, None);
        }
        false
    });
}

fn bar(img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(COLOR)
}

unsafe fn barriers(cmd: vk::CommandBuffer, b: &[vk::ImageMemoryBarrier]) {
    let c = crate::gpu::vk::ctx();
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    unsafe { c.device.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], b) };
}

/// One frame's captures at its output pass.
struct Capture {
    frame: u64,
    hudless: Img,
    alpha: Img,
}

/// Three slots taken in turn (a frame's present comes up to a few frames after its output pass).
static CAPTURES: Mutex<Vec<Option<Capture>>> = Mutex::new(Vec::new());
const SLOTS: usize = 3;
static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);
/// The interface layer's empty stand-in (1x1 RGBA16F, zero), cleared at its first use.
static EMPTY: Mutex<Option<(Img, bool)>> = Mutex::new(None);

/// The output pass's redraw of a frame: where it draws, the view standing in for the interface
/// layer, and its slot.
pub struct OutputTargets {
    pub hudless_image: vk::Image,
    pub hudless_view: vk::ImageView,
    pub empty_view: vk::ImageView,
    alpha_view: vk::ImageView,
    slot: usize,
    frame: u64,
    w: u32,
    h: u32,
}

/// The targets of `frame`'s output pass redraw (display buffer `format`, `w`x`h`; the empty
/// layer's first clear and the targets' layouts recorded into `cmd`). None: frame generation is
/// not running, or an image could not be made (the frame is then generated without them).
pub fn output_targets(cmd: vk::CommandBuffer, frame: u64, format: vk::Format, w: u32, h: u32) -> Option<OutputTargets> {
    if !active() {
        return None;
    }
    let c = crate::gpu::vk::ctx();
    let fail = |e: String| {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Relaxed) < 4 {
            crate::warn!("upscaler: frame generation's frame without the HUD: {e} (generated without it)");
        }
    };
    let empty_view = {
        let mut e = EMPTY.lock();
        if e.is_none() {
            match unsafe { make_img(vk::Format::R16G16B16A16_SFLOAT, 1, 1, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST) } {
                Ok(i) => *e = Some((i, false)),
                Err(err) => {
                    fail(err);
                    return None;
                }
            }
        }
        let (img, cleared) = e.as_mut().unwrap();
        if !*cleared {
            unsafe {
                barriers(cmd, &[bar(img.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
                c.device.cmd_clear_color_image(cmd, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0; 4] }, &[COLOR]);
                barriers(cmd, &[bar(img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL)]);
            }
            *cleared = true;
        }
        img.view
    };
    let mut caps = CAPTURES.lock();
    if caps.len() < SLOTS {
        caps.resize_with(SLOTS, || None);
    }
    let slot = (NEXT_SLOT.fetch_add(1, Relaxed) % SLOTS as u64) as usize;
    let fits = caps[slot].as_ref().is_some_and(|k| (k.hudless.format, k.hudless.w, k.hudless.h) == (format, w, h));
    if !fits {
        if let Some(old) = caps[slot].take() {
            retire(old.hudless);
            retire(old.alpha);
        }
        let made = unsafe {
            make_img(format, w, h, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED).and_then(|hl| match make_img(ALPHA_FORMAT, w, h, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED) {
                Ok(a) => Ok((hl, a)),
                Err(e) => {
                    retire(hl);
                    Err(e)
                }
            })
        };
        match made {
            Ok((hudless, alpha)) => caps[slot] = Some(Capture { frame: u64::MAX, hudless, alpha }),
            Err(e) => {
                fail(e);
                return None;
            }
        }
    }
    let k = caps[slot].as_mut().unwrap();
    k.frame = u64::MAX;
    unsafe { barriers(cmd, &[bar(k.hudless.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL), bar(k.alpha.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL)]) };
    Some(OutputTargets { hudless_image: k.hudless.image, hudless_view: k.hudless.view, empty_view, alpha_view: k.alpha.view, slot, frame, w, h })
}

/// The interface layer's alpha kernel: (set layout, pipeline layout, pipeline).
static ALPHA_KERNEL: std::sync::OnceLock<Option<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)>> = std::sync::OnceLock::new();

fn alpha_kernel() -> Option<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)> {
    *ALPHA_KERNEL.get_or_init(|| {
        let c = crate::gpu::vk::ctx();
        let d = &c.device;
        let r = unsafe {
            (|| -> Result<_, String> {
                let bindings = [
                    vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                    vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                ];
                let dsl = d
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&bindings), None)
                    .map_err(|e| format!("set layout: {e}"))?;
                let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 8 }];
                let dsls = [dsl];
                let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None).map_err(|e| format!("layout: {e}"))?;
                let code = rdna::kernels::fg_ui_alpha();
                let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| format!("module: {e}"))?;
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
                let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| format!("pipeline: {e}"));
                d.destroy_shader_module(module, None);
                Ok((dsl, layout, p?[0]))
            })()
        };
        match r {
            Ok(k) => Some(k),
            Err(e) => {
                crate::warn!("upscaler: frame generation's UI alpha kernel: {e} (generated without the UI's alpha)");
                None
            }
        }
    })
}

/// After the output pass's redraw (`t`): the interface layer's alpha (`layer`, as the pass
/// samples it, in the layout of its binding `bound`) copied into the slot, and the slot given to
/// `t`'s frame.
pub fn capture_alpha(cmd: vk::CommandBuffer, t: &OutputTargets, layer: vk::ImageView, bound: vk::DescriptorImageInfo) {
    let layout = bound.image_layout;
    let c = crate::gpu::vk::ctx();
    if let Some((_, pl, pipeline)) = alpha_kernel() {
        unsafe {
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            c.device.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            c.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            let src = [vk::DescriptorImageInfo::default().image_view(layer).image_layout(layout)];
            let dst = [vk::DescriptorImageInfo::default().image_view(t.alpha_view).image_layout(vk::ImageLayout::GENERAL)];
            let writes = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&src),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&dst),
            ];
            c.push_desc.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &writes);
            let pc: [u32; 2] = [t.w, t.h];
            c.device.cmd_push_constants(cmd, pl, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8));
            let l = rdna::kernels::FG_UI_ALPHA_LOCAL;
            c.device.cmd_dispatch(cmd, t.w.div_ceil(l), t.h.div_ceil(l), 1);
            c.device.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        }
    }
    let mut caps = CAPTURES.lock();
    if let Some(Some(k)) = caps.get_mut(t.slot) {
        if k.hudless.image == t.hudless_image {
            k.frame = t.frame;
        }
    }
}

/// The backbuffer-size images the present scales the captures into: (frame without the HUD, UI
/// alpha, a 1x1 one to mark the port's own boxes, that one cleared), made again for another size
/// or format.
static BACK: Mutex<Option<(Img, Img, Img, bool)>> = Mutex::new(None);

/// The present of `frame` (the vblank thread, into its command buffer `cmd`, after the frame was
/// blitted to the backbuffer): its captures scaled into images of the backbuffer's size `bw`x`bh`
/// and `format`, into `rect` as the frame was, the rectangles `ui` (the port's boxes) marked as
/// UI, and both tagged for Streamline (copied by it in `cmd`). False: no captures for this frame.
pub fn present_ui(cmd: vk::CommandBuffer, frame: u64, bw: u32, bh: u32, format: vk::Format, rect: (u32, u32, u32, u32), ui: &[(u32, u32, u32, u32)]) -> bool {
    free_retired();
    let Some(fns) = FNS.get() else { return false };
    let Some(s) = sl() else { return false };
    let caps = CAPTURES.lock();
    let Some(k) = caps.iter().flatten().find(|k| k.frame == frame) else { return false };
    let c = crate::gpu::vk::ctx();
    let mut back = BACK.lock();
    let fits = back.as_ref().is_some_and(|(h, a, _, _)| (h.format, h.w, h.h, a.w, a.h) == (format, bw, bh, bw, bh));
    if !fits {
        if let Some((h, a, one, _)) = back.take() {
            retire(h);
            retire(a);
            retire(one);
        }
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED;
        let made = unsafe { (make_img(format, bw, bh, usage), make_img(ALPHA_FORMAT, bw, bh, usage), make_img(ALPHA_FORMAT, 1, 1, usage)) };
        match made {
            (Ok(h), Ok(a), Ok(one)) => *back = Some((h, a, one, false)),
            (h, a, one) => {
                for i in [h, a, one].into_iter().flatten() {
                    retire(i);
                }
                static N: AtomicU32 = AtomicU32::new(0);
                if N.fetch_add(1, Relaxed) < 4 {
                    crate::warn!("upscaler: frame generation's window-size images could not be made (generated without the frame without the HUD)");
                }
                return false;
            }
        }
    }
    let (hb, ab, one, one_ready) = back.as_mut().unwrap();
    let (rx, ry, rw, rh) = rect;
    let linear = |f: vk::Format| unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) }.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    let sub = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let blit = |src: &Img, dst: &Img, filter: vk::Filter| {
        let region = vk::ImageBlit {
            src_subresource: sub,
            src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: src.w as i32, y: src.h as i32, z: 1 }],
            dst_subresource: sub,
            dst_offsets: [vk::Offset3D { x: rx as i32, y: ry as i32, z: 0 }, vk::Offset3D { x: (rx + rw) as i32, y: (ry + rh) as i32, z: 1 }],
        };
        unsafe { c.device.cmd_blit_image(cmd, src.image, vk::ImageLayout::GENERAL, dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], filter) };
    };
    unsafe {
        barriers(cmd, &[bar(hb.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL), bar(ab.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
        if !*one_ready {
            barriers(cmd, &[bar(one.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
            c.device.cmd_clear_color_image(cmd, one.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [1.0; 4] }, &[COLOR]);
            barriers(cmd, &[bar(one.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL)]);
            *one_ready = true;
        }
        // (Black and no UI outside the picture, as the frame's borders.)
        if (rw, rh) != (bw, bh) {
            c.device.cmd_clear_color_image(cmd, hb.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[COLOR]);
        }
        c.device.cmd_clear_color_image(cmd, ab.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0; 4] }, &[COLOR]);
        barriers(cmd, &[bar(hb.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL), bar(ab.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
        blit(&k.hudless, hb, if linear(k.hudless.format) { vk::Filter::LINEAR } else { vk::Filter::NEAREST });
        blit(&k.alpha, ab, if linear(ALPHA_FORMAT) { vk::Filter::LINEAR } else { vk::Filter::NEAREST });
        // The port's boxes over the picture (the text box, the performance overlay) are UI too.
        for &(x, y, w, h) in ui {
            let region = vk::ImageBlit {
                src_subresource: sub,
                src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: 1, y: 1, z: 1 }],
                dst_subresource: sub,
                dst_offsets: [vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, vk::Offset3D { x: (x + w) as i32, y: (y + h) as i32, z: 1 }],
            };
            barriers(cmd, &[bar(ab.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
            c.device.cmd_blit_image(cmd, one.image, vk::ImageLayout::GENERAL, ab.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::NEAREST);
        }
        barriers(cmd, &[bar(hb.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL), bar(ab.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL)]);
    }
    // (`fgshot <name>`, diagnosis: both read back after this present, `finish_shot`.)
    if let Some(name) = SHOT.lock().take() {
        let mut bufs = Vec::new();
        for (img, bpp) in [(&*hb, 4u64), (&*ab, 4u64)] {
            match c.host_buffer(bw as u64 * bh as u64 * bpp, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok((buf, mem, ptr)) => unsafe {
                    barriers(cmd, &[bar(img.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)]);
                    let region = vk::BufferImageCopy::default().image_subresource(sub).image_extent(vk::Extent3D { width: bw, height: bh, depth: 1 });
                    c.device.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                    barriers(cmd, &[bar(img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL)]);
                    bufs.push((buf, mem, ptr as usize));
                },
                Err(e) => crate::warn!("fgshot: {e}"),
            }
        }
        if bufs.len() == 2 {
            *READBACK.lock() = Some(Readback { name, w: bw, h: bh, format, bufs });
        }
    }
    let tex = |i: &Img| Tex { image: i.image, view: i.view, range: COLOR, format: i.format, size: (i.w, i.h), usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED, layout: vk::ImageLayout::GENERAL };
    let res = [sl_resource(&tex(hb)), sl_resource(&tex(ab))];
    let ext = SlExtent { top: 0, left: 0, width: bw, height: bh };
    let Some(t) = token(s, frame) else { return false };
    let viewport = SlViewport { base: SlBase::new(SL_VIEWPORT, 1), value: 0 };
    let tag = |i: usize, ty: u32| SlResourceTag { base: SlBase::new(SL_RESOURCE_TAG, 1), resource: &res[i], ty, lifecycle: SL_ONLY_VALID_NOW, extent: ext };
    let tags = [tag(0, BUFFER_HUDLESS), tag(1, BUFFER_UI_ALPHA)];
    let r = unsafe { (fns.set_tag)(t, &viewport, tags.as_ptr(), tags.len() as u32, cmd) };
    if r != SL_OK {
        static N: AtomicU32 = AtomicU32::new(0);
        warn_some(&N, "slSetTagForFrame (the frame without the HUD, the UI's alpha)", r);
        return false;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::info!("upscaler: frame generation gets the frame without the HUD and the HUD's alpha ({bw}x{bh} from the {}x{} display buffer)", k.hudless.w, k.hudless.h));
    true
}

/// `fgshot <name>` (control, diagnosis): the next present's frame without the HUD and UI alpha,
/// as Streamline gets them, written to the run folder (`<name>-hudless.png`, `<name>-uialpha.png`).
static SHOT: Mutex<Option<String>> = Mutex::new(None);

struct Readback {
    name: String,
    w: u32,
    h: u32,
    format: vk::Format,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, usize)>,
}

// SAFETY: Vulkan handles and a mapped pointer, used under the lock by the present's thread.
unsafe impl Send for Readback {}

static READBACK: Mutex<Option<Readback>> = Mutex::new(None);

/// `fgshot <name>`.
pub fn shot(name: &str) {
    *SHOT.lock() = Some(name.to_string());
    crate::info!("fgshot: the next frame generation inputs written as {name}-hudless.png and {name}-uialpha.png");
}

/// After the present that recorded a readback (`fence`: its command buffer's): the images written.
pub fn finish_shot(fence: vk::Fence) {
    let Some(r) = READBACK.lock().take() else { return };
    let c = crate::gpu::vk::ctx();
    unsafe { c.device.wait_for_fences(&[fence], true, 5_000_000_000).ok() };
    let n = (r.w * r.h) as usize;
    let dir = crate::run_dir();
    for (k, &(buf, mem, ptr)) in r.bufs.iter().enumerate() {
        let raw = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(ptr as u64) as *const u8, n * 4) }.to_vec();
        let rgba = if k == 0 {
            crate::gpu::images::to_rgba8(crate::gpu::hal::vulkan::from_vk_format(r.format), &raw)
        } else {
            Some(raw.chunks_exact(4).flat_map(|b| {
                let v = (f32::from_le_bytes([b[0], b[1], b[2], b[3]]).clamp(0.0, 1.0) * 255.0).round() as u8;
                [v, v, v, 255]
            }).collect())
        };
        if let (Some(rgba), Some(dir)) = (rgba, dir.as_ref()) {
            let path = dir.join(format!("{}-{}.png", r.name, if k == 0 { "hudless" } else { "uialpha" }));
            if std::fs::write(&path, crate::gpu::png::encode(r.w, r.h, &rgba)).is_ok() {
                crate::info!("fgshot: {}", path.display());
            }
        }
        unsafe {
            crate::gpu::hal::free_buffer(buf, mem);
        }
    }
}
