//! Swapchain presentation: blits a rendered image (or uploaded pixels) to the window.
//!
//! The frame keeps its aspect (centred, black bars where the window's aspect
//! differs by 1% or more). A frame more than twice the window's size is first
//! halved by 2:1 linear blits (2x2 box filters) until the last blit reduces by
//! at most 2:1: a single linear blit samples 2x2 texels per pixel, so beyond
//! 2:1 it skips texels (a 3840x2160 frame in a 1280x720 window was point
//! sampled: aliased HUD text and edges).

use crate::gpu::vk::FreeTracked as _;
use super::{ctx, window};
use ash::vk;
use parking_lot::Mutex;

const FRAMES: usize = 2;
/// The frames on their way to the screen on the present queue (`Shown`): one more than the main
/// queue's, since these wait for the display.
const SHOWN: usize = 3;

/// An intermediate image of the halving chain.
struct Half {
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    width: u32,
    height: u32,
}

/// One frame on its way to the screen through the present queue: drawn into `image` on the main
/// queue, copied from there into the swapchain's image on the present queue, which alone waits
/// until the display lets go of that image (`acquire`).
struct Shown {
    image: Option<Half>,
    cmd: vk::CommandBuffer,
    /// The main queue finished `image`.
    drawn: vk::Semaphore,
    acquire: vk::Semaphore,
    copied: vk::Fence,
    /// The copy was submitted, `copied` not waited for since.
    pending: bool,
}

struct Presenter {
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    acquire: Vec<vk::Semaphore>,
    /// The frames shown through the present queue (`through_present_queue`).
    shown: Vec<Shown>,
    done: Vec<vk::Semaphore>,
    frame: usize,
    staging: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    upload: Option<(vk::Image, vk::DeviceMemory, u32, u32)>,
    /// The halving chain's images, largest first.
    halves: Vec<Half>,
    /// An sRGB frame's bits in its UNORM format (`stored_values_format`).
    raw: Option<Half>,
    /// The last (frame size, window size) logged.
    logged: (u32, u32, u32, u32),
    /// The PC settings' sharpening pass (made on first use; `sharpen_failed` after an error).
    sharpen: Option<super::sharpen::Sharpen>,
    sharpen_failed: bool,
    /// The swapchain holds exclusive fullscreen (VK_EXT_full_screen_exclusive, application
    /// controlled), on this monitor.
    exclusive: Option<isize>,
    /// The swapchain is HDR10 (ST 2084 PQ, BT.2020): the title's display buffers hold HDR.
    hdr: bool,
    /// The frames shown are HDR (the title's display buffers' format; the next swapchain's).
    want_hdr: bool,
    /// The frame watch (`framewatch`: one-frame flashes), made on first use.
    watch: Option<super::framewatch::Watch>,
    watch_failed: bool,
    /// The overlays' images (`crate::overlay`: the system dialogs' box, the performance overlay,
    /// the Advanced Settings panel), by name, each made on first use.
    overlays: Vec<(&'static str, Option<TextBox>)>,
    /// The last present's id on this swapchain (`DS_PRESENT_STATS=1`: `waiter`).
    present_id: u64,
    /// The swapchain went through Streamline's proxies (frame generation, `upscale::framegen`):
    /// their functions, used for it until it goes.
    proxy: Option<crate::gpu::upscale::framegen::SwapFns>,
    /// Presents and acquires in a row that failed with a result other than the swapchain's own
    /// (out of date, suboptimal, exclusive fullscreen lost) while the GPU worked on (`refused`).
    failing: u32,
    /// The recoveries tried for them this session, and the earliest time of the next.
    recoveries: u32,
    next_try: Option<std::time::Instant>,
    /// Swapchains not made in a row (their own count: exclusive fullscreen's give-up counts the
    /// refusals' recoveries alone).
    create_fails: u32,
}

/// On-screen frame times (`DS_PRESENT_STATS=1`): each present's id goes to a thread that waits
/// until it is shown and counts how many of the display's refreshes each frame stayed. The
/// swapchain is not destroyed while it waits (`PW_LOCK`, and `PW_GEN` drops older waits).
static PW_LOCK: Mutex<()> = Mutex::new(());
static PW_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PW_TX: Mutex<Option<std::sync::mpsc::Sender<(u64, u64, u64, std::time::Instant)>>> = Mutex::new(None);
/// Frames by refreshes shown (1 to 7, 8 and more), all intervals and those over 25 ms.
static PW_STATS: Mutex<([u64; 9], u64, u64)> = Mutex::new(([0; 9], 0, 0));
/// The time from a present's call to its present wait's return (when the display showed it),
/// in quarter milliseconds up to 64 ms (the last bucket: more).
static PW_LATENCY: Mutex<[u64; 257]> = Mutex::new([0; 257]);

fn present_waiter(rx: std::sync::mpsc::Receiver<(u64, u64, u64, std::time::Instant)>) {
    crate::log::set_thread_name("present-wait");
    let c = ctx();
    let pw = ash::khr::present_wait::Device::new(&c.instance, &c.device);
    let mut prev: Option<std::time::Instant> = None;
    let mut missed = 0u32;
    while let Ok(first) = rx.recv() {
        // (Behind, after a wait that timed out: only the newest present is waited for.)
        let (mut generation, mut sc, mut id, mut at) = first;
        while let Ok(m) = rx.try_recv() {
            (generation, sc, id, at) = m;
            prev = None;
        }
        let start = std::time::Instant::now();
        loop {
            let g = PW_LOCK.lock();
            if PW_GEN.load(std::sync::atomic::Ordering::Relaxed) != generation {
                prev = None;
                break;
            }
            use ash::vk::Handle;
            let r = unsafe { pw.wait_for_present(vk::SwapchainKHR::from_raw(sc), id, 20_000_000) };
            drop(g);
            match r {
                Ok(()) => {
                    let now = std::time::Instant::now();
                    #[cfg(unix)]
                    crate::platform::present_timing::completed(id);
                    let q = (now.saturating_duration_since(at).as_secs_f64() * 4000.0) as usize;
                    PW_LATENCY.lock()[q.min(256)] += 1;
                    if let Some(p) = prev {
                        let gap = now.duration_since(p).as_secs_f64();
                        let refresh = crate::displayclock::snapshot().map_or(1.0 / 60.0, |s| s.period.as_secs_f64());
                        #[cfg(unix)]
                        let refresh = { let _ = refresh; 1.0 / crate::displayclock::nominal_refresh() };
                        let n = ((gap / refresh).round() as usize).clamp(1, 8);
                        let mut s = PW_STATS.lock();
                        s.0[n] += 1;
                        s.1 += 1;
                        s.2 += (gap > 0.025) as u64;
                    }
                    prev = Some(now);
                    break;
                }
                Err(vk::Result::TIMEOUT) if start.elapsed() < std::time::Duration::from_secs(1) => continue,
                r => {
                    // (A window covered by others: its presents may never be shown.)
                    missed += 1;
                    if missed <= 3 {
                        crate::warn!("present waits: present {id} not shown within a second ({r:?}){}", if missed == 3 { "; not logged again" } else { "" });
                    }
                    prev = None;
                    break;
                }
            }
        }
    }
}

/// The on-screen counts afresh (`profile reset`).
pub fn reset_stats() {
    *PW_STATS.lock() = ([0; 9], 0, 0);
    *PW_LATENCY.lock() = [0; 257];
}

/// The present-to-display times' part of the status line (p50 and p90 in ms; "" when none).
fn latency_part() -> String {
    let h = *PW_LATENCY.lock();
    let n: u64 = h.iter().sum();
    if n == 0 {
        return String::new();
    }
    let at = |q: f64| -> f64 {
        let want = (q * n as f64).ceil() as u64;
        let mut acc = 0;
        for (i, &c) in h.iter().enumerate() {
            acc += c;
            if acc >= want {
                return i as f64 / 4.0;
            }
        }
        64.0
    };
    format!("; present to display p50 {:.2} ms, p90 {:.2} ms ({n} presents)", at(0.5), at(0.9))
}

/// Status: the frames shown and for how many refreshes each stayed (`DS_PRESENT_STATS=1`).
pub fn stats_line() -> String {
    let s = PW_STATS.lock();
    if s.1 == 0 {
        return present_queue_line();
    }
    let pct = |n: u64| 100.0 * n as f64 / s.1 as f64;
    let refresh = crate::displayclock::snapshot().map_or(1000.0 / 60.0, |x| x.period.as_secs_f64() * 1e3);
    #[cfg(unix)]
    let refresh = { let _ = refresh; 1000.0 / crate::displayclock::nominal_refresh() };
    format!(
        "    on screen (present waits): {} frame intervals; shown 1 refresh {:.1}%, 2 {:.1}%, 3 {:.1}%, 4 {:.1}%, 5+ {:.1}% (a refresh {:.2} ms); over 25 ms {}{}\n",
        s.1,
        pct(s.0[1]),
        pct(s.0[2]),
        pct(s.0[3]),
        pct(s.0[4]),
        pct(s.0[5..].iter().sum()),
        refresh,
        s.2,
        latency_part()
    ) + &present_queue_line()
}

/// The images asked for over the surface's minimum (`DS_PRESENT_IMAGES`, diagnosis; 1).
fn images_over_minimum() -> u32 {
    std::env::var("DS_PRESENT_IMAGES").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=4).contains(n)).unwrap_or(1)
}

/// Whether frames go to the screen through the present queue: in Windows, where the driver has a
/// second queue of the graphics family (`DS_PRESENT_QUEUE=0`: neither made nor used; 1: on other
/// systems too). An acquire may return an image the display still shows; work on it then waits
/// for the display, and on the main queue all of the title's work submitted after it waits too:
/// AMD's driver for Windows left the GPU idle for 6 to 28 ms after up to every seventh present.
/// (On Linux Mesa's acquire returned free images in all presents looked at: nothing to gain for
/// the copy.) Not through Streamline, which has its own queue rules.
fn through_present_queue(p: &Presenter) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PRESENT_QUEUE").map_or(cfg!(windows), |v| v != "0"))
        && ctx().present_queue.is_some()
        && p.proxy.is_none()
        && crate::gpu::upscale::present_hook().is_none()
}

/// Frames through the present queue; those that found the frame before not yet copied, the
/// display holding its image; waits for a slot over 1 ms and the longest, in microseconds.
static PRESENT_QUEUE: Mutex<[u64; 4]> = Mutex::new([0; 4]);

fn present_queue_line() -> String {
    let s = *PRESENT_QUEUE.lock();
    if s[0] == 0 {
        return String::new();
    }
    format!("    frames through the present queue: {} ({} with the frame before still waiting for the display; {} waits for a slot over 1 ms, longest {:.1} ms)\n", s[0], s[1], s[2], s[3] as f64 / 1000.0)
}

/// The slot of the frame about to be recorded: its last copy done, its image the swapchain's
/// size and format. None (the main queue then) when that image cannot be made.
unsafe fn shown_slot(c: &super::Ctx, p: &mut Presenter) -> Option<usize> {
    let v = p.frame % SHOWN;
    let before = &p.shown[(v + SHOWN - 1) % SHOWN];
    let (format, extent) = (p.format, p.extent);
    unsafe {
        let behind = before.pending && c.device.get_fence_status(before.copied) == Ok(false);
        let s = &mut p.shown[v];
        let t = std::time::Instant::now();
        if s.pending {
            c.device.wait_for_fences(&[s.copied], true, u64::MAX).ok();
            s.pending = false;
        }
        {
            let us = t.elapsed().as_micros() as u64;
            let mut n = PRESENT_QUEUE.lock();
            n[0] += 1;
            n[1] += behind as u64;
            n[2] += (us > 1000) as u64;
            n[3] = n[3].max(us);
        }
        if s.image.as_ref().is_none_or(|i| (i.format, i.width, i.height) != (format, extent.width, extent.height)) {
            if let Some(old) = s.image.take() {
                c.device.destroy_image(old.image, None);
                c.device.free_tracked(old.memory, None);
            }
            match own_image(c, format, extent.width, extent.height) {
                Ok(i) => s.image = Some(i),
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| crate::warn!("present: no {}x{} image for the present queue ({e}): shown from the main queue", extent.width, extent.height));
                    return None;
                }
            }
        }
    }
    Some(v)
}

/// The copy of slot `v`'s finished frame into the swapchain's image `idx`, submitted to the
/// present queue behind the main queue's drawing and the display's release of that image.
unsafe fn copy_to_screen(c: &super::Ctx, p: &mut Presenter, v: usize, idx: usize) -> Result<(), String> {
    let q = c.present_queue.as_ref().ok_or("no present queue")?;
    let (screen, done, extent) = (p.images[idx], p.done[idx], p.extent);
    let s = &mut p.shown[v];
    let from = s.image.as_ref().ok_or("no image of the frame")?.image;
    unsafe {
        c.device.reset_command_buffer(s.cmd, vk::CommandBufferResetFlags::empty()).ok();
        c.device
            .begin_command_buffer(s.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .map_err(|e| format!("present queue's commands: {e}"))?;
        barrier(c, s.cmd, screen, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let region = vk::ImageCopy {
            src_subresource: layers,
            src_offset: vk::Offset3D::default(),
            dst_subresource: layers,
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 },
        };
        c.device.cmd_copy_image(s.cmd, from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, screen, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        barrier(c, s.cmd, screen, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
        c.device.end_command_buffer(s.cmd).map_err(|e| format!("present queue's commands: {e}"))?;
        c.device.reset_fences(&[s.copied]).ok();
        let (waits, cmds, signals) = ([s.drawn, s.acquire], [s.cmd], [done]);
        // (All stages: the first barrier's layout change waits too.)
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS; 2];
        let si = vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&signals);
        let q = q.lock();
        c.device.queue_submit(*q, &[si], s.copied).map_err(|e| format!("vkQueueSubmit (present queue): {e}"))?;
        s.pending = true;
    }
    Ok(())
}

/// Every copy on the present queue done, and the queue idle (its presents read the swapchain).
unsafe fn finish_shown(c: &super::Ctx, p: &mut Presenter) {
    let mut any = false;
    for s in p.shown.iter_mut().filter(|s| s.pending) {
        unsafe { c.device.wait_for_fences(&[s.copied], true, u64::MAX) }.ok();
        s.pending = false;
        any = true;
    }
    if let (true, Some(q)) = (any, c.present_queue.as_ref()) {
        let q = q.lock();
        unsafe { c.device.queue_wait_idle(*q) }.ok();
    }
}

/// A device-local image the size and format of the swapchain's, copied to and from.
unsafe fn own_image(c: &super::Ctx, format: vk::Format, width: u32, height: u32) -> Result<Half, String> {
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
    unsafe {
        let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let bound = c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL).and_then(|memory| match c.device.bind_image_memory(image, memory, 0) {
            Ok(()) => Ok(memory),
            Err(e) => {
                c.device.free_tracked(memory, None);
                Err(e.to_string())
            }
        });
        match bound {
            Ok(memory) => Ok(Half { image, memory, format, width, height }),
            Err(e) => {
                c.device.destroy_image(image, None);
                Err(e)
            }
        }
    }
}

/// An overlay's image (BGRA8 UNORM), its staging buffers (one per presenter slot) and the
/// content it holds (`overlay::Layer::key`).
struct TextBox {
    image: vk::Image,
    memory: vk::DeviceMemory,
    w: u32,
    h: u32,
    staging: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    key: Option<(u64, u64)>,
}

impl TextBox {
    unsafe fn destroy(self) {
        let c = ctx();
        unsafe {
            for (b, m, _) in self.staging {
                crate::gpu::hal::vulkan::free_buffer(b, m);
            }
            c.device.destroy_image(self.image, None);
            c.device.free_tracked(self.memory, None);
        }
    }
}

/// Makes `boxed` an image of `w` x `h` with a staging buffer per presenter slot unless it is
/// one (the other slots' frames finished first: they may still read the old one); false when it
/// cannot be made (`what` names it in the warning).
unsafe fn ensure_box(fences: &[vk::Fence], slot: usize, boxed: &mut Option<TextBox>, w: u32, h: u32, what: &str) -> bool {
    let c = ctx();
    if boxed.as_ref().is_some_and(|t| (t.w, t.h) == (w, h)) {
        return true;
    }
    unsafe {
        let others: Vec<vk::Fence> = fences.iter().enumerate().filter(|&(i, _)| i != slot).map(|(_, &f)| f).collect();
        c.device.wait_for_fences(&others, true, u64::MAX).ok();
        if let Some(old) = boxed.take() {
            old.destroy();
        }
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::B8G8R8A8_UNORM)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let Ok(image) = c.device.create_image(&ici, None) else { return false };
        let Ok(memory) = c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
            c.device.destroy_image(image, None);
            return false;
        };
        if c.device.bind_image_memory(image, memory, 0).is_err() {
            c.device.destroy_image(image, None);
            c.device.free_tracked(memory, None);
            return false;
        }
        let mut staging = Vec::new();
        for _ in 0..FRAMES {
            match c.host_buffer((w * h * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC) {
                Ok(b) => staging.push(b),
                Err(e) => {
                    crate::warn!("{what}: no staging buffer ({e})");
                    TextBox { image, memory, w, h, staging, key: None }.destroy();
                    return false;
                }
            }
        }
        *boxed = Some(TextBox { image, memory, w, h, staging, key: None });
        true
    }
}

/// Copies `px` (the box's BGRA rows) into the box through this slot's staging buffer, recorded
/// in `cmd`, and leaves the image a blit source.
unsafe fn upload_box(cmd: vk::CommandBuffer, t: &TextBox, slot: usize, px: &[u8]) {
    let c = ctx();
    unsafe {
        std::ptr::copy_nonoverlapping(px.as_ptr(), t.staging[slot].2, px.len().min((t.w * t.h * 4) as usize));
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(t.image)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: t.w, height: t.h, depth: 1 });
        c.device.cmd_copy_buffer_to_image(cmd, t.staging[slot].0, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(t.image)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
    }
}

/// Draws the overlays (`crate::overlay::layers`: the system dialogs' box, the performance
/// overlay, the Advanced Settings panel) over the frame in `dst` (TRANSFER_DST_OPTIMAL), each
/// at 1:1 where the overlay places it; their rectangles (frame generation keeps them as UI).
/// (Until the panel came, 2026-12-10, this presenter had its own copies of the box's and the
/// performance overlay's placement; the Metal one drew `overlay::layers` already.)
unsafe fn draw_layers(p: &mut Presenter, cmd: vk::CommandBuffer, slot: usize, dst: vk::Image, picture: (u32, u32, u32, u32)) -> Vec<(u32, u32, u32, u32)> {
    // A layer and size whose image or staging buffers could not be made, and when: tried again
    // after 2 s, not every frame.
    static FAILED: Mutex<Vec<(&'static str, (u32, u32), std::time::Instant)>> = Mutex::new(Vec::new());
    let c = ctx();
    let mut out = Vec::new();
    for l in crate::overlay::layers(picture, p.hdr) {
        let size = (l.w, l.h);
        if FAILED.lock().iter().any(|(n, s, at)| *n == l.name && *s == size && at.elapsed() < std::time::Duration::from_secs(2)) {
            continue;
        }
        let i = match p.overlays.iter().position(|(n, _)| *n == l.name) {
            Some(i) => i,
            None => {
                p.overlays.push((l.name, None));
                p.overlays.len() - 1
            }
        };
        unsafe {
            if !ensure_box(&p.fences, slot, &mut p.overlays[i].1, l.w, l.h, l.name) {
                let mut f = FAILED.lock();
                let known = f.iter().any(|(n, s, _)| *n == l.name && *s == size);
                f.retain(|(n, _, _)| *n != l.name);
                f.push((l.name, size, std::time::Instant::now()));
                if !known {
                    crate::warn!("{}: no image of {}x{} for it (tried again every 2 s)", l.name, l.w, l.h);
                }
                continue;
            }
            let t = p.overlays[i].1.as_mut().unwrap();
            if t.key != Some(l.key) {
                upload_box(cmd, t, slot, l.px());
                t.key = Some(l.key);
            }
            barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let at = (l.x, l.y, l.w, l.h);
            blit(c, cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, l.w, l.h), dst, at);
            out.push(at);
        }
    }
    out
}

unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

/// The next presented frame is read back (`shot_next`).
static SHOT_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Control channel `wshot`: the next presented frame to `window-<n>.png`.
pub fn shot_next() {
    SHOT_NEXT.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// `DS_WINDOW_SHOT=<n,...>`: presented frame numbers whose swapchain image is
/// read back to `window-<n>.png` (what the window shows, after scaling).
fn window_shot(frame: usize) -> bool {
    static LIST: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    SHOT_NEXT.swap(false, std::sync::atomic::Ordering::SeqCst)
        || LIST.get_or_init(|| std::env::var("DS_WINDOW_SHOT").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()).contains(&frame)
}

pub enum Source {
    /// An image in TRANSFER_SRC_OPTIMAL-compatible state; `layout` is its current layout; `hdr`:
    /// its values are HDR10 (PQ-encoded BT.2020, the title's HDR output); `buffer`: the display
    /// buffer it shows (its guest address; frame generation finds the frame by it), 0 none.
    Image { image: vk::Image, format: vk::Format, layout: vk::ImageLayout, width: u32, height: u32, hdr: bool, buffer: u64 },
    /// Linear BGRA8 pixels.
    Pixels { data: Vec<u8>, width: u32, height: u32 },
}

/// Exclusive fullscreen given up for the session: its recoveries did not bring the frames back
/// (`refused`); the window shows them as borderless fullscreen.
static EXCLUSIVE_GIVEN_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The exclusive fullscreen the swapchain should hold: the window's wish, unless given up.
fn exclusive_target() -> Option<isize> {
    if EXCLUSIVE_GIVEN_UP.load(std::sync::atomic::Ordering::Relaxed) || ctx().fse.is_none() {
        return None;
    }
    window::exclusive_wanted()
}

/// `DS_SIM_PRESENT_LOST=<frame>[:<count>]` (a test of issue #1's frozen picture): from that
/// presenter frame the presents report the device lost (made all the same, so the swapchain's
/// images come back as the player's did through 303 refused presents), until a recovery
/// (count 0, as the player's driver did until the game left exclusive fullscreen and came back)
/// or for `count` frames whatever is done (a fault that stays: the give-up path).
fn sim_present_lost(frame: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static SIM: std::sync::OnceLock<Option<(usize, u32)>> = std::sync::OnceLock::new();
    let Some((from, count)) = *SIM.get_or_init(|| {
        let v = std::env::var("DS_SIM_PRESENT_LOST").ok()?;
        let (f, n) = v.trim().split_once(':').unwrap_or((v.trim(), "0"));
        Some((f.parse().ok()?, n.parse().ok()?))
    }) else {
        return false;
    };
    if frame < from {
        return false;
    }
    // (Cured by a recovery only without a count: with one it stays its frames whatever is done.)
    if count == 0 {
        return !SIM_CURED.load(Relaxed);
    }
    SIM_COUNT.fetch_add(1, Relaxed) < count
}
static SIM_CURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SIM_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Frames failed in a row before a recovery is tried, and the longest pause between two.
const REFUSED_FRAMES: u32 = 3;
const RECOVERY_MAX_GAP: std::time::Duration = std::time::Duration::from_secs(30);
/// Recoveries of exclusive fullscreen tried before it is given up for the session.
const EXCLUSIVE_TRIES: u32 = 3;

/// A present or acquire failed with `e`, not the swapchain's own result (issue #1: an RTX 4090's
/// presents in exclusive fullscreen with HDR reported the device lost for 24 s while the GPU
/// worked on, and only leaving exclusive fullscreen for the desktop and coming back brought the
/// frames back; FINDINGS.md 2026-11-24 morning). After a few such frames the swapchain is made
/// again with exclusive fullscreen given up and taken anew, paced (2 s, then twice as long each
/// time up to 30 s: each new swapchain waits for an idle queue); after `EXCLUSIVE_TRIES` that do
/// not help, the session goes on in borderless fullscreen. Nothing while the device itself is lost.
fn refused(p: &mut Presenter, what: &str, e: vk::Result) {
    use std::sync::atomic::Ordering::Relaxed;
    p.failing += 1;
    if p.failing <= 3 || p.failing % 300 == 0 {
        crate::error!("{what}: {e} ({} in a row)", p.failing);
    }
    if crate::gpu::exec::DEVICE_LOST.load(Relaxed) || p.failing < REFUSED_FRAMES {
        return;
    }
    let now = std::time::Instant::now();
    if p.next_try.is_some_and(|t| now < t) {
        return;
    }
    let c = ctx();
    if p.exclusive.is_some() && p.recoveries >= EXCLUSIVE_TRIES {
        EXCLUSIVE_GIVEN_UP.store(true, Relaxed);
        crate::warn!("present: the driver still takes no frames after {} times exclusive fullscreen was given up and taken again: borderless fullscreen for this session", p.recoveries);
    } else if let (Some(f), Some(_), None) = (c.fse.as_ref(), p.exclusive, p.proxy) {
        // (Given up here, so the new swapchain takes it anew rather than inheriting it; not on
        // Streamline's proxied swapchain, whose handle is its own: that one is only made again.)
        let r = unsafe { f.release_full_screen_exclusive_mode(p.swapchain) };
        crate::warn!(
            "present: the driver takes no frames ({e}, {} in a row): exclusive fullscreen given up and taken again with a new swapchain (try {}{})",
            p.failing,
            p.recoveries + 1,
            r.err().map(|e| format!("; its release: {e}")).unwrap_or_default()
        );
    } else {
        crate::warn!("present: the driver takes no frames ({e}, {} in a row): a new swapchain (try {})", p.failing, p.recoveries + 1);
    }
    p.recoveries += 1;
    p.next_try = Some(now + std::time::Duration::from_secs(1u64 << p.recoveries.min(5)).min(RECOVERY_MAX_GAP));
    SIM_CURED.store(true, Relaxed);
    window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// A frame shown: the presents' failures, if any, are over.
fn shown(p: &mut Presenter) {
    if p.failing > 0 {
        crate::info!(
            "present: frames shown again after {} refused ({} recoveries this session{})",
            p.failing,
            p.recoveries,
            if p.exclusive.is_some() { ", exclusive fullscreen" } else { "" }
        );
        p.failing = 0;
        p.next_try = None;
    }
}

/// The window's swapchain made (`create_swapchain_once`). Through Streamline's proxies a failure
/// leaves frame generation out for the session and makes the surface and swapchain natively at
/// once (the review of 2026-12-02: the same failing call came again each frame and at each start,
/// the picture frozen, and a failed proxied surface left none, a crash when frame generation was
/// turned off).
unsafe fn create_swapchain(p: &mut Presenter) -> Result<(), String> {
    let proxied = crate::gpu::upscale::framegen::wants_proxy();
    match unsafe { create_swapchain_once(p) } {
        Err(e) if proxied => {
            crate::gpu::upscale::framegen::leave_out(&e);
            unsafe { create_swapchain_once(p) }
        }
        r => r,
    }
}

unsafe fn create_swapchain_once(p: &mut Presenter) -> Result<(), String> {
    let c = ctx();
    unsafe {
        // Through Streamline's proxies while frame generation is chosen (it renders into images of
        // its own and presents through a swapchain of its own); made again without them when it
        // is not (Streamline's guide, section 18: no extra copy then). Frame generation off first.
        let want = if crate::gpu::upscale::framegen::wants_proxy() { crate::gpu::upscale::framegen::swap_fns() } else { None };
        crate::gpu::upscale::framegen::swapchain_changing();
        // (Windows: the surface remade through Streamline's proxy or Vulkan's Win32 one. Linux's
        // surface is SDL's, made with the window; Streamline is not loaded there.)
        #[cfg(windows)]
        if want.is_some() != p.proxy.is_some() || p.surface == vk::SurfaceKHR::null() {
            // (Another API, or no surface after a failure: the old swapchain goes first, not handed to the new one's creation, and
            // the window's surface is made again with that API: Streamline learns the window from
            // a surface made through its proxy.)
            if p.swapchain != vk::SwapchainKHR::null() {
                c.device.wait_for_fences(&p.fences, true, u64::MAX).ok();
                finish_shown(c, p);
                {
                    let q = c.queue.lock();
                    c.device.queue_wait_idle(*q).ok();
                }
                let _pw = PW_LOCK.lock();
                PW_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                destroy_with(c, p.proxy, p.swapchain);
                for s in p.done.drain(..) {
                    c.device.destroy_semaphore(s, None);
                }
                p.swapchain = vk::SwapchainKHR::null();
            }
            match p.proxy {
                Some(f) => (f.destroy_surface)(c.instance.handle(), p.surface, std::ptr::null()),
                None => c.surface_i.destroy_surface(p.surface, None),
            }
            // (No surface, so no API, until the new one is made: `p.proxy` always names the
            // surface's own.)
            p.surface = vk::SurfaceKHR::null();
            p.proxy = None;
            let w = window::get().ok_or("no window")?;
            let sci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(w.hinstance as vk::HINSTANCE).hwnd(w.hwnd as vk::HWND);
            p.surface = match want {
                Some(f) => {
                    let mut s = vk::SurfaceKHR::null();
                    let r = (f.create_surface)(c.instance.handle(), &sci, std::ptr::null(), &mut s);
                    if r != vk::Result::SUCCESS {
                        return Err(format!("create surface (through Streamline): {r}"));
                    }
                    s
                }
                None => c.win32_i.create_win32_surface(&sci, None).map_err(|e| format!("create surface: {e}"))?,
            };
            p.proxy = want;
            if !c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, p.surface).unwrap_or(false) {
                return Err("the queue family cannot present to the new surface".into());
            }
        }
        let caps = c.surface_i.get_physical_device_surface_capabilities(c.pdev, p.surface).map_err(|e| format!("surface caps: {e}"))?;
        let formats = c.surface_i.get_physical_device_surface_formats(c.pdev, p.surface).map_err(|e| format!("surface formats: {e}"))?;
        // (The OS's HDR as the surface shows it: reported to the title where no monitor query
        // says, `display::surface_hdr10`.)
        crate::display::note_surface_hdr10(c.colorspaces && formats.iter().any(|f| f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT && matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32)));
        {
            // (Once: the formats and color spaces the display offers; HDR10's appear while
            // Windows' HDR is on for it.)
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                let list: Vec<String> = formats.iter().map(|f| format!("{:?}/{:?}", f.format, f.color_space)).collect();
                crate::info!("present: surface formats {}", list.join(", "));
            });
        }
        // Display buffers hold display-encoded values (the title applies its
        // own transfer function): UNORM swapchain formats show them as is. SDR goes to 8 bits
        // per channel as PC games present (until 2026-11-13 10-bit first, the title's buffers
        // being 10:10:10:2: the user saw a grey picture and NVIDIA overlay in exclusive
        // fullscreen); `DS_PRESENT_10BIT=1` keeps 10-bit SDR (diagnosis). HDR10 is 10-bit.
        let srgb_space = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
        // The title's HDR output (PQ-encoded BT.2020 in 10:10:10:2 display buffers) goes to an
        // HDR10 swapchain as it is, where the display offers one.
        let hdr10 = p.want_hdr && c.colorspaces;
        let hdr_fmt = formats
            .iter()
            .find(|f| hdr10 && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT && matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32))
            .copied();
        if p.want_hdr && hdr_fmt.is_none() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::warn!("present: the frames are HDR but the display offers no HDR10 format: shown as SDR values"));
        }
        let ten = std::env::var("DS_PRESENT_10BIT").is_ok_and(|v| v == "1");
        let fmt = hdr_fmt
            .or_else(|| formats.iter().filter(srgb_space).find(|f| ten && f.format == vk::Format::A2B10G10R10_UNORM_PACK32).copied())
            .or_else(|| formats.iter().filter(srgb_space).find(|f| f.format == vk::Format::B8G8R8A8_UNORM).copied())
            .or_else(|| formats.iter().filter(srgb_space).find(|f| f.format == vk::Format::R8G8B8A8_UNORM).copied())
            .or_else(|| formats.iter().filter(srgb_space).find(|f| f.format == vk::Format::A2B10G10R10_UNORM_PACK32).copied())
            .or_else(|| formats.first().copied())
            .ok_or("no surface format")?;
        let mut extent = caps.current_extent;
        if extent.width == u32::MAX {
            extent = vk::Extent2D { width: window::CLIENT_W.load(std::sync::atomic::Ordering::Relaxed), height: window::CLIENT_H.load(std::sync::atomic::Ordering::Relaxed) };
        }
        if extent.width == 0 || extent.height == 0 {
            return Err("window minimized".into());
        }
        // (The surface's size against the window's client, measured on the window's thread: they
        // differ when Windows scales the size for this thread, as on 2026-11-23 before the process
        // was made DPI aware; the swapchain must take the surface's. Logged once per size, five
        // times at most: a resize in progress can differ for a moment too.)
        {
            static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static TIMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let (cw, ch) = (window::CLIENT_W.load(std::sync::atomic::Ordering::Relaxed), window::CLIENT_H.load(std::sync::atomic::Ordering::Relaxed));
            let key = (extent.width as u64) << 32 | extent.height as u64;
            if (cw, ch) != (extent.width, extent.height) && WARNED.swap(key, std::sync::atomic::Ordering::Relaxed) != key && TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                crate::warn!("swapchain: the surface is {}x{}, the window's client {cw}x{ch} (Windows display scaling applied to this thread?)", extent.width, extent.height);
            }
        }
        let count = (caps.min_image_count + images_over_minimum()).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let old = p.swapchain;
        // FIFO (each frame at a refresh); with frame generation not: on Vulkan it has no VSync
        // (Streamline's guide, section 22.5) and presents the real and generated frames itself,
        // immediately where the display allows it (G-Sync and FreeSync screens keep them whole).
        #[cfg(windows)]
        let present_mode = if want.is_some() {
            let modes = c.surface_i.get_physical_device_surface_present_modes(c.pdev, p.surface).unwrap_or_default();
            [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX].into_iter().find(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO)
        } else {
            vk::PresentModeKHR::FIFO
        };
        // Exclusive fullscreen: held by the swapchain when the window asks for it (the PC tab's
        // Fullscreen), and never taken by the driver on its own for a window or borderless
        // fullscreen (a driver may change a display's mode for a window that covers it).
        let exclusive = exclusive_target();
        let mut fse_info = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if exclusive.is_some() {
            vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED
        } else {
            vk::FullScreenExclusiveEXT::DISALLOWED
        });
        let mut fse_win = vk::SurfaceFullScreenExclusiveWin32InfoEXT::default().hmonitor(exclusive.unwrap_or(0) as vk::HMONITOR);
        #[cfg(unix)]
        let present_mode = {
            let modes = c.surface_i.get_physical_device_surface_present_modes(c.pdev, p.surface).map_err(|e| format!("surface present modes: {e}"))?;
            let requested = std::env::var("DS_LINUX_PRESENT_MODE").ok();
            let mode = linux_present_mode(&modes, requested.as_deref());
            crate::info!("Linux swapchain modes {modes:?}; requested {:?}, selected {mode:?}; title pacing uses its own timer (no compositor vblank clock)", requested.as_deref().unwrap_or("fifo"));
            mode
        };
        let mut sci = vk::SwapchainCreateInfoKHR::default()
            .surface(p.surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | (caps.supported_usage_flags & vk::ImageUsageFlags::TRANSFER_SRC))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old);
        if c.fse.is_some() {
            sci = sci.push_next(&mut fse_info);
            if exclusive.is_some() {
                sci = sci.push_next(&mut fse_win);
            }
        }
        let sc = match want {
            Some(f) => {
                let mut sc = vk::SwapchainKHR::null();
                let r = (f.create)(c.device.handle(), &sci, std::ptr::null(), &mut sc);
                if r != vk::Result::SUCCESS {
                    return Err(format!("create swapchain (through Streamline): {r}"));
                }
                sc
            }
            None => c.swapchain_d.create_swapchain(&sci, None).map_err(|e| format!("create swapchain: {e}"))?,
        };
        if old != vk::SwapchainKHR::null() {
            // The old swapchain's images are only the presenter's: its frames done and the queue
            // idle under the queue's lock (a device-wide idle wait touches the queue while the
            // GPU threads submit to it).
            c.device.wait_for_fences(&p.fences, true, u64::MAX).ok();
            finish_shown(c, p);
            {
                let q = c.queue.lock();
                c.device.queue_wait_idle(*q).ok();
            }
            // (No present wait on it meanwhile, and none after: `present_waiter`.)
            let _pw = PW_LOCK.lock();
            PW_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            destroy_with(c, p.proxy, old);
            for s in p.done.drain(..) {
                c.device.destroy_semaphore(s, None);
            }
        }
        p.swapchain = sc;
        p.proxy = want;
        crate::gpu::upscale::framegen::note_proxied(want.is_some());
        p.present_id = 0;
        p.hdr = fmt.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        if p.hdr {
            if let Some(m) = c.hdr_metadata.as_ref() {
                // HDR10's usual mastering description (BT.2020 primaries, D65 white); the title's
                // own Display Adjustment sets its brightness.
                let xy = |x: f32, y: f32| vk::XYColorEXT { x, y };
                let md = vk::HdrMetadataEXT::default()
                    .display_primary_red(xy(0.708, 0.292))
                    .display_primary_green(xy(0.170, 0.797))
                    .display_primary_blue(xy(0.131, 0.046))
                    .white_point(xy(0.3127, 0.3290))
                    .max_luminance(1000.0)
                    .min_luminance(0.001)
                    .max_content_light_level(1000.0)
                    .max_frame_average_light_level(400.0);
                m.set_hdr_metadata(&[sc], &[md]);
            }
        }
        // (The images and their semaphores made before the presenter takes them: a failure here
        // leaves no swapchain rather than one whose images outnumber their semaphores, which the
        // next present indexed; the review of 2026-11-24. Through Streamline's proxy while frame
        // generation holds the swapchain.)
        let made = (|| -> Result<(Vec<vk::Image>, Vec<vk::Semaphore>), String> {
            let images = match want {
                Some(f) => {
                    let mut n = 0u32;
                    let r = (f.images)(c.device.handle(), sc, &mut n, std::ptr::null_mut());
                    let mut v = vec![vk::Image::null(); n as usize];
                    let r2 = if r == vk::Result::SUCCESS { (f.images)(c.device.handle(), sc, &mut n, v.as_mut_ptr()) } else { r };
                    if r2 != vk::Result::SUCCESS {
                        return Err(format!("swapchain images (through Streamline): {r2}"));
                    }
                    v.truncate(n as usize);
                    v
                }
                None => c.swapchain_d.get_swapchain_images(sc).map_err(|e| format!("swapchain images: {e}"))?,
            };
            let mut done = Vec::with_capacity(images.len());
            for _ in 0..images.len() {
                match c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
                    Ok(s) => done.push(s),
                    Err(e) => {
                        for s in done {
                            c.device.destroy_semaphore(s, None);
                        }
                        return Err(format!("swapchain semaphores: {e}"));
                    }
                }
            }
            Ok((images, done))
        })();
        let (images, done) = match made {
            Ok(v) => v,
            Err(e) => {
                destroy_with(c, want, sc);
                p.swapchain = vk::SwapchainKHR::null();
                p.images.clear();
                p.exclusive = None;
                return Err(e);
            }
        };
        p.images = images;
        p.done = done;
        p.format = fmt.format;
        p.extent = extent;
        p.exclusive = None;
        if let (Some(f), Some(mon)) = (c.fse.as_ref(), exclusive) {
            match f.acquire_full_screen_exclusive_mode(sc) {
                Ok(()) => p.exclusive = Some(mon),
                Err(e) => crate::warn!("present: exclusive fullscreen not acquired ({e}): shown as borderless"),
            }
        }
        crate::info!(
            "swapchain {}x{} {:?} {:?} ({} images, {present_mode:?}{}{})",
            extent.width,
            extent.height,
            fmt.format,
            fmt.color_space,
            p.images.len(),
            if p.exclusive.is_some() { ", exclusive fullscreen" } else { "" },
            if p.proxy.is_some() { ", through Streamline for frame generation" } else { "" }
        );
    }
    Ok(())
}

/// Destroys swapchain `sc` with the functions it was made with (Streamline's proxies or Vulkan's).
unsafe fn destroy_with(c: &super::Ctx, proxy: Option<crate::gpu::upscale::framegen::SwapFns>, sc: vk::SwapchainKHR) {
    unsafe {
        match proxy {
            Some(f) => (f.destroy)(c.device.handle(), sc, std::ptr::null()),
            None => c.swapchain_d.destroy_swapchain(sc, None),
        }
    }
}

/// Runs without a window (`--headless`: the drivers' measurement runs) present too: one
/// 64x64 image a flip to a swapchain on a window that is never shown. A process that
/// presents nothing is left at about a third of the GPU's clock rate by the driver's power
/// management while the CPU side limits its frame, and every batch completes late: 48
/// flips/s where a run with a window makes 62 (FINDINGS.md 2026-11-17 night). `tune
/// headless_present 0` (`DS_HEADLESS_PRESENT=0`): none, as until then.
///
/// It runs on a thread of its own (`gpu-hidden`, woken by each flip; the vblank thread never
/// waits for it) and a queue of its own (`Ctx::present_queue`, a second queue of the graphics
/// family; none on a device with one: then nothing is presented). Its image is asked for with
/// a fence and presented only once free (a later flip if not yet), at most one in `HIDDEN_GAP`.
/// (2026-11-20: presented from the vblank thread on the main queue, a present twice blocked in
/// the driver while holding the main queue's lock, its own submission queued behind the main
/// queue's work, which waited for submissions the submission thread could not make without that
/// lock: the GPU idled, the game hung, and the ended process kept the driver's threads and its
/// video memory until a restart; once at ~90 flips a second, once at 59.94 beside 19 compile
/// threads.)
struct Hidden {
    swapchain: vk::SwapchainKHR,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    /// Per slot: the fence an image asked for signals once it is free.
    acquired: Vec<vk::Fence>,
    done: Vec<vk::Semaphore>,
    images: Vec<vk::Image>,
    frame: usize,
    /// An image asked for and its slot, not free yet at the flip that asked.
    pending: Option<(u32, usize)>,
    last: Option<std::time::Instant>,
    presented: u64,
    skipped: u64,
    held: u64,
    waited: u64,
}

/// The least time between two of `Hidden`'s presents (some 83 a second at most: every flip at
/// 59.94 Hz, every other one of the fast-forward's 120).
const HIDDEN_GAP: std::time::Duration = std::time::Duration::from_millis(12);
// (Vulkan handles; used under the lock.)
unsafe impl Send for Hidden {}

static HIDDEN: parking_lot::Mutex<Option<Hidden>> = parking_lot::Mutex::new(None);
static HIDDEN_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe fn hidden_make() -> Result<Hidden, String> {
    let c = ctx();
    let (hwnd, hinstance) = window::create_hidden()?;
    unsafe {
        let surface = window::surface(c, hwnd, hinstance)?;
        if !c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface).unwrap_or(false) {
            return Err("queue family cannot present".into());
        }
        let caps = c.surface_i.get_physical_device_surface_capabilities(c.pdev, surface).map_err(|e| format!("surface caps: {e}"))?;
        let formats = c.surface_i.get_physical_device_surface_formats(c.pdev, surface).map_err(|e| format!("surface formats: {e}"))?;
        let fmt = formats.first().copied().ok_or("no surface format")?;
        let modes = c.surface_i.get_physical_device_surface_present_modes(c.pdev, surface).unwrap_or_default();
        // (Never held back by a display's refresh: the flips have their own clock.)
        let mode = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX].into_iter().find(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO);
        let extent = if caps.current_extent.width == u32::MAX || caps.current_extent.width == 0 { vk::Extent2D { width: 64, height: 64 } } else { caps.current_extent };
        let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(mode)
            .clipped(true);
        let swapchain = c.swapchain_d.create_swapchain(&sci, None).map_err(|e| format!("create swapchain: {e}"))?;
        let images = c.swapchain_d.get_swapchain_images(swapchain).map_err(|e| format!("swapchain images: {e}"))?;
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .map_err(|e| e.to_string())?;
        let cmds = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(FRAMES as u32)).map_err(|e| e.to_string())?;
        let sem = || c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string());
        let mut h = Hidden { swapchain, cmds, fences: Vec::new(), acquired: Vec::new(), done: Vec::new(), images, frame: 0, pending: None, last: None, presented: 0, skipped: 0, held: 0, waited: 0 };
        for _ in 0..FRAMES {
            h.fences.push(c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| e.to_string())?);
            h.acquired.push(c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?);
        }
        // (A present's semaphore per image, as the window's presenter has them: an image
        // comes back only after its present let go of the semaphore.)
        for _ in 0..h.images.len() {
            h.done.push(sem()?);
        }
        crate::info!("present: no window: one {}x{} image a flip presented to a swapchain that is never shown ({mode:?}, {} images; `tune headless_present`)", extent.width, extent.height, h.images.len());
        Ok(h)
    }
}

/// Flips seen by the vblank thread (`headless_present`), for the hidden present's thread.
static HIDDEN_KICK: (parking_lot::Mutex<u64>, parking_lot::Condvar) = (parking_lot::Mutex::new(0), parking_lot::Condvar::new());
static HIDDEN_THREAD: std::sync::Once = std::sync::Once::new();

/// A flip of a run without a window: the hidden present's thread woken (started at the first),
/// nothing waited for here.
fn headless_present() {
    if !crate::gpu::tune::headless_present() || HIDDEN_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    // Only with Streamline loaded: without it NVIDIA's present hangs in the driver
    // (`NtDxgkSubmitPresentToHwQueue`), batches stop completing and the ended process stays,
    // holding its video memory, until a restart (2026-11-20, 2026-11-24 night, and 2026-11-26
    // morning: an FSR boot at a 3840x2160 render, -075115; the drivers' runs had to set
    // `DS_HEADLESS_PRESENT=0` by hand, and one did not). Such a run's GPU clock may stay low.
    if !crate::gpu::upscale::streamline_loaded() {
        static NOTED: std::sync::Once = std::sync::Once::new();
        NOTED.call_once(|| crate::info!("present: no window and Streamline not loaded: no hidden present (NVIDIA's present hangs without it; the GPU's clock may stay low)"));
        return;
    }
    HIDDEN_THREAD.call_once(|| {
        if ctx().present_queue.is_none() {
            crate::info!("present: no window and no second queue of the graphics family: nothing presented (the driver may keep the GPU's clock low)");
            HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let _ = crate::thread::spawn_host("gpu-hidden", 4 << 20, Box::new(|| {
            crate::log::set_thread_name("gpu-hidden");
            let mut seen = 0u64;
            loop {
                {
                    let mut k = HIDDEN_KICK.0.lock();
                    while *k == seen {
                        HIDDEN_KICK.1.wait(&mut k);
                    }
                    seen = *k;
                }
                hidden_present_once();
                if HIDDEN_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
        }));
    });
    *HIDDEN_KICK.0.lock() += 1;
    HIDDEN_KICK.1.notify_one();
}

/// The hidden present's work for a flip (its own thread): skipped while the frame slot's last
/// submission or a free image is not there yet, or the last present was less than `HIDDEN_GAP`
/// ago (nothing here waits, on the CPU or on the GPU).
fn hidden_present_once() {
    let c = ctx();
    let Some(pq) = c.present_queue.as_ref() else { return };
    let mut g = HIDDEN.lock();
    if g.is_none() {
        match unsafe { hidden_make() } {
            Ok(h) => *g = Some(h),
            Err(e) => {
                crate::warn!("present: no window and no hidden swapchain ({e})");
                HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
    }
    let h = g.as_mut().unwrap();
    if h.last.is_some_and(|t| t.elapsed() < HIDDEN_GAP) {
        h.held += 1;
        return;
    }
    unsafe {
        // (An image asked for at an earlier flip: presented once it is free.)
        let (idx, f) = match h.pending {
            Some(p) => p,
            None => {
                let f = h.frame % FRAMES;
                if c.device.get_fence_status(h.fences[f]) != Ok(true) {
                    h.skipped += 1;
                    return;
                }
                match c.swapchain_d.acquire_next_image(h.swapchain, 0, vk::Semaphore::null(), h.acquired[f]) {
                    Ok((i, _)) => {
                        h.pending = Some((i, f));
                        (i, f)
                    }
                    Err(_) => {
                        h.skipped += 1;
                        return;
                    }
                }
            }
        };
        if c.device.get_fence_status(h.acquired[f]) != Ok(true) {
            h.waited += 1;
            return;
        }
        h.pending = None;
        h.frame += 1;
        let cmd = h.cmds[f];
        c.device.reset_fences(&[h.fences[f], h.acquired[f]]).ok();
        c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_present = vk::ImageMemoryBarrier::default()
            .image(h.images[idx as usize])
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[to_present]);
        c.device.end_command_buffer(cmd).ok();
        // (No wait: the image's fence said it is free.)
        let signal = [h.done[idx as usize]];
        let cmds = [cmd];
        let si = vk::SubmitInfo::default().command_buffers(&cmds).signal_semaphores(&signal);
        let scs = [h.swapchain];
        let idxs = [idx];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&signal).swapchains(&scs).image_indices(&idxs);
        let q = pq.lock();
        if c.device.queue_submit(*q, &[si], h.fences[f]).is_ok() {
            // (Through Streamline's present once DLSS runs, as a window's: it needs to see every
            // frame's present, `upscale::note_sl_present`.)
            match crate::gpu::upscale::present_hook() {
                Some(p) => {
                    let _call = crate::gpu::upscale::sl_present_call();
                    let _ = p(*q, &pi);
                    crate::gpu::upscale::note_sl_present();
                }
                None => {
                    let _ = c.swapchain_d.queue_present(*q, &pi);
                }
            }
            h.presented += 1;
            h.last = Some(std::time::Instant::now());
        }
    }
}

/// Status part: the hidden swapchain's presents (`headless_present`).
pub fn hidden_line() -> String {
    // (Without waiting: a present stuck in the driver holds the lock, and every exit reads this.)
    let Some(g) = HIDDEN.try_lock() else { return "    hidden swapchain: busy (a present in the driver)\n".to_string() };
    match g.as_ref() {
        Some(h) => format!("hidden swapchain: {} flips presented, {} skipped (no free image or the slot's submission still running), {} within {} ms of the last, {} waited for their image to be free", h.presented, h.skipped, h.held, HIDDEN_GAP.as_millis(), h.waited),
        None => String::new(),
    }
}

pub fn init(title: &str) -> Result<(), String> {
    super::init()?;
    let w = window::create(title, 1280, 720)?;
    let c = ctx();
    unsafe {
        let surface = window::surface(c, w.hwnd, w.hinstance)?;
        let supported = c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface).unwrap_or(false);
        if !supported {
            return Err("queue family cannot present".into());
        }
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .map_err(|e| e.to_string())?;
        let cmds = c
            .device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count((FRAMES + SHOWN) as u32))
            .map_err(|e| e.to_string())?;
        let mut shown = Vec::with_capacity(SHOWN);
        for &cmd in &cmds[FRAMES..] {
            shown.push(Shown {
                image: None,
                cmd,
                drawn: c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?,
                acquire: c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?,
                copied: c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?,
                pending: false,
            });
        }
        let mut p = Presenter {
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            pool,
            cmds,
            fences: (0..FRAMES).map(|_| c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap()).collect(),
            acquire: (0..FRAMES).map(|_| c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap()).collect(),
            shown,
            done: Vec::new(),
            frame: 0,
            staging: None,
            upload: None,
            halves: Vec::new(),
            raw: None,
            logged: (0, 0, 0, 0),
            sharpen: None,
            sharpen_failed: false,
            exclusive: None,
            hdr: false,
            want_hdr: false,
            watch: None,
            watch_failed: false,
            overlays: Vec::new(),
            present_id: 0,
            proxy: None,
            failing: 0,
            recoveries: 0,
            next_try: None,
            create_fails: 0,
        };
        super::framewatch::init_from_env();
        create_swapchain(&mut p)?;
        *PRESENTER.lock() = Some(p);
    }
    ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

fn barrier(c: &super::Ctx, cmd: vk::CommandBuffer, img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) {
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
    unsafe {
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
    }
}

/// Presents one frame. Returns false if presentation is not possible (minimized).
pub fn present(src: Source) -> bool {
    #[cfg(unix)]
    if !crate::gpu::framegen::bypass_present_hook() && ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(ok) = crate::gpu::framegen::adaptive_present(&src) { return ok; }
        crate::gpu::framegen::present_pair(&src);
    }
    let c = ctx();
    let mut g = PRESENTER.lock();
    let Some(p) = g.as_mut() else {
        drop(g);
        headless_present();
        // Without a window: the frame watch still sees each frame (`framewatch::headless`).
        if let Source::Image { image, layout, width, height, .. } = src {
            super::framewatch::init_from_env();
            super::framewatch::headless(image, layout, width, height);
        }
        return false;
    };
    unsafe {
        // HDR frames from SDR ones or back (the title's display buffers' format): a new swapchain.
        if let Source::Image { hdr, .. } = &src {
            if *hdr != p.want_hdr {
                p.want_hdr = *hdr;
                crate::info!("present: the title's frames are {}", if *hdr { "HDR10" } else { "SDR" });
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        // The window's exclusive fullscreen changed (Alt+Tab, the mode): a new swapchain.
        if exclusive_target() != p.exclusive && c.fse.is_some() {
            window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        // (No swapchain after a failed creation: tried again at the recoveries' pace.)
        if p.swapchain == vk::SwapchainKHR::null() && !p.next_try.is_some_and(|t| std::time::Instant::now() < t) {
            window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        // Frame generation chosen or no longer: a swapchain through Streamline's proxies or not.
        if crate::gpu::upscale::framegen::wants_proxy() != p.proxy.is_some() {
            window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        let buffer = match &src {
            Source::Image { buffer, .. } if *buffer != 0 => Some(*buffer),
            _ => None,
        };
        if window::RESIZED.swap(false, std::sync::atomic::Ordering::SeqCst) {
            if let Err(e) = create_swapchain(p) {
                crate::debug!("swapchain recreate: {e}");
                if p.swapchain == vk::SwapchainKHR::null() {
                    crate::error!("present: no swapchain ({e}): tried again shortly");
                    p.create_fails += 1;
                    p.next_try = Some(std::time::Instant::now() + std::time::Duration::from_secs(1u64 << p.create_fails.min(5)).min(RECOVERY_MAX_GAP));
                }
                return false;
            }
            p.create_fails = 0;
        }
        if p.swapchain == vk::SwapchainKHR::null() {
            return false;
        }
        // macOS: a window out of view gets no drawables back, and an acquire then waits for one
        // (the game ran at 2 fps behind other windows); its frames are not shown meanwhile.
        // `DS_PRESENT_OCCLUDED=1` presents anyway.
        #[cfg(target_os = "macos")]
        if window::OCCLUDED.load(std::sync::atomic::Ordering::Acquire) && std::env::var("DS_PRESENT_OCCLUDED").ok().as_deref() != Some("1") {
            return false;
        }
        #[cfg(unix)]
        let frame_start = std::time::Instant::now();
        let f = p.frame % FRAMES;
        p.frame += 1;
        c.device.wait_for_fences(&[p.fences[f]], true, u64::MAX).ok();
        // The present queue's place for this frame, None on the main queue alone.
        let via = if through_present_queue(p) { shown_slot(c, p) } else { None };
        let free = via.map_or(p.acquire[f], |v| p.shown[v].acquire);
        if let Some(w) = p.watch.as_mut() {
            w.collect(f);
        }
        #[cfg(unix)]
        let acquire_start = std::time::Instant::now();
        let acquired = match p.proxy {
            Some(fns) => {
                let mut i = 0u32;
                match (fns.acquire)(c.device.handle(), p.swapchain, u64::MAX, free, vk::Fence::null(), &mut i) {
                    vk::Result::SUCCESS => Ok((i, false)),
                    vk::Result::SUBOPTIMAL_KHR => Ok((i, true)),
                    e => Err(e),
                }
            }
            None => c.swapchain_d.acquire_next_image(p.swapchain, u64::MAX, free, vk::Fence::null()),
        };
        let (idx, _) = match acquired {
            Ok(r) => r,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
                return false;
            }
            Err(e) => {
                refused(p, "acquire", e);
                return false;
            }
        };
        #[cfg(unix)]
        let record_start = std::time::Instant::now();
        let cmd = p.cmds[f];
        c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        let (dst, dst_ends) = match via.and_then(|v| p.shown[v].image.as_ref()) {
            Some(i) => (i.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            None => (p.images[idx as usize], vk::ImageLayout::PRESENT_SRC_KHR),
        };
        barrier(c, cmd, dst, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let (src_img, src_format, src_layout, sw, sh) = match src {
            Source::Image { image, format, layout, width, height, .. } => {
                // GENERAL images are blitted in place (after a barrier that
                // makes earlier GPU writes visible).
                let to = if layout == vk::ImageLayout::GENERAL { layout } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL };
                barrier(c, cmd, image, layout, to);
                (image, format, layout, width, height)
            }
            Source::Pixels { data, width, height } => match upload_pixels(p, cmd, &data, width, height) {
                Ok(img) => (img, vk::Format::B8G8R8A8_SRGB, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, width, height),
                Err(e) => {
                    crate::error!("present upload: {e}");
                    c.device.end_command_buffer(cmd).ok();
                    return false;
                }
            },
        };
        let mut blit_layout = if src_layout == vk::ImageLayout::GENERAL { src_layout } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL };
        // The display shows the values the buffer stores (the console's scan-out): an sRGB frame
        // is copied bit for bit into its UNORM format first, since a blit from an sRGB image
        // decodes it and the UNORM swapchain would show the decoded values.
        let (src_img, src_format) = match stored_values_format(src_format) {
            Some(unorm) => match raw_image(p, f, unorm, sw, sh) {
                Ok(raw) => {
                    barrier(c, cmd, raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
                    let region = vk::ImageCopy {
                        src_subresource: layers,
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: layers,
                        dst_offset: vk::Offset3D::default(),
                        extent: vk::Extent3D { width: sw, height: sh, depth: 1 },
                    };
                    c.device.cmd_copy_image(cmd, src_img, blit_layout, raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                    barrier(c, cmd, raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    blit_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                    (raw, unorm)
                }
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| crate::warn!("present: no {sw}x{sh} image for an sRGB frame's stored values ({e}): shown decoded"));
                    (src_img, src_format)
                }
            },
            None => (src_img, src_format),
        };
        let fitted = crate::gpu::tune::present_fit();
        let (rx, ry, rw, rh) = if fitted { fit(sw, sh, p.extent.width, p.extent.height) } else { (0, 0, p.extent.width, p.extent.height) };
        if (rw, rh) != (p.extent.width, p.extent.height) {
            let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            c.device.cmd_clear_color_image(cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]);
            barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        // Halvings while the frame is more than twice the destination's size.
        let (mut from, mut from_layout, mut fw, mut fh) = (src_img, blit_layout, sw, sh);
        let mut level = 0;
        while fitted && (fw > 2 * rw || fh > 2 * rh) {
            let (hw, hh) = (fw.div_ceil(2), fh.div_ceil(2));
            let half = match half_image(p, f, level, src_format, hw, hh) {
                Ok(h) => h,
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| crate::warn!("present: no {hw}x{hh} halving image ({e}): one blit"));
                    break;
                }
            };
            barrier(c, cmd, half, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            blit(c, cmd, from, from_layout, (0, 0, fw, fh), half, (0, 0, hw, hh));
            barrier(c, cmd, half, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            (from, from_layout, fw, fh) = (half, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, hw, hh);
            level += 1;
        }
        // The PC settings' sharpening: the frame blitted at its shown size, sharpened, blitted
        // to the window.
        let amount = super::sharpen::amount();
        let mut sharpened = false;
        if amount > 0.0 && !p.sharpen_failed {
            if p.sharpen.is_none() {
                match super::sharpen::Sharpen::new() {
                    Ok(s) => p.sharpen = Some(s),
                    Err(e) => {
                        crate::warn!("present: no sharpening ({e})");
                        p.sharpen_failed = true;
                    }
                }
            }
            let fences: Vec<vk::Fence> = p.fences.iter().enumerate().filter(|&(i, _)| i != f).map(|(_, &x)| x).collect();
            if let Some(s) = p.sharpen.as_mut() {
                match s.ensure(rw, rh, || {
                    c.device.wait_for_fences(&fences, true, u64::MAX).ok();
                }) {
                    Ok((a, b, fresh)) => {
                        s.begin(cmd, fresh);
                        blit_to(c, cmd, from, from_layout, (0, 0, fw, fh), a, vk::ImageLayout::GENERAL, (0, 0, rw, rh));
                        s.record(cmd, amount);
                        blit(c, cmd, b, vk::ImageLayout::GENERAL, (0, 0, rw, rh), dst, (rx, ry, rw, rh));
                        sharpened = true;
                    }
                    Err(e) => {
                        crate::warn!("present: no sharpening images ({e})");
                        p.sharpen_failed = true;
                    }
                }
            }
        }
        if !sharpened {
            blit(c, cmd, from, from_layout, (0, 0, fw, fh), dst, (rx, ry, rw, rh));
        }
        // The frame watch's copy of the frame as shown (before the window's scaling).
        if super::framewatch::ON.load(std::sync::atomic::Ordering::Relaxed) && !p.watch_failed {
            if p.watch.is_none() {
                match super::framewatch::Watch::new(FRAMES) {
                    Ok(w) => p.watch = Some(w),
                    Err(e) => {
                        crate::warn!("frame watch: unavailable ({e})");
                        p.watch_failed = true;
                    }
                }
            }
            if let Some(w) = p.watch.as_mut() {
                w.record(cmd, f, from, from_layout, fw, fh);
            }
        }
        // The overlays over the frame: the system text box (the character's name), the
        // performance overlay (a PC setting) in the picture's corner, the Advanced Settings panel.
        let boxes = draw_layers(p, cmd, f, dst, (rx, ry, rw, rh));
        // Frame generation's frame without the HUD and the HUD's alpha for this frame, at the
        // window's size, the boxes as UI (`upscale::framegen::present_ui`).
        if let Some(fg) = buffer.filter(|_| crate::gpu::upscale::framegen::active()).and_then(crate::gpu::upscale::framegen::frame_of) {
            crate::gpu::upscale::framegen::present_ui(cmd, fg, p.extent.width, p.extent.height, p.format, (rx, ry, rw, rh), &boxes);
        }
        if p.logged != (sw, sh, p.extent.width, p.extent.height) {
            p.logged = (sw, sh, p.extent.width, p.extent.height);
            crate::info!("present: {sw}x{sh} frame into a {}x{} window at {rw}x{rh}+{rx}+{ry}: {level} halving(s), then {fw}x{fh} -> {rw}x{rh}", p.extent.width, p.extent.height);
        }
        if src_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL && src_layout != vk::ImageLayout::GENERAL && src_img != vk::Image::null() {
            barrier(c, cmd, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, src_layout);
        }
        // Window shot: copy the swapchain image to a host buffer.
        let shot = if window_shot(p.frame) {
            let (w, h) = (p.extent.width, p.extent.height);
            match c.host_buffer(w as u64 * h as u64 * 4, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok((buf, mem, ptr)) => {
                    barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                    c.device.cmd_copy_image_to_buffer(cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                    barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst_ends);
                    Some((buf, mem, ptr, w, h))
                }
                Err(e) => {
                    crate::warn!("window shot: {e}");
                    barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, dst_ends);
                    None
                }
            }
        } else {
            barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, dst_ends);
            None
        };
        c.device.end_command_buffer(cmd).ok();
        let done = p.done[idx as usize];
        // The acquire orders the first layout transition as well as the blit.
        #[cfg(unix)]
        let acquire_stage = vk::PipelineStageFlags::ALL_COMMANDS;
        #[cfg(windows)]
        let acquire_stage = vk::PipelineStageFlags::TRANSFER;
        // (Reset only here: a return before the submission leaves the fence signalled, or this
        // slot's next frame would wait for it for ever.)
        c.device.reset_fences(&[p.fences[f]]).ok();
        let submitted = match via {
            Some(v) => c.submit(cmd, &[], &[p.shown[v].drawn], p.fences[f]).and_then(|()| copy_to_screen(c, p, v, idx as usize)),
            None => c.submit(cmd, &[(free, acquire_stage)], &[done], p.fences[f]),
        };
        if let Err(e) = submitted {
            crate::error!("{e}");
            return false;
        }
        #[cfg(unix)]
        let ready_start = std::time::Instant::now();
        // Earlier queue submissions can wait on cpu_done, signalled from the completion
        // thread after their CPU effects. WSI binary waits cannot depend on a timeline
        // signal that has not happened/submitted yet (VUID-03268). Wait outside the queue
        // lock so the completion/submission threads can resolve those dependencies.
        #[cfg(unix)]
        if let Err(e) = c.device.wait_for_fences(&[p.fences[f]], true, u64::MAX) {
            crate::error!("present completion fence: {e}");
            return false;
        }
        #[cfg(unix)]
        let ready_end = std::time::Instant::now();
        // The census used to drain only through optional framewatch. Instrumentation
        // alone then logged shader identities but never any measured positions.
        #[cfg(unix)]
        if p.watch.is_none() && crate::gpu::shaders::vs_outlier().is_some() {
            crate::gpu::exec::outlier_note(crate::log::elapsed_ms(), crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
        }
        crate::gpu::upscale::framegen::finish_shot(p.fences[f]);
        if let Some((buf, mem, ptr, w, h)) = shot {
            #[cfg(windows)]
            c.device.wait_for_fences(&[p.fences[f]], true, 5_000_000_000).ok();
            let raw = std::slice::from_raw_parts(ptr, (w * h * 4) as usize).to_vec();
            if let Some(rgba) = crate::gpu::images::to_rgba8(crate::gpu::hal::vulkan::from_vk_format(p.format), &raw) {
                if let Some(dir) = crate::run_dir() {
                    #[cfg(unix)]
                    let prefix = if crate::gpu::framegen::presenting() { "generated" } else { "window" };
                    #[cfg(windows)]
                    let prefix = "window";
                    let path = dir.join(format!("{prefix}-{}.png", p.frame));
                    // Linux WSI uses OPAQUE composition. A generated image's alpha is
                    // an SDK inpainting mask, not window transparency.
                    #[cfg(unix)]
                    let png = crate::gpu::png::encode_opaque(w, h, &rgba);
                    #[cfg(windows)]
                    let png = crate::gpu::png::encode(w, h, &rgba);
                    if std::fs::write(&path, png).is_ok() {
                        crate::info!("window shot of presented frame {}: {}", p.frame, path.display());
                    }
                }
            }
            crate::gpu::hal::vulkan::free_buffer(buf, mem);
        }
        let scs = [p.swapchain];
        let idxs = [idx];
        let waits = [done];
        // (`DS_PRESENT_STATS=1`: the present's id for `present_waiter`.)
        let pw = super::PRESENT_WAIT.load(std::sync::atomic::Ordering::Relaxed);
        if pw {
            p.present_id += 1;
        }
        let ids = [p.present_id];
        let mut pid = vk::PresentIdKHR::default().present_ids(&ids);
        let mut pi = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&scs).image_indices(&idxs);
        if pw {
            pi = pi.push_next(&mut pid);
        }
        let q = match (via, c.present_queue.as_ref()) {
            (Some(_), Some(q)) => q.lock(),
            _ => c.queue.lock(),
        };
        // (Frame generation's markers for the frame this buffer shows, and its options.)
        let fg_frame = crate::gpu::upscale::framegen::present_begin(buffer);
        // (Through Streamline's present once DLSS runs: its per-frame bookkeeping.)
        #[cfg(unix)]
        let present_start = std::time::Instant::now();
        let presented = {
            match crate::gpu::upscale::present_hook() {
            Some(f) => {
                let _call = crate::gpu::upscale::sl_present_call();
                let r = f(*q, &pi);
                crate::gpu::upscale::note_sl_present();
                match r {
                    vk::Result::SUCCESS => Ok(false),
                    vk::Result::SUBOPTIMAL_KHR => Ok(true),
                    e => Err(e),
                }
            }
            None => c.swapchain_d.queue_present(*q, &pi),
            }
        };
        crate::gpu::upscale::framegen::present_end(fg_frame);
        drop(q);
        // (The simulated refusal: the frame presented, so its image goes back to the swapchain
        // and the acquires go on as the player's did, and reported refused.)
        let presented = if sim_present_lost(p.frame) { Err(vk::Result::ERROR_DEVICE_LOST) } else { presented };
        #[cfg(unix)]
        {
            if presented.is_ok() {
                crate::platform::present_timing::submit(if pw { p.present_id } else { p.frame as u64 }, [frame_start, acquire_start, record_start, ready_start, ready_end, present_start, std::time::Instant::now()]);
            }
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static CALLS: AtomicU64 = AtomicU64::new(0);
            static NS: AtomicU64 = AtomicU64::new(0);
            let elapsed = present_start.elapsed().as_nanos() as u64;
            let n = CALLS.fetch_add(1, Relaxed) + 1;
            let total = NS.fetch_add(elapsed, Relaxed) + elapsed;
            if n <= 8 || n % 120 == 0 || presented.is_err() {
                crate::info!("Linux present #{n}: result={presented:?}, call {:.3} ms, average {:.3} ms, image {}; slot {:.3} ms acquire {:.3} ms record/submit {:.3} ms ready {:.3} ms capture/queue {:.3} ms; {}", elapsed as f64 / 1e6, total as f64 / n as f64 / 1e6, idxs[0],
                    (acquire_start - frame_start).as_secs_f64() * 1000.0,
                    (record_start - acquire_start).as_secs_f64() * 1000.0,
                    (ready_start - record_start).as_secs_f64() * 1000.0,
                    (ready_end - ready_start).as_secs_f64() * 1000.0,
                    (present_start - ready_end).as_secs_f64() * 1000.0, stats_line());
            }
        }
        if pw && presented.is_ok() {
            use ash::vk::Handle;
            let mut tx = PW_TX.lock();
            if tx.is_none() {
                let (s, r) = std::sync::mpsc::channel();
                std::thread::Builder::new().name("present-wait".into()).spawn(move || present_waiter(r)).ok();
                *tx = Some(s);
            }
            if let Some(s) = tx.as_ref() {
                s.send((PW_GEN.load(std::sync::atomic::Ordering::Relaxed), p.swapchain.as_raw(), p.present_id, std::time::Instant::now())).ok();
            }
        }
        match presented {
            Ok(false) => shown(p),
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                shown(p);
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst)
            }
            Err(e) => refused(p, "present", e),
        }
    }
    true
}

/// Where a `sw`x`sh` frame goes in a `dw`x`dh` window (x, y, width, height):
/// as large as fits with its aspect kept, centred; the whole window when the
/// aspects differ by under 1%.
/// A window shows the frames (`init` succeeded): the render scale follows its area.
static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A window shows the frames.
pub fn active() -> bool {
    ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

pub use crate::gpu::present::fit;

/// A linear blit of rectangle `s` (x, y, width, height) of `src` to rectangle
/// `d` of `dst` (in TRANSFER_DST_OPTIMAL).
fn blit(c: &super::Ctx, cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, s: (u32, u32, u32, u32), dst: vk::Image, d: (u32, u32, u32, u32)) {
    blit_to(c, cmd, src, src_layout, s, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, d);
}

#[allow(clippy::too_many_arguments)]
fn blit_to(c: &super::Ctx, cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, s: (u32, u32, u32, u32), dst: vk::Image, dst_layout: vk::ImageLayout, d: (u32, u32, u32, u32)) {
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let corners = |(x, y, w, h): (u32, u32, u32, u32)| [vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, vk::Offset3D { x: (x + w) as i32, y: (y + h) as i32, z: 1 }];
    let region = vk::ImageBlit { src_subresource: layers, src_offsets: corners(s), dst_subresource: layers, dst_offsets: corners(d) };
    unsafe { c.device.cmd_blit_image(cmd, src, src_layout, dst, dst_layout, &[region], vk::Filter::LINEAR) };
}

/// The UNORM format holding an sRGB format's bits (the values the display shows), for an sRGB
/// frame; None for every other format.
fn stored_values_format(f: vk::Format) -> Option<vk::Format> {
    Some(match f {
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::A8B8G8R8_UNORM_PACK32,
        _ => return None,
    })
}

/// The image an sRGB frame's bits are copied into (`stored_values_format`), made or remade on
/// demand like the halving chain's.
unsafe fn raw_image(p: &mut Presenter, current: usize, format: vk::Format, w: u32, h: u32) -> Result<vk::Image, String> {
    let c = ctx();
    if let Some(r) = p.raw.as_ref() {
        if (r.format, r.width, r.height) == (format, w, h) {
            return Ok(r.image);
        }
    }
    unsafe {
        let others: Vec<vk::Fence> = p.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &f)| f).collect();
        c.device.wait_for_fences(&others, true, u64::MAX).ok();
        if let Some(old) = p.raw.take() {
            c.device.destroy_image(old.image, None);
            c.device.free_tracked(old.memory, None);
        }
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
        p.raw = Some(Half { image, memory, format, width: w, height: h });
        Ok(image)
    }
}

/// The halving chain's image `level` at `w`x`h`: the frame's format when it
/// can be blitted to and from, else 10:10:10:2. Made or remade on demand
/// (after the presenter's other frames in flight, the only other users, are
/// done; `current` is the frame being recorded).
unsafe fn half_image(p: &mut Presenter, current: usize, level: usize, format: vk::Format, w: u32, h: u32) -> Result<vk::Image, String> {
    let c = ctx();
    let blittable = |f: vk::Format| {
        let props = unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) };
        props.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    };
    let format = if blittable(format) { format } else { vk::Format::A2B10G10R10_UNORM_PACK32 };
    if let Some(h_) = p.halves.get(level) {
        if (h_.format, h_.width, h_.height) == (format, w, h) {
            return Ok(h_.image);
        }
    }
    unsafe {
        let others: Vec<vk::Fence> = p.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &f)| f).collect();
        c.device.wait_for_fences(&others, true, u64::MAX).ok();
        for old in p.halves.drain(level..) {
            c.device.destroy_image(old.image, None);
            c.device.free_tracked(old.memory, None);
        }
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
        p.halves.push(Half { image, memory, format, width: w, height: h });
        Ok(image)
    }
}

unsafe fn upload_pixels(p: &mut Presenter, cmd: vk::CommandBuffer, data: &[u8], w: u32, h: u32) -> Result<vk::Image, String> {
    let c = ctx();
    let size = (w * h * 4) as u64;
    unsafe {
        if p.staging.as_ref().is_none_or(|s| s.3 < size) {
            let (b, m, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC)?;
            p.staging = Some((b, m, ptr, size));
        }
        if p.upload.as_ref().is_none_or(|u| u.2 != w || u.3 != h) {
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::B8G8R8A8_SRGB)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
            let img = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
            let mem = c.alloc(c.device.get_image_memory_requirements(img), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            c.device.bind_image_memory(img, mem, 0).map_err(|e| e.to_string())?;
            p.upload = Some((img, mem, w, h));
        }
        let (sb, _, sp, _) = p.staging.unwrap();
        std::ptr::copy_nonoverlapping(data.as_ptr(), sp, size as usize);
        let img = p.upload.unwrap().0;
        barrier(c, cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
        };
        c.device.cmd_copy_buffer_to_image(cmd, sb, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        barrier(c, cmd, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::fit;

    #[test]
    fn srgb_frames_keep_their_bits() {
        use ash::vk::Format as F;
        assert_eq!(super::stored_values_format(F::B8G8R8A8_SRGB), Some(F::B8G8R8A8_UNORM));
        assert_eq!(super::stored_values_format(F::R8G8B8A8_SRGB), Some(F::R8G8B8A8_UNORM));
        assert_eq!(super::stored_values_format(F::A2B10G10R10_UNORM_PACK32), None);
        assert_eq!(super::stored_values_format(F::B8G8R8A8_UNORM), None);
    }

    #[test]
    fn fit_keeps_the_frame_shape() {
        assert_eq!(fit(3840, 2160, 1280, 720), (0, 0, 1280, 720));
        assert_eq!(fit(3840, 2160, 1280, 1024), (0, 152, 1280, 720));
        assert_eq!(fit(3840, 2160, 1600, 600), (266, 0, 1067, 600));
        // Under 1% off: the whole window, no 1-pixel bars.
        assert_eq!(fit(3840, 2160, 1366, 768), (0, 0, 1366, 768));
        assert_eq!(fit(0, 0, 800, 600), (0, 0, 800, 600));
    }
}

// FIFO gave the most consistent warm movement intervals on the Linux relay.
// MAILBOX remains available explicitly; both are synchronized to the compositor.
// FIFO is mandatory and is also the fallback for unsupported requests.
#[cfg(unix)]
fn linux_present_mode(modes: &[vk::PresentModeKHR], requested: Option<&str>) -> vk::PresentModeKHR {
    let want = match requested {
        Some("fifo") => vk::PresentModeKHR::FIFO,
        Some("mailbox") => vk::PresentModeKHR::MAILBOX,
        Some("immediate") => vk::PresentModeKHR::IMMEDIATE,
        _ => vk::PresentModeKHR::FIFO,
    };
    if modes.contains(&want) { want } else { vk::PresentModeKHR::FIFO }
}

#[cfg(all(test, unix))]
mod linux_tests {
    use super::*;
    #[test]
    fn present_mode_is_supported_and_fifo_falls_back() {
        use vk::PresentModeKHR as M;
        assert_eq!(linux_present_mode(&[M::FIFO], None), M::FIFO);
        assert_eq!(linux_present_mode(&[M::FIFO, M::MAILBOX], None), M::FIFO);
        assert_eq!(linux_present_mode(&[M::FIFO, M::MAILBOX], Some("fifo")), M::FIFO);
        assert_eq!(linux_present_mode(&[M::FIFO, M::MAILBOX], Some("mailbox")), M::MAILBOX);
        assert_eq!(linux_present_mode(&[M::FIFO, M::MAILBOX], Some("immediate")), M::FIFO);
        assert_eq!(linux_present_mode(&[M::FIFO, M::IMMEDIATE], Some("immediate")), M::IMMEDIATE);
    }
}
