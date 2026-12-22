//! Frame watch (`DS_FRAME_WATCH=1`, control `framewatch 1|0`): each presented frame copied to a
//! 128x72 image (one linear blit of the frame as shown, before the window's scaling) and read
//! back when its presenter slot comes round again; its 16x9 grid of mean brightness (8x8 pixels
//! a cell) is checked against the frames before and after it. A frame whose cells jump against
//! both neighbours while the neighbours agree is a flash: a light or the whole picture wrong for
//! one frame (the user's videos, 2026-11-13: whole rooms lit as by daylight for one frame,
//! light pools at the player's feet blinking). Flashes are logged; every frame's grid goes to
//! `<run dir>/frames-luma.bin` (f32 log time in ms, then 144 cells, row by row) for analysis.
//! `DS_FRAME_WATCH=2` also keeps the last 8 frames at 480x270 and saves the frames before, at
//! and after a flash of 8 cells or more as `flash_<ms>_{a,b,c}.png` (at most 60, or
//! `DS_FRAME_WATCH_SAVES`; from the log time `DS_FRAME_WATCH_FROM` in ms on, when given).
//! `DS_FRAME_WATCH_FINE=1` also records every frame's brightness at a sixteenth of its size, each
//! value the mean of its 16x16 pixels (the 128x72 copy reads 4 pixels of each 30x30 block at 4K:
//! enough for a flash, too coarse and noisy for a small area changing by a few levels), to
//! `<run dir>/frames-fine.bin`: u32 width, u32 height, then per frame f32 log time in ms, u32
//! flip, width x height u16 in 1/256 display levels (4K: 65 KB a frame).

use crate::gpu::vk::FreeTracked as _;
use ash::vk;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub const W: u32 = 128;
pub const H: u32 = 72;
const CELLS_X: usize = 16;
const CELLS_Y: usize = 9;
pub const CELLS: usize = CELLS_X * CELLS_Y;
/// A cell flashes when it differs from both neighbours by this much in the same direction (0-255
/// display values) while they differ from each other by at most `AGREE`.
const JUMP: i32 = 20;
const AGREE: i32 = 10;
/// A frame with this many flashing cells is logged.
const MIN_CELLS: usize = 2;

pub static ON: AtomicBool = AtomicBool::new(false);
/// The flip count of the frame being presented (`videoout`'s, set before each present): each
/// recorded frame's goes to `<run dir>/frames-flip.bin` (u64 per frame, in frames-luma.bin's order).
pub static SHOWN_FLIP: AtomicU64 = AtomicU64::new(0);
/// The widest 16:9 viewport of a depth-tested draw since the last frame presented: the size a title
/// with dynamic resolution draws its scene at (its targets keep the largest size, so they do not
/// tell). Each recorded frame's goes to `<run dir>/frames-scene.bin` (u64 per frame).
static SCENE_WIDTH: AtomicU64 = AtomicU64::new(0);

/// A depth-tested draw's viewport (`SCENE_WIDTH`).
#[inline]
pub fn note_viewport(w: f32, h: f32) {
    if ON.load(Relaxed) && is_scene(w, h) {
        SCENE_WIDTH.fetch_max(w as u64, Relaxed);
    }
}

/// Whether a viewport has a picture's shape (not a shadow map's or a probe's).
fn is_scene(w: f32, h: f32) -> bool {
    let h = h.abs();
    w >= 640.0 && h > 0.0 && (w / h - 16.0 / 9.0).abs() < 0.02
}

#[test]
fn only_picture_shaped_viewports_tell_the_scene_size() {
    assert!(is_scene(1280.0, 720.0) && is_scene(2304.0, -1296.0) && is_scene(1534.0, 863.0));
    assert!(!is_scene(2048.0, 2048.0) && !is_scene(320.0, 180.0) && !is_scene(1280.0, 0.0));
}

/// A missed inline budget still goes through async_gfx_submit. That draw can
/// finish in time, or count once there as omitted. Inline timeouts that do
/// omit a draw already increment the same total.
fn omitted_draws() -> u64 {
    crate::gpu::exec::draw::ASYNC_GFX_STATS[0].load(Relaxed)
}

/// Large flashes' frames saved (`DS_FRAME_WATCH=2`).
pub static SAVE: AtomicBool = AtomicBool::new(false);
const RING: usize = 8;
const RW: u32 = 480;
const RH: u32 = 270;
/// A flash this large saves its frames.
const SAVE_CELLS: usize = 8;
fn save_max() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_FRAME_WATCH_SAVES").ok().and_then(|v| v.parse().ok()).unwrap_or(60))
}

fn save_from() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("DS_FRAME_WATCH_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}
/// Frames watched, flash frames, flash frames with a quarter of the picture or more.
pub static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `DS_FRAME_WATCH=1` turns it on at start.
pub fn init_from_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(init_env);
}

fn init_env() {
    match std::env::var("DS_FRAME_WATCH").as_deref() {
        Ok("1") => ON.store(true, Relaxed),
        Ok("2") => {
            ON.store(true, Relaxed);
            SAVE.store(true, Relaxed);
        }
        _ => {}
    }
}

/// `DS_FRAME_WATCH_FINE=1`: the sizes of the halvings from a `w`x`h` frame to a sixteenth.
fn fine_sizes(w: u32, h: u32) -> [(u32, u32); 4] {
    [1, 2, 3, 4].map(|s| ((w >> s).max(1), (h >> s).max(1)))
}

/// An RGBA half-float pixel's brightness (Rec. 709 weights on display values 0-1) in 1/256 levels.
fn fine_luma(px: [u16; 4]) -> u16 {
    let f = |v: u16| crate::gpu::images::half_to_f32(v);
    let l = f(px[0]) * 0.2126 + f(px[1]) * 0.7152 + f(px[2]) * 0.0722;
    // (NaN and negative values: 0.)
    (l.clamp(0.0, 1.0) * 255.0 * 256.0 + 0.5) as u16
}

/// The fine record's images (one per halving, half-float so that no step rounds) and buffers.
struct Fine {
    size: (u32, u32),
    levels: Vec<(vk::Image, vk::DeviceMemory)>,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    file: std::io::BufWriter<std::fs::File>,
}

impl Fine {
    fn new(slots: usize, w: u32, h: u32) -> Result<Fine, String> {
        let c = super::ctx();
        let dir = crate::run_dir().ok_or("no run directory")?;
        let mut file = std::io::BufWriter::new(std::fs::File::create(dir.join("frames-fine.bin")).map_err(|e| e.to_string())?);
        let sizes = fine_sizes(w, h);
        let (fw, fh) = sizes[3];
        file.write_all(&fw.to_le_bytes()).and_then(|_| file.write_all(&fh.to_le_bytes())).map_err(|e| e.to_string())?;
        let mut f = Fine { size: (w, h), levels: Vec::new(), bufs: Vec::new(), file };
        let made = (|| -> Result<(), String> {
            for (lw, lh) in sizes {
                let ici = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R16G16B16A16_SFLOAT)
                    .extent(vk::Extent3D { width: lw, height: lh, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
                unsafe {
                    let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
                    let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                        Ok(m) => m,
                        Err(e) => {
                            c.device.destroy_image(image, None);
                            return Err(e);
                        }
                    };
                    f.levels.push((image, memory));
                    c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
                }
            }
            for _ in 0..slots {
                f.bufs.push(c.host_buffer(fw as u64 * fh as u64 * 8, vk::BufferUsageFlags::TRANSFER_DST)?);
            }
            Ok(())
        })();
        match made {
            Ok(()) => Ok(f),
            Err(e) => {
                f.destroy();
                Err(e)
            }
        }
    }

    /// Records the halvings of `src` (in `layout`) and the copy of the last into `slot`'s buffer.
    ///
    /// # Safety
    /// As `Watch::record`.
    unsafe fn record(&self, cmd: vk::CommandBuffer, slot: usize, src: vk::Image, layout: vk::ImageLayout) {
        let c = super::ctx();
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let sizes = fine_sizes(self.size.0, self.size.1);
        let (mut from, mut from_layout, mut from_size) = (src, layout, self.size);
        for (&(image, _), (lw, lh)) in self.levels.iter().zip(sizes) {
            let b = vk::ImageMemoryBarrier::default().image(image).subresource_range(range).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let to_dst = b
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let to_src = b
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            // (Exactly two source texels a step, an odd last row or column left out: the linear
            // filter then reads the middle of each 2x2 block, its mean.)
            let step = |a: u32, l: u32| if a >= 2 { l * 2 } else { a } as i32;
            let region = vk::ImageBlit {
                src_subresource: layers,
                src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: step(from_size.0, lw), y: step(from_size.1, lh), z: 1 }],
                dst_subresource: layers,
                dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: lw as i32, y: lh as i32, z: 1 }],
            };
            unsafe {
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
                c.device.cmd_blit_image(cmd, from, from_layout, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
            }
            (from, from_layout, from_size) = (image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (lw, lh));
        }
        let copy = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: from_size.0, height: from_size.1, depth: 1 });
        let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, from, from_layout, self.bufs[slot].0, &[copy]);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
        }
    }

    /// Writes `slot`'s frame (its fence waited for) to the file.
    fn collect(&mut self, slot: usize, t: f64, flip: u64) {
        let (fw, fh) = fine_sizes(self.size.0, self.size.1)[3];
        let px = unsafe { std::slice::from_raw_parts(self.bufs[slot].2 as *const [u16; 4], (fw * fh) as usize) };
        let mut rec = Vec::with_capacity(8 + px.len() * 2);
        rec.extend_from_slice(&(t as f32).to_le_bytes());
        rec.extend_from_slice(&(flip as u32).to_le_bytes());
        for p in px {
            rec.extend_from_slice(&fine_luma(*p).to_le_bytes());
        }
        let _ = self.file.write_all(&rec);
    }

    fn destroy(self) {
        let c = super::ctx();
        unsafe {
            for (b, m, _) in self.bufs {
                c.device.destroy_buffer(b, None);
                c.device.unmap_memory(m);
                c.device.free_tracked(m, None);
            }
            for (i, m) in self.levels {
                c.device.destroy_image(i, None);
                c.device.free_tracked(m, None);
            }
        }
    }
}

pub struct Watch {
    /// `DS_FRAME_WATCH_FINE=1`: the fine record, made at the first frame (it needs its size; a
    /// frame of another size is not recorded), and whether each slot holds a frame of it.
    fine: Option<Fine>,
    fine_wanted: bool,
    fine_slots: Vec<bool>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    /// One read-back buffer per presenter slot, and the log time of the frame recorded into it.
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    pending: Vec<Option<f64>>,
    pending_flip: Vec<u64>,
    flip_file: Option<std::fs::File>,
    /// The graphics command processors' draw total when each frame was presented
    /// (`<run dir>/frames-draws.bin`, u64 per frame in frames-flip.bin's order; 2026-11-21: a
    /// flash frame's draws against its neighbours', the title's decision or the GPU's).
    pending_draws: Vec<u64>,
    draws_file: Option<std::fs::File>,
    /// The draws left out so far while their pipelines compile (`async_gfx` and the inline
    /// budget) when each frame was presented (`<run dir>/frames-leftout.bin`, same order).
    pending_left: Vec<u64>,
    left_file: Option<std::fs::File>,
    /// `SCENE_WIDTH` when each frame was presented.
    pending_scene: Vec<u64>,
    scene_file: Option<std::fs::File>,
    grids: VecDeque<(f64, [u8; CELLS])>,
    file: Option<std::fs::File>,
    logged: u32,
    /// The last frames at RWxRH (`SAVE`): images, their memory, the log time each holds.
    ring: Vec<(vk::Image, vk::DeviceMemory)>,
    ring_t: Vec<f64>,
    ring_next: usize,
    saved: u32,
    /// The saves' command buffer and fence (its own pool), and host buffer for three frames.
    pool: Option<vk::CommandPool>,
    one_shot: Option<(vk::CommandBuffer, vk::Fence)>,
    ring_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
}

unsafe impl Send for Watch {}

impl Watch {
    pub fn new(slots: usize) -> Result<Watch, String> {
        let c = super::ctx();
        unsafe {
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D { width: W, height: H, depth: 1 })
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
            let mut bufs = Vec::new();
            for _ in 0..slots {
                bufs.push(c.host_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?);
            }
            let file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-luma.bin")).ok());
            let flip_file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-flip.bin")).ok());
            let draws_file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-draws.bin")).ok());
            let left_file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-leftout.bin")).ok());
            let scene_file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-scene.bin")).ok());
            let mut ring = Vec::new();
            let (mut pool, mut one_shot, mut ring_buf) = (None, None, None);
            if SAVE.load(Relaxed) {
                let p = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| e.to_string())?;
                let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(p).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
                let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
                pool = Some(p);
                one_shot = Some((cmd, fence));
                ring_buf = Some(c.host_buffer(3 * (RW * RH * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?);
                for _ in 0..RING {
                    let ici = ici.extent(vk::Extent3D { width: RW, height: RH, depth: 1 });
                    let img = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
                    let mem = c.alloc(c.device.get_image_memory_requirements(img), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                    c.device.bind_image_memory(img, mem, 0).map_err(|e| e.to_string())?;
                    ring.push((img, mem));
                }
            }
            crate::info!("frame watch: on (each presented frame's 16x9 brightness grid; one-frame flashes logged; frames-luma.bin{})", if ring.is_empty() { "" } else { "; large flashes' frames saved" });
            let fine_wanted = std::env::var("DS_FRAME_WATCH_FINE").ok().as_deref() == Some("1");
            Ok(Watch { fine: None, fine_wanted, fine_slots: vec![false; slots], image, memory, bufs, pending: vec![None; slots], pending_flip: vec![0; slots], flip_file, pending_draws: vec![0; slots], draws_file, pending_left: vec![0; slots], left_file, pending_scene: vec![0; slots], scene_file, grids: VecDeque::new(), file, logged: 0, ring_t: vec![-1.0; ring.len()], ring, ring_next: 0, saved: 0, pool, one_shot, ring_buf })
        }
    }

    /// Records the copy of `src` (in `layout`, `w`x`h`) for presenter slot `slot`.
    ///
    /// # Safety
    /// `cmd` is recording; `src` is valid in `layout` until the command buffer completes.
    pub unsafe fn record(&mut self, cmd: vk::CommandBuffer, slot: usize, src: vk::Image, layout: vk::ImageLayout, w: u32, h: u32) {
        let c = super::ctx();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let region = vk::ImageBlit {
            src_subresource: layers,
            src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: w as i32, y: h as i32, z: 1 }],
            dst_subresource: layers,
            dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: W as i32, y: H as i32, z: 1 }],
        };
        let copy = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: W, height: H, depth: 1 });
        let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
            c.device.cmd_blit_image(cmd, src, layout, self.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
            c.device.cmd_copy_image_to_buffer(cmd, self.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.bufs[slot].0, &[copy]);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
        }
        let t = crate::log::elapsed_ms();
        if self.fine_wanted && self.fine.is_none() {
            match Fine::new(self.bufs.len(), w, h) {
                Ok(f) => {
                    crate::info!("frame watch: fine record on ({w}x{h} frames at a sixteenth; frames-fine.bin)");
                    self.fine = Some(f);
                }
                Err(e) => {
                    crate::warn!("frame watch: no fine record ({e})");
                    self.fine_wanted = false;
                }
            }
        }
        if let Some(f) = self.fine.as_ref() {
            self.fine_slots[slot] = f.size == (w, h);
            if f.size == (w, h) {
                unsafe { f.record(cmd, slot, src, layout) };
            }
        }
        if !self.ring.is_empty() {
            let i = self.ring_next % self.ring.len();
            self.ring_next += 1;
            let img = self.ring[i].0;
            let rd = vk::ImageMemoryBarrier::default().image(img).subresource_range(range);
            let to_dst = rd
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let to_src = rd
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let region = vk::ImageBlit { dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: RW as i32, y: RH as i32, z: 1 }], ..region };
            unsafe {
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
                c.device.cmd_blit_image(cmd, src, layout, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
            }
            self.ring_t[i] = t;
        }
        self.pending[slot] = Some(t);
        self.pending_flip[slot] = SHOWN_FLIP.load(Relaxed);
        self.pending_draws[slot] = crate::gpu::cp::DRAWS.load(Relaxed);
        self.pending_scene[slot] = SCENE_WIDTH.swap(0, Relaxed);
        self.pending_left[slot] = omitted_draws();
    }

    /// Saves the kept frames at the log times `times` (`SAVE`) as `flash_<ms>_<tag>.png`: copied
    /// to a host buffer with the watch's own command buffer (their frames' command buffers are
    /// done: collected frames are), written on a thread.
    fn save(&mut self, at: f64, times: [(f64, char); 3]) {
        let c = super::ctx();
        let mut found = Vec::new();
        for (t, tag) in times {
            if let Some(i) = self.ring_t.iter().position(|&x| x == t) {
                found.push((self.ring[i].0, tag));
            }
        }
        let (Some((cmd, fence)), Some(&(buf, _, ptr)), Some(dir)) = (self.one_shot, self.ring_buf.as_ref(), crate::run_dir()) else { return };
        if found.len() < 3 {
            return;
        }
        let bytes = (RW * RH * 4) as u64;
        unsafe {
            if c.device.reset_fences(&[fence]).is_err() || c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).is_err() {
                return;
            }
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
            let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            for (k, (img, _)) in found.iter().enumerate() {
                let copy = vk::BufferImageCopy::default().buffer_offset(k as u64 * bytes).image_subresource(layers).image_extent(vk::Extent3D { width: RW, height: RH, depth: 1 });
                c.device.cmd_copy_image_to_buffer(cmd, *img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[copy]);
            }
            let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
            c.device.end_command_buffer(cmd).ok();
            if c.submit(cmd, &[], &[], fence).is_err() || c.device.wait_for_fences(&[fence], true, 2_000_000_000).is_err() {
                crate::warn!("frame watch: the kept frames could not be read back");
                return;
            }
            for (k, (_, tag)) in found.iter().enumerate() {
                let px = std::slice::from_raw_parts(ptr.add((k as u64 * bytes) as usize), bytes as usize).to_vec();
                let path = dir.join(format!("flash_{:.0}_{tag}.png", at));
                let _ = std::thread::Builder::new().name("flash-shot".into()).spawn(move || {
                    let _ = std::fs::write(&path, crate::gpu::png::encode(RW, RH, &px));
                });
            }
        }
        self.saved += 1;
    }

    /// Reads slot `slot`'s copy (its fence waited for) and checks the frame before it.
    pub fn collect(&mut self, slot: usize) {
        let Some(t) = self.pending[slot].take() else { return };
        if let Some(f) = self.fine.as_mut().filter(|_| self.fine_slots[slot]) {
            f.collect(slot, t, self.pending_flip[slot]);
        }
        let px = unsafe { std::slice::from_raw_parts(self.bufs[slot].2, (W * H * 4) as usize) };
        let mut grid = [0u8; CELLS];
        for cy in 0..CELLS_Y {
            for cx in 0..CELLS_X {
                let mut sum = 0u32;
                for y in cy * 8..cy * 8 + 8 {
                    for x in cx * 8..cx * 8 + 8 {
                        let i = (y * W as usize + x) * 4;
                        // Rec. 709 weights on the display values.
                        sum += (px[i] as u32 * 54 + px[i + 1] as u32 * 183 + px[i + 2] as u32 * 19) >> 8;
                    }
                }
                grid[cy * CELLS_X + cx] = (sum / 64) as u8;
            }
        }
        STATS[0].fetch_add(1, Relaxed);
        super::super::exec::outlier_note(t as f64, self.pending_flip[slot] as u64);
        if let Some(f) = self.file.as_mut() {
            let mut rec = Vec::with_capacity(4 + CELLS);
            rec.extend_from_slice(&(t as f32).to_le_bytes());
            rec.extend_from_slice(&grid);
            let _ = f.write_all(&rec);
        }
        if let Some(f) = self.flip_file.as_mut() {
            let _ = f.write_all(&self.pending_flip[slot].to_le_bytes());
        }
        if let Some(f) = self.draws_file.as_mut() {
            let _ = f.write_all(&self.pending_draws[slot].to_le_bytes());
        }
        if let Some(f) = self.left_file.as_mut() {
            let _ = f.write_all(&self.pending_left[slot].to_le_bytes());
        }
        if let Some(f) = self.scene_file.as_mut() {
            let _ = f.write_all(&self.pending_scene[slot].to_le_bytes());
        }
        self.grids.push_back((t, grid));
        if self.grids.len() > 3 {
            self.grids.pop_front();
        }
        if self.grids.len() == 3 {
            let (a, (tm, m), b) = (self.grids[0].1, self.grids[1], self.grids[2].1);
            let mut n = 0;
            let mut sign = 0i32;
            let mut worst = 0i32;
            for k in 0..CELLS {
                let (p, q, r) = (a[k] as i32, m[k] as i32, b[k] as i32);
                let (d1, d2) = (q - p, q - r);
                if d1.signum() == d2.signum() && d1.abs() >= JUMP && d2.abs() >= JUMP && (p - r).abs() <= AGREE {
                    n += 1;
                    sign += d1.signum();
                    worst = worst.max(d1.abs().min(d2.abs()));
                }
            }
            if n >= MIN_CELLS {
                STATS[1].fetch_add(1, Relaxed);
                if n >= CELLS / 4 {
                    STATS[2].fetch_add(1, Relaxed);
                }
                if n >= 20 {
                    super::super::drawring::dump(tm);
                    let l = super::super::exec::worker_progs_line();
                    if !l.is_empty() {
                        crate::info!("{}", l.trim_end());
                    }
                }
                if n >= SAVE_CELLS && !self.ring.is_empty() && self.saved < save_max() && tm >= save_from() {
                    let times = [(self.grids[0].0, 'a'), (tm, 'b'), (self.grids[2].0, 'c')];
                    self.save(tm, times);
                }
                if self.logged < 300 {
                    self.logged += 1;
                    crate::info!(
                        "frame watch: a {} flash at {:.0} ms: {n} of {CELLS} cells for one frame (up to {worst} levels against both neighbours)",
                        if sign >= 0 { "bright" } else { "dark" },
                        tm
                    );
                }
            }
        }
    }

    pub fn destroy(self) {
        let c = super::ctx();
        if let Some(f) = self.fine {
            f.destroy();
        }
        unsafe {
            for (b, m, _) in self.bufs {
                c.device.destroy_buffer(b, None);
                c.device.unmap_memory(m);
                c.device.free_tracked(m, None);
            }
            c.device.destroy_image(self.image, None);
            c.device.free_tracked(self.memory, None);
            for (i, m) in self.ring {
                c.device.destroy_image(i, None);
                c.device.free_tracked(m, None);
            }
            if let Some((_, f)) = self.one_shot {
                c.device.destroy_fence(f, None);
            }
            if let Some(p) = self.pool {
                c.device.destroy_command_pool(p, None);
            }
            if let Some((b, m, _)) = self.ring_buf {
                c.device.destroy_buffer(b, None);
                c.device.unmap_memory(m);
                c.device.free_tracked(m, None);
            }
        }
    }
}

/// The watch without a window (headless runs): its own command buffers and fences, one per
/// slot, on the main queue after the frame's work (the display buffer `image`, in `layout`).
struct Headless {
    watch: Watch,
    pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    n: usize,
}

unsafe impl Send for Headless {}

static HEADLESS: parking_lot::Mutex<Option<Headless>> = parking_lot::Mutex::new(None);
static HEADLESS_FAILED: AtomicBool = AtomicBool::new(false);

/// A flipped frame while no presenter runs (`present::present` without a window).
pub fn headless(image: vk::Image, layout: vk::ImageLayout, w: u32, h: u32) {
    if !ON.load(Relaxed) || HEADLESS_FAILED.load(Relaxed) {
        return;
    }
    let c = super::ctx();
    let mut g = HEADLESS.lock();
    if g.is_none() {
        let made = (|| -> Result<Headless, String> {
            unsafe {
                let pool = c
                    .device
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                    .map_err(|e| e.to_string())?;
                let cmds = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)).map_err(|e| e.to_string())?;
                let mut fences = Vec::new();
                for _ in 0..2 {
                    fences.push(c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| e.to_string())?);
                }
                Ok(Headless { watch: Watch::new(2)?, pool, cmds, fences, n: 0 })
            }
        })();
        match made {
            Ok(hd) => {
                crate::info!("frame watch: without a window (its own command buffers after each flipped frame)");
                *g = Some(hd);
            }
            Err(e) => {
                crate::warn!("frame watch: unavailable without a window ({e})");
                HEADLESS_FAILED.store(true, Relaxed);
                return;
            }
        }
    }
    let hd = g.as_mut().unwrap();
    let slot = hd.n % 2;
    hd.n += 1;
    unsafe {
        if c.device.wait_for_fences(&[hd.fences[slot]], true, 2_000_000_000).is_err() {
            return;
        }
        hd.watch.collect(slot);
        let cmd = hd.cmds[slot];
        if c.device.reset_fences(&[hd.fences[slot]]).is_err() || c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).is_err() {
            return;
        }
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        // The frame's writes (earlier on this queue) before the copy reads it.
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        hd.watch.record(cmd, slot, image, layout, w, h);
        c.device.end_command_buffer(cmd).ok();
        if c.submit(cmd, &[], &[], hd.fences[slot]).is_err() {
            HEADLESS_FAILED.store(true, Relaxed);
        }
    }
    let _ = hd.pool;
}

/// Status line.
pub fn line() -> String {
    let n = STATS[0].load(Relaxed);
    if n == 0 {
        return String::new();
    }
    format!("    frame watch: {n} frames watched, {} one-frame flashes ({} over a quarter of the picture)\n", STATS[1].load(Relaxed), STATS[2].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_budget_misses_are_not_extra_omissions() {
        // Isolate the process-wide counters from other tests.
        const CHILD: &str = "PRISM5_FRAMEWATCH_COUNTER_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", concat!(module_path!(), "::inline_budget_misses_are_not_extra_omissions").split_once("::").unwrap().1])
                .env(CHILD, "1")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        use crate::gpu::exec::draw::{ASYNC_GFX_STATS, INLINE_STATS};
        INLINE_STATS[2].store(1, Relaxed);
        assert_eq!(omitted_draws(), 0); // The pipeline was ready on recheck.
        INLINE_STATS[2].store(2, Relaxed);
        ASYNC_GFX_STATS[0].store(1, Relaxed);
        assert_eq!(omitted_draws(), 1); // Only the second draw was omitted.
    }

    /// The halvings of the sizes titles show, and a pixel's brightness in 1/256 display levels.
    #[test]
    fn fine_record() {
        assert_eq!(fine_sizes(3840, 2160), [(1920, 1080), (960, 540), (480, 270), (240, 135)]);
        assert_eq!(fine_sizes(1280, 720)[3], (80, 45));
        assert_eq!(fine_sizes(9, 1), [(4, 1), (2, 1), (1, 1), (1, 1)]);
        // (1, -1, NaN and 1/255 as half floats.)
        let (one, minus, nan, level) = (0x3C00, 0xBC00, 0x7E00, 0x1C04);
        assert_eq!(fine_luma([one, one, one, 0]), 255 * 256);
        assert_eq!(fine_luma([0, 0, 0, one]), 0);
        assert_eq!(fine_luma([nan, 0, 0, 0]), 0);
        assert_eq!(fine_luma([minus, 0, 0, 0]), 0);
        // (One level of green alone: 0.7152 of a level.)
        assert!((fine_luma([0, level, 0, 0]) as i32 - 183).abs() <= 1);
    }
}
