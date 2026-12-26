//! macOS host for the guest-work Metal recorder.
use backend_metal::{
    cp::Guest,
    engine::{MetalBackend, MetalHost},
    metal::{DisplayFormat, DisplaySurface, MetalGpu},
};
use gpu_backend::{Backend, FlipItem, GuestRange, PresentResult, QueueId};
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_quartz_core::CAMetalLayer;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

static BACKEND: std::sync::OnceLock<&'static MetalBackend> = std::sync::OnceLock::new();
static GPU: std::sync::OnceLock<Arc<MetalGpu>> = std::sync::OnceLock::new();
static LAYER: AtomicUsize = AtomicUsize::new(0);
struct Host(String);
fn queue_name(queue: QueueId) -> String {
    if queue.0 == 0 { "gpu-gfx".into() } else { format!("gpu-acb{:#x}", queue.0) }
}

impl Guest for Host {
    fn valid(&self, address: u64, bytes: u64) -> bool {
        super::super::cp::guest_readable(address, bytes)
    }
    fn gpu_clock(&self) -> u64 {
        super::super::cp::gpu_clock()
    }
    fn label_written(&self, address: u64, value: u64, words: usize) {
        super::super::cp::metal_label_written(address, value, words);
    }
    fn would_hold_label(&self, queue: QueueId, address: u64, value: u64, words: usize) -> bool {
        super::super::labelhold::metal_would_hold(&queue_name(queue), address, value, words)
    }
    fn publish_label(&self, queue: QueueId, address: u64, value: u64, words: usize, eop: bool, publish: backend_metal::queue::Completion) {
        super::super::labelhold::metal_write_or_hold(&queue_name(queue), address, value, words, eop.then_some(queue.0), publish);
    }
}
impl MetalHost for Host {
    fn metal_title_id(&self) -> Option<&str> {
        Some(&self.0)
    }
    fn metal_display(&self, flip: &FlipItem) -> Option<DisplaySurface> {
        let a = crate::hle::libs::videoout::metal_attributes(flip.attribute_set)?;
        let format = match a.pixel_format {
            0x8100000022000000 => DisplayFormat::Bgra8Srgb,
            0x8100070422000000 => DisplayFormat::A2R10G10B10,
            _ => {
                crate::warn!("Metal: unsupported display format {:#x}", a.pixel_format);
                return None;
            }
        };
        Some(DisplaySurface {
            width: a.width,
            height: a.height,
            pitch: a.pitch,
            swizzle: if a.tiling == 0 { 10 } else { 0 },
            format,
        })
    }
    fn metal_layer(&self) -> Option<Retained<CAMetalLayer>> {
        unsafe { Retained::retain(LAYER.load(Ordering::Acquire) as *mut CAMetalLayer) }
    }
    fn present(&self, _: &FlipItem) -> PresentResult {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count == 1 {
            crate::warn!("Metal: missing display attributes (1 refused present)");
        }
        PresentResult::Failed
    }
    fn refuse(&self, reason: &str) -> ! {
        crate::error!("Metal: refused work (1 fatal refusal): {reason}");
        log_status("refusal");
        crate::log::flush();
        unsafe { libc::_exit(3) }
    }
}

pub(in crate::gpu) fn read_guest_snapshot(address: u64, bytes: &mut [u8]) -> bool {
    // The recorder can hold its region lock across this call, while a
    // mapping event holds the runtime's VM lock. Yield on contention.
    let Some(mappings) = crate::mem::try_mapping_read() else { return false };
    let Some(end) = address.checked_add(bytes.len() as u64) else { return false };
    let mut cursor = address;
    while cursor < end {
        let Some(mapping) = mappings.find(cursor) else { return false };
        if mapping.prot & 1 == 0 {
            return false;
        }
        cursor = mapping.end();
    }
    unsafe {
        crate::platform::sys::read_memory(address, bytes.as_mut_ptr().cast(), bytes.len()) == bytes.len() as isize
    }
}

pub fn install(title: &str) -> Result<(), String> {
    // (The title pack's CPU patches are applied for every backend: `native::set_title`.)
    let title = if matches!(title, "PPSA01341" | "PPSA01342") {
        "des"
    } else {
        title
    };
    let host = Arc::new(Host(title.into()));
    let gpu = Arc::new(MetalGpu::open(host.metal_cache_dir())?);
    gpu.use_front_end_waits();
    super::super::labelhold::enable_metal();
    gpu.set_guest_reader(read_guest_snapshot);
    #[cfg(target_arch = "aarch64")]
    gpu.set_image_write_watch(crate::platform::write_watch::stamp, crate::platform::write_watch::epoch);
    let memory = gpu.clone();
    let backend = Box::leak(Box::new(MetalBackend::with_gpu(
        host,
        gpu.clone(),
        gpu.name(),
        Box::new(move || memory.memory()),
    )));
    BACKEND.set(backend).ok();
    GPU.set(gpu).ok();
    let mut message = String::new();
    backend.describe(&mut message);
    crate::info!("{}", message.trim_end());
    super::install(backend);
    Ok(())
}

pub fn window() -> Result<(), String> {
    let window = super::super::window::create("PriSm5 - Demon's Souls", 1280, 720)?;
    unsafe {
        let view = sdl3::sys::metal::SDL_Metal_CreateView(::platform::guestspace::host(window.hwnd as u64) as *mut _);
        if view.is_null() {
            return Err("SDL Metal view unavailable".into());
        }
        let layer = sdl3::sys::metal::SDL_Metal_GetLayer(view) as *mut AnyObject;
        if layer.is_null() {
            return Err("SDL Metal layer unavailable".into());
        }
        LAYER.store(layer as usize, Ordering::Release);
    }
    resize();
    Ok(())
}

pub fn screenshot(flip: &FlipItem, name: &str) -> Result<(), String> {
    let surface = Host(String::new())
        .metal_display(flip)
        .ok_or("display attributes")?;
    let rgba = GPU
        .get()
        .ok_or("Metal device")?
        .screenshot(flip.address, surface)?;
    let path = crate::run_dir().ok_or("run directory")?.join(name);
    std::fs::write(
        path,
        super::super::png::encode(surface.width, surface.height, &rgba),
    )
    .map_err(|e| e.to_string())
}

pub fn resize() {
    if let Some(layer) = Host(String::new()).metal_layer() {
        let mut size = layer.drawableSize();
        size.width = super::super::window::CLIENT_W.load(Ordering::Relaxed) as f64;
        size.height = super::super::window::CLIENT_H.load(Ordering::Relaxed) as f64;
        if layer.drawableSize() != size {
            layer.setDrawableSize(size);
        }
    }
}

pub fn flush_archive() {
    if let Some(gpu) = GPU.get() {
        gpu.flush_archive();
    }
}


pub(in crate::gpu) fn front_end_wait_passes(queue: QueueId, range: GuestRange, wait: &guest_gpu::ir::Wait) -> bool {
    BACKEND.get().is_some_and(|backend| backend.front_end_wait_passes(queue, range, wait))
}

pub(in crate::gpu) fn cross_queue_promise(queue: QueueId, range: GuestRange, wait: &guest_gpu::ir::Wait) -> Option<gpu_backend::Ticket> {
    BACKEND.get()?.cross_queue_promise(queue, range, wait)
}

pub(in crate::gpu) fn submit_after(
    queue: QueueId, list: gpu_backend::WorkList, dependencies: &gpu_backend::TicketSet,
) -> gpu_backend::Ticket {
    BACKEND.get().expect("Metal backend installed").submit_after(queue, list, dependencies)
}

pub(in crate::gpu) fn wait_for_label_progress() -> bool {
    if let Some(gpu) = GPU.get() {
        gpu.wait_for_label_progress();
        true
    } else {
        false
    }
}

pub(in crate::gpu) fn command_writers(
    queue: gpu_backend::QueueId,
    range: gpu_backend::GuestRange,
) -> Option<gpu_backend::TicketSet> {
    BACKEND.get()?.command_writers(queue, range)
}

pub fn log_status(context: &str) {
    if GPU.get().is_some() {
        let mut status = String::new();
        super::active().status(&mut status);
        let (waits, wait_ms, labels) = super::super::front::metal_label_waits();
        #[cfg(target_arch = "aarch64")]
        crate::info!("{}", crate::platform::write_watch::status());
        crate::info!("Metal {context}: {} front end label waits {waits} ({wait_ms} ms), most time by queue and address [{labels}];", status.trim_end());
    }
}
