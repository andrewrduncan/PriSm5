//! `DS_BACKEND=native|auto` on Linux (ARCH-SPEC §13, M7): opens backend-amd's `NativeBackend` on
//! the device RADV holds, right after the Vulkan device exists and before the title's GPU work,
//! and makes it the process's backend. Vulkan stays for present.
//!
//! - `native`: the backend opens or the run stops with the reason.
//! - `auto`: native when it opens and this title was not refused natively before with the same
//!   ACO bridge; Vulkan otherwise.
//! - The native backend runs only on the work-list path (`front::on`).
//!
//! A refusal (work the native backend cannot run) stops the run with the reason and records it
//! for the title, so `auto` picks Vulkan next time (until the bridge changes).
use backend_amd::engine::{NativeBackend, NativeHost};
use backend_amd::program::store::Store;
use gpu_backend::{Backend, FlipItem, MemBudget, PresentResult};
use std::sync::Arc;

struct Host;

impl NativeHost for Host {
    fn read_u32(&self, va: u64) -> Option<u32> {
        // (The GPU or the title may be writing it.)
        crate::gpu::cp::guest_readable(va, 4).then(|| unsafe { std::ptr::read_volatile(va as *const u32) })
    }

    fn program(&self, code_base: u64) -> Option<Arc<[u32]>> {
        let size = crate::hle::libs::agc::shader_code_size(code_base).unwrap_or_else(|| crate::gpu::capture::scan_to_endpgm(code_base));
        if size < 4 || !crate::gpu::cp::guest_readable(code_base, size as u64) {
            return None;
        }
        // SAFETY: readable guest memory, checked above.
        let b = unsafe { std::slice::from_raw_parts(code_base as *const u8, size & !3) };
        Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn present(&self, flip: &FlipItem) -> PresentResult {
        // The display buffer is in guest memory in the guest's tiling; showing it needs a detile
        // the native path does not have yet. A black frame of the registered size keeps the
        // presenter's pacing.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("native backend: display buffers are not shown yet (black frames)"));
        let (w, h) = crate::hle::libs::videoout::display_size(flip.attribute_set).map(|(w, h)| (w.clamp(1, 8192), h.clamp(1, 8192))).unwrap_or((1920, 1080));
        if crate::gpu::present::ready() {
            crate::gpu::present::pixels(vec![0u8; (w * h * 4) as usize], w, h);
        }
        PresentResult::Presented
    }

    fn budget(&self) -> MemBudget {
        crate::gpu::vk::try_ctx().map_or_else(MemBudget::default, |c| c.backend_budget())
    }

    fn refuse(&self, reason: &str) -> ! {
        let title = crate::hle::libs::savedata::title_id();
        crate::error!("DS_BACKEND=native: {title} needs what the native backend cannot run: {reason}. Run with DS_BACKEND=vulkan.");
        eprintln!("DS_BACKEND=native: {title} needs what the native backend cannot run: {reason}. Run with DS_BACKEND=vulkan.");
        record_refusal(&title, reason);
        let mut s = String::new();
        super::active().status(&mut s);
        crate::info!("native at refusal: {s}");
        crate::log::flush();
        // (As `shutdown`: no DSO finalizers under the process's other workers.)
        unsafe { libc::_exit(3) }
    }
}

/// `<program store>/refused-titles.txt`: title, bridge build id, reason, one per line.
fn refusals() -> Option<std::path::PathBuf> {
    Store::default_dir().map(|d| d.join("refused-titles.txt"))
}

fn bridge_id() -> String {
    backend_amd::program::aco::bridge().map(|b| b.build_id.clone()).unwrap_or_default()
}

fn record_refusal(title: &str, reason: &str) {
    let Some(path) = refusals() else { return };
    let line = format!("{title}\t{}\t{}\n", bridge_id(), reason.replace(['\t', '\n'], " "));
    let _ = std::fs::create_dir_all(path.parent().unwrap());
    let _ = std::fs::OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| std::io::Write::write_all(&mut f, line.as_bytes()));
}

/// The reason this title was refused before with this bridge, if it was.
fn refused_before(title: &str) -> Option<String> {
    let text = std::fs::read_to_string(refusals()?).ok()?;
    let bridge = bridge_id();
    text.lines().rev().find_map(|l| {
        let mut f = l.splitn(3, '\t');
        (f.next() == Some(title) && f.next() == Some(bridge.as_str())).then(|| f.next().unwrap_or("").to_owned())
    })
}

fn open() -> Result<NativeBackend, String> {
    if !crate::sections::on() {
        return Err("sections are off (guest memory is not file-backed)".into());
    }
    if crate::mem::env_is("DS_NATIVE_VM", "1") {
        return Err("DS_NATIVE_VM=1 (the diagnostic mirror) and the native backend both own the GPU VM; unset DS_NATIVE_VM".into());
    }
    // Chunk imports pin section pages: shut out `give_back` while they do.
    backend_amd::vm::kernel::set_pin_guard(crate::gpu::vk::hostmem::dmabuf::with_pinning);
    let mut last = String::from("no AMD render node held by the Vulkan device");
    for minor in 128..136 {
        match NativeBackend::open(minor, Arc::new(crate::native_vm::Sections), (crate::mem::GUEST_BASE, crate::mem::GUEST_END), Arc::new(Host)) {
            Ok(b) => return Ok(b),
            Err(e) => last = format!("renderD{minor}: {e}"),
        }
    }
    Err(last)
}

/// Selects the process's backend (after the Vulkan device exists, before the title's GPU work).
/// Exits when native was asked for and cannot run.
pub fn select(request: Option<&str>) {
    let want = request.unwrap_or("vulkan");
    if want == "vulkan" {
        return;
    }
    let title = crate::hle::libs::savedata::title_id();
    if want == "auto" {
        if let Some(why) = refused_before(&title) {
            crate::info!("DS_BACKEND=auto: Vulkan ({title} was refused natively before with this ACO bridge: {why})");
            return;
        }
    }
    let backend = match open() {
        Ok(b) => b,
        Err(e) if want == "auto" => {
            crate::info!("DS_BACKEND=auto: Vulkan (native backend unavailable: {e})");
            return;
        }
        Err(e) => {
            crate::error!("DS_BACKEND=native: the native backend cannot run here: {e}");
            eprintln!("DS_BACKEND=native: the native backend cannot run here: {e}");
            std::process::exit(3);
        }
    };
    let backend: &'static NativeBackend = Box::leak(Box::new(backend));
    // The mappings made so far, then the switch, under the mapping table's lock that every map
    // event holds: an event is either in the snapshot or delivered to the native backend after.
    let n = {
        let table = crate::mem::mapping_read();
        let mut n = 0;
        for v in table.all() {
            if let Some((sec, off)) = crate::native_vm::backing(v) {
                backend_amd_mapped(backend, v.start, v.size, sec, off);
                n += 1;
            }
        }
        super::install(backend);
        n
    };
    let mut s = String::new();
    backend.describe(&mut s);
    crate::info!("{} ({n} existing mappings mapped)", s.trim_end());
}

fn backend_amd_mapped(b: &NativeBackend, start: u64, size: u64, sec: crate::sections::Sec, off: u64) {
    let backing = match sec {
        crate::sections::Sec::Dmem => gpu_backend::Backing::Direct,
        crate::sections::Sec::Anon => gpu_backend::Backing::Anonymous,
    };
    b.map_existing(start, size, backing, off);
}
