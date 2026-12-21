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
use backend_amd::vm::kernel::SectionFiles;
use backend_amd::vm::table::Section;
use std::os::fd::{AsRawFd, RawFd};
use std::sync::{Arc, OnceLock};

struct Host;

/// The guest memory section files the native VM manager imports pages from.
struct Sections;

impl SectionFiles for Sections {
    fn fd(&self, s: Section) -> Option<RawFd> {
        // One descriptor per section for the process's life (the VM manager imports pages from
        // it with udmabuf); `section_fd` hands out an independent one per call.
        static FDS: [OnceLock<std::os::fd::OwnedFd>; 2] = [OnceLock::new(), OnceLock::new()];
        let i = (s.0 != 0) as usize;
        if FDS[i].get().is_none() {
            let fd = crate::sections::section_fd(if i == 0 { crate::sections::Sec::Dmem } else { crate::sections::Sec::Anon }).ok()?;
            let _ = FDS[i].set(fd);
        }
        FDS[i].get().map(|f| f.as_raw_fd())
    }
    fn size(&self, s: Section) -> u64 {
        let Some(fd) = self.fd(s) else { return 0 };
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: valid fd and out pointer.
        if unsafe { libc::fstat(fd, &mut st) } == 0 { st.st_size as u64 } else { 0 }
    }
}

/// The section and offset behind a mapping, as `mem::observer_map_event` derives it (Linux:
/// every kind but Reserved is section-backed). Protection is not looked at: the native backend maps every
/// section-backed mapping read-write whatever the guest's CPU protection (no `protected` hook),
/// so a later change of protection needs no event.
fn backing(v: &platform::guestmem::Vma) -> Option<(crate::sections::Sec, u64)> {
    use platform::guestmem::VmaKind;
    match v.kind {
        VmaKind::Reserved => None,
        VmaKind::Direct => Some((crate::sections::Sec::Dmem, v.phys)),
        _ => Some((crate::sections::Sec::Anon, v.off)),
    }
}

/// Keep the mapping alive for the guest read. A single timed shared acquire
/// parks behind a mapping writer and bounds a failure if this stack holds MEM.
fn guarded<R>(f: impl FnOnce(&crate::mem::MappingRead) -> Option<R>) -> Option<R> {
    let Some(table) = crate::mem::shared_mapping_read_for(std::time::Duration::from_millis(100)) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("native backend: guest mapping table busy for 100 ms; a guest read failed"));
        return None;
    };
    f(&table)
}

/// Whether `[a, a + len)` is covered by CPU-readable guest mappings (the table held).
fn covered(table: &crate::mem::MappingRead, a: u64, len: u64) -> bool {
    let Some(end) = a.checked_add(len) else { return false };
    let mut at = a;
    while at < end {
        let Some(v) = table.find(at) else { return false };
        if v.kind == platform::guestmem::VmaKind::Reserved || v.prot & crate::mem::PROT_CPU_READ == 0 {
            return false;
        }
        at = v.start + v.size;
    }
    true
}

/// s_endpgm.
const ENDPGM: u32 = 0xBF81_0000;
/// The longest program looked for without a registered size.
const PROGRAM_MAX: u64 = 0x10000;

impl NativeHost for Host {
    fn read_u32(&self, va: u64) -> Option<u32> {
        if va % 4 != 0 {
            return None;
        }
        guarded(|table| {
            // SAFETY: an aligned dword in a CPU-readable guest mapping, kept by the table's lock.
            // (Volatile: the GPU or the title may be writing it.)
            covered(table, va, 4).then(|| unsafe { std::ptr::read_volatile(va as *const u32) })
        })
    }

    fn read_with(&self, f: &mut dyn FnMut(&dyn Fn(u64) -> Option<u32>)) {
        let mut f = Some(f);
        let ran = guarded(|table| {
            let read = |va: u64| -> Option<u32> {
                // SAFETY: an aligned dword in a CPU-readable guest mapping, kept by the table's lock.
                (va % 4 == 0 && covered(table, va, 4)).then(|| unsafe { std::ptr::read_volatile(va as *const u32) })
            };
            (f.take().unwrap())(&read);
            Some(())
        });
        if ran.is_none() {
            // (The table stayed busy: every read fails.)
            if let Some(f) = f {
                f(&|_| None);
            }
        }
    }

    fn program(&self, code_base: u64) -> Option<Arc<[u32]>> {
        if code_base % 4 != 0 {
            return None;
        }
        // (The size registry's lock before the mapping table's, never inside it.)
        let size = crate::hle::libs::agc::shader_code_size(code_base).map(|s| s as u64 & !3);
        guarded(|table| {
            let read = |i: u64| unsafe { std::ptr::read_volatile((code_base + 4 * i) as *const u32) };
            match size {
                Some(n) if n >= 4 && n <= 16 * PROGRAM_MAX => {
                    // SAFETY: inside CPU-readable mappings, checked under the table's lock.
                    covered(table, code_base, n).then(|| (0..n / 4).map(read).collect())
                }
                Some(_) => None,
                None => {
                    let mut words = Vec::new();
                    for i in 0..PROGRAM_MAX / 4 {
                        if !covered(table, code_base + 4 * i, 4) {
                            return None;
                        }
                        // SAFETY: checked just above, under the table's lock.
                        let w = read(i);
                        words.push(w);
                        if w == ENDPGM {
                            return Some(words.into());
                        }
                    }
                    None
                }
            }
        })
    }

    fn program_matches(&self, code_base: u64, expected: &[u32]) -> bool {
        if code_base % 4 != 0 || expected.is_empty() {
            return false;
        }
        let bytes = expected.len() as u64 * 4;
        let size = crate::hle::libs::agc::shader_code_size(code_base).map(|s| s as u64 & !3);
        let exact_extent = match size {
            Some(n) => n == bytes && n <= 16 * PROGRAM_MAX,
            None => bytes <= PROGRAM_MAX && expected.last() == Some(&ENDPGM)
                && !expected[..expected.len() - 1].contains(&ENDPGM),
        };
        exact_extent && guarded(|table| {
            Some(covered(table, code_base, bytes) && expected.iter().enumerate().all(|(i, &word)| {
                // SAFETY: the exact extent is CPU-readable under this mapping guard.
                unsafe { std::ptr::read_volatile((code_base + 4 * i as u64) as *const u32) == word }
            }))
        }).unwrap_or(false)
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
        let next = if std::env::var("DS_BACKEND").ok().as_deref() == Some("auto") {
            "DS_BACKEND=auto uses Vulkan for it from the next start: run it again"
        } else {
            "Run with DS_BACKEND=vulkan (or auto)"
        };
        crate::error!("native backend: {title} needs what it cannot run: {reason}. The run stops. {next}.");
        eprintln!("native backend: {title} needs what it cannot run: {reason}. The run stops. {next}.");
        record_refusal(&title, reason);
        let mut s = String::new();
        super::active().status(&mut s);
        crate::info!("native at refusal: {s}");
        crate::log::flush();
        // (As `shutdown`: no DSO finalizers under the process's other workers.)
        unsafe { libc::_exit(3) }
    }
}

/// `<program store>/refused-titles.txt`: title, build (this binary and the ACO bridge), reason,
/// one per line. A new prism5 build or bridge tries the title natively again.
fn refusals() -> Option<std::path::PathBuf> {
    Store::default_dir().map(|d| d.join("refused-titles.txt"))
}

fn bridge_id() -> String {
    let bridge = backend_amd::program::aco::bridge().map(|b| b.build_id.clone()).unwrap_or_default();
    // The binary by size and modification time: the engine and re-encoder that refused.
    let exe = std::env::current_exe().and_then(std::fs::metadata).map(|m| {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        format!("{:x}-{t:x}", m.len())
    });
    format!("{}+{bridge}", exe.unwrap_or_default())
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
    // Chunk imports pin section pages: shut out `give_back` while they do.
    backend_amd::vm::kernel::set_pin_guard(crate::gpu::vk::hostmem::dmabuf::with_pinning);
    // The render node of the device Vulkan chose (several AMD GPUs: the same one, or the VM
    // and buffers would not be shared).
    use ash::vk;
    let c = crate::gpu::vk::try_ctx().ok_or("the Vulkan device is not open")?;
    let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
    // SAFETY: the context's live instance and physical device.
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut props) };
    if drm.has_render == vk::FALSE {
        return Err("the Vulkan device has no DRM render node".into());
    }
    let minor = drm.render_minor;
    NativeBackend::open(minor, Arc::new(Sections), (crate::mem::GUEST_BASE, crate::mem::GUEST_END), Arc::new(Host)).map_err(|e| format!("renderD{minor}: {e}"))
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
            if let Some((sec, off)) = backing(v) {
                backend_amd_mapped(backend, v.start, v.size, sec, off);
                n += 1;
            }
        }
        super::install(backend);
        n
    };
    let mut s = String::new();
    super::active().describe(&mut s);
    crate::info!("{} ({n} existing mappings mapped)", s.trim_end());
}

fn backend_amd_mapped(b: &NativeBackend, start: u64, size: u64, sec: crate::sections::Sec, off: u64) {
    let backing = match sec {
        crate::sections::Sec::Dmem => gpu_backend::Backing::Direct,
        crate::sections::Sec::Anon => gpu_backend::Backing::Anonymous,
    };
    b.map_existing(start, size, backing, off);
}
