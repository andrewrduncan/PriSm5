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

/// Reads on behalf of the GPU require GPU_READ. The guest CPU's permissions
/// are independent. For either GPU access bit, guestmem::win_prot gives the
/// host a read/write view, held stable by the mapping guard.
fn covered(table: &platform::guestmem::MappingRead<'_, crate::mem::RuntimeMemoryHooks>, a: u64, len: u64) -> bool {
    table.permits(a, len, crate::mem::PROT_GPU_READ)
}

/// s_endpgm.
const ENDPGM: u32 = 0xBF81_0000;
/// The longest program looked for without a registered size.
const PROGRAM_MAX: u64 = 0x10000;

// A WAIT_REG_MEM is a GPU read. The guest may deny CPU reads while the host
// mapping still permits the command processor to observe the label.
fn poll_label(table: &platform::guestmem::MappingRead<'_, crate::mem::RuntimeMemoryHooks>, va: u64, wide: bool) -> Option<u64> {
    if va % 4 != 0 || !covered(table, va, if wide { 8 } else { 4 }) {
        return None;
    }
    // SAFETY: the guard keeps the whole label host-readable. Poll aligned
    // 64-bit labels in one load, retaining dword reads for split alignment.
    unsafe {
        if wide && va % 8 == 0 {
            return Some(std::ptr::read_volatile(va as *const u64));
        }
        let low = u64::from(std::ptr::read_volatile(va as *const u32));
        Some(if wide { low | (u64::from(std::ptr::read_volatile((va + 4) as *const u32)) << 32) } else { low })
    }
}

#[test]
fn native_wait_repolls_gpu_only_label_after_cpu_write() {
    use platform::guestmem::{MappingRead, Vma, VmaKind, PROT_GPU_READ, PROT_GPU_WRITE};
    let label = std::cell::Cell::new(0u64);
    let va = label.as_ptr() as u64;
    let mut state = crate::mem::MemState::new(0, crate::mem::RuntimeMemoryHooks);
    state.vmas.insert(va, Vma {
        start: va, size: 8, kind: VmaKind::Direct, prot: PROT_GPU_READ | PROT_GPU_WRITE,
        phys: 0, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0,
    });
    let lock = crate::memlock::Lock::with_wait_trace(state, || false, |_, _| {});
    let poll = |addr, wide| poll_label(&MappingRead::shared(lock.try_read().unwrap()), addr, wide);
    assert_eq!(poll(va, true), Some(0));
    label.set(2);
    assert_eq!(poll(va, true), Some(2));
    label.set(0x1_0000_0001);
    assert_eq!(poll(va, false), Some(1));
    assert_eq!(poll(va, true), Some(0x1_0000_0001));
    assert_eq!(poll(va + 4, true), None);
    assert_eq!(poll(va + 1, false), None);
    {
        let table = MappingRead::shared(lock.try_read().unwrap());
        assert!(!table.permits(va, 8, crate::mem::PROT_CPU_READ));
        assert!(table.permits(va, 8, PROT_GPU_WRITE));
        assert!(!table.permits(u64::MAX, 4, PROT_GPU_READ));
    }
    // CPU-write + GPU-read/write, as on a write-combined shader/label heap.
    lock.lock().vmas.get_mut(&va).unwrap().prot = 0xf2;
    assert_eq!(poll(va, true), Some(0x1_0000_0001));
    lock.lock().vmas.get_mut(&va).unwrap().prot = PROT_GPU_READ;
    assert!(!MappingRead::shared(lock.try_read().unwrap()).permits(va, 8, PROT_GPU_WRITE));
    lock.lock().vmas.get_mut(&va).unwrap().prot = PROT_GPU_WRITE;
    assert_eq!(poll(va, false), None);
    lock.lock().vmas.get_mut(&va).unwrap().prot = crate::mem::PROT_CPU_READ;
    assert_eq!(poll(va, false), None);
    lock.lock().vmas.get_mut(&va).unwrap().prot = 0;
    assert_eq!(poll(va, false), None);
}

impl NativeHost for Host {
    fn read_label(&self, va: u64, wide: bool) -> Option<u64> {
        guarded(|table| poll_label(table, va, wide))
    }

    fn read_u32(&self, va: u64) -> Option<u32> {
        if va % 4 != 0 {
            return None;
        }
        guarded(|table| {
            // SAFETY: an aligned dword in a GPU-readable guest mapping, kept by the table's lock.
            // (Volatile: the GPU or the title may be writing it.)
            covered(table, va, 4).then(|| unsafe { std::ptr::read_volatile(va as *const u32) })
        })
    }

    fn with_guest_bytes(&self, va: u64, len: u64, f: &mut dyn FnMut(Option<&[u8]>)) {
        let mut f = Some(f);
        guarded(|table| {
            let ok = covered(table, va, len);
            // SAFETY: GPU-readable guest mappings (guest VAs are this process's), kept mapped by
            // the table's lock for the call; the bytes may change under a GPU or title writer.
            (f.take().unwrap())(ok.then(|| unsafe { std::slice::from_raw_parts(va as *const u8, len as usize) }));
            Some(())
        });
        if let Some(f) = f {
            f(None);
        }
    }

    fn copy_guest_bytes_sparse(&self, va: u64, len: u64) -> Option<Vec<u8>> {
        let end = va.checked_add(len)?;
        let size = usize::try_from(len).ok()?;
        guarded(|table| {
            let mut out = Vec::new();
            out.try_reserve_exact(size).ok()?;
            out.resize(size, 0);
            let (mut at, mut any) = (va, false);
            while at < end {
                let Some(v) = table.find(at) else {
                    // (A hole: on to the next page.)
                    at = (at | 0xfff) + 1;
                    continue;
                };
                let stop = (v.start + v.size).min(end);
                if v.permits(crate::mem::PROT_GPU_READ) {
                    // SAFETY: a GPU-readable guest mapping, kept mapped by the table's lock.
                    let src = unsafe { std::slice::from_raw_parts(at as *const u8, (stop - at) as usize) };
                    out[(at - va) as usize..(stop - va) as usize].copy_from_slice(src);
                    any = true;
                }
                at = stop;
            }
            any.then_some(out)
        })
    }

    fn with_guest_spans(&self, va: u64, len: u64, f: &mut dyn FnMut(Option<&[(u64, &[u8])]>)) {
        let mut f = Some(f);
        if let Some(end) = va.checked_add(len) {
            guarded(|table| {
                let mut spans = Vec::new();
                let mut at = va;
                while at < end {
                    let Some(v) = table.find(at) else {
                        at = (at | 0xfff) + 1;
                        continue;
                    };
                    let stop = (v.start + v.size).min(end);
                    if v.permits(crate::mem::PROT_GPU_READ) {
                        // SAFETY: a GPU-readable guest mapping, kept mapped by the table's lock
                        // until `f` returns.
                        spans.push((at - va, unsafe { std::slice::from_raw_parts(at as *const u8, (stop - at) as usize) }));
                    }
                    at = stop;
                }
                (f.take().unwrap())((!spans.is_empty()).then_some(&spans[..]));
                Some(())
            });
        }
        if let Some(f) = f {
            f(None);
        }
    }

    fn with_guest_bytes_mut(&self, va: u64, len: u64, f: &mut dyn FnMut(Option<&mut [u8]>)) {
        let mut f = Some(f);
        guarded(|table| {
            let ok = table.permits(va, len, crate::mem::PROT_GPU_WRITE);
            // SAFETY: as above, and GPU-writable.
            (f.take().unwrap())(ok.then(|| unsafe { std::slice::from_raw_parts_mut(va as *mut u8, len as usize) }));
            Some(())
        });
        if let Some(f) = f {
            f(None);
        }
    }

    fn read_with(&self, f: &mut dyn FnMut(&dyn Fn(u64) -> Option<u32>)) {
        let mut f = Some(f);
        let ran = guarded(|table| {
            let read = |va: u64| -> Option<u32> {
                // SAFETY: an aligned dword in a GPU-readable guest mapping, kept by the table's lock.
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
        // The GPU fetches shader code. Its host mapping can be readable even
        // when the guest CPU has no read permission. Check under the guard for
        // both initial copies and cache validation.
        // (The size registry's lock before the mapping table's, never inside it.)
        let size = crate::hle::libs::agc::shader_code_size(code_base).map(|s| s as u64 & !3);
        guarded(|table| {
            let read = |i: u64| unsafe { std::ptr::read_volatile((code_base + 4 * i) as *const u32) };
            match size {
                Some(n) if n >= 4 && n <= 16 * PROGRAM_MAX => {
                    // SAFETY: inside host-readable mappings, checked under the table's lock.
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
                // SAFETY: the exact extent is host-readable under this mapping guard.
                unsafe { std::ptr::read_volatile((code_base + 4 * i as u64) as *const u32) == word }
            }))
        }).unwrap_or(false)
    }

    fn is_display_buffer(&self, va: u64) -> bool {
        static KNOWN: std::sync::RwLock<Vec<u64>> = std::sync::RwLock::new(Vec::new());
        if KNOWN.read().unwrap().contains(&va) {
            return true;
        }
        match crate::hle::libs::videoout::display_buffer_addrs_try() {
            Some(addrs) => {
                let hit = addrs.contains(&va);
                *KNOWN.write().unwrap() = addrs;
                hit
            }
            None => false,
        }
    }

    fn present(&self, flip: &FlipItem) -> PresentResult {
        // The guest display buffer, read from guest memory (linear only for now; the native
        // backend's work completed before this). 10:10:10:2 (HDR class) or 8:8:8:8, down to
        // at most 1920 wide, as RGBA8 for the presenter.
        let found = (0..16).find_map(|i| crate::hle::libs::videoout::display_buffer(i).filter(|(b, _)| b.addr == flip.address));
        let Some((b, a)) = found else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::warn!("native backend: flip of {:#x} names no registered display buffer", flip.address));
            return PresentResult::Presented;
        };
        if a.tiling != 0 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::warn!("native backend: tiled display buffers are not shown yet (tiling {}): black frames", a.tiling));
            if crate::gpu::present::ready() {
                crate::gpu::present::pixels(vec![0u8; (a.width * a.height * 4) as usize], a.width.max(1), a.height.max(1));
            }
            return PresentResult::Presented;
        }
        let (w, h, pitch) = (a.width.clamp(1, 8192), a.height.clamp(1, 8192), a.pitch.max(a.width));
        let step = w.div_ceil(1920).max(1);
        let (ow, oh) = (w / step, h / step);
        let hdr = crate::hle::libs::videoout::packs_10_10_10_2(a.pixel_format);
        let bytes = pitch as u64 * h as u64 * 4;
        let pixels = guarded(|table| {
            if !covered(table, b.addr, bytes) {
                return None;
            }
            let mut out = vec![0u8; (ow * oh * 4) as usize];
            for y in 0..oh {
                let row = b.addr + (y * step) as u64 * pitch as u64 * 4;
                for x in 0..ow {
                    // SAFETY: inside the covered guest mapping, kept by the table's lock.
                    let v = unsafe { std::ptr::read_volatile((row + (x * step) as u64 * 4) as *const u32) };
                    let px = if hdr {
                        [(v & 0x3ff) >> 2, (v >> 10 & 0x3ff) >> 2, (v >> 20 & 0x3ff) >> 2, 255].map(|c| c as u8)
                    } else {
                        v.to_le_bytes()
                    };
                    let o = ((y * ow + x) * 4) as usize;
                    out[o..o + 4].copy_from_slice(&px);
                    out[o + 3] = 255;
                }
            }
            // DS_NATIVE_PRESENT_POISON=1 (diagnostic): mid-grey over the shown buffer after reading
            // it, so the next frame's pixels tell whether the GPU wrote it at all.
            static POISON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *POISON.get_or_init(|| crate::mem::env_is("DS_NATIVE_PRESENT_POISON", "1")) {
                let grey: u32 = if hdr { 0xC020_0802 << 0 | 0x200 | 0x200 << 10 | 0x200 << 20 } else { 0xff80_8080 };
                for i in 0..(bytes / 4) {
                    // SAFETY: inside the covered guest mapping, kept by the table's lock.
                    unsafe { std::ptr::write_volatile((b.addr + i * 4) as *mut u32, grey) };
                }
            }
            Some(out)
        });
        match pixels {
            Some(p) if crate::gpu::present::ready() => crate::gpu::present::pixels(p, ow, oh),
            Some(_) => {}
            None => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| crate::warn!("native backend: display buffer {:#x} ({bytes:#x} bytes) is not GPU-readable guest memory", b.addr));
            }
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
        // (A failed native submit is usually the kernel resetting a hung context.)
        if reason.contains("submit failed") || reason.contains("lost") {
            super::native_only::post_mortem(reason);
        }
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
    NativeBackend::open_standalone(minor, Arc::new(Sections), (crate::mem::GUEST_BASE, crate::mem::GUEST_END), Arc::new(Host))
        .map_err(|e| format!("renderD{minor}: {e}"))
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
    super::native_only::start_watchdog(true);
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
        backend.set_standalone();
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
