//! `DS_NATIVE_VM=1` (Linux, diagnostic): every section-backed guest mapping is mirrored into RADV's
//! GPU VM at its guest address by backend-amd's VM manager (native-engine-session/DESIGN.md §3),
//! next to the Vulkan path, which is unchanged. Nothing native is submitted. It runs the VM manager
//! on a title's real map stream and reports what the native backend will meet: event rates, time
//! spent inside the guest's calls (ARCH-SPEC §12 F4), chunk imports, REPLACEs, unbacked bytes and
//! failures (a VA the Vulkan path already uses in RADV's VM shows up as a failed map).
//!
//! The mirror starts after the Vulkan device exists (backend-amd shares RADV's libdrm device) and
//! first mirrors the mappings made before; events then arrive through `vm_observer`. With no native
//! queues, nothing can still use an unmapped range on the GPU: tombstones retire at once.
use backend_amd::device::Device;
use backend_amd::sync::TicketSet;
use backend_amd::vm::kernel::SectionFiles;
use backend_amd::vm::table::Section;
use backend_amd::vm::VmManager;
use platform::guestmem::{MapEvent, GUEST_BASE, GUEST_END};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

mod e2_prepare;
pub mod gfx_shadow;
mod verify_sampling;

struct Mirror {
    vm: Arc<VmManager>,
    dev: Arc<Device>,
    owns_mappings: bool,
}

static MIRROR: OnceLock<Option<Mirror>> = OnceLock::new();

#[cfg(test)]
pub(crate) fn fixture_device_and_vm() -> (&'static Arc<Device>, &'static VmManager) {
    init();
    let m = MIRROR.get().and_then(Option::as_ref).expect("fixture requires native section-backed VM");
    m.vm.settle();
    (&m.dev, &m.vm)
}
/// mapped events, unmapping events, ns inside them, the slowest one (ns), unbacked bytes.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) struct Sections;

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

fn section(sec: crate::sections::Sec) -> Section {
    Section(match sec {
        crate::sections::Sec::Dmem => 0,
        crate::sections::Sec::Anon => 1,
    })
}

fn on() -> bool {
    crate::mem::env_is("DS_NATIVE_VM", "1")
}

/// Starts the mirror (after the Vulkan device exists), mirroring the mappings already made. The
/// snapshot and the publication of the mirror happen under the mapping table's lock, which every
/// map event holds: an event is either in the snapshot or delivered after, never both or neither.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !on() || MIRROR.get().is_some() {
        return;
    }
    ONCE.call_once(|| {
        let m = match start() {
            Ok(m) => m,
            Err(e) => {
                crate::info!("native VM mirror: not started: {e}");
                let _ = MIRROR.set(None);
                return;
            }
        };
        let (mut n, mut unbacked) = (0u64, 0u64);
        let t0 = std::time::Instant::now();
        {
            let table = crate::mem::mapping_read();
            for v in table.all() {
                if let Some(b) = backing(v) {
                    unbacked += m.vm.mapped(v.start, v.size, Some((section(b.0), b.1)), || TicketSet::EMPTY);
                    n += 1;
                }
            }
            if MIRROR.set(Some(m)).is_err() {
                unreachable!("native VM mirror published twice");
            }
        }
        let Some(Some(m)) = MIRROR.get() else { return };
        check::start(m);
        let mut s = String::new();
        m.vm.status(&mut s);
        crate::info!("native VM mirror: started; {n} existing mappings mirrored in {:.1} ms ({unbacked} bytes unbacked); {s}", t0.elapsed().as_secs_f64() * 1e3);
    });
}

/// The section ranges the mirror's chunks pin, as (device, inode, from, to) of the section files:
/// `give_back` must not punch them out (the GPU would keep the old pages).
pub fn pins() -> Vec<(u64, u64, u64, u64)> {
    if !matches!(MIRROR.get(), Some(Some(_))) {
        return Vec::new();
    }
    let id = |s: Section| {
        let fd = Sections.fd(s)?;
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: valid fd and out pointer.
        (unsafe { libc::fstat(fd, &mut st) } == 0).then_some((st.st_dev as u64, st.st_ino as u64))
    };
    let ids = [id(Section(0)), id(Section(1))];
    backend_amd::vm::kernel::pinned_ranges()
        .into_iter()
        .filter_map(|(s, off, len)| ids.get(s.0 as usize).copied().flatten().map(|(d, i)| (d, i, off, off + len)))
        .collect()
}

/// One reference to the Vulkan hostmem chunk also used by ordinary import
/// windows. The shared fd makes native and Vulkan refer to one kernel BO.
struct VulkanResidency(ash::vk::DeviceMemory);

impl Drop for VulkanResidency {
    fn drop(&mut self) {
        use crate::gpu::vk::FreeTracked;
        // The VM manager holds this reference through chunk retirement.
        unsafe { crate::gpu::vk::ctx().device.free_tracked(self.0, None) };
    }
}

pub(crate) fn import_vulkan_residency(section_fd: RawFd, off: u64, len: u64) -> Result<(OwnedFd, Box<dyn Send>), String> {
    let (fd, mem, _) = crate::gpu::vk::hostmem::dmabuf::share_native_chunk(section_fd, off, len)?;
    Ok((fd, Box::new(VulkanResidency(mem))))
}

fn start() -> Result<Mirror, String> {
    // Chunk imports pin section pages: shut out `give_back` while they do.
    backend_amd::vm::kernel::set_pin_guard(crate::gpu::vk::hostmem::dmabuf::with_pinning);
    if !crate::sections::on() {
        return Err("sections are off (guest memory is not file-backed)".into());
    }
    let dev = selected_device()?;
    let residency = crate::mem::env_is("DS_NATIVE_VK_RESIDENCY", "1")
        .then_some(import_vulkan_residency as backend_amd::vm::kernel::ResidencyImport);
    let shared_chunk = if residency.is_some() {
        let chunk = crate::gpu::vk::hostmem::dmabuf::chunk_bytes();
        if chunk == 0 {
            return Err("same-VA residency needs Vulkan section chunks".into());
        }
        Some(chunk)
    } else {
        None
    };
    let vm = VmManager::with_residency(dev.clone(), Arc::new(Sections), (GUEST_BASE, GUEST_END), residency, shared_chunk)?;
    crate::info!("native VM mirror: {:?}, DRM client {:?} shared with RADV, guest range {GUEST_BASE:#x}..{GUEST_END:#x} reserved", dev.info.gfx, dev.info.client);
    Ok(Mirror { vm: Arc::new(vm), dev, owns_mappings: true })
}

/// Attach the synchronous GFX11.5 replacement probe to native compute's VM.
/// The backend publishes mappings and retires its queues. The borrowed mirror
/// never publishes or retires a mapping through the standalone observers.
pub(crate) fn attach_graphics_diagnostic(dev: Arc<Device>, vm: Arc<VmManager>) -> Result<(), &'static str> {
    if dev.info.gfx != Some(backend_amd::device::GfxLevel::Gfx11_5) {
        return Err("the combined graphics diagnostic requires GFX11.5");
    }
    if gfx_shadow::piece_mode() || gfx_shadow::queued_wanted() || gfx_shadow::verify_n() != 0 {
        return Err("the combined graphics diagnostic needs DS_NATIVE_GFX_QUEUED=0 with piece mode and graphics verification off");
    }
    MIRROR.set(Some(Mirror { vm, dev, owns_mappings: false }))
        .map_err(|_| "the standalone VM mirror is already initialized")?;
    crate::info!("native graphics diagnostic: using the native compute backend's GPU VM");
    Ok(())
}

pub(crate) fn selected_device() -> Result<Arc<Device>, String> {
    use ash::vk;
    let c = crate::gpu::vk::ctx();
    let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut props) };
    if drm.has_render == vk::FALSE {
        return Err("Vulkan device has no DRM render node".into());
    }
    let dev = Arc::new(Device::open(drm.render_minor)?);
    if !dev.info.gfx.is_some_and(|g| g.admitted()) {
        return Err(format!("host gfx level {:?} not admitted", dev.info.gfx));
    }
    Ok(dev)
}

/// The section and offset behind a mapping, as `mem::observer_map_event` derives it (Linux:
/// every kind but Reserved is section-backed). Protection is not looked at: the mirror maps every
/// section-backed mapping read-write whatever the guest's CPU protection (no `protected` hook),
/// so a later change of protection needs no event.
pub(crate) fn backing(v: &platform::guestmem::Vma) -> Option<(crate::sections::Sec, u64)> {
    use platform::guestmem::VmaKind;
    match v.kind {
        VmaKind::Reserved => None,
        VmaKind::Direct => Some((crate::sections::Sec::Dmem, v.phys)),
        _ => Some((crate::sections::Sec::Anon, v.off)),
    }
}

fn timed(f: impl FnOnce()) {
    let t0 = std::time::Instant::now();
    f();
    let ns = t0.elapsed().as_nanos() as u64;
    STATS[2].fetch_add(ns, Relaxed);
    STATS[3].fetch_max(ns, Relaxed);
}

pub fn mapped(ev: &MapEvent<'_>) {
    let Some(Some(m)) = MIRROR.get() else { return };
    if !m.owns_mappings { return; }
    let v = ev.mapping;
    let Some((sec, off)) = ev.backing else { return };
    STATS[0].fetch_add(1, Relaxed);
    timed(|| {
        let u = m.vm.mapped(v.start, v.size, Some((section(sec), off)), check::submitted);
        STATS[4].fetch_add(u, Relaxed);
    });
    report();
}

pub fn unmapping(ev: &MapEvent<'_>) {
    let Some(Some(m)) = MIRROR.get() else { return };
    if !m.owns_mappings { return; }
    let v = ev.mapping;
    STATS[1].fetch_add(1, Relaxed);
    timed(|| {
        // Only the check queue (DS_NATIVE_VM_CHECK) submits native work: what it may still be
        // reading stays until it completes; anything else retires at once (CLEAR, chunk refs).
        m.vm.unmapping(v.start, v.size, check::submitted);
        m.vm.retire(&check::completed());
    });
    report();
}

/// `DS_NATIVE_VM_CHECK=1`: every 2 s, the GPU copies sampled bytes of mirrored mappings neither
/// the CPU nor the GPU may write, through their guest addresses, on a native compute queue; they
/// are compared with what the CPU reads there. A mismatch means the mirror maps the wrong pages.
mod check {
    use super::*;
    use backend_amd::pm4::Ib;
    use backend_amd::queue::{Engine, GpuBuf, Queue, QueueHandle};
    use backend_amd::sync::{QueueId, Ticket};
    use std::time::Duration;

    const QUEUE: QueueId = QueueId(0);
    /// The `--e2-spec` native dispatch's queue (`e2_native`).
    pub const E2_QUEUE: QueueId = QueueId(1);
    const SAMPLE: u64 = 1024;
    const SAMPLES: usize = 32;

    static HANDLE: OnceLock<QueueHandle> = OnceLock::new();
    static SUBMITTED: AtomicU64 = AtomicU64::new(0);
    pub static E2_HANDLE: OnceLock<QueueHandle> = OnceLock::new();
    pub static E2_SUBMITTED: AtomicU64 = AtomicU64::new(0);
    /// Rounds, samples compared, samples that differed, bytes that differed.
    pub static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    fn set(check: u64, e2: u64, gfx: u64) -> TicketSet {
        let mut t = TicketSet::EMPTY;
        if gfx > 0 {
            t.add(Ticket { queue: super::gfx_shadow::GFX_QUEUE, seq: gfx });
        }
        if check > 0 {
            t.add(Ticket { queue: QUEUE, seq: check });
        }
        if e2 > 0 {
            t.add(Ticket { queue: E2_QUEUE, seq: e2 });
        }
        t
    }

    /// Native work submitted so far, on every native queue of the process (sampled in queue
    /// order by `unmapping`).
    pub fn submitted() -> TicketSet {
        let a = std::sync::atomic::Ordering::Acquire;
        set(SUBMITTED.load(a), E2_SUBMITTED.load(a), super::gfx_shadow::GFX_SUBMITTED.load(a))
    }

    pub fn completed() -> TicketSet {
        set(HANDLE.get().map_or(0, |h| h.point()), E2_HANDLE.get().map_or(0, |h| h.point()), super::gfx_shadow::GFX_HANDLE.get().map_or(0, |h| h.point()))
    }

    pub fn start(m: &'static Mirror) {
        if !crate::mem::env_is("DS_NATIVE_VM_CHECK", "1") {
            return;
        }
        let r = std::thread::Builder::new().name("native-vm-check".into()).spawn(move || {
            if let Err(e) = run(m) {
                crate::info!("native VM check: stopped: {e}");
            }
        });
        if let Err(e) = r {
            crate::info!("native VM check: not started: {e}");
        }
    }

    fn run(m: &'static Mirror) -> Result<(), String> {
        let mut q = Queue::new(&m.dev, QUEUE, Engine::Compute { ring: 0 })?;
        let _ = HANDLE.set(q.handle());
        // The samples, then 64 bytes for the end-of-copy release (a timestamp).
        let out = GpuBuf::new(&m.dev, SAMPLE * SAMPLES as u64 + 64, false, false)?;
        let gfx12 = m.dev.info.gfx.is_some_and(|g| g.is_gfx12());
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        crate::info!("native VM check: on (every 2 s, {SAMPLES} samples of {SAMPLE} bytes from read-only mirrored mappings)");
        loop {
            std::thread::sleep(Duration::from_secs(2));
            // Candidates: section-backed, nobody may write them.
            let picks: Vec<u64> = {
                let table = crate::mem::mapping_read();
                let ro: Vec<(u64, u64)> = table
                    .all()
                    .filter(|v| backing(v).is_some() && v.prot & (crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_WRITE) == 0 && v.prot != 0 && v.size >= SAMPLE)
                    .map(|v| (v.start, v.size))
                    .collect();
                if ro.is_empty() {
                    continue;
                }
                (0..SAMPLES)
                    .map(|_| {
                        let (a, n) = ro[(rnd() % ro.len() as u64) as usize];
                        a + (rnd() % (n / SAMPLE)) * SAMPLE
                    })
                    .collect()
            };
            let mut ib = Ib::new(gfx12);
            for (i, &va) in picks.iter().enumerate() {
                for w in (0..SAMPLE).step_by(8) {
                    ib.copy_data(va + w, out.va + i as u64 * SAMPLE + w, true);
                }
            }
            ib.release(out.va + SAMPLE * SAMPLES as u64, None, false, true);
            let r = q.reserve(&mut ib).map_err(|e| format!("{e:?}"))?;
            let next = q.submitted() + 1;
            let t_sub = std::time::Instant::now();
            let t = m
                .vm
                .with_bo_list(|| SUBMITTED.store(next, std::sync::atomic::Ordering::Release), |l| q.submit_reserved(r, &[], l))?
                .map_err(|e| format!("{e:?}"))?;
            let ioctl = t_sub.elapsed();
            if !q.wait(t.seq, Duration::from_secs(5)).map_err(|e| format!("{e:?}"))? {
                return Err("check copy did not complete in 5 s".into());
            }
            m.vm.retire(&completed());
            // Compare with the CPU's view, under the table's lock (the ranges cannot go meanwhile).
            let table = crate::mem::mapping_read();
            let (mut bad, mut bytes) = (0u64, 0u64);
            for (i, &va) in picks.iter().enumerate() {
                if !table.all().any(|v| v.start <= va && va + SAMPLE <= v.start + v.size && v.prot & (crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_WRITE) == 0) {
                    continue; // unmapped or made writable since
                }
                // SAFETY: a live guest mapping with read access, held by the table lock.
                let cpu = unsafe { std::slice::from_raw_parts(va as *const u8, SAMPLE as usize) };
                // SAFETY: the copy completed; `out` holds SAMPLES * SAMPLE bytes.
                let gpu = unsafe { std::slice::from_raw_parts(out.cpu.add(i * SAMPLE as usize), SAMPLE as usize) };
                COUNTS[1].fetch_add(1, Relaxed);
                let d = cpu.iter().zip(gpu).filter(|(a, b)| a != b).count() as u64;
                if d > 0 {
                    bad += 1;
                    bytes += d;
                    if COUNTS[2].load(Relaxed) + bad <= 8 {
                        crate::info!("native VM check: MISMATCH at {va:#x}: {d} of {SAMPLE} bytes differ (cpu {:02x?} gpu {:02x?})", &cpu[..16], &gpu[..16]);
                    }
                }
            }
            drop(table);
            COUNTS[2].fetch_add(bad, Relaxed);
            COUNTS[3].fetch_add(bytes, Relaxed);
            let rounds = COUNTS[0].fetch_add(1, Relaxed) + 1;
            if rounds <= 3 || ioctl > Duration::from_millis(5) {
                crate::info!("native VM check: round {rounds}: BO list and submit {:.2} ms (the ioctl outside the VM lock)", ioctl.as_secs_f64() * 1e3);
            }
            if rounds <= 3 || rounds % 30 == 0 || bad > 0 {
                crate::info!("native VM check: round {rounds}: {} samples compared so far, {} differed ({} bytes)", COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed), COUNTS[3].load(Relaxed));
            }
        }
    }
}

/// One line every 4096 events.
fn report() {
    let n = STATS[0].load(Relaxed) + STATS[1].load(Relaxed);
    if n % 4096 == 0 {
        crate::info!("{}", status());
    }
}

pub fn status() -> String {
    let Some(Some(m)) = MIRROR.get() else { return "native VM mirror: off".into() };
    let n = (STATS[0].load(Relaxed) + STATS[1].load(Relaxed)).max(1);
    let mut s = format!(
        "native VM mirror: {} maps, {} unmaps, {:.1} us per event (slowest {:.1} ms), {} bytes unbacked; ",
        STATS[0].load(Relaxed),
        STATS[1].load(Relaxed),
        STATS[2].load(Relaxed) as f64 / n as f64 / 1e3,
        STATS[3].load(Relaxed) as f64 / 1e6,
        STATS[4].load(Relaxed)
    );
    m.vm.status(&mut s);
    s.push_str(&format!("; {} chunks pinned against give_back", backend_amd::vm::kernel::pinned_ranges().len()));
    s
}


/// `--e2-spec` with `DS_E2_NATIVE=1` (and `DS_NATIVE_VM=1`): the spec's dispatch on backend-amd
/// through the runtime's own guest memory (native-engine DESIGN §6). The regions are already
/// mapped and filled by the runtime (so mirrored into the GPU VM at their guest addresses), the
/// guest descriptors patched and the guest program written; this writes the spec's host
/// descriptor words and host program (`host_code`, lifted by the ACO bridge for `code_va`) over
/// them, runs the dispatch `reps` times between GPU timestamps, writes the regions after the
/// first run to `<spec>.native.bin`, and compares them with the translated path's
/// `<spec>.vk.bin` (patched and code bytes skipped).
#[allow(clippy::too_many_arguments)]
pub fn e2_native(path: &std::path::Path, j: &serde_json::Value, guest_code: &[u8], regions: &[(u64, u64)], code_va: u64, rsrc1: u32, rsrc2: u32, initiator: u32, groups: &[u32], threads: &[u32], user: &[u32], reps: u32) -> Result<(), String> {
    use backend_amd::pm4::{Dispatch, Ib};
    use backend_amd::queue::{Engine, GpuBuf, Queue};
    use std::time::Duration;
    let Some(Some(m)) = MIRROR.get() else { return Err("DS_E2_NATIVE needs the native VM mirror (DS_NATIVE_VM=1) running".into()) };
    let prepared = e2_prepare::maybe_prepare(m.dev.info.gfx, j, guest_code, code_va, rsrc1, rsrc2, initiator, user)?;
    let num = |v: &serde_json::Value| v.as_u64().ok_or_else(|| format!("not a number: {v}"));
    let within = |va: u64, len: u64| regions.iter().any(|&(lo, size)| va >= lo && va + len <= lo + size);
    let mut skip: Vec<(u64, u64)> = Vec::new();
    // Host descriptor words over the guest ones.
    for p in j["patches"].as_array().ok_or("spec: no patches")? {
        let va = num(&p["va"])?;
        let w: Vec<u32> = p["host"].as_array().ok_or("spec: patch without host words")?.iter().map(|v| num(v).map(|x| x as u32)).collect::<Result<_, _>>()?;
        if va % 4 != 0 || !within(va, w.len() as u64 * 4) {
            return Err(format!("spec: host patch outside a region at {va:#x}"));
        }
        // SAFETY: inside a region the runtime mapped read-write for this run.
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), va as *mut u32, w.len()) };
        skip.push((va, w.len() as u64 * 4));
    }
    let (host, vgprs, key) = match prepared {
        Some((lifted, key)) => (lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect(), lifted.vgprs.max(1), Some(key)),
        None => {
            let hex = j["host_code"].as_str().ok_or("spec: no host_code (lift it first)")?;
            if !hex.is_ascii() || hex.len() % 2 != 0 {
                return Err("spec: bad host_code hex".into());
            }
            let host = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)).collect::<Result<Vec<u8>, _>>().map_err(|_| "spec: bad host_code hex")?;
            (host, j["host_vgprs"].as_u64().unwrap_or(1).max(1) as u32, None)
        }
    };
    let guest_len = guest_code.len() as u64;
    if host.is_empty() || host.len() % 4 != 0 || !within(code_va, host.len() as u64) {
        return Err("spec: host program does not fit the code region".into());
    }
    // SAFETY: inside the code region the runtime mapped for this run. The GPU reads the same
    // pages through the mirror; nothing runs the guest program after this.
    unsafe { std::ptr::copy_nonoverlapping(host.as_ptr(), code_va as *mut u8, host.len()) };
    skip.push((code_va, (host.len() as u64).max(guest_len)));
    let granule = if initiator & 0x8000 != 0 { 8 } else { 4 };
    let d = Dispatch {
        code_va,
        rsrc1: (rsrc1 & !0x3f) | ((rsrc1 & 0x3f).max((vgprs - 1) / granule)),
        rsrc2,
        rsrc3: 0,
        threads: [threads[0], threads[1], threads[2]],
        groups: [groups[0], groups[1], groups[2]],
        tmpring: 0,
        user: user.to_vec(),
        initiator,
    };
    let mut q = Queue::new(&m.dev, check::E2_QUEUE, Engine::Compute { ring: 0 })?;
    let _ = check::E2_HANDLE.set(q.handle());
    let notes = GpuBuf::new(&m.dev, 4096, false, false)?;
    let gfx12 = m.dev.info.gfx.is_some_and(|g| g.is_gfx12());
    let period = crate::gpu::hal::timestamp_period() as f64;
    let mut times = Vec::new();
    for rep in 0..reps {
        notes.write(0, &[0u8; 24]);
        let mut ib = Ib::new(gfx12);
        ib.acquire_inv();
        ib.release(notes.va, None, false, false);
        ib.dispatch(&d);
        ib.release(notes.va + 8, None, false, false);
        ib.release(notes.va + 16, Some(1), false, true);
        let r = q.reserve(&mut ib).map_err(|e| format!("{e:?}"))?;
        let next = q.submitted() + 1;
        let t = m.vm.with_bo_list(|| check::E2_SUBMITTED.store(next, std::sync::atomic::Ordering::Release), |l| q.submit_reserved(r, &[], l))?.map_err(|e| format!("{e:?}"))?;
        if !q.wait(t.seq, Duration::from_secs(10)).map_err(|e| format!("{e:?}"))? {
            e2_prepare::quarantine(key.as_ref(), "native dispatch did not complete in 10 s");
            return Err("native dispatch did not complete in 10 s".into());
        }
        if let Some(f) = m.dev.new_fault() {
            e2_prepare::quarantine(key.as_ref(), &format!("VM fault {f:?}"));
            return Err(format!("VM fault {f:?}"));
        }
        let (t0, t1, done) = (notes.read_u64(0), notes.read_u64(8), notes.read_u64(16));
        if done == 0 || t0 == 0 || t1 < t0 {
            return Err("timestamps missing or unordered".into());
        }
        times.push((t1 - t0) as f64 * period / 1000.0);
        if rep == 0 {
            let mut out = Vec::new();
            for &(va, size) in regions {
                out.extend_from_slice(&va.to_le_bytes());
                out.extend_from_slice(&size.to_le_bytes());
                // SAFETY: the regions are mapped for this run; the dispatch completed.
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(va as *const u8, size as usize) });
            }
            std::fs::write(path.with_extension("native.bin"), &out).map_err(|e| e.to_string())?;
            match std::fs::read(path.with_extension("vk.bin")) {
                Ok(reference) => {
                    let (mut differ, mut first) = (0u64, None);
                    let mut at = 0usize;
                    for &(va, size) in regions {
                        let head = reference.get(at..at + 16).ok_or("reference truncated")?;
                        if u64::from_le_bytes(head[..8].try_into().unwrap()) != va || u64::from_le_bytes(head[8..].try_into().unwrap()) != size {
                            return Err(format!("reference region order differs at {va:#x}"));
                        }
                        let want = reference.get(at + 16..at + 16 + size as usize).ok_or("reference truncated")?;
                        let got = &out[at + 16..at + 16 + size as usize];
                        for (k, (a, b)) in got.iter().zip(want).enumerate() {
                            let v = va + k as u64;
                            if a != b && !skip.iter().any(|&(s, n)| v >= s && v < s + n) {
                                differ += 1;
                                first.get_or_insert((v, *a, *b));
                            }
                        }
                        at += 16 + size as usize;
                    }
                    match first {
                        None => println!("e2-spec native: first run {:.1} us; 0 bytes differ from the translated path's dump; no VM fault", times[0]),
                        Some((v, a, b)) => println!("e2-spec native: first run {:.1} us; {differ} bytes differ from the translated path's dump (first at {v:#x}: native {a:#04x} translated {b:#04x})", times[0]),
                    }
                    if differ > 0 {
                        e2_prepare::quarantine(key.as_ref(), &format!("E2 reference differs by {differ} bytes"));
                        return Err(format!("{differ} bytes differ"));
                    }
                }
                Err(_) => println!("e2-spec native: first run {:.1} us; no {} to compare with", times[0], path.with_extension("vk.bin").display()),
            }
        }
    }
    let mut sorted = times[1.min(times.len() - 1)..].to_vec();
    sorted.sort_by(f64::total_cmp);
    println!("e2-spec native: GPU time over {} runs: median {:.1} us (runs after the first), first {:.1} us; native e2-spec PASS", times.len(), sorted[sorted.len() / 2], times[0]);
    Ok(())
}

#[cfg(test)]
mod residency_tests {
    use super::*;
    use ash::vk;
    use backend_amd::sync::{QueueId, Ticket};
    use std::os::fd::FromRawFd;

    const BYTES: u64 = 64 << 10;
    const WORDS: u32 = 1024;
    static LIVE: AtomicU64 = AtomicU64::new(0);

    struct File(OwnedFd);
    impl SectionFiles for File {
        fn fd(&self, sec: Section) -> Option<RawFd> {
            (sec == Section(0)).then(|| self.0.as_raw_fd())
        }
        fn size(&self, _: Section) -> u64 {
            BYTES
        }
    }

    struct Tracked(Option<Box<dyn Send>>);
    impl Drop for Tracked {
        fn drop(&mut self) {
            drop(self.0.take());
            LIVE.fetch_sub(1, Relaxed);
        }
    }
    fn tracked_import(section_fd: RawFd, off: u64, len: u64) -> Result<(OwnedFd, Box<dyn Send>), String> {
        let (fd, owner) = import_vulkan_residency(section_fd, off, len)?;
        LIVE.fetch_add(1, Relaxed);
        Ok((fd, Box::new(Tracked(Some(owner)))))
    }

    #[test]
    #[ignore = "requires RADV same-VA and udmabuf; run alone under gpu.lock"]
    fn vulkan_same_va_residency_and_retirement() {
        crate::gpu::vk::init().unwrap();
        let c = crate::gpu::vk::ctx();
        assert!(c.device_addresses);
        let d = &c.device;
        let dev = selected_device().unwrap();
        let raw = unsafe { libc::memfd_create(c"same-va-test".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        assert!(raw >= 0);
        let file = Arc::new(File(unsafe { OwnedFd::from_raw_fd(raw) }));
        assert_eq!(unsafe { libc::ftruncate(raw, BYTES as i64) }, 0);
        assert_eq!(unsafe { libc::fcntl(raw, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) }, 0);
        let src: Vec<u32> = (0..WORDS).map(|i| i ^ 0x12345678).collect();
        let len = src.len() * 4;
        assert_eq!(unsafe { libc::pwrite(raw, src.as_ptr().cast(), len, 0) }, len as isize);
        // Vulkan-first: acquire an ordinary chunk reference before native
        // mapping. The native importer must add a reference to this same
        // allocation, not create another BO with the same section pages.
        use crate::gpu::vk::hostmem::dmabuf;
        let census = dmabuf::chunk_census();
        let (fd, mem, ty) = dmabuf::share_native_chunk(raw, 0, BYTES).unwrap();
        let ordinary = VulkanResidency(mem);
        let chunk = dmabuf::chunk_bytes();
        let vm = VmManager::with_residency(dev.clone(), file.clone(), (GUEST_BASE, GUEST_END), Some(tracked_import), Some(chunk)).unwrap();
        let va = GUEST_BASE + (64 << 20);
        vm.mapped(va, BYTES, Some((Section(0), 0)), || TicketSet::EMPTY);
        assert!(vm.gpu_live(va, BYTES));
        assert_eq!(LIVE.load(Relaxed), 1);
        assert_eq!(dmabuf::chunk_census(), (census.0 + 1, census.1 + 2, census.2 + BYTES));
        drop(fd);

        let code = ash::util::read_spv(&mut std::io::Cursor::new(include_bytes!("native_vm/testdata/same_va.spv"))).unwrap();
        let mut pc = [0u8; 24];
        pc[..8].copy_from_slice(&va.to_le_bytes());
        pc[16..20].copy_from_slice(&WORDS.to_le_bytes());
        pc[20..].copy_from_slice(&3u32.to_le_bytes());
        unsafe {
            let mut external = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(BYTES)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .push_next(&mut external), None).unwrap();
            let req = d.get_buffer_memory_requirements(buffer);
            assert!(req.size <= BYTES && req.memory_type_bits & (1 << ty) != 0);
            d.bind_buffer_memory(buffer, mem, 0).unwrap();
            let alias = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            assert_ne!(alias, 0);
            // Read/write via the native guest mapping and via a normal Vulkan
            // buffer address into the very same VkDeviceMemory chunk.
            pc[8..16].copy_from_slice(&(alias + BYTES / 2).to_le_bytes());
            let shader = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(24)];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let pipeline = d.create_compute_pipelines(vk::PipelineCache::default(), &[ci], None).unwrap()[0];
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).unwrap();
            let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap();
            let cmd = cmds[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            d.cmd_dispatch(cmd, WORDS / 64, 1, 1);
            d.end_command_buffer(cmd).unwrap();
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            {
                let queue = c.queue.lock();
                if let Err(e) = d.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) {
                    std::mem::forget(vm);
                    std::mem::forget(ordinary);
                    panic!("same-VA Vulkan submit: {e}");
                }
            }
            // On timeout retain the mapped backing and all pending Vulkan resources
            // until process exit. The ignored test must run in its own process.
            if let Err(e) = d.wait_for_fences(&[fence], true, 5_000_000_000) {
                std::mem::forget(vm);
                panic!("same-VA Vulkan fence: {e}");
            }
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_pipeline(pipeline, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_shader_module(shader, None);
            d.destroy_buffer(buffer, None);
        }
        let mut got = vec![0u32; WORDS as usize];
        assert_eq!(unsafe { libc::pread(raw, got.as_mut_ptr().cast(), len, (BYTES / 2) as i64) }, len as isize);
        assert!(got.iter().zip(&src).enumerate().all(|(i, (&g, &s))| g == s.wrapping_mul(3).wrapping_add(i as u32)));
        assert_eq!(unsafe { libc::pread(raw, got.as_mut_ptr().cast(), len, 0) }, len as isize);
        assert!(got.iter().zip(&src).all(|(&g, &s)| g == s ^ 0xA5A5A5A5));

        // The residency callback's owner must survive an unmap until all its
        // tickets complete, even though this test's GPU fence has completed.
        let mut pending = TicketSet::EMPTY;
        pending.add(Ticket { queue: QueueId(0), seq: 1 });
        vm.unmapping(va, BYTES, || pending);
        vm.retire(&TicketSet::EMPTY);
        vm.settle();
        assert_eq!(LIVE.load(Relaxed), 1);
        vm.retire(&pending);
        vm.settle();
        assert_eq!(LIVE.load(Relaxed), 0);
        assert_eq!(dmabuf::chunk_census(), (census.0 + 1, census.1 + 1, census.2 + BYTES));
        drop(ordinary);
        assert_eq!(dmabuf::chunk_census(), census);

        // Native-first order: no ordinary chunk yet. A later Vulkan window
        // takes a reference to the existing native chunk.
        vm.mapped(va, BYTES, Some((Section(0), 0)), || TicketSet::EMPTY);
        assert!(vm.gpu_live(va, BYTES));
        assert_eq!(dmabuf::chunk_census(), (census.0 + 1, census.1 + 1, census.2 + BYTES));
        let (fd, mem, _) = dmabuf::share_native_chunk(raw, 0, BYTES).unwrap();
        drop(fd);
        let ordinary = VulkanResidency(mem);
        assert_eq!(dmabuf::chunk_census(), (census.0 + 1, census.1 + 2, census.2 + BYTES));
        vm.unmapping(va, BYTES, || TicketSet::EMPTY);
        vm.retire(&TicketSet::EMPTY);
        vm.settle();
        assert_eq!(LIVE.load(Relaxed), 0);
        assert_eq!(dmabuf::chunk_census(), (census.0 + 1, census.1 + 1, census.2 + BYTES));
        drop(ordinary);
        assert_eq!(dmabuf::chunk_census(), census);
        assert!(dev.new_fault().is_none());
    }
}
