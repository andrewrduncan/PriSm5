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
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

struct Mirror {
    vm: VmManager,
    dev: Arc<Device>,
}

static MIRROR: OnceLock<Option<Mirror>> = OnceLock::new();
/// mapped events, unmapping events, ns inside them, the slowest one (ns), unbacked bytes.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

struct Sections;

impl SectionFiles for Sections {
    fn fd(&self, s: Section) -> Option<RawFd> {
        crate::sections::section_fd(if s.0 == 0 { crate::sections::Sec::Dmem } else { crate::sections::Sec::Anon })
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

fn start() -> Result<Mirror, String> {
    // Chunk imports pin section pages: shut out `give_back` while they do.
    backend_amd::vm::kernel::set_pin_guard(crate::gpu::vk::hostmem::dmabuf::with_pinning);
    if !crate::sections::on() {
        return Err("sections are off (guest memory is not file-backed)".into());
    }
    let mut last = String::from("no AMD render node held by the Vulkan device");
    for minor in 128..136 {
        match Device::open(minor) {
            Ok(dev) => {
                let dev = Arc::new(dev);
                if !dev.info.gfx.is_some_and(|g| g.admitted()) {
                    return Err(format!("host gfx level {:?} not admitted", dev.info.gfx));
                }
                let vm = VmManager::new(dev.clone(), Arc::new(Sections), (GUEST_BASE, GUEST_END))?;
                crate::info!("native VM mirror: renderD{minor} {:?}, DRM client {:?} shared with RADV, guest range {GUEST_BASE:#x}..{GUEST_END:#x} reserved", dev.info.gfx, dev.info.client);
                return Ok(Mirror { vm, dev });
            }
            Err(e) => last = format!("renderD{minor}: {e}"),
        }
    }
    Err(last)
}

/// The section and offset behind a mapping, as `mem::observer_map_event` derives it (Linux:
/// every kind but Reserved is section-backed). Protection is not looked at: the mirror maps every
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

fn timed(f: impl FnOnce()) {
    let t0 = std::time::Instant::now();
    f();
    let ns = t0.elapsed().as_nanos() as u64;
    STATS[2].fetch_add(ns, Relaxed);
    STATS[3].fetch_max(ns, Relaxed);
}

pub fn mapped(ev: &MapEvent<'_>) {
    let Some(Some(m)) = MIRROR.get() else { return };
    let v = ev.mapping;
    let Some((sec, off)) = ev.backing else { return };
    STATS[0].fetch_add(1, Relaxed);
    timed(|| {
        let u = m.vm.mapped(v.start, v.size, Some((section(sec), off)), || TicketSet::EMPTY);
        STATS[4].fetch_add(u, Relaxed);
    });
    report();
}

pub fn unmapping(ev: &MapEvent<'_>) {
    let Some(Some(m)) = MIRROR.get() else { return };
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
    const SAMPLE: u64 = 1024;
    const SAMPLES: usize = 32;

    static HANDLE: OnceLock<QueueHandle> = OnceLock::new();
    static SUBMITTED: AtomicU64 = AtomicU64::new(0);
    /// Rounds, samples compared, samples that differed, bytes that differed.
    pub static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    fn set(seq: u64) -> TicketSet {
        let mut t = TicketSet::EMPTY;
        if seq > 0 {
            t.add(Ticket { queue: QUEUE, seq });
        }
        t
    }

    /// Native work submitted so far (sampled under the VM lock by `unmapping`).
    pub fn submitted() -> TicketSet {
        set(SUBMITTED.load(std::sync::atomic::Ordering::Acquire))
    }

    pub fn completed() -> TicketSet {
        set(HANDLE.get().map_or(0, |h| h.point()))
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
