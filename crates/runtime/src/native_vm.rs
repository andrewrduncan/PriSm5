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
    _dev: Arc<Device>,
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
                return Ok(Mirror { vm, _dev: dev });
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
        m.vm.unmapping(v.start, v.size, || TicketSet::EMPTY);
        // No native queue can still use it: retire at once (CLEAR, chunk refs).
        m.vm.retire(&TicketSet::EMPTY);
    });
    report();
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
