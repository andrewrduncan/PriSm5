//! Runtime's implementation of the platform guest-memory observer. GPU retirement and
//! tracking stay here during M3(b), so host mapping operations can move behind the platform
//! interface while existing backend callbacks retain their behavior.
use ::platform::guestmem::{ChangeKind, MapEvent, MemoryLogLevel, UnmapEvent, VmObserver, VmaKind};
#[cfg(test)]
use ::platform::guestmem::{EventStamp, Vma};

use crate::gpu::backend::on_memory;
use gpu_backend::{Backend, Backing, GuestRange, RemapKind};

pub struct RuntimeVmObserver;
pub(crate) static VM_OBSERVER: RuntimeVmObserver = RuntimeVmObserver;

fn range(start: u64, size: u64) -> GuestRange { GuestRange { start, size } }

/// Translate a synchronous platform event into the backend's guest-only vocabulary. Keep the
/// old backing and generation on pre-unmap notifications, even if that VA is later reused.
fn backend_mapping(event: MapEvent<'_>) -> gpu_backend::MapEvent<'_> {
    use gpu_backend::{Backing, GuestRange, MappingKind};
    let v = event.mapping;
    gpu_backend::MapEvent {
        range: GuestRange { start: v.start, size: v.size },
        generation: event.stamp.generation,
        seq: event.stamp.seq,
        kind: match v.kind {
            VmaKind::Reserved => MappingKind::Reserved,
            VmaKind::Direct => MappingKind::Direct,
            VmaKind::Flexible => MappingKind::Flexible,
            VmaKind::Module => MappingKind::Module,
            VmaKind::Internal => MappingKind::Internal,
        },
        protection: v.prot,
        memory_type: v.mtype,
        physical: v.phys,
        section_offset: v.off,
        backing: event.backing.map(|(section, offset)| (match section {
            crate::sections::Sec::Dmem => Backing::Direct,
            crate::sections::Sec::Anon => Backing::Anonymous,
        }, offset)),
        name: &v.name,
    }
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct RecordedMapping {
    pub(crate) stamp: EventStamp,
    pub(crate) mapping: Vma,
    pub(crate) backing: Option<(crate::sections::Sec, u64)>,
}

#[cfg(test)]
impl From<MapEvent<'_>> for RecordedMapping {
    fn from(event: MapEvent<'_>) -> Self {
        Self { stamp: event.stamp, mapping: event.mapping.clone(), backing: event.backing }
    }
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) enum RecordedEvent {
    Mapped(RecordedMapping),
    Unmapping(RecordedMapping),
    Unmapped(UnmapEvent),
    Protected(RecordedMapping, u32),
}

#[cfg(test)]
impl RecordedEvent {
    pub(crate) fn stamp(&self) -> EventStamp {
        match self {
            Self::Mapped(e) | Self::Unmapping(e) | Self::Protected(e, _) => e.stamp,
            Self::Unmapped(e) => e.stamp,
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static RECORDED_EVENTS: std::cell::RefCell<Option<Vec<RecordedEvent>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record_mapping_event(event: impl FnOnce() -> RecordedEvent) {
    RECORDED_EVENTS.with(|events| {
        if let Some(events) = events.borrow_mut().as_mut() {
            events.push(event());
        }
    });
}

impl VmObserver for RuntimeVmObserver {
    #[cfg(unix)]
    type ChangeGuard = crate::remapgate::RemapGuard;
    #[cfg(windows)]
    type ChangeGuard = parking_lot::RwLockWriteGuard<'static, ()>;

    fn track_remapped(&self, base: u64, len: u64, kind: ChangeKind) {
        let kind = match kind {
            ChangeKind::Commit => RemapKind::Commit,
            ChangeKind::Decommit => RemapKind::Decommit,
            ChangeKind::Protect => RemapKind::Protect,
        };
        on_memory!(b => b.remapped(range(base, len), kind));
    }

    #[track_caller]
    fn changing(&self, base: u64, len: u64) -> Self::ChangeGuard {
        let guard = crate::remapgate::remap_guard_for(base, len);
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
        crate::platform::write_watch::before_remap(base, len);
        guard
    }

    fn settled(&self, base: u64, len: u64) {
        crate::pagetrack::settled(base, len);
    }

    fn import_in_use(&self, base: u64, len: u64) -> bool {
        on_memory!(b => b.imports(range(base, len)))
    }

    fn import_in_use_in(&self, base: u64, len: u64, slot: u8) -> bool {
        // (macOS: by the slot's views. Elsewhere by the guest range, as before: there an
        // import of the range mapped again holds the old mapping's alias slot as well, until
        // the range is no longer imported.)
        if cfg!(target_os = "macos") {
            crate::gpu::imports_may_cover_in(base, len, slot)
        } else {
            crate::gpu::imports_may_cover(base, len)
        }
    }

    fn before_map_reuse(&self, base: u64, len: u64, direct: bool, off: u64) {
        let backing = if direct { Backing::Direct } else { Backing::Anonymous };
        on_memory!(b => b.reusing(range(base, len), backing, off));
    }

    fn before_host_access(&self, base: u64, len: u64) {
        on_memory!(b => b.before_host_access(range(base, len)));
    }

    fn release_held(&self, base: u64, len: u64) {
        on_memory!(b => b.release_held(range(base, len)));
    }

    fn drop_held(&self, base: u64, len: u64) {
        on_memory!(b => b.drop_held(range(base, len)));
    }

    fn disarm_hosted(&self, base: u64, len: u64) {
        crate::hosted::disarm(base, len);
    }

    fn hosted_armed(&self, page: u64) -> bool {
        crate::hosted::armed(page)
    }

    fn recover_kernel_io(&self, base: u64, len: u64, into_guest: bool) {
        if into_guest {
            on_memory!(b => b.unprotect_for_host(range(base, len)));
        }
        crate::hostcensus::release(base, len);
        self.release_held(base, len);
        self.disarm_hosted(base, len);
    }

    fn take_written(&self, base: u64, len: u64, out: &mut Vec<u64>) -> Option<()> {
        crate::pagetrack::take_written(base, len, out)
    }

    fn host_wrote_pages(&self, pages: &[u64]) {
        on_memory!(b => b.host_wrote_pages(pages));
    }

    fn force_hash_tracking(&self) -> bool {
        crate::gpu::images::forced_hash_tracking()
    }

    fn write_epoch(&self) -> u64 {
        crate::gpu::precache::epoch()
    }

    fn frame(&self) -> u64 {
        crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    fn readability_map(&self) -> bool { crate::gpu::tune::r2() }

    #[inline]
    fn mapping_range_cache(&self) -> bool { crate::gpu::tune::map_ranges() }

    #[inline]
    fn check_readability_map(&self) -> bool { crate::gpu::shaders::r2_check() }

    fn note_readability_check(&self, a: u64, len: u64, b: bool, old: bool) {
        use std::sync::atomic::Ordering;
        crate::gpu::shaders::R2_CHECKS[0].fetch_add(1, Ordering::Relaxed);
        if old != b && crate::gpu::shaders::R2_CHECKS[1].fetch_add(1, Ordering::Relaxed) < 40 {
            crate::info!("r2 check: readability map says {b} for {a:#x}+{len:#x}, the table {old}");
        }
    }

    #[inline]
    fn probe_write_watch(&self) -> bool { crate::gpu::tune::ww_probe() }

    #[inline]
    fn repaged_check_first(&self) -> bool { crate::gpu::record_opts::repaged_load() }

    fn wait_private_copy(&self, base: u64, len: u64) -> Option<u64> {
        let backend = crate::gpu::backend::active();
        let pending = backend.pending_writer(gpu_backend::GuestRange { start: base, size: len })?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        for &ticket in pending.tickets() {
            if backend.wait(ticket, deadline.saturating_duration_since(std::time::Instant::now())) != gpu_backend::WaitResult::Complete {
                return Some(ticket.seq);
            }
        }
        None
    }

    type Timer = crate::gpu::record_opts::Timer;

    #[inline]
    fn timer_start(&self) -> Self::Timer { crate::gpu::record_opts::Timer::start() }

    #[inline]
    fn timer_elapsed(&self, timer: &Self::Timer) -> std::time::Duration { timer.elapsed() }

    #[inline]
    fn placement_probe_start(&self) -> Option<std::time::Instant> {
        (crate::gpu::fe2::slow_place_us() != 0).then(std::time::Instant::now)
    }

    #[inline]
    fn placement_probe_end(&self, started: Option<std::time::Instant>) {
        crate::gpu::fe2::probe_ns(crate::gpu::fe2::P_MEMLOCK_NS, started);
    }

    #[inline]
    fn traced(&self, start: u64, end: u64) -> Option<u64> { crate::gpu::fe2::traced(start, end) }

    fn trace_event(&self, page: u64, message: &str) { crate::gpu::fe2::trace_event(page, message); }

    fn note_memory_hitch(&self, started: std::time::Instant, message: impl FnOnce() -> String) {
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Mirror, started, message);
    }

    fn note_reader_wait(&self, us: u64, at: &'static std::panic::Location<'static>) {
        crate::gpu::timeline::span_ago(us, || format!("wait: guest readers ({}:{})", at.file().rsplit('/').next().unwrap_or(""), at.line()));
    }

    fn log_memory(&self, level: MemoryLogLevel, message: std::fmt::Arguments<'_>) {
        match level {
            MemoryLogLevel::Info => crate::info!("{message}"),
            MemoryLogLevel::Warn => crate::warn!("{message}"),
            MemoryLogLevel::Error => crate::error!("{message}"),
        }
    }

    fn prepare_kernel_io(&self, base: u64, len: u64, into_guest: bool) {
        crate::platform::file_hooks::prepare_kernel_io(base, len, into_guest);
    }

    fn note_kernel_read(&self, base: u64, len: u64, offset: u64, result: &std::io::Result<usize>, what: &dyn Fn() -> String) {
        crate::platform::file_hooks::note_kernel_read(base, len, offset, result, what);
    }

    fn describe_host(&self, base: u64, len: u64) -> String { crate::mem::describe_host(base, len) }

    fn log_device_memory(&self) {
        if crate::gpu::hal::ready() {
            crate::info!("{}", crate::gpu::hal::memory_status_lines()[3]);
        }
    }

    fn view_census(&self) -> String { crate::pagetrack::view_census() }
    fn describe_tracking(&self, base: u64, len: u64) -> String { crate::pagetrack::describe(base, len) }

    fn mapped(&self, event: MapEvent<'_>) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Mapped(event.into()));
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
        crate::platform::write_watch::mapped(event.mapping.start, event.mapping.size, event.backing);
        crate::gpu::backend::on_backend!(b => gpu_backend::Backend::mapped(b, &backend_mapping(event)));
    }

    fn unmapping(&self, event: MapEvent<'_>) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Unmapping(event.into()));
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
        crate::platform::write_watch::unmapping(event.mapping.start, event.mapping.size);
        crate::gpu::backend::on_backend!(b => gpu_backend::Backend::unmapping(b, &gpu_backend::UnmapEvent { mapping: backend_mapping(event) }));
    }

    fn unmapped(&self, event: UnmapEvent) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Unmapped(event));
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
        crate::platform::write_watch::unmapped();
        on_memory!(b => b.unmapped(range(event.start, event.end - event.start)));
    }

    fn protected(&self, event: MapEvent<'_>, old_prot: u32) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Protected(event.into(), old_prot));
        let v = event.mapping;
        if opens_direct(v.kind, old_prot, v.prot) {
            crate::gpu::backend::active().mapped(&backend_mapping(event));
        }
    }
}

/// Whether a protection change gives direct memory mapped without access its first: from then on
/// the GPU's table has to lead to it, as `map` sees to for memory mapped with access.
pub(crate) fn opens_direct(kind: VmaKind, old: u32, new: u32) -> bool {
    kind == VmaKind::Direct && old == 0 && new != 0
}

#[cfg(test)]
mod backend_event_tests {
    use super::*;
    use gpu_backend::{Backing, GuestRange, MappingKind};
    use crate::sections::Sec;

    #[test]
    fn backend_mapping_retains_old_identity() {
        for (kind, backend_kind, backing, expected_backing) in [
            (VmaKind::Reserved, MappingKind::Reserved, None, None),
            (VmaKind::Direct, MappingKind::Direct, Some((Sec::Dmem, 0x4000)), Some((Backing::Direct, 0x4000))),
            (VmaKind::Flexible, MappingKind::Flexible, Some((Sec::Anon, 0x8000)), Some((Backing::Anonymous, 0x8000))),
            (VmaKind::Module, MappingKind::Module, None, None),
            (VmaKind::Internal, MappingKind::Internal, None, None),
        ] {
            let old = Vma {
                start: 0x3_0000_0000, size: 0x4000, kind, prot: 3, phys: 0x4000,
                mtype: 7, name: "old backing".into(), slots: 0, off: 0x8000, born: 10,
            };
            let stamp = EventStamp { seq: 19, generation: 23 };
            let event = backend_mapping(MapEvent { stamp, mapping: &old, backing });
            assert_eq!(event.range, GuestRange { start: old.start, size: old.size });
            assert_eq!((event.seq, event.generation), (stamp.seq, stamp.generation));
            assert_eq!(event.kind, backend_kind);
            assert_eq!((event.protection, event.memory_type, event.physical, event.section_offset), (old.prot, old.mtype, old.phys, old.off));
            assert_eq!(event.backing, expected_backing);
            assert_eq!(event.name, old.name);
        }
    }
}
