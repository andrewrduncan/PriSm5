//! Runtime's implementation of the platform guest-memory observer. GPU retirement and
//! tracking stay here during M3(b), so host mapping operations can move behind the platform
//! interface while existing backend callbacks retain their behavior.
use ::platform::guestmem::{ChangeKind, MapEvent, MemoryLogLevel, UnmapEvent, VmObserver, Vma, VmaKind};
use parking_lot::Mutex;
#[cfg(test)]
use ::platform::guestmem::EventStamp;

pub struct RuntimeVmObserver;
pub(crate) static VM_OBSERVER: RuntimeVmObserver = RuntimeVmObserver;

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
    type ChangeGuard = crate::gpu::resident::RemapGuard;
    #[cfg(windows)]
    type ChangeGuard = parking_lot::RwLockWriteGuard<'static, ()>;

    fn track_remapped(&self, base: u64, len: u64, kind: ChangeKind) {
        let kind = match kind {
            ChangeKind::Commit => crate::gpu::track::REMAP_COMMIT,
            ChangeKind::Decommit => crate::gpu::track::REMAP_DECOMMIT,
            ChangeKind::Protect => crate::gpu::track::REMAP_PROTECT,
        };
        crate::gpu::track::remapped(base, len, kind);
    }

    #[track_caller]
    fn changing(&self, base: u64, len: u64) -> Self::ChangeGuard {
        crate::gpu::resident::remap_guard_for(base, len)
    }

    fn settled(&self, base: u64, len: u64) {
        crate::gpu::resident::settled(base, len);
    }

    fn import_in_use(&self, base: u64, len: u64) -> bool {
        crate::gpu::imports_may_cover(base, len)
    }

    fn before_map_reuse(&self, base: u64, len: u64, direct: bool, off: u64) {
        mapped_over_gpu_writes(base, len, direct, off);
    }

    fn before_host_access(&self, base: u64, len: u64) {
        crate::gpu::resident::release_range(base, len);
    }

    fn release_held(&self, base: u64, len: u64) {
        crate::gpu::fe2::c4_release_sync(base, len, false);
    }

    fn drop_held(&self, base: u64, len: u64) {
        crate::gpu::fe2::c4_drop_sync(base, len);
    }

    fn disarm_hosted(&self, base: u64, len: u64) {
        crate::hosted::disarm(base, len);
    }

    fn hosted_armed(&self, page: u64) -> bool {
        crate::hosted::armed(page)
    }

    fn recover_kernel_io(&self, base: u64, len: u64, into_guest: bool) {
        if into_guest {
            crate::gpu::resident::disarm_for_host(base, len);
        }
        crate::hostcensus::release(base, len);
        self.release_held(base, len);
        self.disarm_hosted(base, len);
    }

    fn take_written(&self, base: u64, len: u64, out: &mut Vec<u64>) -> Option<()> {
        crate::gpu::resident::take_written(base, len, out)
    }

    fn host_wrote_pages(&self, pages: &[u64]) {
        crate::gpu::zk::cpu_written(pages);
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
        let seq = crate::gpu::exec::pending_writes(base, len)?;
        (!crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_secs(2))).then_some(seq)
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

    fn view_census(&self) -> String { crate::gpu::resident::view_census() }
    fn describe_tracking(&self, base: u64, len: u64) -> String { crate::gpu::resident::describe(base, len) }

    fn mapped(&self, event: MapEvent<'_>) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Mapped(event.into()));
        #[cfg(target_os = "linux")]
        crate::native_vm::mapped(&event);
        let v = event.mapping;
        if v.kind == VmaKind::Direct && v.prot != 0 {
            crate::gpu::dmempool::mapped(v.start, v.size, v.phys);
        }
    }

    fn unmapping(&self, event: MapEvent<'_>) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Unmapping(event.into()));
        #[cfg(target_os = "linux")]
        crate::native_vm::unmapping(&event);
        let v = event.mapping;
        if matches!(v.kind, VmaKind::Direct | VmaKind::Flexible) {
            unmapped_with_gpu_writes(v);
        }
    }

    fn unmapped(&self, event: UnmapEvent) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Unmapped(event));
        crate::gpu::dmempool::unmapped(event.start, event.end);
    }

    fn protected(&self, event: MapEvent<'_>, old_prot: u32) {
        #[cfg(test)]
        record_mapping_event(|| RecordedEvent::Protected(event.into(), old_prot));
        let v = event.mapping;
        if opens_direct(v.kind, old_prot, v.prot) {
            crate::gpu::dmempool::mapped(v.start, v.size, v.phys);
        }
    }
}

/// Whether a protection change gives direct memory mapped without access its first: from then on
/// the GPU's table has to lead to it, as `map` sees to for memory mapped with access.
pub(crate) fn opens_direct(kind: VmaKind, old: u32, new: u32) -> bool {
    kind == VmaKind::Direct && old == 0 && new != 0
}


/// Guest mappings unmapped while unfinished GPU work writes them: their
/// physical pages (section offset) and the batch: with section-backed memory
/// those writes land in the pages wherever they are mapped next
/// (`section_commit` waits for the batch with `DS_PHYS_WAIT=1`). Counts:
/// [unmapped with writes pending, of them direct, mapped again while
/// pending, waits that ended in time].
static PENDING_REUSE: Mutex<Vec<(bool, u64, u64, u64, u64)>> = Mutex::new(Vec::new());
pub static PENDING_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn phys_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::mem::env_is("DS_PHYS_WAIT", "1"))
}

fn unmapped_with_gpu_writes(v: &Vma) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(seq) = crate::gpu::exec::pending_writes(v.start, v.size) else { return };
    let direct = v.kind == VmaKind::Direct;
    let n = PENDING_STATS[0].fetch_add(1, Relaxed);
    if direct {
        PENDING_STATS[1].fetch_add(1, Relaxed);
    }
    if n < 16 {
        crate::info!(
            "mem: {:?} {:#x}+{:#x} '{}' unmapped while batch {seq} (completed up to {}) writes it",
            v.kind,
            v.start,
            v.size,
            v.name,
            crate::gpu::exec::completed_seq()
        );
    }
    if crate::sections::on() {
        let off = if direct { v.phys } else { v.off };
        let mut g = PENDING_REUSE.lock();
        let done = crate::gpu::exec::completed_seq();
        g.retain(|e| e.3 > done);
        if g.len() < 4096 {
            g.push((direct, off, v.size, seq, v.start));
        }
    }
}

/// A new mapping of section pages [off, off+size) (`direct`: direct memory,
/// else anonymous): GPU work still writing them through an earlier mapping
/// is counted, and waited for with `DS_PHYS_WAIT=1` (at most 250 ms).
fn mapped_over_gpu_writes(addr: u64, size: u64, direct: bool, off: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let hit = {
        let mut g = PENDING_REUSE.lock();
        if g.is_empty() {
            return;
        }
        let done = crate::gpu::exec::completed_seq();
        g.retain(|e| e.3 > done);
        g.iter().filter(|e| e.0 == direct && e.1 < off + size && off < e.1 + e.2).max_by_key(|e| e.3).copied()
    };
    let Some((_, o, n, seq, va)) = hit else { return };
    let k = PENDING_STATS[2].fetch_add(1, Relaxed);
    let waited = phys_wait() && crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(250));
    if waited {
        PENDING_STATS[3].fetch_add(1, Relaxed);
    }
    if k < 16 {
        crate::info!(
            "mem: {} {off:#x}+{size:#x} mapped at {addr:#x} while batch {seq} still writes {o:#x}+{n:#x} through its previous mapping at {va:#x}{}",
            if direct { "direct memory" } else { "anonymous memory" },
            if phys_wait() { if waited { " (waited for it)" } else { " (wait timed out)" } } else { "" }
        );
    }
}
