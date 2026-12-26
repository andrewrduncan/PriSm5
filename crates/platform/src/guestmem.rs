//! Guest address space and physical memory geometry.
pub const GUEST_BASE: u64 = 0x3_0000_0000; // 12 GiB
/// 8.5 TiB: the title's own mappings and ours end at `FIXED_AMM_BASE`; the system's fixed AMM area
/// lies above them.
pub const GUEST_END: u64 = 0x880_0000_0000;
/// The console's AMM area, [8, 8.5) TiB, at the same place in every process: titles map there at
/// built-in addresses without asking for the range (`sceAmprAmmGetVirtualAddressRanges`).
pub const FIXED_AMM_BASE: u64 = 0x800_0000_0000;
pub const DMEM_SIZE: u64 = 12800 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmaKind {
    Reserved,
    Direct,
    Flexible,
    Module,
    Internal,
}

#[derive(Clone, Debug)]
pub struct Vma {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: String,
    /// Section-backed memory (`sections`): the alias slots holding alias
    /// views of its pages that it references (bit per slot: the slot its
    /// mapping took, and slots `bridge_aliases` added) and, for memory other
    /// than direct, its offset in the anonymous section.
    pub slots: u8,
    pub off: u64,
    /// The flip it was mapped at (diagnostics; its pieces keep it).
    pub born: u64,
}

impl Vma {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }

    /// Whether this is a window other memory of the process held when the guest range was
    /// reserved: nothing is ever mapped in it, and unmapping leaves it in the map.
    pub fn host_hole(&self) -> bool {
        self.kind == VmaKind::Reserved && self.name == HOST_HOLE_NAME
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DmemBlock {
    pub size: u64,
    pub mtype: i32,
}

/// An ordered guest-memory notification. The generation is a diagnostic snapshot of the
/// mapping table's existing generation at delivery; stream order comes from `seq` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventStamp {
    pub seq: u64,
    pub generation: u64,
}

/// A mapping's guest range, protection, memory type and original backing identity. The
/// section/offset pair is present for section-backed memory; private views have no section.
#[derive(Clone, Copy, Debug)]
pub struct MapEvent<'a> {
    pub stamp: EventStamp,
    pub mapping: &'a Vma,
    pub backing: Option<(crate::sections::Sec, u64)>,
}

/// The committed unmap range, including holes. Each old mapping was delivered separately
/// through `unmapping` before its host view was released.
#[derive(Clone, Copy, Debug)]
pub struct UnmapEvent {
    pub stamp: EventStamp,
    pub start: u64,
    pub end: u64,
}

/// Why the host mapping's tracking state is changing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    Commit,
    Decommit,
    Protect,
}

/// Synchronous guest-memory observer for the R-equal M3(b) extraction. Mapping-event methods
/// are serialized by the existing table lock. They must not reacquire the table (including a
/// MappingRead guard), acquire the remap guard, recursively map/unmap, or wait on GPU work.
/// All successful events are delivered before the guest mapping operation returns. Maps are
/// delivered after VMA insertion and readability refresh, before the existing final generation
/// bump. Successful protection changes are delivered per VMA before the final readability refresh.
/// The current R-equal protection path can fail after changing its table protection and some host
/// pieces. It reports no committed event for the failed VMA, as before, and earlier successful
/// pieces retain their events. The native/two-phase implementation must resolve that partial
/// failure before publishing committed state; restoring the old table entry alone is insufficient.
pub trait VmObserver: Send + Sync {
    /// The runtime protection/remap guard. The associated type keeps the existing guard on the
    /// stack rather than allocating an erased guard on every mapping change.
    type ChangeGuard;

    /// Mark prior tracking state invalid at its existing call site, before a host change.
    fn track_remapped(&self, base: u64, len: u64, kind: ChangeKind);

    /// Enter the existing remap bracket, preserving the caller and its guard lifetime.
    /// The later two-phase VM implementation moves kernel mmap-lock work out of this bracket.
    #[track_caller]
    fn changing(&self, base: u64, len: u64) -> Self::ChangeGuard;

    /// Reset page states after the host change, before the change guard is released.
    /// This includes forgetting held write-back data and clearing hashes for the old mapping.
    fn settled(&self, base: u64, len: u64);

    /// Legacy Vulkan alias lifetime check. True while a host import prevents releasing it.
    fn import_in_use(&self, base: u64, len: u64) -> bool;
    /// `import_in_use` for the alias views of `slot` alone: an import made through another
    /// slot's views (the same guest range mapped again) does not hold this slot's.
    fn import_in_use_in(&self, base: u64, len: u64, slot: u8) -> bool {
        let _ = slot;
        self.import_in_use(base, len)
    }

    /// Legacy physical-reuse diagnostic before mapping section pages. DS_PHYS_WAIT can wait
    /// here under the table lock when explicitly enabled, independently of event delivery. Native memory
    /// will retire host resources through backend tickets instead.
    fn before_map_reuse(&self, base: u64, len: u64, direct: bool, off: u64);

    /// Resolve GPU-owned guest pages before the CPU accesses them. Unlike mapping-event
    /// delivery, this may require readback of already submitted writes.
    fn before_host_access(&self, base: u64, len: u64);

    /// Release or discard held write-back words at the existing protection-change boundaries.
    fn release_held(&self, base: u64, len: u64);
    fn drop_held(&self, base: u64, len: u64);

    fn disarm_hosted(&self, base: u64, len: u64);
    fn hosted_armed(&self, page: u64) -> bool;

    /// Repair protected/held pages after a kernel copy failed with a memory-access error.
    fn recover_kernel_io(&self, base: u64, len: u64, into_guest: bool);

    /// Take dirty pages from the runtime's current write-tracking implementation.
    fn take_written(&self, base: u64, len: u64, out: &mut Vec<u64>) -> Option<()>;

    /// Tell the backend which pages a CPU write-watch take found written.
    fn host_wrote_pages(&self, pages: &[u64]);
    fn force_hash_tracking(&self) -> bool;
    fn write_epoch(&self) -> u64;
    fn frame(&self) -> u64;

    // Runtime live tuning remains the source of these policies during the R-equal move.
    fn readability_map(&self) -> bool;
    fn mapping_range_cache(&self) -> bool;
    fn check_readability_map(&self) -> bool;
    fn note_readability_check(&self, base: u64, len: u64, map: bool, table: bool);
    fn probe_write_watch(&self) -> bool;
    fn repaged_check_first(&self) -> bool;

    /// Legacy mixed-view copy-out wait. Returns the batch that timed out, if any.
    /// This remains outside synchronous mapping-event delivery.
    fn wait_private_copy(&self, base: u64, len: u64) -> Option<u64>;

    type Timer;
    fn timer_start(&self) -> Self::Timer;
    fn timer_elapsed(&self, timer: &Self::Timer) -> std::time::Duration;
    fn placement_probe_start(&self) -> Option<std::time::Instant>;
    fn placement_probe_end(&self, started: Option<std::time::Instant>);
    fn traced(&self, start: u64, end: u64) -> Option<u64>;
    fn trace_event(&self, page: u64, message: &str);
    fn note_memory_hitch(&self, started: std::time::Instant, message: impl FnOnce() -> String);
    fn note_reader_wait(&self, us: u64, at: &'static std::panic::Location<'static>);
    fn log_device_memory(&self);
    fn log_memory(&self, level: MemoryLogLevel, message: std::fmt::Arguments<'_>);
    fn prepare_kernel_io(&self, base: u64, len: u64, into_guest: bool);
    fn note_kernel_read(&self, base: u64, len: u64, offset: u64, result: &std::io::Result<usize>, what: &dyn Fn() -> String);
    fn describe_host(&self, base: u64, len: u64) -> String;
    fn view_census(&self) -> String;
    fn describe_tracking(&self, base: u64, len: u64) -> String;

    fn mapped(&self, event: MapEvent<'_>);
    fn unmapping(&self, event: MapEvent<'_>);
    fn unmapped(&self, event: UnmapEvent);
    fn protected(&self, event: MapEvent<'_>, old_prot: u32);
}

pub const PAGE: u64 = 0x4000; // PS5 page size
pub const PROT_CPU_READ: u32 = 0x1;
pub const PROT_CPU_WRITE: u32 = 0x2;
pub const PROT_CPU_EXEC: u32 = 0x4;
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    NoSpace,
    Invalid,
    Busy,
    HostFailure(u32),
}

#[inline]
pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
#[inline]
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

#[inline]
pub fn win_prot(prot: u32) -> u32 {
    use crate::os::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_READ, PAGE_READWRITE, PAGE_READONLY, PAGE_NOACCESS};
    let cpu = prot & 7;
    let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
    let exec = cpu & PROT_CPU_EXEC != 0;
    let write = cpu & PROT_CPU_WRITE != 0 || gpu_rw;
    let read = cpu != 0 || gpu_rw;
    match (read, write, exec) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

/// Guest virtual and physical memory bookkeeping. The caller serializes mutations and
/// performs host mapping changes with the observer at the existing transaction boundaries.
pub struct MappingTable {
    // Runtime legacy inspectors and boot/test initialization still use these fields. Guest
    // mapping mutations must go through GuestMemory to emit events and refresh readability.
    pub vmas: std::collections::BTreeMap<u64, Vma>,
    pub dmem: std::collections::BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
}

impl MappingTable {
    pub const fn new() -> Self {
        Self { vmas: std::collections::BTreeMap::new(), dmem: std::collections::BTreeMap::new(), flexible_used: 0 }
    }

    /// Finds a free, aligned range of `size` bytes at or above `hint`.
    #[inline]
    pub fn find_free(&self, hint: u64, size: u64, align: u64, limit: u64) -> Option<u64> {
        let align = align.max(PAGE);
        let mut cand = align_up(hint, align);
        for (_, v) in self.vmas.range(..) {
            if v.end() <= cand {
                continue;
            }
            if v.start >= cand + size {
                break;
            }
            cand = align_up(v.end(), align);
        }
        if cand + size <= limit { Some(cand) } else { None }
    }

    /// The mappings overlapping [a, e), ascending.
    #[inline]
    pub fn vmas_over(&self, a: u64, e: u64) -> impl Iterator<Item = &Vma> {
        let first = self.find(a).map_or(a, |v| v.start);
        self.vmas.range(first..e.max(first)).map(|(_, v)| v)
    }

    #[inline]
    pub fn find(&self, addr: u64) -> Option<&Vma> {
        self.vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())
    }

    pub fn overlapping(&self, start: u64, end: u64) -> Vec<Vma> {
        let mut out = Vec::new();
        if let Some((_, v)) = self.vmas.range(..start).next_back() {
            if v.end() > start {
                out.push(v.clone());
            }
        }
        for (_, v) in self.vmas.range(start..end) {
            out.push(v.clone());
        }
        out
    }

    /// Maximal run of adjacent committed direct/flexible mappings containing
    /// `addr`: [start, end).
    #[inline]
    pub fn committed_span(&self, addr: u64) -> Option<(u64, u64)> {
        let usable = |v: &Vma| matches!(v.kind, VmaKind::Direct | VmaKind::Flexible);
        let v = self.find(addr).filter(|v| usable(v))?;
        let (mut start, mut end) = (v.start, v.end());
        while let Some(p) = self.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
            start = p.start;
        }
        while let Some(n) = self.vmas.get(&end).filter(|n| usable(n)) {
            end = n.end();
        }
        Some((start, end))
    }

    /// Whether [a, a + len) lies in mappings whose host pages are committed and readable.
    #[inline]
    pub fn host_readable(&self, a: u64, len: u64) -> bool {
        use crate::os::Win32::System::Memory::PAGE_NOACCESS;
        let end = a.saturating_add(len.max(1));
        let mut p = a;
        while p < end {
            match self.find(p) {
                Some(v) if v.kind != VmaKind::Reserved && win_prot(v.prot) != PAGE_NOACCESS => p = v.end(),
                _ => return false,
            }
        }
        true
    }

    pub fn dmem_used(&self) -> u64 {
        self.dmem.values().map(|b| b.size).sum()
    }

    /// Largest free direct-memory block within [start, end).
    pub fn dmem_largest_free(&self, start: u64, end: u64) -> (u64, u64) {
        let end = end.min(DMEM_SIZE);
        let mut best = (0u64, 0u64);
        let mut cursor = start;
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cursor {
                continue;
            }
            if s > cursor && s.min(end) > cursor {
                let len = s.min(end) - cursor;
                if len > best.1 {
                    best = (cursor, len);
                }
            }
            cursor = cursor.max(s + b.size);
            if cursor >= end {
                break;
            }
        }
        if end > cursor && end - cursor > best.1 {
            best = (cursor, end - cursor);
        }
        best
    }

    fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let align = align.max(PAGE);
        let end_limit = search_end.min(DMEM_SIZE);
        let mut cand = align_up(search_start, align);
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cand {
                continue;
            }
            if s >= cand + len {
                break;
            }
            cand = align_up(s + b.size, align);
        }
        if cand + len > end_limit {
            return None;
        }
        self.dmem.insert(cand, DmemBlock { size: len, mtype });
        Some(cand)
    }

    fn dmem_release(&mut self, start: u64, len: u64) -> Vec<(u64, u64)> {
        let end = start + len;
        let keys: Vec<u64> = self.dmem.range(..end).filter(|(s, b)| **s + b.size > start).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            if s < start {
                self.dmem.insert(s, DmemBlock { size: start - s, mtype: b.mtype });
            }
            if s + b.size > end {
                self.dmem.insert(end, DmemBlock { size: s + b.size - end, mtype: b.mtype });
            }
        }
        self.direct_release_ranges(start, len)
    }

    /// Virtual aliases of a physical range that dmem_release will unmap.
    /// A caller can use this before changing the table to retire GPU users.
    pub fn direct_release_ranges(&self, start: u64, len: u64) -> Vec<(u64, u64)> {
        let end = start + len;
        self.vmas.values()
            .filter(|v| v.kind == VmaKind::Direct && v.phys < end && start < v.phys + v.size)
            .map(|v| {
                let s = v.start + start.saturating_sub(v.phys);
                let e = v.start + (end.min(v.phys + v.size) - v.phys);
                (s, e)
            })
            .collect()
    }
}

/// Incremented whenever guest mappings or their protections change (inside
/// the MEM lock): per-thread caches of readable ranges are valid for one
/// value (`readable_span`).
pub static MAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The latest mapping changes: (generation it made, start, end), oldest
/// first. A thread's cached readable runs that no change since its
/// generation touched stay valid: the title's texture streaming remaps
/// 64 KiB pieces many times per second, and every change used to empty
/// every command processor's cache (`readable_span` was ~12% of the
/// graphics thread's busy samples, run 20261011-111123).
static CHANGES: parking_lot::RwLock<std::collections::VecDeque<(u64, u64, u64)>> = parking_lot::RwLock::new(std::collections::VecDeque::new());
pub const CHANGES_KEEP: usize = 256;

/// Notes a mapping change of [start, end) (inside the MEM lock).
pub fn bump_generation(start: u64, end: u64) -> u64 {
    let mut c = CHANGES.write();
    let generation = MAP_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    if c.len() >= CHANGES_KEEP {
        c.pop_front();
    }
    c.push_back((generation, start, end));
    drop(c);
    generation
}

/// Brings a thread's cached runs from generation `from` to `to`: drops the
/// runs a change in between touched; false when the changes are not all
/// known any more (the caller empties the cache).
pub fn revalidate(runs: &mut Vec<(u64, u64, bool)>, from: u64, to: u64) -> bool {
    if from == u64::MAX {
        return false;
    }
    // (Read by every recording thread after each change: shared, and only
    // the entries after `from`, newest first: generations rise along it.)
    let c = CHANGES.read();
    if c.front().is_none_or(|&(g, _, _)| g > from + 1) {
        return false;
    }
    for &(g, s, e) in c.iter().rev() {
        if g <= from {
            break;
        }
        if g <= to {
            runs.retain(|&(rs, re, _)| e <= rs || re <= s);
        }
    }
    true
}

/// Bulk readers of guest memory on our threads (texture uploads) hold this
/// shared while they check that pages are mapped and read them; decommits and
/// protection changes take it exclusively. A title thread unmapped a layer of
/// a streamed texture array during a level load while a queue thread
/// detiled it (fatal access violation, run 20261012-082109). Holders must not
/// take `MEM` (decommits hold it while they wait here): they check pages with
/// `os_readable`, or with the mapping table before taking this and
/// `table_view_held` after.
pub static GUEST_READERS: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

/// A holder of `GUEST_READERS`, or a wait to hold it alone, this long says so: everyone who
/// uploads from guest memory waits meanwhile (one frame waited 366 ms, 2026-12-25).
const LONG_HOLD_MS: u128 = 20;
static LONG_HOLDS_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_long_hold(observer: &impl VmObserver, what: std::fmt::Arguments<'_>) {
    if LONG_HOLDS_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
        observer.log_memory(MemoryLogLevel::Warn, format_args!("mem: guest memory's readers' lock: {what} (thread {})", std::thread::current().name().unwrap_or("?")));
    }
}

/// `GUEST_READERS` alone, for a mapping change of [addr, addr+size); said when the wait for it or
/// the hold was long.
pub(crate) struct ReadersOut<'a, O: VmObserver> {
    guard: Option<parking_lot::RwLockWriteGuard<'static, ()>>,
    observer: &'a O,
    what: (&'static str, u64, u64),
    waited: std::time::Duration,
    since: std::time::Instant,
}

pub(crate) fn readers_out<'a, O: VmObserver>(observer: &'a O, what: &'static str, addr: u64, size: u64) -> ReadersOut<'a, O> {
    let t = std::time::Instant::now();
    let guard = Some(GUEST_READERS.write());
    let since = std::time::Instant::now();
    ReadersOut { guard, observer, what: (what, addr, size), waited: since - t, since }
}

impl<O: VmObserver> Drop for ReadersOut<'_, O> {
    fn drop(&mut self) {
        // (Released first: nobody waits for the log.)
        self.guard = None;
        let (waited, held) = (self.waited, self.since.elapsed());
        if waited.as_millis() >= LONG_HOLD_MS || held.as_millis() >= LONG_HOLD_MS {
            let (what, addr, size) = self.what;
            note_long_hold(self.observer, format_args!("a {what} of {addr:#x}+{size:#x} waited {waited:.1?} for the readers and held it {held:.1?}"));
        }
    }
}

/// `DS_PROTECT_SAME=1` (default off; MAPPING-COST.md design 2): a guest protection change over
/// [start, end) that changes nothing (every mapping there has that protection already, and no
/// mapping crosses start or end, so nothing would be split) returns at once: no split, no
/// generation bump, no host protection call, no texture or watch marks. The guest sees the same:
/// the same protections, the same mapping bounds (queries), the same result (Ok; protect never
/// fails over a gap).
pub fn protect_same_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PROTECT_SAME").as_deref() == Ok("1"))
}

/// Protection changes looked at with `DS_PROTECT_SAME=1`, and those that changed nothing (returned
/// at once).
pub static PROTECT_SAME: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether protecting [start, end) with `prot` changes nothing in `vmas`: no mapping crosses start
/// or end (no split), and every mapping there other than a reserved window has protection `prot`.
/// A gap changes nothing either (protect passes over it).
pub fn protect_changes_nothing(vmas: &std::collections::BTreeMap<u64, Vma>, start: u64, end: u64, prot: u32) -> bool {
    let crosses = |a: u64| vmas.range(..a).next_back().is_some_and(|(_, v)| a > v.start && a < v.end());
    start < end && !crosses(start) && !crosses(end) && vmas.range(start..end).all(|(_, v)| v.kind == VmaKind::Reserved || v.prot == prot)
}

/// Every wait of a `guest_readers`/`guest_readers_recursive` caller behind an exclusive
/// holder (a decommit or protection change): [count, total us].
pub static GUEST_READER_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `GUEST_READERS` shared, its wait counted and put on the timeline.
#[track_caller]
#[inline]
pub fn guest_readers(note_wait: fn(u64, &'static std::panic::Location<'static>)) -> parking_lot::RwLockReadGuard<'static, ()> {
    if let Some(g) = GUEST_READERS.try_read() { return g; }
    guest_readers_slow(false, std::panic::Location::caller(), note_wait)
}

/// `guest_readers`, recursive (even while a writer waits).
#[track_caller]
#[inline]
pub fn guest_readers_recursive(note_wait: fn(u64, &'static std::panic::Location<'static>)) -> parking_lot::RwLockReadGuard<'static, ()> {
    if let Some(g) = GUEST_READERS.try_read_recursive() { return g; }
    guest_readers_slow(true, std::panic::Location::caller(), note_wait)
}

#[cold]
fn guest_readers_slow(recursive: bool, at: &'static std::panic::Location<'static>, note_wait: fn(u64, &'static std::panic::Location<'static>)) -> parking_lot::RwLockReadGuard<'static, ()> {
    use std::sync::atomic::Ordering::Relaxed;
    let t = std::time::Instant::now();
    let g = if recursive { GUEST_READERS.read_recursive() } else { GUEST_READERS.read() };
    let us = t.elapsed().as_micros() as u64;
    GUEST_READER_WAITS[0].fetch_add(1, Relaxed);
    GUEST_READER_WAITS[1].fetch_add(us, Relaxed);
    if us >= 20 {
        note_wait(us, at);
    }
    g
}

/// Whether a view of the mapping table taken at generation `g0` (`MAP_GEN`
/// read before the table checks) still holds now that `GUEST_READERS` is
/// held: no mapping or protection change since. Unmaps and protection
/// changes move the generation before they change pages, and wait for the
/// readers, so ranges the table showed readable stay readable while the
/// lock is held. (`VirtualQuery` sizes its region by walking page tables:
/// thousands of checks per streamed texture array cost 0.5-0.6 s.)
#[inline]
pub fn table_view_held(g0: u64) -> bool {
    MAP_GEN.load(std::sync::atomic::Ordering::SeqCst) == g0
}

/// `table_view_held` for one range: no mapping or protection change since generation `g0`
/// touched guest [start, end) (the latest changes are kept, `CHANGES`; when they no longer
/// reach back to `g0`, as `table_view_held`). A change elsewhere leaves the range's table view
/// and import windows as they were: arrivals map and unmap memory many times a second, and
/// textures uploaded meanwhile (the 1-1 arrival's 138 and 184 MB arrays) fell back to the CPU's
/// detiling on the recording threads (2026-11-21).
#[inline]
pub fn table_view_held_for(g0: u64, start: u64, end: u64) -> bool {
    if MAP_GEN.load(std::sync::atomic::Ordering::SeqCst) == g0 {
        return true;
    }
    let c = CHANGES.read();
    // (Every change after g0 still listed: generations rise by one along the list.)
    if c.front().is_none_or(|&(g, _, _)| g > g0 + 1) {
        return false;
    }
    !c.iter().rev().take_while(|&&(g, _, _)| g > g0).any(|&(_, s, e)| s < end && start < e)
}

/// Name of reserved ranges occupied by the host before guest address-space setup.
pub const HOST_HOLE_NAME: &str = "held by the host at the start";

#[derive(Clone, Copy)]
pub struct MapRequest<'a> {
    pub addr: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: &'a str,
}

/// Host operations used by the shared guest-memory transactions. The runtime supplies its
/// current legacy implementation during M3(c); a native Linux implementation can later replace
/// those operations while keeping the same mapping table, event order and reader gates.
/// Hooks run under the mapping table lock and retain the old remap/host call ordering.
pub trait GuestMemoryHooks {
    type Observer: VmObserver;
    fn observer(&self) -> &Self::Observer;
    fn section_backed(&self, kind: VmaKind) -> bool;
    fn split_host_mapping(&self, v: &Vma, addr: u64, why: usize);
    fn trace_map(&self, op: &str, start: u64, end: u64, detail: std::fmt::Arguments<'_>);
    fn note_unmap(&self, table: &MappingTable, op: &'static str, start: u64, end: u64);
    fn before_replacement(&self, request: MapRequest<'_>, existing: &[Vma]);
    fn commit_host_mapping(&self, request: MapRequest<'_>) -> Result<(u8, u64), MemError>;
    fn note_committed_mapping(&self, table: &MappingTable, request: MapRequest<'_>);
    fn release_host_mapping(&self, v: &Vma);
    fn protect_host_mapping(&self, base: u64, len: u64, prot: u32) -> Result<(), MemError>;
    fn physical_allocated(&self, start: u64, len: u64);
    fn physical_released(&self, start: u64, len: u64);
}

#[derive(Default)]
struct SectionSpans {
    // Sorted by physical start. The prefix end also covers ranges starting
    // earlier that enclose one or more later entries.
    spans: Vec<(u64, u64, u64)>, // offset, end, guest VA
    prefix_end: Vec<u64>,
    overflow: bool,
}

impl SectionSpans {
    fn finish(&mut self) {
        self.spans.sort_unstable();
        let mut end = 0;
        self.prefix_end.extend(self.spans.iter().map(|&(_, span_end, _)| {
            end = end.max(span_end);
            end
        }));
    }

    fn unique(&self, offset: u64, end: u64, expected: u64) -> bool {
        if self.overflow {
            return false;
        }
        let first = self.prefix_end.partition_point(|&prefix| prefix <= offset);
        self.spans[first..].iter().take_while(|&&(start, _, _)| start < end).all(|&(start, span_end, va)| {
            let overlap = offset.max(start);
            overlap >= end.min(span_end) || va + (overlap - start) == expected + (overlap - offset)
        })
    }
}

fn section_index(section: crate::sections::Sec) -> usize {
    match section {
        crate::sections::Sec::Dmem => 0,
        crate::sections::Sec::Anon => 1,
    }
}

/// Guest-memory mapping manager. The caller owns the existing serialized mapping lock.
/// Host operations and observer implementations are typed to avoid dispatch or heap allocation
/// on each mapping query or protection/remap guard.
pub struct GuestMemory<H: GuestMemoryHooks> {
    table: MappingTable,
    hooks: H,
    internal_cursor: u64,
    observer_seq: u64,
    section_spans: std::sync::OnceLock<[SectionSpans; 2]>,
    building_section_spans: parking_lot::Mutex<()>,
}

impl<H: GuestMemoryHooks> GuestMemory<H> {
    pub const fn new(internal_cursor: u64, hooks: H) -> Self {
        Self {
            table: MappingTable::new(),
            hooks,
            internal_cursor,
            observer_seq: 0,
            section_spans: std::sync::OnceLock::new(),
            building_section_spans: parking_lot::Mutex::new(()),
        }
    }

    pub fn observer_sequence(&self) -> u64 { self.observer_seq }

    /// Physical section spans of the entire guest interval, in VA order. A gap, reservation
    /// or private mapping makes the entire lookup fail. Adjacent contiguous backing coalesces.
    /// A zero-length interval returns an empty vector.
    /// The caller must keep the mapping lock or independently retain the backing before use.
    pub fn phys_run(&self, base: u64, len: u64) -> Option<Vec<(crate::sections::Sec, u64, u64)>> {
        let end = base.checked_add(len)?;
        let mut at = base;
        let mut runs: Vec<(crate::sections::Sec, u64, u64)> = Vec::new();
        while at < end {
            let v = self.table.find(at)?;
            let (sec, off) = section_backing(&self.hooks, v)?;
            let off = off.checked_add(at - v.start)?;
            let count = v.end().min(end) - at;
            if let Some(last) = runs.last_mut().filter(|last| last.0 == sec && last.1.checked_add(last.2) == Some(off)) {
                last.2 += count;
            } else {
                runs.push((sec, off, count));
            }
            at += count;
        }
        Some(runs)
    }

    /// Every byte has section backing and is reachable at only its given VA.
    /// Even an alias inside the requested interval invalidates this proof.
    pub fn has_unique_section_backing(&self, base: u64, len: u64) -> bool {
        let Some(runs) = self.phys_run(base, len) else { return false; };
        if runs.is_empty() {
            return true;
        }
        let index = self.section_spans.get().or_else(|| {
            let _build = self.building_section_spans.try_lock()?;
            Some(self.section_spans.get_or_init(|| {
                let mut index: [SectionSpans; 2] = Default::default();
                for mapping in self.table.vmas.values() {
                    let Some((section, offset)) = section_backing(&self.hooks, mapping) else { continue };
                    let spans = &mut index[section_index(section)];
                    if let Some(end) = offset.checked_add(mapping.size) {
                        spans.spans.push((offset, end, mapping.start));
                    } else {
                        spans.overflow = true;
                    }
                }
                index.iter_mut().for_each(SectionSpans::finish);
                index
            }))
        });
        let mut expected = base;
        for (section, offset, size) in runs {
            let Some(end) = offset.checked_add(size) else { return false; };
            if let Some(index) = index {
                if !index[section_index(section)].unique(offset, end, expected) { return false; }
            } else {
                // Another reader is building the index. Do the original check
                // against the live table without waiting for that reader.
                for mapping in self.table.vmas.values() {
                    let Some((other, backing)) = section_backing(&self.hooks, mapping) else { continue; };
                    if section != other { continue; }
                    let Some(backing_end) = backing.checked_add(mapping.size) else { return false; };
                    let start = offset.max(backing);
                    if start < end.min(backing_end) && mapping.start + (start - backing) != expected + (start - offset) {
                        return false;
                    }
                }
            }
            expected += size;
        }
        true
    }

    pub fn rg_update(&self, start: u64, end: u64) {
        crate::readability::update(&self.table, start, end);
    }
}

impl<H: GuestMemoryHooks> std::ops::Deref for GuestMemory<H> {
    type Target = MappingTable;
    #[inline]
    fn deref(&self) -> &Self::Target { &self.table }
}

impl<H: GuestMemoryHooks> std::ops::DerefMut for GuestMemory<H> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // Bootstrap and legacy code can still change the table directly.
        self.section_spans.take();
        &mut self.table
    }
}

pub fn bump_with_observer(observer: &impl VmObserver, start: u64, end: u64) {
    let generation = bump_generation(start, end);
    if let Some(p) = observer.traced(start, end) {
        observer.trace_event(p, &format!("a mapping change over it: {start:#x}..{end:#x} (generation {generation})"));
    }
}

fn observer_stamp(seq: &mut u64) -> EventStamp {
    *seq += 1;
    EventStamp {
        seq: *seq,
        // Snapshot at the existing notification point, under the table lock. The generation
        // bumps remain where readers depend on them; stream order comes solely from seq.
        generation: MAP_GEN.load(std::sync::atomic::Ordering::Relaxed),
    }
}

fn section_backing(hooks: &impl GuestMemoryHooks, v: &Vma) -> Option<(crate::sections::Sec, u64)> {
    use crate::sections::Sec;
    if !hooks.section_backed(v.kind) {
        return None;
    }
    Some(if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) })
}

fn observer_map_event<'a>(seq: &mut u64, hooks: &impl GuestMemoryHooks, v: &'a Vma) -> MapEvent<'a> {
    MapEvent { stamp: observer_stamp(seq), mapping: v, backing: section_backing(hooks, v) }
}

impl<H: GuestMemoryHooks> GuestMemory<H> {
    /// Ensures a VMA boundary exists at `addr`.
    fn split_at(&mut self, addr: u64, why: usize) {
        let Some(v) = self.vmas.range(..addr).next_back().map(|(_, v)| v.clone()) else { return };
        if addr > v.start && addr < v.end() {
            self.hooks.split_host_mapping(&v, addr, why);
            let mut lo = v.clone();
            lo.size = addr - v.start;
            let mut hi = v;
            hi.size = hi.end() - addr;
            if hi.kind == VmaKind::Direct {
                hi.phys += lo.size;
            } else {
                hi.off += lo.size;
            }
            hi.start = addr;
            self.section_spans.take();
            self.table.vmas.insert(lo.start, lo);
            self.table.vmas.insert(hi.start, hi);
        }
    }

    /// Removes mappings in [start, end), decommitting host pages. Reserved ranges
    /// are left reserved only if `keep_reserved`.
    pub fn unmap_range(&mut self, start: u64, end: u64) {
        self.unmap_range_for(start, end, crate::sections::SPLIT_UNMAP);
    }

    /// `unmap_range`; `why` names the cause of view splits (diagnostics).
    fn unmap_range_for(&mut self, start: u64, end: u64, why: usize) {
        self.hooks.trace_map("unmap", start, end, format_args!(""));
        self.hooks.note_unmap(&self.table, "unmap", start, end);
        crate::readability::rg_clear(start, end);
        bump_with_observer(self.hooks.observer(), start, end);
        self.split_at(start, why);
        self.split_at(end, why);
        // (A window the host kept stays in the map whatever is unmapped over it: without its entry
        // the next search for room would hand it out.)
        let keys: Vec<u64> = self.vmas.range(start..end).filter(|(_, v)| !v.host_hole()).map(|(k, _)| *k).collect();
        self.section_spans.take();
        for k in keys {
            let v = self.table.vmas.remove(&k).unwrap();
            self.hooks.observer().unmapping(observer_map_event(&mut self.observer_seq, &self.hooks, &v));
            self.hooks.release_host_mapping(&v);
            if v.kind == VmaKind::Flexible {
                self.table.flexible_used = self.table.flexible_used.saturating_sub(v.size);
            }
        }
        self.rg_update(start, end);
        self.hooks.observer().unmapped(UnmapEvent { stamp: observer_stamp(&mut self.observer_seq), start, end });
    }

    /// Maps [addr, addr+size). For fixed mappings any existing mapping there is replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &mut self,
        addr: u64,
        size: u64,
        kind: VmaKind,
        prot: u32,
        phys: u64,
        mtype: i32,
        name: &str,
    ) -> Result<u64, MemError> {
        if addr < GUEST_BASE || addr + size > GUEST_END || size == 0 {
            return Err(MemError::Invalid);
        }
        let existing = self.overlapping(addr, addr + size);
        // (A window other memory of the process held at the start is never mapped over: its
        // window cannot be made, `mixed_make`; the review of 2026-11-25 night.)
        if existing.iter().any(Vma::host_hole) {
            return Err(MemError::Busy);
        }
        let request = MapRequest { addr, size, kind, prot, phys, mtype, name };
        self.hooks.before_replacement(request, &existing);
        if !existing.is_empty() {
            self.unmap_range_for(addr, addr + size, crate::sections::SPLIT_MAP_OVER);
        }
        let (slots, off) = self.hooks.commit_host_mapping(request)?;
        self.hooks.note_committed_mapping(&self.table, request);
        if kind == VmaKind::Flexible {
            self.table.flexible_used += size;
        }
        self.section_spans.take();
        self.table.vmas.insert(addr, Vma { start: addr, size, kind, prot, phys, mtype, name: name.to_string(), slots, off, born: self.hooks.observer().frame() });
        self.rg_update(addr, addr + size);
        let v = self.table.vmas.get(&addr).expect("mapping just inserted");
        self.hooks.observer().mapped(observer_map_event(&mut self.observer_seq, &self.hooks, v));
        bump_with_observer(self.hooks.observer(), addr, addr + size);
        self.hooks.trace_map("map", addr, addr + size, format_args!("{kind:?} prot {prot:#x} phys {phys:#x} '{name}'"));
        Ok(addr)
    }

    pub fn protect(&mut self, start: u64, end: u64, prot: u32) -> Result<(), MemError> {
        self.hooks.trace_map("protect", start, end, format_args!("prot {prot:#x}"));
        // (`DS_PROTECT_SAME=1`: a protection change that changes nothing does nothing.)
        if protect_same_on() {
            PROTECT_SAME[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if protect_changes_nothing(&self.table.vmas, start, end, prot) {
                PROTECT_SAME[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(());
            }
        }
        if prot & 7 == 0 {
            self.hooks.note_unmap(&self.table, "protect none", start, end);
        }
        self.split_at(start, crate::sections::SPLIT_PROTECT);
        self.split_at(end, crate::sections::SPLIT_PROTECT);
        crate::readability::rg_clear(start, end);
        // Before the pages change too: a bulk reader that checked the table
        // before taking `GUEST_READERS` sees the generation move
        // (`table_view_held`).
        bump_with_observer(self.hooks.observer(), start, end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.table.vmas.get_mut(&k).unwrap();
            if v.kind == VmaKind::Reserved {
                continue;
            }
            let old_prot = v.prot;
            v.prot = prot;
            self.hooks.protect_host_mapping(v.start, v.size, prot)?;
            // (Mapped without access, it has no entries in the guest page table yet.)
            self.hooks.observer().protected(observer_map_event(&mut self.observer_seq, &self.hooks, v), old_prot);
        }
        self.rg_update(start, end);
        bump_with_observer(self.hooks.observer(), start, end);
        Ok(())
    }

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let cand = self.table.dmem_allocate(search_start, search_end, len, align, mtype)?;
        self.hooks.physical_allocated(cand, len);
        Some(cand)
    }

    pub fn dmem_release(&mut self, start: u64, len: u64) {
        let vas = self.table.dmem_release(start, len);
        for (s, e) in vas {
            self.unmap_range(s, e);
        }
        self.hooks.physical_released(start, len);
    }

    /// Allocates runtime-owned guest-visible memory (stub code, HLE data objects).
    pub fn alloc_internal(&mut self, size: u64, prot: u32, name: &str) -> Result<u64, MemError> {
        let size = align_up(size, PAGE);
        let addr = self.find_free(self.internal_cursor, size, PAGE, FIXED_AMM_BASE).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }
}

/// Diagnostic severity for platform memory operations, delivered through the runtime's logger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryLogLevel { Info, Warn, Error }

/// Guest ranges whose host pages were committed or decommitted since the
/// GPU executor last looked: its imports of guest memory pin the pages they
/// were made with, so an import over a range that was remapped (even with
/// identical bounds, as the title's sceKernelBatchMap streaming does) is stale.
static REPAGED: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
static REPAGED_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Every repaged range with its sequence, the last `REPAGE_LOG` of them (`repaged_since`).
static REPAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPAGE_RING: parking_lot::Mutex<std::collections::VecDeque<(u64, u64, u64)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
const REPAGE_LOG: usize = 8192;

/// The repage sequence now (`repaged_since`).
pub fn repage_seq() -> u64 {
    REPAGE_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether guest [lo, hi) had pages committed or decommitted after repage sequence `since`
/// (true too when the log no longer reaches back that far). For the GPU's write-backs stored by
/// the CPU after their batch (`gpu::fe2::release_unimported`): a page remapped meanwhile is
/// another page.
pub fn repaged_since(lo: u64, hi: u64, since: u64) -> bool {
    let r = REPAGE_RING.lock();
    if REPAGE_SEQ.load(std::sync::atomic::Ordering::Acquire) <= since {
        return false;
    }
    if r.front().is_none_or(|&(first, _, _)| first > since + 1) {
        return true;
    }
    r.iter().rev().take_while(|e| e.0 > since).any(|&(_, a, b)| a < hi && lo < b)
}

pub fn repaged(addr: u64, size: u64) {
    {
        let mut ring = REPAGE_RING.lock();
        let seq = REPAGE_SEQ.load(std::sync::atomic::Ordering::Relaxed) + 1;
        if ring.len() >= REPAGE_LOG {
            ring.pop_front();
        }
        ring.push_back((seq, addr, addr + size));
        REPAGE_SEQ.store(seq, std::sync::atomic::Ordering::Release);
    }
    let mut r = REPAGED.lock();
    if r.len() >= 1024 {
        // Nobody collected them (no GPU work in between): one covering range.
        let (lo, hi) = r.iter().fold((addr, addr + size), |(a, b), &(s, e)| (a.min(s), b.max(e)));
        r.clear();
        r.push((lo, hi));
    } else {
        r.push((addr, addr + size));
    }
    REPAGED_PENDING.store(true, std::sync::atomic::Ordering::Release);
}

/// Takes the ranges whose pages changed since the last call ([start, end)).
pub fn take_repaged(check_first: bool) -> Vec<(u64, u64)> {
    // `DS_REC_REPAGED_LOAD=1`: a plain load first (every recorder's span lookup asks; the swap
    // wrote the shared flag's cache line each time, almost always false).
    if check_first && !REPAGED_PENDING.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    if !REPAGED_PENDING.swap(false, std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    std::mem::take(&mut *REPAGED.lock())
}

static COMMIT_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn section_commit(observer: &impl VmObserver, hooks: crate::sections::SectionHooks, addr: u64, size: u64, kind: VmaKind, prot: u32, phys: u64) -> Result<(u8, u64), MemError> {
    use crate::sections::{self as sec, Sec};
    observer.track_remapped(addr, size, ChangeKind::Commit);
    repaged(addr, size);
    let (which, off) = if kind == VmaKind::Direct { (Sec::Dmem, phys) } else { (Sec::Anon, sec::anon_alloc(size).ok_or(MemError::NoSpace)?) };
    observer.before_map_reuse(addr, size, which == Sec::Dmem, off);
    // The alias first, outside the mapping guard: it maps the same section bytes at another
    // address, which no take, check or arming covers, and nothing uses it before this
    // returns its slot. (Under the guard its mmap held every reader of the range 3-12 ms
    // more, waiting for the kernel's mm lock.)
    let t = std::time::Instant::now();
    let mut step = crate::memlock::begin();
    let alias = sec::map_alias(addr, size, which, off, hooks);
    let alias_us = t.elapsed().as_micros();
    crate::memlock::step(&mut step, "commit: alias");
    let _arm = observer.changing(addr, size);
    crate::memlock::step(&mut step, "commit: arming guard");
    let t0 = std::time::Instant::now();
    let z0 = sec::zeroed_bytes();
    if let Err(e) = sec::map_new_view(addr, size, which, off, win_prot(prot), hooks) {
        observer.log_memory(MemoryLogLevel::Warn, format_args!("mem: {e}"));
        if let Ok(slot) = alias {
            sec::alias_unref(addr, size, slot, |_, _, _| false);
        }
        if which == Sec::Anon {
            sec::anon_free(off, size);
        }
        return Err(MemError::HostFailure(0));
    }
    let t1 = std::time::Instant::now();
    crate::memlock::step(&mut step, "commit: view");
    let [iso, map, zero, protect] = sec::VIEW_PHASES.with(|p| p.get());
    let slots = match alias {
        Ok(s) => 1u8 << s,
        Err(e) => {
            observer.log_memory(MemoryLogLevel::Warn, format_args!("mem: {e} (the GPU cannot import it)"));
            0
        }
    };
    observer.settled(addr, size);
    crate::memlock::step(&mut step, "commit: settled");
    let total = t0.elapsed();
    if total.as_micros() >= 5_000 && COMMIT_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
        observer.log_memory(MemoryLogLevel::Info, format_args!("section commit {addr:#x}+{size:#x}: {} us under the mapping guard (view {} us: isolate {iso}, map {map}, zero {zero} for {} bytes, protect {protect}; settling {} us; the alias before it {alias_us} us)", total.as_micros(), (t1 - t0).as_micros(), sec::zeroed_bytes() - z0, t1.elapsed().as_micros()));
    }
    Ok((slots, if which == Sec::Anon { off } else { 0 }))
}

/// Unmaps the views of mapping `v` (`sections`): its guest view now, its
/// alias once nothing maps through it and no GPU import may use it.
pub fn section_release(observer: &impl VmObserver, v: &Vma) {
    observer.track_remapped(v.start, v.size, ChangeKind::Decommit);
    repaged(v.start, v.size);
    let mut t = crate::memlock::begin();
    {
        let _readers_out = readers_out(observer, "release", v.start, v.size);
        crate::memlock::step(&mut t, "release: readers out");
        let _arm = observer.changing(v.start, v.size);
        crate::memlock::step(&mut t, "release: arming guard");
        if let Err(e) = crate::sections::unmap_view(v.start) {
            observer.log_memory(MemoryLogLevel::Warn, format_args!("mem: {e}"));
        }
        crate::memlock::step(&mut t, "release: view");
        observer.settled(v.start, v.size);
        crate::memlock::step(&mut t, "release: settled");
    }
    let later = (v.start, v.size, v.slots, v.kind != VmaKind::Direct, v.off);
    if RELEASES_LATER.with(|d| d.0.get()) {
        RELEASES_LATER.with(|d| d.1.borrow_mut().push(later));
        crate::memlock::step(&mut t, "release: alias left for after the lock");
        return;
    }
    release_alias_and_pages(later, |a, n, s| observer.import_in_use_in(a, n, s));
    crate::memlock::step(&mut t, "release: alias");
}

/// A released mapping's alias references and anonymous pages (`section_release`).
fn release_alias_and_pages((start, size, slots, anon, off): (u64, u64, u8, bool, u64), imported: impl Fn(u64, u64, u8) -> bool) {
    for slot in 0..crate::sections::alias_slots() as u8 {
        if slots & (1 << slot) != 0 {
            crate::sections::alias_unref(start, size, slot, &imported);
        }
    }
    if anon {
        crate::sections::anon_free(off, size);
    }
}

thread_local! {
    /// Whether this thread's releases leave their aliases and anonymous pages for after the
    /// table's lock (`releases_after_the_lock`), and those left.
    static RELEASES_LATER: (std::cell::Cell<bool>, std::cell::RefCell<Vec<(u64, u64, u8, bool, u64)>>) = const { (std::cell::Cell::new(false), std::cell::RefCell::new(Vec::new())) };
}

/// Until the guard drops, this thread's mapping releases leave their alias references and
/// anonymous pages (`alias_unref`'s kernel call when a view has no reference left, `anon_free`)
/// for its drop: taken before the table's lock, it drops after it. GTA VI's streaming unmaps
/// held the lock 15.3 s of 150 s in those calls (mh1, 2026-12-20), every reader of the table
/// waiting. In the gap the range is already reserved in the table, so nothing maps or imports
/// through it; a commit meanwhile finds the old alias still referenced and takes another slot
/// (`alias_maps` checks what an alias maps); the anonymous pages come free a moment later.
/// `DS_RELEASE_IN_LOCK=1`: as before, inside the lock.
pub fn releases_after_the_lock(on: bool, imported: fn(u64, u64, u8) -> bool) -> ReleasesAfter {
    let outer = RELEASES_LATER.with(|d| d.0.replace(on || d.0.get()));
    ReleasesAfter { outer, imported }
}

pub struct ReleasesAfter {
    outer: bool,
    imported: fn(u64, u64, u8) -> bool,
}

impl Drop for ReleasesAfter {
    fn drop(&mut self) {
        RELEASES_LATER.with(|d| d.0.set(self.outer));
        if self.outer {
            return;
        }
        let list = RELEASES_LATER.with(|d| std::mem::take(&mut *d.1.borrow_mut()));
        for r in list {
            release_alias_and_pages(r, self.imported);
        }
    }
}

/// Splits the guest view of mapping `v` at `at` (`sections`): views cannot
/// be unmapped in part, so it is unmapped and mapped again as two views of
/// the same section pages (contents kept). Faults of other threads inside it
/// meanwhile wait (`sections::wait_split`); the residency's protections of its
/// pages are reset.
pub fn section_split(observer: &impl VmObserver, hooks: crate::sections::SectionHooks, elapsed_ms: fn() -> f64, splitting: fn(u64, u64), v: &Vma, at: u64, why: usize) {
    use crate::sections::{self as sec, Sec};
    // Linux can give each half a distinct release boundary while retaining
    // its actual pages, protections, write tracking and outstanding imports.
    #[cfg(unix)]
    if sec::try_split_in_place(v.start, at, v.end()) {
        return;
    }
    let (which, off) = if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) };
    observer.track_remapped(v.start, v.size, ChangeKind::Protect);
    let _readers_out = readers_out(observer, "split", v.start, v.size);
    let _arm = observer.changing(v.start, v.size);
    sec::split_begin(v.start, v.end(), why, elapsed_ms, splitting);
    let lo = at - v.start;
    let r = sec::unmap_view(v.start)
        .and_then(|_| sec::map_view(v.start, lo, which, off, win_prot(v.prot), hooks))
        .and_then(|_| sec::map_view(at, v.end() - at, which, off + lo, win_prot(v.prot), hooks));
    sec::split_end(splitting);
    observer.settled(v.start, v.size);
    if let Err(e) = r {
        observer.log_memory(MemoryLogLevel::Error, format_args!("mem: splitting the view {:#x}+{:#x} at {at:#x}: {e}", v.start, v.size));
    }
}

/// Windows' kernel-copy memory errors or Unix EFAULT (the guest-page fault handler cannot
/// service a kernel-mode copy directly).
pub fn is_memory_fault(e: &std::io::Error) -> bool {
    #[cfg(unix)]
    { e.raw_os_error() == Some(libc::EFAULT) }
    #[cfg(windows)]
    { matches!(e.raw_os_error(), Some(998 | 1784)) }
}

/// Keep a Linux section split/decommit from replacing the kernel's destination mid-copy.
/// Release the gate before kernel_io logs/retries (they may consult the table). Windows keeps
/// the existing retry-only path. The copy operation must not acquire the mapping table.
pub fn with_kernel_io_pages<T>(observer: &impl VmObserver, base: u64, len: u64, into_guest: bool, op: impl FnOnce() -> T) -> T {
    #[cfg(unix)]
    let _pages = GUEST_READERS.read_recursive();
    let t = std::time::Instant::now();
    observer.prepare_kernel_io(base, len, into_guest);
    let r = op();
    let took = t.elapsed();
    if took.as_millis() >= LONG_HOLD_MS {
        note_long_hold(observer, format_args!("a file {} of {base:#x}+{len:#x} held it {took:.1?}", if into_guest { "read" } else { "write" }));
    }
    r
}

/// Kernel-mode accesses of guest memory that failed and were retried
/// (`kernel_io`): [calls, retries, calls that failed for good].
pub static KERNEL_IO: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Runs `op`, one kernel-mode access of guest [base, base+len) (a file read
/// into it: `into_guest`, or a file write from it). Such accesses cannot
/// fault into our exception handler: a page inaccessible for a moment (a
/// section view being split, `sections::wait_split`; a page armed for write
/// tracking) fails them with os error 998 or 1784 instead, and the title
/// sees a failed read (the 8-1 load of tour 20261015-151613 never ended).
/// They are run again after the split (pages disarmed again), a few times,
/// with what the range looked like logged.
pub fn kernel_io<T>(observer: &impl VmObserver, what: &dyn Fn() -> String, base: u64, len: u64, into_guest: bool, mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    use std::sync::atomic::Ordering::Relaxed;
    // Mirror mode: no-access pages with GPU-written dwords first.
    observer.before_host_access(base, len);
    const TRIES: u32 = 8;
    let mut tries = 0;
    let traced = observer.traced(base & !4095, base.saturating_add(len));
    loop {
        if let Some(p) = traced {
            observer.trace_event(p, &format!("kernel I/O over it begins (try {tries}, into guest {into_guest}): {} ({base:#x}+{len:#x})", what()));
        }
        let r = with_kernel_io_pages(observer, base, len, into_guest, &mut op);
        if let Some(p) = traced {
            observer.trace_event(p, &format!("kernel I/O over it ended (try {tries}): {}", if r.is_ok() { "ok".to_string() } else { format!("{:?}", r.as_ref().err().and_then(|e| e.raw_os_error())) }));
        }
        match &r {
            Err(e) if is_memory_fault(e) && tries < TRIES => {
                if tries == 0 && KERNEL_IO[0].fetch_add(1, Relaxed) < 32 {
                    observer.log_memory(MemoryLogLevel::Warn, format_args!("{}: {e}; retrying ({})", what(), observer.describe_host(base, len)));
                }
                tries += 1;
                KERNEL_IO[1].fetch_add(1, Relaxed);
                crate::sections::wait_split_range(base, base.saturating_add(len));
                // Pages armed through the host (`hosted`; reads from no-access pages also
                // fail) and held write-back words released before retrying the kernel copy.
                observer.recover_kernel_io(base, len, into_guest);
                std::thread::sleep(std::time::Duration::from_millis(1 << tries.min(5)));
                continue;
            }
            Err(e) if tries > 0 => {
                KERNEL_IO[2].fetch_add(1, Relaxed);
                observer.log_memory(MemoryLogLevel::Warn, format_args!("{}: still failing after {tries} retries: {e} ({})", what(), observer.describe_host(base, len)));
            }
            Ok(_) if tries > 0 && KERNEL_IO[0].load(Relaxed) <= 32 => observer.log_memory(MemoryLogLevel::Info, format_args!("{}: succeeded on retry {tries}", what())),
            _ => {}
        }
        return r;
    }
}

/// [positive short syscalls, EOF results, terminal read errors].
pub static KERNEL_READ_STATUS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// A positional file read into guest memory. Short successful reads advance both the
/// destination and file offset; EFAULT retries repeat only the unfinished suffix. EOF is
/// returned as a short total (APR requires the full total; ordinary reads may return EOF).
pub fn kernel_read_at(observer: &impl VmObserver, what: &dyn Fn(u64) -> String, buf: &mut [u8], offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>) -> std::io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        let at = offset.checked_add(done as u64).ok_or_else(|| std::io::Error::other("file offset overflow"))?;
        let base = buf.as_ptr() as u64 + done as u64;
        let len = buf.len() - done;
        let label = || what(done as u64);
        let result = kernel_io(observer, &label, base, len as u64, true, || read(&mut buf[done..], at));
        observer.note_kernel_read(base, len as u64, at, &result, &label);
        match result {
            Ok(0) => { KERNEL_READ_STATUS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed); break; }
            Ok(n) if n <= len => {
                if n < len { KERNEL_READ_STATUS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
                done += n;
            }
            Ok(_) => return Err(std::io::Error::other("file read exceeded destination")),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                KERNEL_READ_STATUS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                observer.log_memory(MemoryLogLevel::Warn, format_args!("{}: file read failed after {done} of {} bytes: {e}", what(done as u64), buf.len()));
                return Err(e);
            }
        }
    }
    Ok(done)
}

/// The most `file_read_at` reads at once: what a reading thread keeps for it, and what one hold of
/// `GUEST_READERS` copies.
#[cfg(target_os = "linux")]
const FILE_PIECE: usize = 4 << 20;

/// `from` into this process's memory at `dest`, by the kernel: a page not mapped (any more) ends it
/// with EFAULT, as it ends a file read there, not in our fault handler. The bytes copied.
#[cfg(target_os = "linux")]
fn kernel_copy(from: &[u8], dest: u64) -> std::io::Result<usize> {
    let local = libc::iovec { iov_base: from.as_ptr() as *mut _, iov_len: from.len() };
    let remote = libc::iovec { iov_base: dest as *mut _, iov_len: from.len() };
    // SAFETY: `local` is `from`; the kernel checks the pages at `remote`.
    let n = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
    if n < 0 { Err(std::io::Error::last_os_error()) } else { Ok(n as usize) }
}

/// `kernel_read_at` for a `read` that may wait for a disk; the same results. On Linux a kernel
/// access of guest pages holds `GUEST_READERS`: a disk's wait under it kept every mapping change
/// out, and behind the first of those everyone who looks at guest memory (a read of 64 KiB took
/// 370 ms, and so did the frame, 2026-12-25). So the file is read without the lock into memory of
/// the thread's own, a piece at a time, and only copied under it. A mapping change meanwhile is met
/// as by a read that began after it: where the memory is gone, the copy fails with EFAULT. Where the
/// kernel refuses such copies altogether (a sandbox), reads go on as `kernel_read_at`'s.
#[cfg(target_os = "linux")]
pub fn file_read_at(observer: &impl VmObserver, what: &dyn Fn(u64) -> String, buf: &mut [u8], offset: u64,
    read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>) -> std::io::Result<usize> {
    static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    file_read_through(observer, what, buf, offset, read, kernel_copy, &REFUSED)
}

/// `file_read_at` with its copy into guest memory and the note that the kernel refuses it (tests).
#[cfg(target_os = "linux")]
pub fn file_read_through(observer: &impl VmObserver, what: &dyn Fn(u64) -> String, buf: &mut [u8], offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>, copy: impl Fn(&[u8], u64) -> std::io::Result<usize>,
    refused: &std::sync::atomic::AtomicBool) -> std::io::Result<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    if refused.load(Relaxed) {
        return kernel_read_at(observer, what, buf, offset, read);
    }
    thread_local!(static PIECE: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) });
    // (Taken while in use; an early return only costs the next read a new one.)
    let mut piece = PIECE.take();
    let most = buf.len().min(FILE_PIECE);
    if piece.len() < most {
        piece.resize(most, 0);
    }
    let failed = |done: usize, e: std::io::Error| {
        KERNEL_READ_STATUS[2].fetch_add(1, Relaxed);
        observer.log_memory(MemoryLogLevel::Warn, format_args!("{}: file read failed after {done} of {} bytes: {e}", what(done as u64), buf.len()));
        e
    };
    let mut done = 0;
    while done < buf.len() {
        let at = offset.checked_add(done as u64).ok_or_else(|| std::io::Error::other("file offset overflow"))?;
        let want = (buf.len() - done).min(FILE_PIECE);
        let n = match read(&mut piece[..want], at) {
            Ok(n) if n <= want => n,
            Ok(_) => return Err(std::io::Error::other("file read exceeded destination")),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(failed(done, e)),
        };
        if n == 0 {
            KERNEL_READ_STATUS[1].fetch_add(1, Relaxed);
            break;
        }
        if n < want {
            KERNEL_READ_STATUS[0].fetch_add(1, Relaxed);
        }
        let mut from = 0;
        while from < n {
            let base = buf.as_ptr() as u64 + done as u64;
            let label = || what(done as u64);
            let result = kernel_io(observer, &label, base, (n - from) as u64, true, || copy(&piece[from..n], base));
            observer.note_kernel_read(base, (n - from) as u64, offset + done as u64, &result, &label);
            match result {
                Ok(0) => return Err(failed(done, std::io::Error::from_raw_os_error(libc::EFAULT))),
                Ok(copied) => (from, done) = (from + copied, done + copied),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) if matches!(e.raw_os_error(), Some(libc::EPERM | libc::ENOSYS)) => {
                    if !refused.swap(true, Relaxed) {
                        observer.log_memory(MemoryLogLevel::Warn, format_args!("mem: the kernel refuses copies into this process's memory ({e}): file reads hold guest memory's readers from now on"));
                    }
                    let rest = |at| what(done as u64 + at);
                    return kernel_read_at(observer, &rest, &mut buf[done..], offset + done as u64, read).map(|n| done + n);
                }
                Err(e) => return Err(failed(done, e)),
            }
        }
    }
    PIECE.set(piece);
    Ok(done)
}

/// (Elsewhere as `kernel_read_at`: Windows holds no lock over a file read; macOS does.)
#[cfg(not(target_os = "linux"))]
pub fn file_read_at(observer: &impl VmObserver, what: &dyn Fn(u64) -> String, buf: &mut [u8], offset: u64,
    read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>) -> std::io::Result<usize> {
    kernel_read_at(observer, what, buf, offset, read)
}

/// A stable, read-only view of guest mappings. Some GPU callers must keep
/// mappings stable while updating their page table or writing guest memory.
/// Keep the lock order of the memory manager: mappings, readers, arming.
pub struct MappingRead<'a, H: GuestMemoryHooks>(MappingGuard<'a, H>);

enum MappingGuard<'a, H: GuestMemoryHooks> {
    Exclusive(crate::memlock::Guard<'a, GuestMemory<H>>),
    Shared(crate::memlock::ReadGuard<'a, GuestMemory<H>>),
}

impl<'a, H: GuestMemoryHooks> MappingRead<'a, H> {
    #[inline]
    pub fn new(guard: crate::memlock::Guard<'a, GuestMemory<H>>) -> Self {
        Self(MappingGuard::Exclusive(guard))
    }

    #[inline]
    pub fn shared(guard: crate::memlock::ReadGuard<'a, GuestMemory<H>>) -> Self {
        Self(MappingGuard::Shared(guard))
    }

    #[inline]
    fn state(&self) -> &GuestMemory<H> {
        match &self.0 {
            MappingGuard::Exclusive(guard) => guard,
            MappingGuard::Shared(guard) => guard,
        }
    }

    /// Resolve backing while this read guard keeps guest mappings stable.
    #[inline]
    pub fn phys_run(&self, base: u64, len: u64) -> Option<Vec<(crate::sections::Sec, u64, u64)>> {
        self.state().phys_run(base, len)
    }

    pub fn has_unique_section_backing(&self, base: u64, len: u64) -> bool {
        self.state().has_unique_section_backing(base, len)
    }

    #[inline]
    pub fn find(&self, a: u64) -> Option<&Vma> {
        self.state().find(a)
    }

    #[inline]
    pub fn overlapping(&self, a: u64, e: u64) -> impl Iterator<Item = &Vma> {
        self.state().vmas_over(a, e)
    }

    #[inline]
    pub fn all(&self) -> impl Iterator<Item = &Vma> {
        self.state().vmas.values()
    }

    #[inline]
    pub fn before(&self, a: u64) -> Option<&Vma> {
        self.state().vmas.range(..a).next_back().map(|(_, v)| v)
    }

    #[inline]
    pub fn starting_at(&self, a: u64) -> Option<&Vma> {
        self.state().vmas.get(&a)
    }

    #[inline]
    pub fn starting_in(&self, a: u64, e: u64) -> impl DoubleEndedIterator<Item = &Vma> {
        self.state().vmas.range(a..e).map(|(_, v)| v)
    }
}

thread_local! {
    /// This thread's recently found mappings (`vma_bounds`): [start, end, unused),
    /// sorted and disjoint, valid for one MAP_GEN value (carried over changes by `revalidate`).
    static VMAS: std::cell::RefCell<(u64, Vec<(u64, u64, bool)>)> = const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
}

/// Mappings cached per thread (`vma_bounds`).
const VMA_CACHED: usize = 256;

/// `vma_bounds`' cache carried over mapping changes (`tune map_ranges`; `DS_VMA_REVALIDATE=0`:
/// emptied at every change, as before 2026-12-03).
pub fn vma_revalidate(observer: &impl VmObserver) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_VMA_REVALIDATE").ok().as_deref() != Some("0")) && observer.mapping_range_cache()
}

/// `vma_bounds`: [cache hits, lookups under the mapping table's lock].
pub static VMA_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [start, end) of the guest mapping holding `a` as the mapping table has
/// it (None in a gap or a reservation), from a per-thread cache while the
/// table has not changed since (`tune vma_cache`: the GPU executors look up
/// every range of a GPU-resolved command's chains and every unsized
/// binding, and the table's lock is shared with the title's threads).
/// Uses the process-wide guest mapping cache and generation. Pass the singleton guest memory manager.
pub fn vma_bounds<H: GuestMemoryHooks>(a: u64, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> Option<(u64, u64)> {
    let generation = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let hit = VMAS.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            // Only the mappings the changes since touched leave the cache (`revalidate`, as the
            // readable runs'): emptied at every change, the cache missed through the title's
            // texture streaming, and each miss took the mapping table's lock, which the title's
            // threads hold through their mapping changes: 37% of the recording workers' blocked
            // samples in three tours were here (DS_SLOW_CHUNK_MS, 2026-12-03).
            let from = c.0;
            if !vma_revalidate(observer) || !revalidate(&mut c.1, from, generation) {
                c.1.clear();
            }
            c.0 = generation;
        }
        let i = c.1.partition_point(|r| r.0 <= a);
        i.checked_sub(1).map(|i| c.1[i]).filter(|r| a < r.1).map(|r| (r.0, r.1))
    });
    if hit.is_some() {
        VMA_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return hit;
    }
    VMA_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let found = {
        let st = mem.lock();
        st.find(a).filter(|v| v.kind != VmaKind::Reserved).map(|v| (v.start, v.end()))
    };
    if let Some((s, e)) = found {
        VMAS.with(|c| {
            let mut c = c.borrow_mut();
            if c.0 != generation {
                c.0 = generation;
                c.1.clear();
            }
            c.1.retain(|r| r.1 <= s || e <= r.0);
            if c.1.len() >= VMA_CACHED {
                c.1.clear();
            }
            let i = c.1.partition_point(|r| r.0 < s);
            c.1.insert(i, (s, e, true));
        });
    }
    found
}

/// `readable_span` calls and cache misses (diagnostics). Calls are counted
/// per thread and added here every SPAN_CALLS_BATCH (one shared counter
/// bumped by every recording thread ~2.3 million times per second was
/// 0.5-1% of their busy samples, run 20261013-115322).
pub static SPAN_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const SPAN_CALLS_BATCH: u32 = 1024;
pub static SPAN_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Per-thread span caches found full by a miss (`readable_span`).
pub static SPAN_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cached runs per thread, all cleared when full (512 with one evicted at a
/// time and a last-hit check were level in replay A/Bs: FINDINGS.md 2026-10-29).
const READABLE_RUNS: usize = 64;

/// The runs the threads' misses found (`readable_span`), shared: [start,
/// end) and readability, sorted and disjoint, for one
/// MAP_GEN value (carried over changes by `revalidate`, as the threads' own
/// are). Written under the MEM lock; read without it, as a thread's own
/// cache is (a change right after the generation was read is seen by the
/// next call). Every recording thread misses the runs a change dropped, and
/// each miss took the mapping table's lock for a walk of up to 64 mappings
/// either side (~3% of the graphics CP, half of it contended: sampler
/// -055047; in-run A/B: the graphics CP 0.4-0.6 ms a flip less, FINDINGS.md
/// 2026-11-03 morning).
static SHARED_RUNS: parking_lot::RwLock<(u64, Vec<(u64, u64, bool)>)> = parking_lot::RwLock::new((u64::MAX, Vec::new()));
const SHARED_RUNS_MAX: usize = 4096;
/// Misses `SHARED_RUNS` served (diagnostics).
pub static SPAN_SHARED_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The shared run holding `a` if it is current for generation `generation`.
fn shared_run(a: u64, generation: u64) -> Option<(u64, u64, bool)> {
    let sh = SHARED_RUNS.read();
    if sh.0 != generation {
        return None;
    }
    let i = sh.1.partition_point(|r| r.0 <= a);
    i.checked_sub(1).map(|i| sh.1[i]).filter(|r| a < r.1)
}

/// Adds a run found under the MEM lock (`generation`: MAP_GEN read there).
fn share_run(run: (u64, u64, bool), generation: u64, observer: &impl VmObserver) {
    let mut sh = SHARED_RUNS.write();
    if sh.0 != generation {
        let from = sh.0;
        if !observer.mapping_range_cache() || !revalidate(&mut sh.1, from, generation) {
            sh.1.clear();
        }
        sh.0 = generation;
    }
    let (start, end, _) = run;
    sh.1.retain(|r| r.1 <= start || end <= r.0);
    if sh.1.len() >= SHARED_RUNS_MAX {
        sh.1.clear();
    }
    let i = sh.1.partition_point(|r| r.0 < start);
    sh.1.insert(i, run);
}

thread_local! {
    /// This thread's recently confirmed runs: [start, end) and whether they
    /// are readable (unmapped gaps are kept too: descriptors of unbound
    /// resources point there again and again), sorted by start and
    /// disjoint; valid for one MAP_GEN value (`revalidate` carries them
    /// over changes elsewhere).
    static READABLE: std::cell::RefCell<(u64, Vec<(u64, u64, bool)>)> = const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
    /// This thread's `readable_span` calls not yet added to SPAN_CALLS.
    static SPAN_CALLS_LOCAL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Looks up a readable mapping run using the process-wide caches and generation.
/// Pass the singleton guest memory manager. With `wait=false`, a contended cache miss returns None.
#[track_caller]
pub fn readable_span_with<H: GuestMemoryHooks>(a: u64, wait: bool, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> Option<(u64, u64)> {
    SPAN_CALLS_LOCAL.with(|n| {
        let k = n.get() + 1;
        if k == SPAN_CALLS_BATCH {
            SPAN_CALLS.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(k);
        }
    });
    let generation = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let hit = READABLE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            let from = c.0;
            if !observer.mapping_range_cache() || !revalidate(&mut c.1, from, generation) {
                c.1.clear();
            }
            c.0 = generation;
        }
        let i = c.1.partition_point(|r| r.0 <= a);
        i.checked_sub(1).map(|i| c.1[i]).filter(|r| a < r.1)
    });
    if let Some((s, e, ok)) = hit {
        return ok.then_some((s, e));
    }
    SPAN_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let found = shared_run(a, generation);
    if found.is_some() {
        SPAN_SHARED_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let (start, end, ok) = match found { Some(r) => r, None => {
        let pl = observer.placement_probe_start();
        let st = if wait {
            mem.lock()
        } else {
            match mem.try_lock() {
                Some(g) => g,
                None => return None,
            }
        };
        observer.placement_probe_end(pl);
        // (Unchanged while the lock is held: changes bump it inside.)
        let now = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let usable = |v: &Vma| v.kind != VmaKind::Reserved && v.prot != 0;
        let run = match st.find(a) {
            Some(v) if usable(v) => {
                let (mut start, mut end) = (v.start, v.end());
                for _ in 0..64 {
                    match st.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
                        Some(p) => start = p.start,
                        None => break,
                    }
                }
                for _ in 0..64 {
                    match st.vmas.get(&end).filter(|p| usable(p)) {
                        Some(p) => end = p.end(),
                        None => break,
                    }
                }
                (start, end, true)
            }
            // Reserved or inaccessible: that mapping.
            Some(v) => (v.start, v.end(), false),
            // Between mappings: the gap.
            None => {
                let lo = st.vmas.range(..=a).next_back().map(|(_, p)| p.end()).filter(|&e| e <= a).unwrap_or(a);
                let hi = st.vmas.range(a..).next().map(|(&k, _)| k).filter(|&k| k > a).unwrap_or(a + 1);
                (lo, hi, false)
            }
        };
        share_run(run, now, observer);
        run
    } };
    READABLE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            c.0 = generation;
            c.1.clear();
        }
        // Newer runs replace the ones they overlap.
        c.1.retain(|r| r.1 <= start || end <= r.0);
        let mut i = c.1.partition_point(|r| r.0 < start);
        if c.1.len() >= READABLE_RUNS {
            SPAN_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            c.1.clear();
            i = 0;
        }
        c.1.insert(i, (start, end, ok));
    });
    ok.then_some((start, end))
}

/// Where the accessible memory that holds `from` ends, looked for up to `end` (at most `end`;
/// `from` itself when it lies in none): `readable_span` without its limit of 64 mappings. Whole
/// granules by the readability map, a word of 64 at a time and without the table's lock; where the
/// map does not say "readable", the table decides.
#[track_caller]
pub fn readable_to<H: GuestMemoryHooks>(from: u64, end: u64, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> u64 {
    let mut a = from;
    while a < end {
        let g = a >> crate::readability::RG_SHIFT;
        let n = crate::readability::readable_granules(a);
        if n != 0 {
            a = (g + n) << crate::readability::RG_SHIFT;
            continue;
        }
        match readable_span_with(a, true, mem, observer) {
            Some((_, e)) if e > a => a = e,
            _ => break,
        }
    }
    a.min(end)
}

/// `rg_readable`'s decided answer `b` (`DS_R2_CHECK=1`: checked against the
/// table's: `readable_span`, else `mapped`).
fn rg_checked<H: GuestMemoryHooks>(a: u64, len: u64, end: u64, b: bool, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> Option<bool> {
    // (Only "readable" is used: `readable`, `Reader::readable`.)
    if b && observer.check_readability_map() {
        let old = match readable_span_with(a, true, mem, observer) {
            Some((_, e)) if end <= e => true,
            Some(_) => mapped(a, len, mem),
            None => false,
        };
        observer.note_readability_check(a, len, b, old);
    }
    Some(b)
}

#[inline]
pub fn rg_readable<H: GuestMemoryHooks>(a: u64, len: u64, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> Option<bool> {
    crate::readability::rg_readable(a, len, |a, len, end, b| rg_checked(a, len, end, b, mem, observer))
}

/// Whether guest [a, a+len) is accessible (`readable_span`, else `mapped`).
#[track_caller]
pub fn readable<H: GuestMemoryHooks>(a: u64, len: u64, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> bool {
    // (R2: the map's "readable" stands; any other answer goes the table's
    // way, which waits for a change in progress.)
    if observer.readability_map() && rg_readable(a, len, mem, observer) == Some(true) {
        return true;
    }
    // (A mixed granule's pages: "readable" stands as the granule's does. Their checks waited for
    // the table's lock behind the title's unmaps, 10.6 s of 150 s at GTA VI's cutscene, mh1
    // 2026-12-20; "unreadable" still asks the table, as before.)
    if observer.readability_map() && crate::readability::rg_page_readable(a, len) == Some(true) {
        return true;
    }
    let end = a.saturating_add(len.max(1));
    match readable_span_with(a, true, mem, observer) {
        Some((_, e)) if end <= e => true,
        Some(_) => mapped(a, len, mem),
        None => false,
    }
}

/// Whether guest [a, a+len) is covered by accessible mappings (from the
/// mapping table: VirtualQuery walks page tables and is very slow on the
/// title's multi-GiB mappings).
#[track_caller]
pub fn mapped<H: GuestMemoryHooks>(a: u64, len: u64, mem: &crate::memlock::Lock<GuestMemory<H>>) -> bool {
    let st = mem.lock();
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        match st.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && v.prot != 0 => p = v.end(),
            _ => return false,
        }
    }
    true
}

/// Whether the mapping table holds [a, a+len) in mappings whose host pages
/// are committed and readable (`win_prot` not PAGE_NOACCESS): what
/// `os_readable` asks the operating system, from the table (bulk readers
/// under `GUEST_READERS` use it from before the lock: `table_view_held`).
pub fn host_readable<H: GuestMemoryHooks>(a: u64, len: u64, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> bool {
    // (The map's "readable" stands, as for `readable`: any access bit makes the host's pages
    // readable, `win_prot`.)
    map_readable(a, len, mem, observer) || mem.lock().host_readable(a, len)
}

/// Whether the readability map alone calls [a, a + len) readable (no lock; false: ask the table).
pub fn map_readable<H: GuestMemoryHooks>(a: u64, len: u64, mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> bool {
    observer.readability_map() && rg_readable(a, len, mem, observer) == Some(true)
}

/// `host_readable` of [a, a + len) and, when that is not readable as a whole, of each of `parts`
/// (address, bytes): the table's lock is taken once at most, for what the readability map does
/// not call readable. Changes hold that lock through the kernel's calls, and GTA VI maps and
/// unmaps its streamed memory all the time: taking the lock for each of a texture's dozen parts,
/// the slow uploads spent 13 ms on average here (154 of them in four minutes, 2026-12-19).
pub fn host_readable_parts<H: GuestMemoryHooks>(a: u64, len: u64, parts: &[(u64, u64)], mem: &crate::memlock::Lock<GuestMemory<H>>, observer: &impl VmObserver) -> (bool, Vec<bool>) {
    let mut known: Vec<bool> = parts.iter().map(|&(a, n)| map_readable(a, n, mem, observer)).collect();
    let st = mem.lock();
    if st.host_readable(a, len) {
        return (true, Vec::new());
    }
    for (k, &(a, n)) in known.iter_mut().zip(parts) {
        *k = *k || st.host_readable(a, n);
    }
    (false, known)
}

/// The mapped, readable mapping containing `a` as [start, end), if any.
pub fn mapped_span<H: GuestMemoryHooks>(a: u64, mem: &crate::memlock::Lock<GuestMemory<H>>) -> Option<(u64, u64)> {
    let st = mem.lock();
    st.find(a).filter(|v| v.kind != VmaKind::Reserved && v.prot != 0).map(|v| (v.start, v.end()))
}

#[cfg(test)]
mod section_span_tests {
    use super::SectionSpans;

    #[test]
    fn index_finds_an_earlier_enclosing_physical_alias() {
        let mut spans = SectionSpans {
            spans: vec![(0x280, 0x2c0, 0x5280), (0x100, 0x400, 0x1100), (0x200, 0x210, 0x2200)],
            ..Default::default()
        };
        spans.finish();
        assert!(!spans.unique(0x290, 0x2a0, 0x5290));
        assert!(spans.unique(0x2c0, 0x300, 0x12c0));
        assert!(spans.unique(0x130, 0x140, 0x1130));
    }
}

#[cfg(test)]
mod protect_same_tests {
    use super::{protect_changes_nothing, Vma, VmaKind};
    use std::collections::BTreeMap;

    fn vma(start: u64, size: u64, kind: VmaKind, prot: u32) -> (u64, Vma) {
        (start, Vma { start, size, kind, prot, phys: 0, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0 })
    }

    /// Design 2: only a change over whole mappings that all have the protection already is
    /// nothing; a different protection, a cut through a mapping (it would split, and queries
    /// would see new bounds), or an empty range is done as before.
    #[test]
    fn a_protection_change_is_nothing_only_over_whole_mappings_that_have_it() {
        let m: BTreeMap<u64, Vma> = [vma(0x1000, 0x2000, VmaKind::Direct, 3), vma(0x3000, 0x1000, VmaKind::Flexible, 3), vma(0x6000, 0x1000, VmaKind::Direct, 1), vma(0x8000, 0x1000, VmaKind::Reserved, 0)].into_iter().collect();
        assert!(protect_changes_nothing(&m, 0x1000, 0x4000, 3), "two whole mappings with it");
        assert!(protect_changes_nothing(&m, 0x1000, 0x5000, 3), "and the gap behind them");
        assert!(!protect_changes_nothing(&m, 0x1000, 0x4000, 1), "another protection");
        assert!(!protect_changes_nothing(&m, 0x2000, 0x3000, 3), "a cut inside the first: it would split");
        assert!(!protect_changes_nothing(&m, 0x1000, 0x7000, 3), "a mapping with another protection inside");
        assert!(protect_changes_nothing(&m, 0x8000, 0x9000, 3), "a reserved window is passed over as before");
        assert!(!protect_changes_nothing(&m, 0x3000, 0x3000, 3), "empty: as before");
    }
}
