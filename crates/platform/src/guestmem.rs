//! Guest address space and physical memory geometry.
pub const GUEST_BASE: u64 = 0x3_0000_0000; // 12 GiB
pub const GUEST_END: u64 = 0x800_0000_0000; // 8 TiB (the title reserves ~1 TiB for virtual textures)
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

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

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
    pub vmas: std::collections::BTreeMap<u64, Vma>,
    pub dmem: std::collections::BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
}

impl MappingTable {
    pub const fn new() -> Self {
        Self { vmas: std::collections::BTreeMap::new(), dmem: std::collections::BTreeMap::new(), flexible_used: 0 }
    }

    /// Finds a free, aligned range of `size` bytes at or above `hint`.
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

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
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

    pub fn dmem_release(&mut self, start: u64, len: u64) -> Vec<(u64, u64)> {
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
        // Return virtual ranges of released physical memory for the caller to unmap.
        self
            .vmas
            .values()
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

/// Guest-memory mapping manager. The caller owns the existing serialized mapping lock.
/// Host operations and observer implementations are typed to avoid dispatch or heap allocation
/// on each mapping query or protection/remap guard.
pub struct GuestMemory<H: GuestMemoryHooks> {
    table: MappingTable,
    hooks: H,
    internal_cursor: u64,
    observer_seq: u64,
}

impl<H: GuestMemoryHooks> GuestMemory<H> {
    pub const fn new(internal_cursor: u64, hooks: H) -> Self {
        Self { table: MappingTable::new(), hooks, internal_cursor, observer_seq: 0 }
    }

    pub fn observer_sequence(&self) -> u64 { self.observer_seq }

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
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.table }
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

fn observer_map_event<'a>(seq: &mut u64, hooks: &impl GuestMemoryHooks, v: &'a Vma) -> MapEvent<'a> {
    use crate::sections::Sec;
    let backing = if hooks.section_backed(v.kind) {
        Some(if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) })
    } else {
        None
    };
    MapEvent { stamp: observer_stamp(seq), mapping: v, backing }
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
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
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
        if existing.iter().any(|v| v.kind == VmaKind::Reserved && v.name == HOST_HOLE_NAME) {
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
        let addr = self.find_free(self.internal_cursor, size, PAGE, GUEST_END).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }
}
