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
    /// here when explicitly enabled, independently of mapping-event delivery. Native memory
    /// will retire host resources through backend tickets instead.
    fn before_map_reuse(&self, base: u64, len: u64, direct: bool, off: u64);

    fn mapped(&self, event: MapEvent<'_>);
    fn unmapping(&self, event: MapEvent<'_>);
    fn unmapped(&self, event: UnmapEvent);
    fn protected(&self, event: MapEvent<'_>, old_prot: u32);
}
