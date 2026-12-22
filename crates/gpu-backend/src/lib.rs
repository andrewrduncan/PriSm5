//! Guest work interface between the front end and GPU engines (ARCH-SPEC §10).
//! All arguments are expressed in guest terms; concrete API handles stay in the engine.

use std::{sync::Arc, time::{Duration, Instant}};

pub use guest_gpu::{ir::Wait as WaitCond, worklist::WorkList};

/// A guest queue by its end-of-pipe event id: 0 is graphics, a compute queue has its own id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QueueId(pub u32);

impl QueueId {
    /// The legacy Vulkan executor retires a process-wide batch sequence in order. This
    /// conservative completion point covers every queue through that sequence.
    pub const GLOBAL: Self = Self(u32::MAX);

    /// Vulkan's CPU invalidation receipt for a native queue. Guest queue IDs
    /// occupy the low half; these receipts have an independent completion order.
    pub fn raw_receipt(queue: Self) -> Self {
        assert!(queue.0 < 0x7fff_ffff);
        Self(queue.0 | 0x8000_0000)
    }

    pub fn is_raw_receipt(self) -> bool {
        self.0 >= 0x8000_0000 && self != Self::GLOBAL
    }
}

/// A completion point on one guest queue. Sequence numbers increase on that queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket {
    pub queue: QueueId,
    pub seq: u64,
}

impl Ticket {
    pub const fn global(seq: u64) -> Self { Self { queue: QueueId::GLOBAL, seq } }
}

/// Completion points on independent queues, keeping only the latest on each queue. Most
/// waits (including Vulkan's global completion prefix) need one ticket and allocate nothing.
#[derive(Clone, Debug)]
pub struct TicketSet(TicketStorage);

#[derive(Clone, Debug, PartialEq, Eq)]
enum TicketStorage {
    Inline { len: usize, tickets: [Ticket; 4] },
    Heap(Vec<Ticket>),
}

impl PartialEq for TicketSet {
    fn eq(&self, other: &Self) -> bool { self.tickets() == other.tickets() }
}
impl Eq for TicketSet {}

impl Default for TicketSet {
    fn default() -> Self {
        Self(TicketStorage::Inline { len: 0, tickets: [Ticket::global(0); 4] })
    }
}

impl TicketSet {
    pub fn insert(&mut self, ticket: Ticket) {
        let at = self.tickets().binary_search_by_key(&ticket.queue, |t| t.queue);
        match &mut self.0 {
            TicketStorage::Inline { len, tickets } => match at {
                Ok(i) => tickets[i].seq = tickets[i].seq.max(ticket.seq),
                Err(i) if *len < tickets.len() => {
                    tickets.copy_within(i..*len, i + 1);
                    tickets[i] = ticket;
                    *len += 1;
                }
                Err(i) => {
                    let mut heap = Vec::with_capacity(2 * tickets.len());
                    heap.extend_from_slice(&tickets[..*len]);
                    heap.insert(i, ticket);
                    self.0 = TicketStorage::Heap(heap);
                }
            },
            TicketStorage::Heap(tickets) => match at {
                Ok(i) => tickets[i].seq = tickets[i].seq.max(ticket.seq),
                Err(i) => tickets.insert(i, ticket),
            },
        }
    }

    pub fn tickets(&self) -> &[Ticket] {
        match &self.0 {
            TicketStorage::Inline { len, tickets } => &tickets[..*len],
            TicketStorage::Heap(tickets) => tickets,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind { Vulkan, Native, Metal }

#[derive(Clone, Debug)]
pub struct Caps {
    pub backend: BackendKind,
    pub device: String,
    pub gfx_level: Option<u32>,
    pub profile: String,
    pub available: bool,
    /// `submit` and `satisfied` are there: the front end may run on work lists.
    pub work_lists: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage { Compute, Es, Gs, Hs, Ls, Ps }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramRef {
    pub address: u64,
    pub code_hash: [u8; 32],
    pub stage: Stage,
    pub wave_size: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prepare { Ahead, FirstUse }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramStatus { Ready, Pending, Fallback, Unsupported }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestRange { pub start: u64, pub size: u64 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing { Direct, Anonymous }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingKind { Reserved, Direct, Flexible, Module, Internal }

/// Mapping identity valid for the duration of a synchronous platform notification.
#[derive(Clone, Copy, Debug)]
pub struct MapEvent<'a> {
    pub range: GuestRange,
    pub generation: u64,
    pub seq: u64,
    pub kind: MappingKind,
    pub protection: u32,
    pub memory_type: i32,
    pub physical: u64,
    pub section_offset: u64,
    pub backing: Option<(Backing, u64)>,
    pub name: &'a str,
}

/// The old mapping, delivered before its host view is released. A range-wide
/// post-unmap notification is a separate platform bookkeeping operation.
#[derive(Clone, Copy, Debug)]
pub struct UnmapEvent<'a> {
    pub mapping: MapEvent<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitResult { Complete, Timeout, Failed }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlipItem {
    /// Guest display buffer address, and the video-out attribute set still registered for it.
    pub address: u64,
    pub attribute_set: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentResult { Presented, Deferred, Failed }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapBudget { pub budget: u64, pub usage: u64 }

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemBudget { pub heaps: Vec<HeapBudget> }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LostInfo { pub reason: String }

/// Told by a backend when an item the CPU is to hear of (an interrupt, a flip) is reached: the
/// work before it on its queue is done and the values it writes are in guest memory.
/// Called in queue order, at most once an item; an item whose work is discarded is never reached.
pub trait CompletionSink: Send + Sync {
    fn reached(&self, queue: QueueId, item: u64);
}

/// A pending raw write published before the native submission starts.
/// Mapping registration uses the receipt while the mapping guard is held.
/// A failed admission may cancel only if no native work was submitted.
pub trait RawWriteReservation: Send {
    fn receipt(&self) -> Ticket;
    /// Register all actual guest reads and writes while the mapping guard
    /// is held, after validating the dispatch against that mapping. A
    /// reservation from reserve_gpu_access requires this before submission.
    fn register_mapping(&self, _ranges: &[GuestRange]) -> bool { false }
    fn gpu_wrote(self: Box<Self>, source: &'static dyn Backend, by: &TicketSet) -> TicketSet;
    fn cancel(self: Box<Self>);
}

/// Decodes whole GDeflate tiles into private host storage.
pub type GDeflateDecode = fn(&[&[u8]], &mut [u8]) -> std::io::Result<()>;

/// Coarse guest work interface. Recording strategies and API calls are internal to the engine.
pub trait Backend: Send + Sync {
    fn caps(&self) -> &Caps;
    /// Whether this backend can route guest commands through the Vulkan translator.
    fn uses_vulkan_guest_work(&self) -> bool { self.caps().backend == BackendKind::Vulkan }
    /// Optional archive accelerator. When absent, APR decodes on the CPU.
    fn gdeflate_decoder(&self) -> Option<GDeflateDecode> { None }
    fn describe(&self, out: &mut String);
    fn set_sink(&self, sink: Arc<dyn CompletionSink>);
    fn prepare(&self, p: &ProgramRef, why: Prepare) -> ProgramStatus;
    fn mapped(&self, ev: &MapEvent<'_>);
    /// Retire host resources when their outstanding work completes, without blocking the guest.
    fn unmapping(&self, ev: &UnmapEvent<'_>);
    fn host_wrote(&self, range: GuestRange);
    /// Publish a native segment's exact raw buffer writes at submit time.
    /// The source tickets are physical completion points; returned tickets
    /// include this backend's cache invalidation. Image leases retire separately.
    fn gpu_wrote(&self, ranges: &[GuestRange], source: &'static dyn Backend, by: &TicketSet) -> TicketSet;
    /// Publish before native submission, under the mapping exclusion.
    /// None means that the backend cannot reserve these raw writes.
    fn reserve_gpu_writes(&self, _q: QueueId, _ranges: &[GuestRange]) -> Option<Box<dyn RawWriteReservation>> { None }
    /// Reserve a raw segment, including one which only reads. Register the
    /// complete read/write mapping footprint under mapping exclusion before
    /// submitting; only the writes are passed here for cache invalidation.
    fn reserve_gpu_access(&self, _q: QueueId, _writes: &[GuestRange]) -> Option<Box<dyn RawWriteReservation>> { None }
    /// Pages the write watch found written by the CPU.
    fn host_wrote_pages(&self, _pages: &[u64]) {}

    /// The guest submitted a new IB chain on this queue. CPU writes between title submissions
    /// become visible before the backend consumes any of this submission's lists.
    fn begin_submission(&self, q: QueueId, index: u64, submitted_at: Instant);
    /// May block at M5. A single call consumes the entire list in queue order.
    fn submit(&self, q: QueueId, list: WorkList) -> Ticket;
    /// Submit a list carrying writer receipts. Backends issuing receipts must revalidate them
    /// before submission and use the callback at any stale wait after submitting its prefix.
    /// False from the callback means shutdown. The backend returns the last submitted ticket.
    fn submit_with_waits(&self, q: QueueId, list: WorkList, _cpu_wait: &mut dyn FnMut(&WaitCond) -> bool) -> Ticket {
        self.submit(q, list)
    }
    /// Poll a condition without waiting for submitted work. The front end first makes a
    /// memory condition's range current if the backend keeps a newer copy elsewhere.
    fn satisfied(&self, q: QueueId, cond: &WaitCond) -> bool;
    /// A successfully submitted writer that proves the memory comparison. A backend that
    /// returns a ticket must consume the wait receipt carried by the resulting work list.
    fn submitted_wait(&self, _q: QueueId, _cond: &WaitCond) -> Option<Ticket> { None }
    fn pending_writer(&self, range: GuestRange) -> Option<TicketSet>;
    /// The front end of `q` reads `range` next, as command words or as data: contents the backend
    /// keeps elsewhere are in guest memory on return. May block. (Writes still to come are
    /// `pending_writer`'s.)
    fn make_current(&self, q: QueueId, range: GuestRange, commands: bool);
    fn done(&self, t: Ticket) -> bool;
    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult;
    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult;
    fn budget(&self) -> MemBudget;
    fn device_lost(&self) -> Option<LostInfo>;
    fn status(&self, out: &mut String);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_receipts_have_independent_queue_ids() {
        let a = QueueId::raw_receipt(QueueId(1));
        let b = QueueId::raw_receipt(QueueId(2));
        assert!(a.is_raw_receipt() && b.is_raw_receipt());
        assert_ne!(a, b);
        assert!(!QueueId::GLOBAL.is_raw_receipt());
        assert!(!QueueId(1).is_raw_receipt());
    }

    #[test]
    fn ticket_set_keeps_latest_on_each_queue() {
        let mut set = TicketSet::default();
        for (queue, seq) in [(2, 7), (1, 3), (2, 5), (1, 6)] {
            set.insert(Ticket { queue: QueueId(queue), seq });
        }
        assert_eq!(set.tickets(), &[Ticket { queue: QueueId(1), seq: 6 }, Ticket { queue: QueueId(2), seq: 7 }]);
    }
    #[test]
    fn ticket_set_spills_without_losing_queue_order() {
        let mut set = TicketSet::default();
        for queue in (0..8).rev() { set.insert(Ticket { queue: QueueId(queue), seq: u64::from(queue) }); }
        set.insert(Ticket { queue: QueueId(2), seq: 100 });
        assert_eq!(set.tickets().iter().map(|t| t.queue.0).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        assert_eq!(set.tickets()[2].seq, 100);
    }

}

/// Whole-process selection before a guest starts. Mixed routing needs shared GPU addresses
/// and is deliberately deferred to M7a. The M5 native engine is unavailable.
pub fn select(request: Option<&str>, native: Option<&Caps>) -> Result<BackendKind, String> {
    match request.unwrap_or("vulkan") {
        "vulkan" => Ok(BackendKind::Vulkan),
        "auto" => Ok(if native.is_some_and(|c| c.available) { BackendKind::Native } else { BackendKind::Vulkan }),
        "native" if native.is_some_and(|c| c.available) => Ok(BackendKind::Native),
        "native" => Err("DS_BACKEND=native: native AMD backend is not available in this build".into()),
        value => Err(format!("invalid DS_BACKEND={value}, expected vulkan, native or auto")),
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn unavailable_native_refuses_explicit_selection() {
        assert_eq!(select(None, None), Ok(BackendKind::Vulkan));
        assert_eq!(select(Some("auto"), None), Ok(BackendKind::Vulkan));
        assert_eq!(select(Some("vulkan"), None), Ok(BackendKind::Vulkan));
        assert!(select(Some("native"), None).is_err());
        assert!(select(Some("unknown"), None).is_err());
    }
}
