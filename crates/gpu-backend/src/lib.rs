//! The `Backend` trait (ARCH-SPEC.md §4, §10) and the small types the front end and the
//! backends share (Ticket, TicketSet, Caps, ProgramStatus, MapEvent, MemBudget, CompletionSink).
//! Depends on nothing beyond `guest-gpu`. Filled by M4 (the completion sink) and M5.

/// A guest queue by its end-of-pipe event id: 0 is graphics, a compute queue has its own id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QueueId(pub u32);

/// Told by a backend when an item the CPU is to hear of (an interrupt, a flip) is reached: the
/// work before it on its queue is done and the values it writes are in guest memory. The front end
/// implements it and does what the guest sees (ARCH-SPEC §10 B4).
///
/// Called in queue order, at most once an item; an item whose work is discarded is never reached.
pub trait CompletionSink: Send + Sync {
    fn reached(&self, queue: QueueId, item: u64);
}
