//! Tickets (ARCH-SPEC §4.1, §10): a ticket names one submission on one guest queue; tickets are
//! monotonic per queue, so a completed ticket implies every earlier one on that queue completed.
//! A `TicketSet` holds one ticket per queue: "everything submitted up to here", the guard that
//! host resources are retired on (§10 B3).
//!
//! These mirror the vocabulary §10 assigns to `gpu-backend`; they move there (or are replaced by
//! its types) when M5 lands, mechanically.

/// The most guest queues one backend serves: the graphics ring, the ACB (async compute) queues and
/// DMA. The PS5 exposes far fewer; the bound keeps `TicketSet` a small `Copy` value.
pub const MAX_QUEUES: usize = 16;

/// A guest queue, by dense index (0 = graphics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QueueId(pub u8);

/// One submission on one queue. `seq` starts at 1; 0 means "nothing".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket {
    pub queue: QueueId,
    pub seq: u64,
}

/// One ticket per queue (0 = no work on that queue).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TicketSet {
    seqs: [u64; MAX_QUEUES],
}

impl TicketSet {
    pub const EMPTY: TicketSet = TicketSet { seqs: [0; MAX_QUEUES] };

    pub fn from_seqs(seqs: [u64; MAX_QUEUES]) -> TicketSet {
        TicketSet { seqs }
    }

    pub fn seq(&self, q: QueueId) -> u64 {
        self.seqs[q.0 as usize]
    }

    pub fn is_empty(&self) -> bool {
        self.seqs.iter().all(|&s| s == 0)
    }

    /// Adds a ticket (keeps the later one per queue).
    pub fn add(&mut self, t: Ticket) {
        let s = &mut self.seqs[t.queue.0 as usize];
        *s = (*s).max(t.seq);
    }

    /// The later of the two per queue.
    pub fn join(&self, other: &TicketSet) -> TicketSet {
        let mut seqs = self.seqs;
        for (a, b) in seqs.iter_mut().zip(other.seqs) {
            *a = (*a).max(b);
        }
        TicketSet { seqs }
    }

    /// True when every ticket is at or below the completed point of its queue.
    pub fn done_by(&self, completed: &TicketSet) -> bool {
        self.seqs.iter().zip(completed.seqs).all(|(&want, have)| want <= have)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticket_sets() {
        let mut a = TicketSet::EMPTY;
        assert!(a.is_empty() && a.done_by(&TicketSet::EMPTY));
        a.add(Ticket { queue: QueueId(1), seq: 5 });
        a.add(Ticket { queue: QueueId(1), seq: 3 });
        assert_eq!(a.seq(QueueId(1)), 5);
        let mut done = TicketSet::EMPTY;
        done.add(Ticket { queue: QueueId(1), seq: 4 });
        assert!(!a.done_by(&done));
        done.add(Ticket { queue: QueueId(1), seq: 5 });
        assert!(a.done_by(&done));
        let mut b = TicketSet::EMPTY;
        b.add(Ticket { queue: QueueId(0), seq: 9 });
        let j = a.join(&b);
        assert_eq!((j.seq(QueueId(0)), j.seq(QueueId(1))), (9, 5));
        assert!(!j.done_by(&done));
    }
}
