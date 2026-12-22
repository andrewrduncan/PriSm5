//! Proofs based on actual native submissions. Reserved VM tickets are published
//! before the ioctl and cannot be used as writer receipts.
use crate::submit::{Entry, Item, When};
use crate::sync::{QueueId, Ticket, TicketSet, MAX_QUEUES};
use gpu_backend::{QueueId as GuestQueue, Ticket as GuestTicket, WaitCond};
use std::collections::{HashSet, VecDeque};

const HISTORY: usize = 16;
const MAX_ACCESSES: usize = 128;
const PAGE: u64 = 4096;

#[derive(Default)]
pub(super) struct SubmittedLabels {
    lanes: [Lane; MAX_QUEUES],
    failed: bool,
}

#[derive(Default)]
struct Lane {
    forgotten: u64,
    batches: VecDeque<Batch>,
}

struct Batch {
    guest_queue: GuestQueue,
    seq: u64,
    completed_before_submit: TicketSet,
    writes: Vec<Write>,
}

#[derive(Clone, Copy)]
pub(super) enum Write {
    Unknown,
    Range { start: u64, bytes: u64 },
    Label { start: u64, bytes: u64, value: u64 },
}

impl Write {
    fn overlaps(self, start: u64, bytes: u64) -> bool {
        match self {
            Self::Unknown => true,
            Self::Range { start: a, bytes: n } | Self::Label { start: a, bytes: n, .. } =>
                n != 0 && a < start.saturating_add(bytes) && start < a.saturating_add(n),
        }
    }

    fn value_at(self, address: u64, bytes: u64) -> Option<u64> {
        let Self::Label { start, bytes: written, value } = self else { return None };
        let offset = address.checked_sub(start)?;
        if offset.checked_add(bytes)? > written {
            return None;
        }
        Some(if bytes == 8 { value } else { (value >> (offset * 8)) & u64::from(u32::MAX) })
    }
}

pub(super) fn writes(entries: &[Entry]) -> Vec<Write> {
    let mut writes = Vec::new();
    for entry in entries {
        match &entry.item {
            Item::LabelWrite { va, wide, value, when: When::EndOfPipe, .. } =>
                writes.push(Write::Label { start: *va, bytes: if *wide { 8 } else { 4 }, value: *value }),
            Item::Raw(_) | Item::Dispatch(_) | Item::DispatchIndirect { .. } => writes.push(Write::Unknown),
            Item::LabelWait { .. } => {}
            item => writes.extend(item.cp_memory_ranges()
                .map(|(start, bytes)| Write::Range { start, bytes })),
        }
        if writes.len() > MAX_ACCESSES {
            // Keep a bounded suffix. Its later end-of-pipe labels still order everything
            // before them on this ring; to other rings the omitted accesses are unknown.
            writes.clear();
            writes.push(Write::Unknown);
        }
    }
    writes
}

impl SubmittedLabels {
    pub(super) fn record(&mut self, queue: GuestQueue, ticket: Ticket, completed: TicketSet, writes: Vec<Write>) {
        let lane = &mut self.lanes[ticket.queue.0 as usize];
        if lane.batches.len() == HISTORY {
            lane.forgotten = lane.batches.pop_front().unwrap().seq;
        }
        lane.batches.push_back(Batch { guest_queue: queue, seq: ticket.seq, completed_before_submit: completed, writes });
    }

    /// Wait through the newest possible writer, not later disjoint CP work.
    /// A split submission records just its last ticket. Any gap encountered
    /// before finding a writer requires the original broad wait. This never
    /// grants a GPU label promise. Remaps discard history under the same mutex.
    pub(super) fn last_conflict(&self, lane: QueueId, completed: u64, submitted: u64, start: u64, bytes: u64) -> u64 {
        if submitted <= completed { return 0; }
        if self.failed || bytes == 0 || start.checked_add(bytes).is_none() { return submitted; }
        let lane = &self.lanes[lane.0 as usize];
        if lane.forgotten > completed { return submitted; }
        let mut next = submitted;
        for b in lane.batches.iter().rev() {
            if b.seq != next { return submitted; }
            if b.writes.iter().any(|w| w.overlaps(start, bytes)) { return next; }
            next -= 1;
            if next <= completed { return 0; }
        }
        submitted
    }

    /// Host writes or remaps can replace label values. Preserve the pending hazard even after
    /// discarding the proofs.
    pub(super) fn invalidate(&mut self) {
        for lane in &mut self.lanes {
            if let Some(batch) = lane.batches.back() {
                lane.forgotten = batch.seq;
                lane.batches.clear();
            }
        }
    }

    pub(super) fn host_wrote(&mut self, start: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let first = start & !(PAGE - 1);
        let last = start.saturating_add(bytes - 1) | (PAGE - 1);
        self.invalidate_literals(|address, width| {
            address <= last && first <= address.saturating_add(width - 1)
        });
    }

    pub(super) fn host_wrote_pages(&mut self, pages: &[u64]) {
        let pages: HashSet<_> = pages.iter().map(|p| p & !(PAGE - 1)).collect();
        self.invalidate_literals(|address, width| {
            pages.contains(&(address & !(PAGE - 1)))
                || pages.contains(&(address.saturating_add(width - 1) & !(PAGE - 1)))
        });
    }

    fn invalidate_literals(&mut self, changes: impl Fn(u64, u64) -> bool) {
        for batch in self.lanes.iter_mut().filter_map(|lane| lane.batches.back_mut()) {
            for write in &mut batch.writes {
                if let Write::Label { start, bytes, .. } = *write
                    && changes(start, bytes)
                {
                    *write = Write::Range { start, bytes };
                }
            }
        }
    }

    pub(super) fn submit_failed(&mut self) {
        // An earlier IB in the same batch may have reached the kernel. Its
        // writes have no recorded receipt, so stop issuing proofs.
        self.failed = true;
    }

    pub(super) fn valid(&self, waiter: GuestQueue, wait: &WaitCond, receipt: GuestTicket) -> bool {
        // The writer can finish between the walk and the ioctl. Its fence and literal
        // are still usable unless another write or a remap invalidated the proof.
        self.writer(waiter, wait, TicketSet::EMPTY) == Some(receipt)
    }

    pub(super) fn writer(&self, waiter: GuestQueue, wait: &WaitCond, completed: TicketSet) -> Option<GuestTicket> {
        let start = wait.at.address;
        let bytes = if wait.at.wide { 8 } else { 4 };
        if self.failed || !wait.at.compares_memory() || start % 4 != 0 || start.checked_add(bytes).is_none() {
            return None;
        }
        for (i, lane) in self.lanes.iter().enumerate() {
            let Some(batch) = lane.batches.back() else { continue };
            if batch.guest_queue == waiter || batch.seq <= completed.seq(QueueId(i as u8)) {
                continue;
            }
            let value = batch.writes.iter().rev().find(|write| write.overlaps(start, bytes))
                .and_then(|write| write.value_at(start, bytes));
            if !value.is_some_and(|value| wait.test.satisfied(value)) {
                continue;
            }
            // Anything on another lane that was still pending when this writer entered the
            // kernel, or was enqueued later, could execute after the label.
            let conflict = self.lanes.iter().enumerate().any(|(other, lane)| {
                if other == i {
                    return false;
                }
                let before = batch.completed_before_submit.seq(QueueId(other as u8));
                lane.forgotten > before || lane.batches.iter().rev().take_while(|b| b.seq > before)
                    .any(|b| b.writes.iter().any(|write| write.overlaps(start, bytes)))
            });
            if !conflict {
                return Some(GuestTicket { queue: batch.guest_queue, seq: batch.seq });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guest_gpu::pm4::{WaitAddress, WaitComparison};

    const LABEL: u64 = 0x1000;

    fn wait(address: u64, reference: u64) -> WaitCond {
        WaitCond {
            at: WaitAddress { control: 0x13, address, wide: false },
            test: WaitComparison { function: 3, reference, mask: u64::from(u32::MAX) },
        }
    }

    fn release() -> Entry {
        Entry {
            item_seq: 0,
            item: Item::LabelWrite {
                va: LABEL, value: 0x12_0000_0034, wide: true,
                when: When::EndOfPipe, cpu_visible: false,
            },
        }
    }

    #[test]
    fn command_read_requires_unbroken_nonoverlapping_history() {
        let mut labels = SubmittedLabels::default();
        let q = QueueId(0);
        let ticket = |seq| Ticket { queue: q, seq };
        let other = LABEL + 8;
        labels.record(GuestQueue(0), ticket(2), TicketSet::EMPTY, writes(&[release()]));
        assert_eq!(labels.last_conflict(q, 0, 2, other, 4), 2, "missing first ticket");
        assert_eq!(labels.last_conflict(q, 1, 3, other, 4), 3, "unrecorded tail");
        assert_eq!(labels.last_conflict(q, 1, 2, LABEL + 4, 4), 2, "overlap");
        assert_eq!(labels.last_conflict(q, 1, 2, other, 4), 0);
        labels.record(GuestQueue(0), ticket(3), TicketSet::EMPTY, vec![Write::Unknown]);
        assert_eq!(labels.last_conflict(q, 1, 3, other, 4), 3);
        labels.record(GuestQueue(0), ticket(4), TicketSet::EMPTY, vec![]);
        assert_eq!(labels.last_conflict(q, 3, 4, other, 4), 0);
        assert_eq!(labels.last_conflict(q, 1, 4, other, 4), 3, "skip only the disjoint suffix");
        labels.invalidate();
        assert_eq!(labels.last_conflict(q, 3, 4, other, 4), 4);
        labels.record(GuestQueue(0), ticket(5), TicketSet::EMPTY, vec![]);
        labels.submit_failed();
        assert_eq!(labels.last_conflict(q, 4, 5, other, 4), 5);
    }

    #[test]
    fn a_proof_requires_an_enqueued_literal_that_meets_the_comparison() {
        let mut labels = SubmittedLabels::default();
        let done = TicketSet::EMPTY;
        let waiter = GuestQueue(1);
        assert_eq!(labels.writer(waiter, &wait(LABEL, 0x34), done), None);
        labels.record(GuestQueue(0), Ticket { queue: QueueId(0), seq: 7 }, done, writes(&[release()]));
        let ticket = Some(GuestTicket { queue: GuestQueue(0), seq: 7 });
        assert_eq!(labels.writer(waiter, &wait(LABEL, 0x34), done), ticket);
        assert_eq!(labels.writer(waiter, &wait(LABEL + 4, 0x12), done), ticket);
        assert_eq!(labels.writer(waiter, &wait(LABEL + 4, 0x34), done), None);
        assert_eq!(labels.writer(GuestQueue(0), &wait(LABEL, 0x34), done), None);
        assert!(labels.valid(waiter, &wait(LABEL, 0x34), ticket.unwrap()));
        labels.invalidate();
        assert!(!labels.valid(waiter, &wait(LABEL, 0x34), ticket.unwrap()));
        assert_eq!(labels.writer(waiter, &wait(LABEL, 0x34), done), None);
    }

    #[test]
    fn a_host_write_between_proof_and_submit_invalidates_the_label_page() {
        let mut labels = SubmittedLabels::default();
        let done = TicketSet::EMPTY;
        let waiter = GuestQueue(1);
        let cond = wait(LABEL, 0x34);
        labels.record(GuestQueue(0), Ticket { queue: QueueId(0), seq: 7 }, done, writes(&[release()]));
        let receipt = labels.writer(waiter, &cond, done).unwrap();
        labels.host_wrote(LABEL + 4096, 1);
        assert!(labels.valid(waiter, &cond, receipt));
        labels.host_wrote(LABEL + 16, 1);
        assert!(!labels.valid(waiter, &cond, receipt));

        labels.record(GuestQueue(0), Ticket { queue: QueueId(0), seq: 8 }, done, writes(&[release()]));
        let receipt = labels.writer(waiter, &cond, done).unwrap();
        labels.host_wrote_pages(&[LABEL + PAGE, LABEL]);
        assert!(!labels.valid(waiter, &cond, receipt));
    }

    #[test]
    fn another_pending_writer_or_a_later_overwrite_voids_the_proof() {
        let done = TicketSet::EMPTY;
        let mut labels = SubmittedLabels::default();
        let first = Ticket { queue: QueueId(0), seq: 7 };
        let other = Ticket { queue: QueueId(2), seq: 4 };
        let waiter = GuestQueue(1);
        let cond = wait(LABEL, 0x34);
        let overwrite = |va| Entry { item_seq: 0, item: Item::WriteData { va, data: vec![1] } };
        labels.record(GuestQueue(2), other, done, writes(&[overwrite(LABEL + 8)]));
        labels.record(GuestQueue(0), first, done, writes(&[release()]));
        assert!(labels.writer(waiter, &cond, done).is_some());

        let other_later = Ticket { seq: 5, ..other };
        labels.record(GuestQueue(2), other_later, done, writes(&[overwrite(LABEL)]));
        assert_eq!(labels.writer(waiter, &cond, done), None);
        let mut done = done;
        done.add(other_later);
        assert_eq!(labels.writer(waiter, &cond, done), None);

        let next = Ticket { seq: 8, ..first };
        labels.record(GuestQueue(0), next, done, writes(&[release()]));
        assert!(labels.writer(waiter, &cond, done).is_some());
        labels.record(GuestQueue(0), Ticket { seq: 9, ..first }, done, writes(&[release(), overwrite(LABEL)]));
        assert_eq!(labels.writer(waiter, &cond, done), None);
    }
}
