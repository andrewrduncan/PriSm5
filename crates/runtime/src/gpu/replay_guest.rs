//! Guest-side replay observations, independent of cross-queue host submission
//! scheduling. The old executor and a future IR adapter can compare at this
//! seam. Record the packet words actually accessed and resolved work arguments.

use super::replay::Digest;
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static QUEUES: Mutex<Option<BTreeMap<String, Queue>>> = Mutex::new(None);
static FIRST_WORK: Mutex<BTreeMap<String, Vec<WorkObservation>>> = Mutex::new(BTreeMap::new());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WorkObservation {
    pub packet: u64,
    pub kind: &'static str,
    pub state: u64,
    pub work: u64,
}


struct Queue {
    packets: Digest,
    work: Digest,
    packet_count: u64,
    work_count: u64,
    work_observations: Vec<WorkObservation>,
    incomplete: BTreeSet<&'static str>,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            packets: Digest::new(),
            work: Digest::new(),
            packet_count: 0,
            work_count: 0,
            work_observations: Vec::new(),
            incomplete: BTreeSet::new(),
        }
    }
}

#[inline]
pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(super) fn begin() {
    *QUEUES.lock() = Some(BTreeMap::new());
    ACTIVE.store(true, Ordering::Release);
}

pub(super) fn end(iteration: u32, completed: bool, last: bool) {
    ACTIVE.store(false, Ordering::Release);
    let Some(queues) = QUEUES.lock().take() else { return };
    let mut first_work = FIRST_WORK.lock();
    if iteration == 1 {
        first_work.clear();
    }
    for (name, mut q) in queues {
        if iteration == 1 {
            first_work.insert(name.clone(), std::mem::take(&mut q.work_observations));
        } else if let Some(first) = first_work.get(&name) {
            let current = &q.work_observations;
            let difference = first.iter().zip(current).position(|(a, b)| a != b);
            if let Some(at) = difference.or_else(|| (first.len() != current.len()).then_some(first.len().min(current.len()))) {
                crate::info!("guest replay first work difference iteration {iteration} {name}: observation {at}, first {:?}, current {:?}, counts {}/{}", first.get(at), current.get(at), first.len(), current.len());
            }
        }
        if !completed { q.incomplete.insert("iteration incomplete"); }
        let reasons = q.incomplete.into_iter().collect::<Vec<_>>().join(", ");
        crate::info!(
            "guest replay digest v1 iteration {iteration} {name}: packet {:016x} ({}), work {:016x} ({}); coverage observed packet/work{}{}",
            q.packets.finish(), q.packet_count, q.work.finish(), q.work_count,
            if reasons.is_empty() { "" } else { ", partial: " }, reasons,
        );
    }
    if last || !completed {
        first_work.clear();
    }
}

/// Observed reads only: avoid reading extra words from live PM4 or crossing
/// any boundaries that the existing walker would have left unread.
pub(super) struct PacketReads {
    seen: RefCell<BTreeMap<u64, u32>>,
    inconsistent: std::cell::Cell<bool>,
}

impl PacketReads {
    pub(super) fn new() -> Self {
        Self { seen: RefCell::new(BTreeMap::new()), inconsistent: std::cell::Cell::new(false) }
    }

    /// The packet's words could not be read: the stream is partial.
    pub(super) fn unread(&self) {
        self.inconsistent.set(true);
    }

    pub(super) fn note(&self, index: u64, value: u32) {
        let mut seen = self.seen.borrow_mut();
        match seen.entry(index) {
            std::collections::btree_map::Entry::Vacant(entry) => { entry.insert(value); }
            std::collections::btree_map::Entry::Occupied(entry) => {
                if *entry.get() != value { self.inconsistent.set(true); }
            }
        }
    }

    pub(super) fn record(self, name: &str, header: u32, at: u64, count: u64, flow: (u32, u64, u32), speculative: bool) {
        let mut queues = QUEUES.lock();
        let Some(queues) = queues.as_mut() else { return };
        let q = queues.entry(name.into()).or_default();
        let words = self.seen.into_inner();
        q.packet_count += 1;
        q.packets.u64(at);
        q.packets.u32(header);
        q.packets.u64(count);
        q.packets.u64(words.len() as u64);
        for (index, value) in words {
            q.packets.u64(index);
            q.packets.u32(value);
        }
        q.packets.u32(flow.0);
        q.packets.u64(flow.1);
        q.packets.u32(flow.2);
        if self.inconsistent.get() { q.incomplete.insert("changing live payload"); }
        if speculative { q.incomplete.insert("speculative packet execution"); }
        if name.contains("-par") { q.incomplete.insert("parallel worker stream"); }
    }
}

pub(super) fn work(name: &str, observation: WorkObservation, speculative: bool) {
    let mut queues = QUEUES.lock();
    let Some(queues) = queues.as_mut() else { return };
    let q = queues.entry(name.into()).or_default();
    q.work_count += 1;
    q.work.u64(observation.work);
    q.work_observations.push(observation);
    if speculative { q.incomplete.insert("speculative work"); }
    if name.contains("-par") { q.incomplete.insert("parallel worker stream"); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_word_reads_record_only_first_value() {
        let p = PacketReads::new();
        p.note(1, 10);
        p.note(0, 5);
        p.note(1, 10);
        assert_eq!(*p.seen.borrow(), BTreeMap::from([(0, 5), (1, 10)]));
        assert!(!p.inconsistent.get());
        p.note(1, 11);
        assert_eq!(p.seen.borrow().get(&1), Some(&10));
        assert!(p.inconsistent.get());
    }
}
