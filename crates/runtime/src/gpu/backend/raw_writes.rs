//! Native raw-buffer writes retire independently of Vulkan batches and image
//! handbacks. A physical native ticket does not complete the Vulkan receipt:
//! every cache invalidation must have run first.

use gpu_backend::{Backend, QueueId, Ticket, TicketSet, WaitResult};
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Once, atomic::{AtomicU64, Ordering}};
use std::time::{Duration, Instant};

use crate::gpu::{self, exec, ranges::Ranges};

struct Job {
    receipt: Ticket,
    physical: Ticket,
    writes: Ranges,
    poll: Box<dyn Fn() -> WaitResult + Send + Sync>,
    invalidate: Box<dyn Fn(&Ranges) + Send + Sync>,
}

#[derive(Default)]
struct Lane {
    next: u64,
    completed: u64,
    failed: bool,
    jobs: VecDeque<Arc<Job>>,
}

#[derive(Default)]
struct State {
    lanes: BTreeMap<QueueId, Lane>,
}

static STATE: Mutex<State> = Mutex::new(State { lanes: BTreeMap::new() });
static CHANGE: Condvar = Condvar::new();
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);

/// Called under the caller's mapping and recorder exclusion, once per native
/// segment (one physical native queue). Keep the receipt pending even while
/// its worker is applying the cache effects.
pub(super) fn register(writes: Ranges, source: &'static dyn Backend, by: &TicketSet) -> TicketSet {
    let &[physical] = by.tickets() else {
        panic!("raw write notification requires one native segment ticket");
    };
    register_with(writes, physical, move || source.wait(physical, Duration::ZERO), exec::retire_native_raw_writes)
}

fn register_with(
    writes: Ranges,
    physical: Ticket,
    poll: impl Fn() -> WaitResult + Send + Sync + 'static,
    invalidate: impl Fn(&Ranges) + Send + Sync + 'static,
) -> TicketSet {
    let queue = QueueId::raw_receipt(physical.queue);
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        crate::thread::spawn_host("gpu-native-raw", 1 << 20, Box::new(worker))
            .expect("native raw completion worker");
    });
    let mut state = STATE.lock();
    let lane = state.lanes.entry(queue).or_default();
    lane.next += 1;
    let receipt = Ticket { queue, seq: lane.next };
    lane.jobs.push_back(Arc::new(Job {
        receipt, physical, writes, poll: Box::new(poll), invalidate: Box::new(invalidate),
    }));
    ACTIVE.fetch_add(1, Ordering::Release);
    // The cull reader's generated Vulkan-only prefix check cannot represent
    // independent native receipts. Use its full pending-writer path.
    crate::cullread::native_raw_submitted();
    drop(state);
    CHANGE.notify_all();
    let mut tickets = TicketSet::default();
    tickets.insert(receipt);
    tickets
}

pub(super) fn any_pending() -> bool {
    ACTIVE.load(Ordering::Acquire) != 0
}

/// Label-only and simple write lists have a known access set. Let a disjoint
/// label producer record even while another native queue is outstanding.
/// Shader and other opaque operations require the conservative barrier until
/// Composite can prove their full accesses.
pub(super) fn list_ranges(list: &gpu_backend::WorkList) -> Option<Vec<(u64, u64)>> {
    use guest_gpu::ir::{Memory, Op};
    let mut ranges = Vec::new();
    for work in list.work() {
        if work.node.predicated() { return None; }
        match work.node.op {
            Op::Release(r) if r.data_kind() == 0 => {}
            Op::Release(r) if r.data_kind() <= 4 => {
                ranges.push((r.address, if r.data_kind() == 1 { 4 } else { 8 }));
            }
            Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address, address, .. }) => {
                let size = if fixed_address { 4 } else { 4 * list.body(work).len() as u64 };
                ranges.push((address, size));
            }
            Op::Wait(w) if w.at.compares_memory() => {
                ranges.push((w.at.address, if w.at.wide { 8 } else { 4 }));
            }
            Op::Marker(_) | Op::Nop => {}
            _ => return None,
        }
    }
    Some(ranges)
}

pub(super) fn pending(ranges: Option<&[(u64, u64)]>) -> TicketSet {
    let mut tickets = TicketSet::default();
    if !any_pending() {
        return tickets;
    }
    let state = STATE.lock();
    for lane in state.lanes.values() {
        if let Some(job) = lane.jobs.iter().rev().find(|j| {
            ranges.is_none_or(|ranges| j.writes.overlaps_any(ranges))
        }) {
            tickets.insert(job.receipt);
        }
    }
    tickets
}

fn result(state: &State, receipt: Ticket) -> WaitResult {
    let Some(lane) = state.lanes.get(&receipt.queue) else { return WaitResult::Failed };
    if receipt.seq <= lane.completed {
        WaitResult::Complete
    } else if lane.failed || receipt.seq > lane.next {
        WaitResult::Failed
    } else {
        WaitResult::Timeout
    }
}

pub(super) fn done(receipt: Ticket) -> bool {
    result(&STATE.lock(), receipt) != WaitResult::Timeout
}

pub(super) fn wait(receipt: Ticket, timeout: Duration) -> WaitResult {
    let start = Instant::now();
    let mut state = STATE.lock();
    loop {
        let status = result(&state, receipt);
        if status != WaitResult::Timeout {
            return status;
        }
        if gpu::shutting_down() {
            return WaitResult::Failed;
        }
        let left = timeout.saturating_sub(start.elapsed());
        if left.is_zero() {
            return WaitResult::Timeout;
        }
        CHANGE.wait_for(&mut state, left.min(Duration::from_millis(100)));
    }
}

/// Longest a recording thread waits for native raw writes before the GPU counts as hung.
const HANG: Duration = Duration::from_secs(20);

/// Waits for `tickets` (native raw writes a Vulkan recording overlaps). False when one failed,
/// the device is lost or the run is shutting down; a wait past `HANG` loses the device
/// (terminal), so a hung native queue cannot stall recording forever.
pub(super) fn wait_recording(tickets: &TicketSet) -> bool {
    let start = Instant::now();
    WAITS.fetch_add(1, Ordering::Relaxed);
    let complete = tickets.tickets().iter().all(|&ticket| loop {
        match wait(ticket, Duration::from_millis(100)) {
            WaitResult::Complete => break true,
            WaitResult::Failed => break false,
            WaitResult::Timeout => {
                if exec::DEVICE_LOST.load(Ordering::Relaxed) || gpu::shutting_down() {
                    break false;
                }
                if start.elapsed() >= HANG {
                    if exec::lose_device() {
                        crate::error!("gpu: native raw write {ticket:?} not done after {} s: the GPU is hung", HANG.as_secs());
                    }
                    break false;
                }
            }
        }
    });
    WAIT_US.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
    complete
}

fn worker() {
    loop {
        let jobs: Vec<_> = {
            let mut state = STATE.lock();
            while state.lanes.values().all(|lane| lane.jobs.is_empty() || lane.failed) {
                if gpu::shutting_down() { return; }
                CHANGE.wait_for(&mut state, Duration::from_millis(100));
            }
            state.lanes.values().filter(|lane| !lane.failed)
                .filter_map(|lane| lane.jobs.front().cloned()).collect()
        };
        let mut progressed = false;
        // Poll each independent queue. A native ticket on one queue must not
        // prevent retiring a disjoint queue, or block the Vulkan completion
        // thread that may still have to write a label or release a flip.
        for job in jobs {
            match (job.poll)() {
                WaitResult::Timeout => continue,
                WaitResult::Complete => {
                    (job.invalidate)(&job.writes);
                    let mut state = STATE.lock();
                    let lane = state.lanes.get_mut(&job.receipt.queue).unwrap();
                    let done = lane.jobs.pop_front().unwrap();
                    assert_eq!(done.receipt, job.receipt);
                    lane.completed = job.receipt.seq;
                    ACTIVE.fetch_sub(1, Ordering::Release);
                }
                WaitResult::Failed => {
                    if exec::lose_device() {
                        crate::error!("gpu: native raw writer {:?} failed", job.physical);
                    }
                    STATE.lock().lanes.get_mut(&job.receipt.queue).unwrap().failed = true;
                }
            }
            progressed = true;
            CHANGE.notify_all();
        }
        if !progressed {
            if gpu::shutting_down() { return; }
            CHANGE.wait_for(&mut STATE.lock(), Duration::from_micros(100));
        }
    }
}

pub(super) fn status(out: &mut String) {
    use std::fmt::Write;
    if WAITS.load(Ordering::Relaxed) != 0 {
        let _ = writeln!(out, "    native raw invalidation CPU waits {} ({} us)",
            WAITS.load(Ordering::Relaxed), WAIT_US.load(Ordering::Relaxed));
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn ranges(base: u64) -> Ranges {
        let mut writes = Ranges::new();
        writes.insert(base, 16);
        writes
    }

    #[test]
    #[ignore = "global native raw worker; run this CPU test alone"]
    fn receipt_waits_for_invalidation_and_independent_lanes_progress() {
        let a = 0x70_0123_4000;
        let b = a + 0x1000;
        let physical_done = Arc::new(AtomicBool::new(false));
        let invalidating = Arc::new(AtomicBool::new(false));
        let invalidated = Arc::new(AtomicBool::new(false));
        let allow = Arc::new(AtomicBool::new(false));
        // Release the worker on panic too.
        struct Release(Arc<AtomicBool>);
        impl Drop for Release {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        let _release = Release(allow.clone());
        let poll = physical_done.clone();
        let (entered, finished, release) = (invalidating.clone(), invalidated.clone(), allow.clone());
        let first = register_with(ranges(a), Ticket { queue: QueueId(1), seq: 5 },
            move || if poll.load(Ordering::Acquire) { WaitResult::Complete } else { WaitResult::Timeout },
            move |_| {
                entered.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) { std::thread::yield_now(); }
                finished.store(true, Ordering::Release);
            });
        let t = first.tickets()[0];
        let other = register_with(ranges(b), Ticket { queue: QueueId(2), seq: 1 },
            || WaitResult::Complete, |_| {});
        let other = other.tickets()[0];
        assert_eq!(wait(other, Duration::from_secs(2)), WaitResult::Complete);
        assert_eq!(wait(t, Duration::ZERO), WaitResult::Timeout);
        assert_eq!(pending(Some(&[(a, 16)])), first);
        assert!(pending(Some(&[(b, 16)])).tickets().is_empty());

        physical_done.store(true, Ordering::Release);
        let start = Instant::now();
        while !invalidating.load(Ordering::Acquire) {
            assert!(start.elapsed() < Duration::from_secs(2));
            std::thread::yield_now();
        }
        assert!(!invalidated.load(Ordering::Acquire));
        assert_eq!(wait(t, Duration::ZERO), WaitResult::Timeout);
        assert_eq!(pending(Some(&[(a, 16)])), first);
        allow.store(true, Ordering::Release);
        assert_eq!(wait(t, Duration::from_secs(2)), WaitResult::Complete);
        assert!(invalidated.load(Ordering::Acquire));
        assert!(pending(Some(&[(a, 16)])).tickets().is_empty());
    }
}
