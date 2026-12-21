//! Native write receipts retire independently of Vulkan batches. A physical
//! native ticket does not complete the Vulkan receipt until its cache
//! invalidation or Vulkan image handback has finished.

use gpu_backend::{Backend, GuestRange, QueueId, RawWriteReservation, Ticket, TicketSet, WaitResult};
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
use std::time::{Duration, Instant};

use crate::gpu::{self, exec, ranges::Ranges};

enum Submission {
    Reserved,
    Submitted {
        physical: Ticket,
        poll: Box<dyn Fn(Duration) -> WaitResult + Send + Sync>,
    },
    Cancelled,
    Abandoned,
}

struct Job {
    receipt: Ticket,
    writes: Ranges,
    mapping: Mutex<Option<Ranges>>,
    requires_mapping: bool,
    submission: Mutex<Submission>,
    invalidate: Box<dyn Fn(&Ranges) + Send + Sync>,
}

pub(super) struct Reservation {
    job: Arc<Job>,
    finalized: bool,
}

impl Reservation {
    pub(super) fn bind(mut self, physical: Ticket, poll: impl Fn(Duration) -> WaitResult + Send + Sync + 'static) -> TicketSet {
        assert_eq!(QueueId::raw_receipt(physical.queue), self.job.receipt.queue);
        assert!(!self.job.requires_mapping || self.job.mapping.lock().is_some(), "raw submission has no mapping registration");
        *self.job.submission.lock() = Submission::Submitted { physical, poll: Box::new(poll) };
        self.finalized = true;
        CHANGE.notify_all();
        let mut tickets = TicketSet::default();
        tickets.insert(self.job.receipt);
        tickets
    }
}

impl RawWriteReservation for Reservation {
    fn receipt(&self) -> Ticket { self.job.receipt }

    fn register_mapping(&self, ranges: &[GuestRange]) -> bool {
        if !self.job.requires_mapping || self.finalized { return false; }
        let mut access = Ranges::new();
        for r in ranges {
            if r.size != 0 && !gpu::cp::valid(r.start, r.size) { return false; }
            access.insert(r.start, r.size);
        }
        if access.is_empty() || !self.job.writes.iter().all(|(a, n)| access.contains(a, n)) {
            return false;
        }
        let mut mapping = self.job.mapping.lock();
        if mapping.is_some() { return false; }
        *mapping = Some(access);
        MAPPING_ACTIVE.fetch_add(1, Ordering::Release);
        true
    }

    fn gpu_wrote(self: Box<Self>, source: &'static dyn Backend, by: &TicketSet) -> TicketSet {
        let &[physical] = by.tickets() else {
            panic!("raw write notification requires one native segment ticket");
        };
        self.bind(physical, move |timeout| source.wait(physical, timeout))
    }

    fn cancel(mut self: Box<Self>) {
        *self.job.submission.lock() = Submission::Cancelled;
        self.finalized = true;
        CHANGE.notify_all();
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.finalized {
            // Submission may have begun. An implicit cancellation would let
            // readers or mapping changes race a GPU write. Stop the run.
            *self.job.submission.lock() = Submission::Abandoned;
            CHANGE.notify_all();
        }
    }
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
static MAPPING_ACTIVE: AtomicU64 = AtomicU64::new(0);
// This census identifies the conservative waits while the GPU-edge route
// is being connected. Opaque lists may do CPU-side lookups or use mirrors.
#[derive(Clone, Copy)]
pub(super) enum WaitKind {
    UnresolvedList,
    KnownList,
    MakeCurrent,
    HomeWriteback,
    ShaderRegistration,
}

const WAIT_KINDS: [(WaitKind, &str); 5] = [
    (WaitKind::UnresolvedList, "unresolved work list"),
    (WaitKind::KnownList, "known work list"),
    (WaitKind::MakeCurrent, "make_current (no stale home at precheck)"),
    (WaitKind::HomeWriteback, "make_current (stale home at precheck)"),
    (WaitKind::ShaderRegistration, "shader registration"),
];
static WAITS: [AtomicU64; WAIT_KINDS.len()] = [const { AtomicU64::new(0) }; WAIT_KINDS.len()];
static WAIT_US: [AtomicU64; WAIT_KINDS.len()] = [const { AtomicU64::new(0) }; WAIT_KINDS.len()];
static LABEL_DEFERS: AtomicU64 = AtomicU64::new(0);

pub(super) fn defer_label() {
    LABEL_DEFERS.fetch_add(1, Ordering::Relaxed);
}

/// Publish before actual native submission, while the caller excludes
/// mapping changes and the Vulkan recorder is parked.
pub(super) fn reserve(q: QueueId, writes: Ranges) -> Box<dyn RawWriteReservation> {
    Box::new(reserve_with(q, writes, exec::retire_native_raw_writes))
}

pub(super) fn reserve_access(q: QueueId, writes: Ranges) -> Box<dyn RawWriteReservation> {
    Box::new(reserve_inner(q, writes, true, exec::retire_native_raw_writes))
}

/// Hold these access hazards on the existing per-lane receipt worker. The
/// submitted completion callback waits for the Vulkan acquire and publishes
/// the image cache update itself, so raw-buffer invalidation must not run.
#[cfg(target_os = "linux")]
pub(super) fn reserve_image_handback(q: QueueId, hazards: Ranges) -> Reservation {
    reserve_inner(q, hazards, true, |_| ())
}

pub(super) fn reserve_uniform_fill(q: QueueId, range: GuestRange, word: u32) -> Box<dyn RawWriteReservation> {
    let mut writes = Ranges::new();
    writes.insert(range.start, range.size);
    Box::new(reserve_inner(q, writes, true, move |writes| {
        exec::retire_native_uniform_fill(writes, range, word);
    }))
}

fn reserve_with(
    q: QueueId,
    writes: Ranges,
    invalidate: impl Fn(&Ranges) + Send + Sync + 'static,
) -> Reservation {
    reserve_inner(q, writes, false, invalidate)
}

fn reserve_inner(
    q: QueueId,
    writes: Ranges,
    requires_mapping: bool,
    invalidate: impl Fn(&Ranges) + Send + Sync + 'static,
) -> Reservation {
    let queue = QueueId::raw_receipt(q);
    let mut state = STATE.lock();
    if !state.lanes.contains_key(&queue) {
        state.lanes.insert(queue, Lane::default());
        crate::thread::spawn_host("gpu-native-raw", 1 << 20, Box::new(move || worker(queue)))
            .expect("native raw completion worker");
    }
    let lane = state.lanes.get_mut(&queue).unwrap();
    lane.next += 1;
    let receipt = Ticket { queue, seq: lane.next };
    let job = Arc::new(Job {
        receipt, writes, mapping: Mutex::new(None), requires_mapping,
        submission: Mutex::new(Submission::Reserved), invalidate: Box::new(invalidate),
    });
    lane.jobs.push_back(job.clone());
    ACTIVE.fetch_add(1, Ordering::Release);
    // Disable the Vulkan-only cull prefix before native submission.
    if !job.writes.is_empty() { crate::cullread::native_raw_submitted(); }
    drop(state);
    CHANGE.notify_all();
    Reservation { job, finalized: false }
}

pub(super) fn any_pending() -> bool {
    ACTIVE.load(Ordering::Acquire) != 0
}

pub(super) fn mapping_active() -> bool {
    MAPPING_ACTIVE.load(Ordering::Acquire) != 0
}

/// A mapping writer holds MEM while querying. Only the receipt worker removes
/// a registration, after the physical work and its cache invalidation end.
pub(super) fn mapping_pending(base: u64, size: u64) -> TicketSet {
    let mut tickets = TicketSet::default();
    if size == 0 || !mapping_active() { return tickets; }
    let state = STATE.lock();
    for lane in state.lanes.values() {
        if let Some(job) = lane.jobs.iter().rev().find(|j| {
            j.mapping.lock().as_ref().is_some_and(|ranges| ranges.overlaps(base, size))
        }) {
            tickets.insert(job.receipt);
        }
    }
    tickets
}

pub(super) fn mapping_ranges(ticket: Ticket) -> Vec<(u64, u64)> {
    let state = STATE.lock();
    state.lanes.get(&ticket.queue).and_then(|lane| lane.jobs.iter().find(|j| j.receipt == ticket))
        .and_then(|job| job.mapping.lock().as_ref().map(|ranges| ranges.iter().collect()))
        .unwrap_or_default()
}

pub(super) fn overlaps(base: u64, size: u64) -> bool {
    size != 0 && any_pending() && STATE.lock().lanes.values().any(|lane| {
        lane.jobs.iter().any(|j| j.writes.overlaps(base, size))
    })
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
            !j.writes.is_empty() && ranges.is_none_or(|ranges| j.writes.overlaps_any(ranges))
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
    exec::DEVICE_LOST.load(Ordering::Acquire) || result(&STATE.lock(), receipt) != WaitResult::Timeout
}

pub(super) fn wait(receipt: Ticket, timeout: Duration) -> WaitResult {
    let start = Instant::now();
    let mut state = STATE.lock();
    loop {
        if exec::DEVICE_LOST.load(Ordering::Acquire) || gpu::shutting_down() {
            return WaitResult::Failed;
        }
        let status = result(&state, receipt);
        if status != WaitResult::Timeout {
            return status;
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
pub(super) fn wait_recording(tickets: &TicketSet, kind: WaitKind) -> bool {
    let start = Instant::now();
    WAITS[kind as usize].fetch_add(1, Ordering::Relaxed);
    let complete = tickets.tickets().iter().all(|&ticket| loop {
        match wait(ticket, Duration::from_millis(100)) {
            WaitResult::Complete => break true,
            WaitResult::Failed => {
                if !gpu::shutting_down() && exec::lose_device() {
                    crate::error!("gpu: native raw receipt {ticket:?} failed");
                }
                break false;
            }
            WaitResult::Timeout => {
                if exec::DEVICE_LOST.load(Ordering::Relaxed) || gpu::shutting_down() {
                    break false;
                }
                if start.elapsed() >= HANG {
                    if exec::lose_device() {
                        crate::error!("gpu: native raw receipt {ticket:?} did not retire in {} s", HANG.as_secs());
                    }
                    break false;
                }
            }
        }
    });
    WAIT_US[kind as usize].fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
    complete
}

fn worker(queue: QueueId) {
    loop {
        let job = {
            let mut state = STATE.lock();
            loop {
                if gpu::shutting_down() || exec::DEVICE_LOST.load(Ordering::Acquire) { return; }
                let lane = state.lanes.get(&queue).unwrap();
                if let Some(job) = lane.jobs.front() { break job.clone(); }
                CHANGE.wait_for(&mut state, Duration::from_millis(100));
            }
        };
        // Each physical queue has its own receipt worker, distinct from
        // Vulkan completion. An image cache wait in
        // one raw lane cannot hold up another lane that needs no image lock.
        let (status, cancelled) = {
            let submission = job.submission.lock();
            match &*submission {
                Submission::Reserved => (WaitResult::Timeout, false),
                Submission::Submitted { poll, .. } => (poll(Duration::from_millis(100)), false),
                Submission::Cancelled => (WaitResult::Complete, true),
                Submission::Abandoned => (WaitResult::Failed, false),
            }
        };
        match status {
            WaitResult::Timeout => {
                // The reservation may not have been bound yet.
                CHANGE.wait_for(&mut STATE.lock(), Duration::from_micros(100));
                continue;
            }
            WaitResult::Complete => {
                if !cancelled && !job.writes.is_empty() { (job.invalidate)(&job.writes); }
                let mut state = STATE.lock();
                let lane = state.lanes.get_mut(&queue).unwrap();
                let done = lane.jobs.pop_front().unwrap();
                assert_eq!(done.receipt, job.receipt);
                lane.completed = job.receipt.seq;
                if job.mapping.lock().is_some() { MAPPING_ACTIVE.fetch_sub(1, Ordering::Release); }
                ACTIVE.fetch_sub(1, Ordering::Release);
            }
            WaitResult::Failed => {
                // Failed jobs remain pending: no mapping reuse can be
                // authorized by a failed write. Device loss ends the run.
                let physical = match &*job.submission.lock() {
                    Submission::Submitted { physical, .. } => Some(*physical),
                    _ => None,
                };
                if exec::lose_device() {
                    crate::error!("gpu: native raw receipt {:?}, physical {physical:?} failed", job.receipt);
                }
                STATE.lock().lanes.get_mut(&queue).unwrap().failed = true;
                CHANGE.notify_all();
                return;
            }
        }
        CHANGE.notify_all();
    }
}

pub(super) fn status(out: &mut String) {
    use std::fmt::Write;
    let total = WAITS.iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>();
    let us = WAIT_US.iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>();
    if total != 0 {
        let _ = writeln!(out, "    native raw invalidation CPU waits {total} ({us} us)");
        for (kind, name) in WAIT_KINDS {
            let count = WAITS[kind as usize].load(Ordering::Relaxed);
            if count != 0 {
                let _ = writeln!(out, "      {name}: {count} ({} us)", WAIT_US[kind as usize].load(Ordering::Relaxed));
            }
        }
    }
    let labels = LABEL_DEFERS.load(Ordering::Relaxed);
    if labels != 0 {
        let _ = writeln!(out, "    native raw label poll deferrals {labels}");
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn failed_lane_does_not_report_unretired_writes_complete() {
        let queue = QueueId::raw_receipt(QueueId(7));
        let mut state = State::default();
        state.lanes.insert(queue, Lane { next: 3, completed: 1, failed: true, jobs: VecDeque::new() });
        assert_eq!(result(&state, Ticket { queue, seq: 1 }), WaitResult::Complete);
        assert_eq!(result(&state, Ticket { queue, seq: 2 }), WaitResult::Failed);
        assert_eq!(result(&state, Ticket { queue, seq: 3 }), WaitResult::Failed);
        assert_eq!(result(&state, Ticket { queue, seq: 4 }), WaitResult::Failed);
    }

    fn ranges(base: u64) -> Ranges {
        let mut writes = Ranges::new();
        writes.insert(base, 16);
        writes
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires RADV same-VA AMD native queue; run alone under gpu.lock"]
    fn native_gpu_write_receipt_marks_guest_tracking() {
        use backend_amd::{pm4::Ib, queue::{Engine, Queue}, sync, vm::{VmManager, kernel::SectionFiles, table::Section}};
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

        const BYTES: u64 = 64 << 10;
        struct File(OwnedFd);
        impl SectionFiles for File {
            fn fd(&self, sec: Section) -> Option<RawFd> {
                (sec == Section(0)).then(|| self.0.as_raw_fd())
            }
            fn size(&self, _: Section) -> u64 { BYTES }
        }

        gpu::vk::init().unwrap();
        let dev = crate::native_vm::selected_device().unwrap();
        let fd = unsafe { libc::memfd_create(c"native-raw-receipt".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        assert!(fd >= 0);
        let file = Arc::new(File(unsafe { OwnedFd::from_raw_fd(fd) }));
        assert_eq!(unsafe { libc::ftruncate(fd, BYTES as i64) }, 0);
        assert_eq!(unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) }, 0);
        let chunk = gpu::vk::hostmem::dmabuf::chunk_bytes();
        let vm = VmManager::with_residency(dev.clone(), file,
            (crate::mem::GUEST_BASE, crate::mem::GUEST_END),
            Some(crate::native_vm::import_vulkan_residency), Some(chunk)).unwrap();
        let va = crate::mem::GUEST_BASE + (64 << 20);
        vm.mapped(va, BYTES, Some((Section(0), 0)), || sync::TicketSet::EMPTY);
        assert!(vm.gpu_live(va, BYTES));
        // This controlled section is not a CPU guest mapping. The unprotected
        // tracker still records GPU writes to its guest address.
        assert!(!gpu::track::protected());
        let watch = gpu::track::watch(va, 16).unwrap();
        assert!(!gpu::track::take_gpu_written(watch));

        let mut q = Queue::new(&dev, sync::QueueId(0), Engine::Compute { ring: 0 }).unwrap();
        let vals = [0x12345678u32, 0x9abcdef0, 0x11223344, 0x55667788];
        let mut ib = Ib::new(dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12()));
        ib.write_data(va, &vals);
        let ib = q.reserve(&mut ib).unwrap();
        let source_queue = QueueId(3);
        let reservation = reserve_with(source_queue, ranges(va), exec::retire_native_raw_writes);
        let receipt = reservation.receipt();
        assert_eq!(wait(receipt, Duration::ZERO), WaitResult::Timeout);
        let physical = vm.with_bo_list(|| {}, |list| q.submit_reserved(ib, &[], list)).unwrap();
        let physical = match physical {
            Ok(t) => t,
            Err(err) => {
                std::mem::forget(vm);
                std::mem::forget(q);
                panic!("native raw GPU submit: {err:?}");
            }
        };
        let handle = q.handle();
        let tickets = reservation.bind(Ticket { queue: source_queue, seq: physical.seq }, move |timeout| {
            match handle.wait(physical.seq, timeout) {
                Ok(true) if handle.lost().is_none() => WaitResult::Complete,
                Ok(false) => WaitResult::Timeout,
                _ => WaitResult::Failed,
            }
        });
        assert_eq!(tickets.tickets(), &[receipt]);
        let result = wait(receipt, Duration::from_secs(5));
        if result != WaitResult::Complete {
            std::mem::forget(vm);
            std::mem::forget(q);
            panic!("native raw GPU receipt: {result:?}");
        }
        assert!(gpu::track::take_gpu_written(watch));
        gpu::track::unwatch(watch);
        assert!(pending(Some(&[(va, 16)])).tickets().is_empty());
        let mut actual = [0u32; 4];
        assert_eq!(unsafe { libc::pread(fd, actual.as_mut_ptr().cast(), 16, 0) }, 16);
        assert_eq!(actual, vals);
        assert!(dev.new_fault().is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "global native raw worker; run this CPU test alone"]
    fn read_only_mapping_receipt_blocks_writer_without_write_invalidation() {
        let va = crate::mem::GUEST_BASE + (64 << 20);
        let range = GuestRange { start: va, size: 16 };
        let physical_done = Arc::new(AtomicBool::new(false));
        let reservation = reserve_inner(QueueId(4), Ranges::new(), true, |_| panic!("read-only native access invalidated writes"));
        let receipt = reservation.receipt();
        assert!(!reservation.register_mapping(&[]));
        {
            let _guard = crate::mem::MEM.lock();
            assert!(reservation.register_mapping(&[range]));
            assert!(!reservation.register_mapping(&[range]));
            assert_eq!(crate::mem::image_mapping_tickets_for(&[(va, 16)]).tickets(), &[receipt]);
            assert!(crate::mem::image_mapping_tickets_for(&[(va + 16, 16)]).tickets().is_empty());
            assert!(pending(None).tickets().is_empty());
        }
        let poll = physical_done.clone();
        reservation.bind(Ticket { queue: QueueId(4), seq: 1 },
            move |_| if poll.load(Ordering::Acquire) { WaitResult::Complete } else { WaitResult::Timeout });
        let guard = crate::mem::lock_image_mapping_write_with(&[(va, 16)], |t, _| {
            assert_eq!(t, receipt);
            assert!(crate::mem::MEM.try_lock().is_some(), "raw mapping wait held MEM");
            physical_done.store(true, Ordering::Release);
            wait(t, Duration::from_secs(2))
        });
        assert!(crate::mem::image_mapping_tickets_for(&[(va, 16)]).tickets().is_empty());
        drop(guard);
        assert!(!mapping_active());

        let write = reserve_inner(QueueId(4), ranges(va), true, |_| panic!("cancelled write invalidated"));
        assert!(!write.register_mapping(&[GuestRange { start: va + 16, size: 16 }]));
        {
            let _guard = crate::mem::MEM.lock();
            assert!(write.register_mapping(&[range]));
        }
        let t = write.receipt();
        Box::new(write).cancel();
        assert_eq!(wait(t, Duration::from_secs(2)), WaitResult::Complete);
        assert!(!mapping_active());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "isolated CPU guest mapping and raw worker fixture"]
    fn direct_release_waits_for_raw_read_across_physical_aliases() {
        use crate::mem::{self, MEM, PAGE, VmaKind};
        mem::reserve_guest_range().unwrap();
        let physical_done = Arc::new(AtomicBool::new(false));
        struct CompleteOnDrop(Arc<AtomicBool>);
        impl Drop for CompleteOnDrop {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        let _complete = CompleteOnDrop(physical_done.clone());
        let reservation = reserve_inner(QueueId(4), Ranges::new(), true, |_| panic!("raw read invalidated writes"));
        let (phys, va, alias) = {
            let mut m = MEM.lock();
            let phys = m.dmem_allocate(0, mem::DMEM_SIZE, PAGE, PAGE, 0).unwrap();
            let va = m.find_free(mem::MMAP_BASE, 2 * PAGE, PAGE, mem::TITLE_END).unwrap();
            let alias = va + PAGE;
            for addr in [va, alias] {
                m.map(addr, PAGE, VmaKind::Direct, mem::PROT_CPU_READ, phys, 0, "raw mapping alias fixture").unwrap();
            }
            assert!(reservation.register_mapping(&[GuestRange { start: alias, size: 16 }]));
            assert!(mem::image_mapping_tickets_for(&[(va, PAGE)]).tickets().is_empty());
            (phys, va, alias)
        };
        let poll = physical_done.clone();
        reservation.bind(Ticket { queue: QueueId(4), seq: 1 },
            move |_| if poll.load(Ordering::Acquire) { WaitResult::Complete } else { WaitResult::Timeout });
        let waits = mem::image_mapping_wait_counts()[0];
        let writer = std::thread::spawn(move || mem::release_direct_memory_checked(phys, PAGE));
        let deadline = Instant::now() + Duration::from_secs(2);
        while mem::image_mapping_wait_counts()[0] == waits {
            assert!(!writer.is_finished(), "physical alias released before raw read retired");
            assert!(Instant::now() < deadline, "mapping writer did not reach the raw receipt wait");
            std::thread::sleep(Duration::from_millis(1));
        }
        {
            let m = MEM.lock();
            assert_eq!(m.find(va).unwrap().phys, phys);
            assert_eq!(m.find(alias).unwrap().phys, phys);
        }
        physical_done.store(true, Ordering::Release);
        writer.join().unwrap();
        let m = MEM.lock();
        assert!(m.find(va).is_none() && m.find(alias).is_none());
        assert!(!mapping_active());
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
        let reservation = reserve_with(QueueId(1), ranges(a), move |_| {
                entered.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) { std::thread::yield_now(); }
                finished.store(true, Ordering::Release);
            });
        let t = reservation.receipt();
        assert_eq!(wait(t, Duration::ZERO), WaitResult::Timeout);
        let first = reservation.bind(Ticket { queue: QueueId(1), seq: 5 },
            move |_| if poll.load(Ordering::Acquire) { WaitResult::Complete } else { WaitResult::Timeout });
        let other = reserve_with(QueueId(2), ranges(b), |_| {})
            .bind(Ticket { queue: QueueId(2), seq: 1 }, |_| WaitResult::Complete);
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
        let disjoint = reserve_with(QueueId(2), ranges(b), |_| {})
            .bind(Ticket { queue: QueueId(2), seq: 2 }, |_| WaitResult::Complete);
        assert_eq!(wait(disjoint.tickets()[0], Duration::from_secs(2)), WaitResult::Complete);
        assert_eq!(wait(t, Duration::ZERO), WaitResult::Timeout);
        assert_eq!(pending(Some(&[(a, 16)])), first);
        let later = reserve_with(QueueId(1), ranges(a), |_| {})
            .bind(Ticket { queue: QueueId(1), seq: 6 }, |_| WaitResult::Complete);
        assert_eq!(pending(Some(&[(a, 16)])), later);
        assert_eq!(wait(later.tickets()[0], Duration::ZERO), WaitResult::Timeout);
        allow.store(true, Ordering::Release);
        assert_eq!(wait(t, Duration::from_secs(2)), WaitResult::Complete);
        assert!(invalidated.load(Ordering::Acquire));
        assert_eq!(wait(later.tickets()[0], Duration::from_secs(2)), WaitResult::Complete);
        assert!(pending(Some(&[(a, 16)])).tickets().is_empty());
        let cancelled = reserve_with(QueueId(1), ranges(a), |_| panic!("cancelled write invalidated"));
        let t = cancelled.receipt();
        Box::new(cancelled).cancel();
        assert_eq!(wait(t, Duration::from_secs(2)), WaitResult::Complete);
    }
}
