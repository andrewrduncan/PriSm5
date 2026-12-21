//! M7a routing (ARCH-SPEC §15, overhaul/M7a-routing.md): `DS_BACKEND=native` with
//! `DS_NATIVE_STAGES=none|compute` runs the process on Vulkan's list consumer and the native
//! backend together. Each work list is cut where the backend changes:
//! - a direct dispatch goes native when the stage is on and native admits it with a declared
//!   write set (§15 (2)); anything else that does work goes to Vulkan;
//! - an ordering node (label, wait, memory write, barrier) follows the work before it, when the
//!   native backend can run it.
//!
//! Order between the pieces of one queue: a piece on the other backend than the piece before it
//! starts once that piece completed, waited on the CPU and counted (`composite cpu waits`, §15
//! (1); the GPU-side edge comes later). So each queue's completion items reach the front end in
//! queue order without reordering here.
//!
//! Composite's tickets are its own per-queue sequence, one a list, each the last piece's ticket.
use backend_amd::engine::{Access, NativeBackend};
use gpu_backend::*;
use guest_gpu::ir::{Control, Frame, Memory, Op, Sync as GuestSync};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Vulkan hears of a native piece's writes through `gpu_wrote` (GTAHELP, §15 (3)), and its
/// receipt completes the piece's list.
const VULKAN_GPU_WROTE: bool = true;

/// What Composite needs of the native side beyond the trait.
pub trait Routed: Backend {
    /// Itself, as the source Vulkan's `gpu_wrote` polls.
    fn as_backend(&'static self) -> &'static dyn Backend;
    /// The program key of direct dispatch `index` (what decisions are cached under).
    fn dispatch_key(&self, list: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)>;
    /// Err: not native (why); else what the dispatch reads and writes.
    fn admit_dispatch(&self, list: &WorkList, index: usize) -> Result<Access, String>;
    /// Runs the list, or says why not (nothing submitted then); `before` sees what the list
    /// reads and writes before it is submitted and may refuse it.
    fn try_submit_with(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>) -> Result<Ticket, String>;
}

impl Routed for NativeBackend {
    fn as_backend(&'static self) -> &'static dyn Backend {
        self
    }
    fn dispatch_key(&self, list: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)> {
        NativeBackend::dispatch_key(list, index)
    }
    fn admit_dispatch(&self, list: &WorkList, index: usize) -> Result<Access, String> {
        NativeBackend::admit_dispatch(self, list, index)
    }
    fn try_submit_with(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>) -> Result<Ticket, String> {
        NativeBackend::try_submit_with(self, q, list, before)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stages {
    None,
    Compute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Vulkan,
    Native,
}

/// What routing found for a program the first time (by program; descriptor classes are taken
/// as the program's until a per-class key is needed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Refused,
    Unknown,
    /// Admitted, writing nothing.
    Clean,
    /// Admitted, with a declared write set (read again at each dispatch when routed).
    Writes,
    /// Admitted, reading memory through something undeclared (what to make current is not known).
    ReadsUnknown,
}

#[derive(Default)]
struct Lane {
    /// Routing decisions of this queue (its walker's lock only, ARCH-SPEC §15 routing cost).
    decisions: HashMap<(u64, u32, u32, u8), Decision>,
    next: u64,
    /// The backend and ticket of the last piece submitted.
    last: Option<(Side, Ticket)>,
    /// What completes the last piece, when not `last` (Vulkan's receipt for native writes).
    last_done: Option<(Side, Ticket)>,
    /// Composite seq -> the list's last piece, oldest first, until done.
    lists: VecDeque<(u64, Side, Ticket)>,
}

/// Counters (status line and the M7a speed report).
#[derive(Default)]
struct Counts {
    lists: AtomicU64,
    split: AtomicU64,
    pieces: [AtomicU64; 2],
    native_dispatches: AtomicU64,
    vulkan_dispatches: AtomicU64,
    cpu_waits: AtomicU64,
    cpu_wait_us: AtomicU64,
    refused: AtomicU64,
    write_set_unknown: AtomicU64,
    read_set_unknown: AtomicU64,
    made_current: AtomicU64,
    reported_writes: AtomicU64,
    gpu_wrote_missing: AtomicU64,
    late_refusals: AtomicU64,
}

pub struct Composite {
    native: &'static dyn Routed,
    vulkan: &'static dyn Backend,
    stages: Stages,
    caps: Caps,
    lanes: Mutex<HashMap<QueueId, Arc<Mutex<Lane>>>>,
    counts: Counts,
    /// The first refusal reason of each kind, for the status line.
    first_refusal: Mutex<Option<String>>,
}

impl Composite {
    pub fn new(native: &'static dyn Routed, vulkan: &'static dyn Backend, stages: Stages) -> Self {
        let mut caps = native.caps().clone();
        caps.work_lists = true;
        Self { native, vulkan, stages, caps, lanes: Mutex::new(HashMap::new()), counts: Counts::default(), first_refusal: Mutex::new(None) }
    }

    fn lane(&self, q: QueueId) -> Arc<Mutex<Lane>> {
        self.lanes.lock().entry(q).or_default().clone()
    }

    /// Whether the native backend runs `op` when it is in a native piece.
    fn native_runs(op: &Op) -> bool {
        match op {
            Op::Release(r) => r.data_kind() <= 3,
            Op::Wait(w) => w.at.compares_memory(),
            Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address: false, .. }) => true,
            Op::Sync(GuestSync::Event { counters: None, .. } | GuestSync::Acquire { .. } | GuestSync::PfpSyncMe) => true,
            Op::State(_) | Op::Marker(_) | Op::Nop | Op::Control(Control::Rewind { .. }) => true,
            _ => false,
        }
    }

    /// The backend of each work node.
    fn route(&self, lane: &mut Lane, list: &WorkList) -> Vec<Side> {
        let mut sides = Vec::with_capacity(list.work().len());
        let mut prev = Side::Vulkan;
        for (i, w) in list.work().iter().enumerate() {
            let side = match w.node.op {
                Op::Dispatch(guest_gpu::ir::Dispatch::Direct { .. }) if self.stages == Stages::Compute => {
                    let key = self.native.dispatch_key(list, i).expect("a direct dispatch");
                    let decision = match lane.decisions.get(&key) {
                        Some(&d) => d,
                        None => {
                            let d = match self.native.admit_dispatch(list, i) {
                                Ok(Access { reads: None, .. }) => Decision::ReadsUnknown,
                                Ok(Access { writes: None, .. }) => Decision::Unknown,
                                Ok(Access { writes: Some(w), .. }) if w.is_empty() => Decision::Clean,
                                Ok(_) => Decision::Writes,
                                Err(e) => {
                                    self.first_refusal.lock().get_or_insert(e);
                                    Decision::Refused
                                }
                            };
                            lane.decisions.insert(key, d);
                            d
                        }
                    };
                    match decision {
                        // (What it reads and writes is taken again from its own descriptors at
                        // submission: `submit_native`.)
                        Decision::Clean => Side::Native,
                        Decision::Writes if VULKAN_GPU_WROTE => Side::Native,
                        Decision::Writes => {
                            self.counts.gpu_wrote_missing.fetch_add(1, Relaxed);
                            Side::Vulkan
                        }
                        Decision::Unknown => {
                            self.counts.write_set_unknown.fetch_add(1, Relaxed);
                            Side::Vulkan
                        }
                        Decision::ReadsUnknown => {
                            self.counts.read_set_unknown.fetch_add(1, Relaxed);
                            Side::Vulkan
                        }
                        Decision::Refused => {
                            self.counts.refused.fetch_add(1, Relaxed);
                            Side::Vulkan
                        }
                    }
                }
                // (Flips stay with Vulkan, which presents.)
                Op::Frame(Frame::Flip { .. }) => Side::Vulkan,
                ref op if prev == Side::Native && Self::native_runs(op) => Side::Native,
                _ => Side::Vulkan,
            };
            match (side, w.node.op) {
                (Side::Native, Op::Dispatch(_)) => self.counts.native_dispatches.fetch_add(1, Relaxed),
                (Side::Vulkan, Op::Dispatch(_)) => self.counts.vulkan_dispatches.fetch_add(1, Relaxed),
                _ => 0,
            };
            sides.push(side);
            prev = side;
        }
        sides
    }

    /// The labels and memory a native piece's ordering nodes write (its dispatches' writes come
    /// from their descriptors).
    fn ordering_writes(piece: &WorkList) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for w in piece.work() {
            match w.node.op {
                Op::Release(r) if r.data_kind() != 0 => out.push((r.address, if r.data_kind() == 1 { 4 } else { 8 })),
                Op::Memory(Memory::Write { address, .. }) => out.push((address, 4 * piece.body(w).len() as u64)),
                _ => {}
            }
        }
        out
    }

    /// Submits a native piece (ARCH-SPEC §15 (2), (3)): what it reads is made current in guest
    /// memory first; what it writes is reported to Vulkan at once, with its ticket. Returns the
    /// native ticket and, when it wrote, Vulkan's receipt: the piece is complete once that is.
    fn submit_native(&self, q: QueueId, piece: &WorkList) -> Result<(Ticket, Option<Ticket>), String> {
        let mut writes = Vec::new();
        let t = self.native.try_submit_with(q, piece, &mut |access| {
            let (Some(reads), Some(w)) = (&access.reads, &access.writes) else {
                return Err("the piece's descriptors changed: what it reads or writes is not declared".into());
            };
            if !w.is_empty() && !VULKAN_GPU_WROTE {
                return Err("the piece's descriptors changed: it writes, and Vulkan cannot hear of it".into());
            }
            for &(start, size) in reads {
                self.vulkan.make_current(q, GuestRange { start, size }, false);
            }
            self.counts.made_current.fetch_add(reads.len() as u64, Relaxed);
            writes.extend_from_slice(w);
            Ok(())
        })?;
        writes.extend(Self::ordering_writes(piece));
        if !VULKAN_GPU_WROTE || writes.is_empty() {
            return Ok((t, None));
        }
        let mut by = TicketSet::default();
        by.insert(t);
        let ranges: Vec<GuestRange> = writes.iter().map(|&(start, size)| GuestRange { start, size }).collect();
        self.counts.reported_writes.fetch_add(ranges.len() as u64, Relaxed);
        let receipts = self.vulkan.gpu_wrote(&ranges, self.native.as_backend(), &by);
        // (The receipt is the ticket of Vulkan's that is not the native one.)
        Ok((t, receipts.tickets().iter().copied().find(|r| *r != t)))
    }

    /// Waits on the CPU for a piece of the other backend (counted).
    fn edge(&self, side: Side, t: Ticket) {
        let t0 = Instant::now();
        loop {
            let r = match side {
                Side::Vulkan => self.vulkan.wait(t, Duration::from_millis(100)),
                Side::Native => self.native.wait(t, Duration::from_millis(100)),
            };
            if r != WaitResult::Timeout || super::super::shutting_down() {
                break;
            }
        }
        self.counts.cpu_waits.fetch_add(1, Relaxed);
        self.counts.cpu_wait_us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    }

    fn inner_done(&self, side: Side, t: Ticket) -> bool {
        match side {
            Side::Vulkan => self.vulkan.done(t),
            Side::Native => self.native.done(t),
        }
    }

    /// The entry of a Composite ticket; None once it is known done (or never was).
    fn find(&self, t: Ticket) -> Option<(Side, Ticket)> {
        let lane = self.lanes.lock().get(&t.queue).cloned()?;
        let lane = lane.lock();
        lane.lists.iter().find(|e| e.0 >= t.seq).map(|e| (e.1, e.2))
    }
}

impl Backend for Composite {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn describe(&self, out: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(out, "GPU backend: composite (native stages {:?}) over Vulkan's list consumer", self.stages);
        self.native.describe(out);
        self.vulkan.describe(out);
    }

    fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        self.native.set_sink(sink.clone());
        self.vulkan.set_sink(sink);
    }

    fn prepare(&self, p: &ProgramRef, why: Prepare) -> ProgramStatus {
        self.vulkan.prepare(p, why)
    }

    fn mapped(&self, ev: &MapEvent<'_>) {
        self.vulkan.mapped(ev);
        self.native.mapped(ev);
    }

    fn unmapping(&self, ev: &UnmapEvent<'_>) {
        self.vulkan.unmapping(ev);
        self.native.unmapping(ev);
    }

    fn host_wrote(&self, range: GuestRange) {
        self.vulkan.host_wrote(range);
    }

    fn gpu_wrote(&self, ranges: &[GuestRange], source: &'static dyn Backend, by: &TicketSet) -> TicketSet {
        self.vulkan.gpu_wrote(ranges, source, by)
    }

    fn begin_submission(&self, q: QueueId, index: u64, submitted_at: Instant) {
        self.vulkan.begin_submission(q, index, submitted_at);
    }

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        let lane = self.lane(q);
        let mut lane = lane.lock();
        self.counts.lists.fetch_add(1, Relaxed);
        let sides = if self.stages == Stages::None { vec![Side::Vulkan; list.work().len()] } else { self.route(&mut lane, &list) };
        // The pieces: runs of one backend.
        let mut pieces: Vec<(Side, std::ops::Range<u32>)> = Vec::new();
        for (i, &s) in sides.iter().enumerate() {
            match pieces.last_mut() {
                Some((side, r)) if *side == s => r.end = i as u32 + 1,
                _ => pieces.push((s, i as u32..i as u32 + 1)),
            }
        }
        if pieces.is_empty() {
            pieces.push((Side::Vulkan, 0..0));
        }
        if pieces.len() > 1 {
            self.counts.split.fetch_add(1, Relaxed);
        }
        let whole = pieces.len() == 1;
        let mut list = Some(list);
        for (side, range) in pieces {
            if let Some((prev, t)) = lane.last {
                if prev != side {
                    self.edge(prev, t);
                }
            }
            let piece = if whole { list.take().unwrap() } else { list.as_ref().unwrap().slice(range) };
            let t = match side {
                Side::Vulkan => self.vulkan.submit(q, piece),
                Side::Native => match self.submit_native(q, &piece) {
                    Ok((t, receipt)) => {
                        self.counts.pieces[1].fetch_add(1, Relaxed);
                        lane.last = Some((Side::Native, t));
                        lane.last_done = receipt.map(|r| (Side::Vulkan, r));
                        continue;
                    }
                    Err(e) => {
                        // (Admitted, then refused in translation: it runs on Vulkan.)
                        self.counts.late_refusals.fetch_add(1, Relaxed);
                        self.first_refusal.lock().get_or_insert(e);
                        if let Some((Side::Native, t)) = lane.last {
                            self.edge(Side::Native, t);
                        }
                        lane.last = None;
                        self.counts.pieces[0].fetch_add(1, Relaxed);
                        let t = self.vulkan.submit(q, piece);
                        lane.last = Some((Side::Vulkan, t));
                        lane.last_done = None;
                        continue;
                    }
                },
            };
            self.counts.pieces[(side == Side::Native) as usize].fetch_add(1, Relaxed);
            lane.last = Some((side, t));
            lane.last_done = None;
        }
        // Done lists leave the map.
        while lane.lists.front().is_some_and(|&(_, s, t)| self.inner_done(s, t)) {
            lane.lists.pop_front();
        }
        lane.next += 1;
        let seq = lane.next;
        // (A receipt of an earlier piece of this list completes no later than the last piece:
        // the edge before a Vulkan piece after native waited for the native piece, and the
        // receipt's invalidation is what Vulkan's own submission waits for.)
        let (side, t) = lane.last_done.or(lane.last).expect("a piece was submitted");
        lane.lists.push_back((seq, side, t));
        Ticket { queue: q, seq }
    }

    fn satisfied(&self, q: QueueId, cond: &WaitCond) -> bool {
        self.vulkan.satisfied(q, cond)
    }

    fn pending_writer(&self, range: GuestRange) -> Option<TicketSet> {
        // Vulkan's own (global) tickets as they are; native work in flight as the Composite
        // tickets of the lists that hold it.
        let mut set = self.vulkan.pending_writer(range).unwrap_or_default();
        if self.native.pending_writer(range).is_some() {
            for (q, lane) in self.lanes.lock().iter() {
                if let Some(&(seq, Side::Native, _)) = lane.lock().lists.iter().rev().find(|e| e.1 == Side::Native) {
                    set.insert(Ticket { queue: *q, seq });
                }
            }
        }
        (!set.tickets().is_empty()).then_some(set)
    }

    fn make_current(&self, q: QueueId, range: GuestRange, commands: bool) {
        self.vulkan.make_current(q, range, commands);
    }

    fn done(&self, t: Ticket) -> bool {
        // (Vulkan's own tickets: its global sequence, and its receipts for native writes.)
        if t.queue == QueueId::GLOBAL || t.queue.is_raw_receipt() {
            return self.vulkan.done(t);
        }
        self.find(t).is_none_or(|(s, inner)| self.inner_done(s, inner))
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        if t.queue == QueueId::GLOBAL || t.queue.is_raw_receipt() {
            return self.vulkan.wait(t, timeout);
        }
        match self.find(t) {
            None => WaitResult::Complete,
            Some((Side::Vulkan, inner)) => self.vulkan.wait(inner, timeout),
            Some((Side::Native, inner)) => self.native.wait(inner, timeout),
        }
    }

    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult {
        if !self.done(after) {
            return PresentResult::Deferred;
        }
        self.vulkan.present(flip, Ticket::global(0))
    }

    fn budget(&self) -> MemBudget {
        self.vulkan.budget()
    }

    fn device_lost(&self) -> Option<LostInfo> {
        self.vulkan.device_lost().or_else(|| self.native.device_lost())
    }

    fn status(&self, out: &mut String) {
        use std::fmt::Write;
        let c = &self.counts;
        let n = |a: &AtomicU64| a.load(Relaxed);
        let _ = writeln!(
            out,
            "composite: {} programs decided, {} lists ({} split), pieces vulkan {} native {}, dispatches native {} vulkan {}; composite cpu waits {} ({} us); {} ranges made current, {} writes reported; not routed: refused {}, write set unknown {}, read set unknown {}, vulkan gpu_wrote missing {}, refused after admission {}; first refusal: {}",
            self.lanes.lock().values().map(|l| l.lock().decisions.len()).sum::<usize>(),
            n(&c.lists),
            n(&c.split),
            n(&c.pieces[0]),
            n(&c.pieces[1]),
            n(&c.native_dispatches),
            n(&c.vulkan_dispatches),
            n(&c.cpu_waits),
            n(&c.cpu_wait_us),
            n(&c.made_current),
            n(&c.reported_writes),
            n(&c.refused),
            n(&c.write_set_unknown),
            n(&c.read_set_unknown),
            n(&c.gpu_wrote_missing),
            n(&c.late_refusals),
            self.first_refusal.lock().as_deref().unwrap_or("none")
        );
        self.native.status(out);
        out.push('\n');
        self.vulkan.status(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guest_gpu::ir::{Body, Dispatch, Node, Release, Source};
    use guest_gpu::worklist::Builder;

    /// A backend that records what it is given; work completes when `done_upto` says.
    struct Fake {
        name: &'static str,
        caps: Caps,
        next: AtomicU64,
        done_upto: AtomicU64,
        events: &'static Mutex<Vec<String>>,
        /// Admission by work index: true admits with no writes.
        admits: fn(usize) -> bool,
    }

    impl Fake {
        fn leak(name: &'static str, kind: BackendKind, events: &'static Mutex<Vec<String>>, admits: fn(usize) -> bool) -> &'static Fake {
            let caps = Caps { backend: kind, device: name.into(), gfx_level: None, profile: String::new(), available: true, work_lists: true };
            Box::leak(Box::new(Fake { name, caps, next: AtomicU64::new(0), done_upto: AtomicU64::new(0), events, admits }))
        }
        fn record(&self, q: QueueId, list: &WorkList) -> Ticket {
            let seq = self.next.fetch_add(1, Relaxed) + 1;
            self.events.lock().push(format!("{} submit {} nodes {} items", self.name, list.work().len(), list.items().len()));
            Ticket { queue: q, seq }
        }
    }

    impl Backend for Fake {
        fn caps(&self) -> &Caps { &self.caps }
        fn describe(&self, _: &mut String) {}
        fn set_sink(&self, _: Arc<dyn CompletionSink>) {}
        fn prepare(&self, _: &ProgramRef, _: Prepare) -> ProgramStatus { ProgramStatus::Pending }
        fn mapped(&self, _: &MapEvent<'_>) {}
        fn unmapping(&self, _: &UnmapEvent<'_>) {}
        fn host_wrote(&self, _: GuestRange) {}
        fn gpu_wrote(&self, _: &[GuestRange], _: &'static dyn Backend, by: &TicketSet) -> TicketSet { by.clone() }
        fn begin_submission(&self, _: QueueId, _: u64, _: Instant) {}
        fn submit(&self, q: QueueId, list: WorkList) -> Ticket { self.record(q, &list) }
        fn satisfied(&self, _: QueueId, _: &WaitCond) -> bool { true }
        fn pending_writer(&self, _: GuestRange) -> Option<TicketSet> { None }
        fn make_current(&self, _: QueueId, r: GuestRange, _: bool) {
            self.events.lock().push(format!("{} current {:#x}", self.name, r.start));
        }
        fn done(&self, t: Ticket) -> bool { t.seq <= self.done_upto.load(Relaxed) }
        fn wait(&self, t: Ticket, _: Duration) -> WaitResult {
            self.events.lock().push(format!("{} wait {}", self.name, t.seq));
            WaitResult::Complete
        }
        fn present(&self, _: &FlipItem, _: Ticket) -> PresentResult { PresentResult::Presented }
        fn budget(&self) -> MemBudget { MemBudget::default() }
        fn device_lost(&self) -> Option<LostInfo> { None }
        fn status(&self, _: &mut String) {}
    }

    impl Routed for Fake {
        fn as_backend(&'static self) -> &'static dyn Backend { self }
        fn dispatch_key(&self, _: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)> { Some((index as u64, 0, 0, 64)) }
        fn admit_dispatch(&self, _: &WorkList, index: usize) -> Result<Access, String> {
            if (self.admits)(index) { Ok(Access { reads: Some(vec![(0x4000, 64)]), writes: Some(Vec::new()) }) } else { Err(format!("refused {index}")) }
        }
        fn try_submit_with(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>) -> Result<Ticket, String> {
            before(&Access { reads: Some(vec![(0x4000, 64)]), writes: Some(Vec::new()) })?;
            Ok(self.record(q, list))
        }
    }

    fn node(op: Op) -> Node {
        Node { source: Source { address: 0x1000, words: 5 }, header: 0, op }
    }

    /// dispatch, label with an item, dispatch, label.
    fn list() -> WorkList {
        let mut b = Builder::new(64, 1024, 64, &[]);
        let read = |_| 0;
        let dispatch = node(Op::Dispatch(Dispatch::Direct { groups: [1, 1, 1], initiator: 0 }));
        let label = node(Op::Release(Release { event: 0x28, select: 1 << 29, address: 0x2000, data: 1, context: 0 }));
        b.push(dispatch, &read).unwrap();
        let l = b.push(label, &read).unwrap().unwrap();
        b.item(l, 7);
        b.push(dispatch, &read).unwrap();
        b.push(label, &read).unwrap();
        let _ = Body { first: 0, count: 0 };
        b.take(None).0
    }

    #[test]
    fn pieces_follow_admission_and_wait_for_each_other() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |i| i == 0);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::Compute);
        let q = QueueId(0);
        let t = c.submit(q, list());
        // The first dispatch and the label after it (with its item) native; the refused dispatch
        // and what follows Vulkan, after the native piece completed.
        assert_eq!(*EVENTS.lock(), ["vulkan current 0x4000", "native submit 2 nodes 1 items", "native wait 1", "vulkan submit 2 nodes 0 items"]);
        assert!(!c.done(t));
        vulkan.done_upto.store(1, Relaxed);
        assert!(c.done(t));
        // The next list starts on native again: it waits for Vulkan's piece first.
        EVENTS.lock().clear();
        let t2 = c.submit(q, list());
        assert_eq!(*EVENTS.lock(), ["vulkan wait 1", "vulkan current 0x4000", "native submit 2 nodes 1 items", "native wait 2", "vulkan submit 2 nodes 0 items"]);
        assert_eq!(t2.seq, t.seq + 1);
        assert!(!c.done(t2));
    }

    #[test]
    fn vulkan_tickets_are_vulkans() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| true);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::Compute);
        let receipt = Ticket { queue: QueueId::raw_receipt(QueueId(2)), seq: 5 };
        assert!(!c.done(receipt));
        vulkan.done_upto.store(5, Relaxed);
        assert!(c.done(receipt));
        assert_eq!(c.wait(Ticket::global(3), Duration::ZERO), WaitResult::Complete);
        assert_eq!(*EVENTS.lock(), ["vulkan wait 3"]);
    }

    #[test]
    fn stages_none_sends_whole_lists_to_vulkan() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| true);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::None);
        c.submit(QueueId(3), list());
        assert_eq!(*EVENTS.lock(), ["vulkan submit 4 nodes 1 items"]);
    }
}
