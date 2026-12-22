//! Submission and completion (DESIGN.md §5, §6; ARCH-SPEC §10 on B4 and 4.5).
//!
//! One `Lane` per guest queue: its amdgpu context and timeline (`queue::Queue`), the submitted
//! and completed points, and the CPU-visible effects still owed. A list of items becomes host PM4
//! on that lane; every item with a CPU-visible effect (`Notify`, a `LabelWrite` the CPU must see)
//! ends a kernel submission, so its timeline point is the item's completion: item granularity
//! without polling. The kernel's fence after the IB runs after the IB's end-of-pipe writes, so
//! when the point signals, guest memory holds the label (§10's label rule).
//!
//! One retire thread waits on every lane's next point, and when lanes advance it calls the sink
//! for their effects in queue order and retires VM tombstones (§10 B3). A context reset fails the
//! lane's outstanding tickets: they count as done and their effects are still delivered, logged
//! "after device loss" (4.5).
//!
//! The item vocabulary here is the subset of ARCH-SPEC §3.2 the native compute path executes
//! today, in host terms; it is replaced by `gpu-backend`'s `WorkList` when M5 lands.
use crate::device::Device;
use crate::pm4::{CacheInvalidate, Cmp, Dispatch, Ib};
use crate::queue::{self, Engine, Queue, QueueError, QueueHandle};
use crate::sync::{QueueId, Ticket, TicketSet, MAX_QUEUES};
use crate::vm::VmManager;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Called for every item with a CPU-visible effect, in queue order, after the item completed
/// (ARCH-SPEC §10 on B4).
pub trait CompletionSink: Send + Sync {
    fn reached(&self, q: QueueId, item_seq: u64);
}

/// When a label write lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    /// When the CP reaches it (WRITE_DATA): earlier dispatches may still run.
    Immediate,
    /// After all earlier work on the queue finished, caches written back (RELEASE_MEM).
    EndOfPipe,
}

#[derive(Clone, Debug)]
pub enum Item {
    Dispatch(Dispatch),
    /// A dispatch whose group counts the GPU reads at `args` (guest VA, three dwords).
    DispatchIndirect { d: Dispatch, args: u64 },
    /// Earlier dispatches finish and their writes are visible to later ones (a guest
    /// CS_PARTIAL_FLUSH + ACQUIRE_MEM pair).
    Barrier,
    /// Full native CP barrier for memory consumed by both graphics and compute.
    CpBarrier { instruction: bool },
    PfpSyncMe,
    OcclusionSample { va: u64 },
    WriteData { va: u64, data: Vec<u32> },
    PredicatedWriteData { va: u64, data: Vec<u32>, address: u64, control: u32 },
    CopyData { src: u64, dst: u64, wide: bool },
    ClockCopy { va: u64, wide: bool },
    DmaCopy { src: u64, dst: u64, bytes: u64 },
    DmaFill { dst: u64, bytes: u64, value: u32 },
    LabelWrite { va: u64, value: u64, wide: bool, when: When, cpu_visible: bool },
    /// Later items run once `(mem[va] & mask) cmp reference`, with caches invalidated after.
    /// `writer`: the front end's knowledge of the ticket that writes the label (KnownWriter).
    /// How it is resolved (DESIGN.md §5.2; a GPU poll may stall other queues sharing its HW queue):
    /// - writer on this queue: an in-IB WAIT_REG_MEM (queue order satisfies it);
    /// - writer on another queue: a kernel syncobj wait on that ticket, then WAIT_REG_MEM as the
    ///   value check (immediate when the hint is right);
    /// - no writer known: the submitting thread waits on the CPU until the value holds (guest
    ///   reader, `set_guest_reader`), then submits the rest.
    LabelWait { va: u64, reference: u32, mask: u32, cmp: Cmp, writer: Option<Ticket> },
    /// A guest-visible CPU effect at this point of the queue (EOP interrupt, HLE event).
    Notify,
    /// Ready PM4 words (a native draw: state, programs, draw packet, colour flush). Graphics
    /// queue only.
    Raw(Vec<u32>),
    /// A native GFX12 draw that may share its acquire and drain with its neighbours
    /// (`draw_runs`): its words, the span of its head's acquire, where its drain begins, and what
    /// the run planner needs (None: never in a run).
    Draw { words: Vec<u32>, acquire: (u32, u32), tail: u32, run: Option<Box<crate::draw_runs::DrawRunFacts>> },
    /// The GPU's 64-bit clock at `va` once earlier work is done (RELEASE_MEM's timestamp; the
    /// host clock, 100 MHz on RDNA like the console's).
    Timestamp { va: u64 },
}

impl Item {
    /// The guest byte ranges read and written by a CP item. Shader and draw
    /// resource footprints are supplied separately.
    pub(crate) fn cp_access(&self) -> (Option<(u64, u64)>, Option<(u64, u64)>) {
        match self {
            Self::WriteData { va, data } => (None, Some((*va, data.len() as u64 * 4))),
            Self::PredicatedWriteData { va, data, address, control } => {
                let width = if (control >> 16) & 7 == 3 { 8 } else { 4 };
                (Some((*address, width)), Some((*va, data.len() as u64 * 4)))
            }
            Self::CopyData { src, dst, wide } => {
                let width = if *wide { 8 } else { 4 };
                (Some((*src, width)), Some((*dst, width)))
            }
            Self::DmaCopy { src, dst, bytes } => (Some((*src, *bytes)), Some((*dst, *bytes))),
            Self::DmaFill { dst, bytes, .. } => (None, Some((*dst, *bytes))),
            Self::LabelWrite { va, wide, .. } | Self::ClockCopy { va, wide } =>
                (None, Some((*va, if *wide { 8 } else { 4 }))),
            Self::LabelWait { va, .. } => (Some((*va, 4)), None),
            Self::Timestamp { va } => (None, Some((*va, 8))),
            Self::OcclusionSample { va } => (None, Some((*va, 256))),
            _ => (None, None),
        }
    }

    pub(crate) fn cp_memory_ranges(&self) -> impl Iterator<Item = (u64, u64)> {
        let (read, write) = self.cp_access();
        [read, write].into_iter().flatten()
    }

    fn effect(&self) -> bool {
        matches!(self, Item::Notify | Item::LabelWrite { cpu_visible: true, .. })
    }
}

/// A leading partial flush reads no memory. Defer the initial acquire through
/// that flush so the first barrier can perform both invalidations. Any other
/// first item (including a wait that could split the IB) keeps the preamble.
fn start_list(ib: &mut Ib, list: &[Entry], initial: CacheInvalidate, combine: bool) -> Option<CacheInvalidate> {
    if combine && matches!(list.first().map(|entry| &entry.item), Some(Item::Barrier | Item::CpBarrier { .. })) {
        Some(initial)
    } else {
        ib.acquire_cache(initial);
        None
    }
}

fn acquire_barrier(ib: &mut Ib, pending: &mut Option<CacheInvalidate>, mut scope: CacheInvalidate) {
    if let Some(first) = pending.take() {
        scope.instruction |= first.instruction;
        scope.vector |= first.vector;
        scope.scalar |= first.scalar;
        scope.l2 |= first.l2;
    }
    ib.acquire_cache(scope);
}

/// What the barrier at `list[at]` invalidates. Work of one list reads what its shaders wrote through
/// GL2, so between shaders only V$ and K$ are dropped, as RADV does; the CPU's writes were made
/// visible by the acquire at the list's start. GL2 is written back and invalidated beside anything
/// that goes past it: the CP (and the geometry engine) on gfx12, whose memory accesses do not use GL2
/// (Mesa's `cp_sdma_ge_use_system_memory_scope`), and a label the CPU may poll, since gfx12's release
/// writes nothing back (`Ib::release`). `DS_NATIVE_BARRIER_L2=1`: at every barrier, as before.
fn barrier_cache(list: &[Entry], at: usize) -> CacheInvalidate {
    static ALWAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let always = *ALWAYS.get_or_init(|| std::env::var("DS_NATIVE_BARRIER_L2").as_deref() == Ok("1"));
    let l2 = always || !between_shaders(list, at);
    crate::engine::time(if l2 { "barrier: with GL2" } else { "barrier: without GL2" }, std::time::Duration::ZERO);
    CacheInvalidate { l2, ..CacheInvalidate::CONSERVATIVE }
}

/// Whether only direct dispatches stand between `list[at]` and the barriers (or ends) around it.
fn between_shaders(list: &[Entry], at: usize) -> bool {
    let barrier = |e: &&Entry| matches!(e.item, Item::Barrier | Item::CpBarrier { .. });
    let shader = |e: &Entry| matches!(e.item, Item::Dispatch(_) | Item::Notify | Item::PfpSyncMe);
    list[..at].iter().rev().take_while(|e| !barrier(e)).all(shader)
        && list[at + 1..].iter().take_while(|e| !barrier(e)).all(shader)
}

/// One item and the front end's sequence number for it (what the sink reports).
#[derive(Clone, Debug)]
pub struct Entry {
    pub item_seq: u64,
    pub item: Item,
}

struct Lane {
    q: Mutex<Queue>,
    h: QueueHandle,
    submitted: AtomicU64,
    completed: AtomicU64,
    /// (timeline point, item seq) of effects not yet delivered, in order.
    effects: Mutex<VecDeque<(u64, u64)>>,
    /// Every ticket from here on failed (0: none).
    failed_from: AtomicU64,
    /// A compute ring (MEC), not the graphics ring.
    mec: bool,
    breadcrumb: Option<Arc<queue::GpuBuf>>,
}

/// Reads a guest dword by guest VA (None: unmapped). Set by the runtime.
pub type GuestReader = Arc<dyn Fn(u64) -> Option<u32> + Send + Sync>;

// A zero proof lives only across adjacent full-page DMA clears in one
// graphics IB. Nothing is remembered across submissions or another item
// (including any write, wait, barrier or completion). Thus a subsequent CPU
// access, shadow write-back or remap never inherits a previous IB's zeros.
#[derive(Default)]
struct ZeroRun(Option<(u64, u64)>);

impl ZeroRun {
    fn repeated(&mut self, item: &Item) -> bool {
        let previous = self.0.take();
        let Item::DmaFill { dst, bytes, value: 0 } = *item else { return false };
        if bytes == 0 || (dst | bytes) & 4095 != 0 { return false; }
        let Some(end) = dst.checked_add(bytes) else { return false };
        self.0 = Some((dst, end));
        previous.is_some_and(|(a, b)| a <= dst && end <= b)
    }
}

#[test]
fn native_writers_break_the_zero_run() {
    let mut run = ZeroRun::default();
    let clear = Item::DmaFill { dst: 4096, bytes: 8192, value: 0 };
    assert!(!run.repeated(&clear));
    assert!(run.repeated(&Item::DmaFill { dst: 8192, bytes: 4096, value: 0 }));
    assert!(!run.repeated(&Item::WriteData { va: 8192, data: vec![42] }));
    assert!(!run.repeated(&clear));
    assert!(!run.repeated(&Item::Barrier));
    assert!(!run.repeated(&clear));
    assert!(!run.repeated(&Item::DmaFill { dst: 4096, bytes: 4096, value: 1 }));
    assert!(!run.repeated(&clear));
}

/// `(value & mask) cmp reference`, as WAIT_REG_MEM evaluates it.
pub fn holds(value: u32, reference: u32, mask: u32, cmp: Cmp) -> bool {
    let v = value & mask;
    match cmp {
        Cmp::Always => true,
        Cmp::Less => v < reference,
        Cmp::LessEqual => v <= reference,
        Cmp::Equal => v == reference,
        Cmp::NotEqual => v != reference,
        Cmp::GreaterEqual => v >= reference,
        Cmp::Greater => v > reference,
    }
}

/// Inspect the encoded stream, including draw packets embedded as raw words.
/// Never count opcode-like register values. A partial decode is unusable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PacketCounts {
    pub acquires: u32,
    pub gl2: u32,
    pub partial: u32,
    pub waits: u32,
    pub dispatches: u32,
    /// The code address and group counts (or arguments' offset) of the first dispatches.
    pub first: [(u64, [u32; 3]); 2],
}

fn packet_counts(mut words: &[u32]) -> Option<PacketCounts> {
    use crate::pm4::*;
    let mut counts = PacketCounts::default();
    let mut code = 0;
    while let Some(&header) = words.first() {
        if header == NOP_PAD || header == 0x8000_0000 {
            words = &words[1..];
            continue;
        }
        if header >> 30 != 3 { return None; }
        let length = 2 + ((header >> 16) & 0x3fff) as usize;
        let packet = words.get(..length)?;
        match (header >> 8) & 255 {
            ACQUIRE_MEM => {
                counts.acquires += 1;
                counts.gl2 += u32::from(*packet.get(7)? & (3 << 14) != 0);
            }
            EVENT_WRITE if matches!(packet[1] & 0x3f, 7 | 16) => counts.partial += 1,
            WAIT_REG_MEM => counts.waits += 1,
            SET_SH_REG if packet[1] & 0xffff == (reg::COMPUTE_PGM_LO - 0xb000) / 4 && length >= 4 => {
                code = u64::from(packet[2]) << 8 | u64::from(packet[3]) << 40;
            }
            op @ (DISPATCH_DIRECT | DISPATCH_INDIRECT) => {
                if let Some(first) = counts.first.get_mut(counts.dispatches as usize) {
                    *first = (code, if op == DISPATCH_DIRECT { [packet[1], packet[2], packet[3]] } else { [packet[1], 0, 0] });
                }
                counts.dispatches += 1;
            }
            _ => {}
        }
        words = &words[length..];
    }
    Some(counts)
}

#[test]
fn trace_counts_raw_packets_and_skips_payload_words() {
    let mut ib = Ib::new(true);
    ib.acquire_inv();
    let raw = ib.w.clone();
    ib.write_data(0x1000, &raw);
    ib.w.extend(raw);
    ib.cs_partial_flush();
    ib.ps_partial_flush();
    ib.acquire_cache(CacheInvalidate { l2: false, ..CacheInvalidate::CONSERVATIVE });
    ib.wait_mem(0x1000, 0, u32::MAX, Cmp::Equal);
    ib.pad(256);
    assert_eq!(packet_counts(&ib.w), Some(PacketCounts {
        acquires: 3, gl2: 2, partial: 2, waits: 1, ..Default::default()
    }));
    let mut ib = Ib::new(true);
    for (code_va, groups) in [(0x12_3456_7800, [3, 4, 5]), (0x9900, [6, 7, 8]), (0xaa00, [1; 3])] {
        ib.dispatch(&Dispatch { code_va, rsrc1: 0, rsrc2: 0, rsrc3: 0, threads: [8, 8, 1], groups, tmpring: 0, user: vec![1, 2], initiator: 1 });
    }
    assert_eq!(packet_counts(&ib.w), Some(PacketCounts {
        dispatches: 3, first: [(0x12_3456_7800, [3, 4, 5]), (0x9900, [6, 7, 8])], ..Default::default()
    }));
    assert_eq!(packet_counts(&ib.w[..7]), None);
    assert_eq!(packet_counts(&[crate::pm4::pkt3(crate::pm4::ACQUIRE_MEM, 0), 0]), None);
}

// Only during an explicit native timeline. Each pair of timestamps owns
// its storage until device teardown, including work pending at capture end.
const MAX_PAIRS: u64 = 65536;
struct Stamps {
    calibration: Mutex<Queue>,
    memory: queue::GpuBuf,
    next: AtomicU64,
    active: AtomicBool,
    records: Mutex<Vec<(Ticket, u64, &'static str, Option<PacketCounts>)>>,
}

fn stamp_ib(ib: &mut Ib, gfx12: bool, va: u64) {
    let mut first = Ib::new(gfx12);
    first.copy_timestamp(va, true);
    ib.w.splice(..0, first.w);
    // BOTTOM_OF_PIPE_TS without an additional cache writeback.
    ib.release(va + 8, None, true, false);
}

#[test]
fn timestamps_surround_the_entire_ib_without_a_flush() {
    for gfx12 in [false, true] {
        let mut ib = Ib::new(gfx12);
        ib.acquire_inv();
        let body = ib.w.clone();
        stamp_ib(&mut ib, gfx12, 0x1_0000_1230);
        assert_eq!(ib.w[0], crate::pm4::pkt3(crate::pm4::COPY_DATA, 4));
        assert_eq!(&ib.w[4..6], &[0x1230, 1]);
        assert_eq!(&ib.w[6..6+body.len()], body);
        let tail = &ib.w[6+body.len()..];
        assert_eq!(tail, &[crate::pm4::pkt3(crate::pm4::RELEASE_MEM, 6), 0x528, 3 << 29, 0x1238, 1, 0, 0, 0]);
    }
}

struct Shared {
    stamps: Option<Stamps>,
    reader: Mutex<Option<GuestReader>>,
    /// CPU-resolved waits and the time spent in them (status).
    cpu_waits: AtomicU64,
    cpu_wait_us: AtomicU64,
    dev: Arc<Device>,
    vm: Arc<VmManager>,
    lanes: Vec<Lane>,
    sink: Mutex<Option<Arc<dyn CompletionSink>>>,
    stop: AtomicBool,
    kick: (Mutex<u64>, Condvar),
    lost_logged: AtomicBool,
    /// DS_NATIVE_VM_POKE=N (diagnostic): the buffer whose mapping changes every N graphics submits.
    poke: Mutex<Option<queue::GpuBuf>>,
}

/// The native backend's queues, their completion and their retire thread.
pub struct Queues {
    s: Arc<Shared>,
    retire: Option<std::thread::JoinHandle<()>>,
}

fn reusable_point(accepted: u64, published: u64, failed: bool, stopped: bool) -> bool {
    accepted != 0 && accepted == published && !failed && !stopped
}

impl Queues {
    /// One lane per engine in `engines` (QueueId = index).
    pub fn new(dev: &Arc<Device>, vm: Arc<VmManager>, engines: &[Engine]) -> Result<Queues, String> {
        if engines.len() > MAX_QUEUES {
            return Err(format!("{} queues, at most {MAX_QUEUES}", engines.len()));
        }
        let mut lanes = Vec::new();
        for (i, &e) in engines.iter().enumerate() {
            let q = Queue::new(dev, QueueId(i as u8), e)?;
            let h = q.handle();
            let breadcrumb = if i == 0 && matches!(e, Engine::Gfx)
                && dev.info.gfx.is_some_and(|g| g.is_gfx12())
                && std::env::var("DS_NATIVE_GFX12_BREADCRUMBS").as_deref() == Ok("1")
            {
                let memory = Arc::new(queue::GpuBuf::with(dev, 4096, false, false, true)?);
                memory.write(0, &[0; 8]);
                crate::watchdog::register_breadcrumbs(&memory);
                Some(memory)
            } else { None };
            lanes.push(Lane {
                q: Mutex::new(q),
                h,
                submitted: AtomicU64::new(0),
                completed: AtomicU64::new(0),
                effects: Mutex::new(VecDeque::new()),
                failed_from: AtomicU64::new(0),
                mec: matches!(e, Engine::Compute { .. }),
                breadcrumb,
            });
        }
        let stamps = if std::env::var("DS_NATIVE_IB_TIMES").as_deref() == Ok("1") {
            Some(Stamps {
                // Private calibration submissions never enter the guest timelines.
                calibration: Mutex::new(Queue::new(dev, QueueId(13), Engine::Compute { ring: 0 })?),
                memory: queue::GpuBuf::with(dev, MAX_PAIRS * 16 + 16, false, false, true)?,
                next: AtomicU64::new(0), active: AtomicBool::new(false),
                records: Mutex::new(Vec::with_capacity(8192)),
            })
        } else { None };
        let s = Arc::new(Shared {
            stamps,
            reader: Mutex::new(None),
            cpu_waits: AtomicU64::new(0),
            cpu_wait_us: AtomicU64::new(0),
            dev: dev.clone(),
            vm,
            lanes,
            sink: Mutex::new(None),
            stop: AtomicBool::new(false),
            kick: (Mutex::new(0), Condvar::new()),
            lost_logged: AtomicBool::new(false),
            poke: Mutex::new(None),
        });
        let s2 = s.clone();
        let retire = std::thread::Builder::new().name("native-retire".into()).spawn(move || s2.retire_loop()).map_err(|e| e.to_string())?;
        Ok(Queues { s, retire: Some(retire) })
    }

    pub(crate) fn ib_clock(&self) -> Option<u64> {
        let st = self.s.stamps.as_ref()?;
        // AMDGPU_INFO_TIMESTAMP and the CP counter can have different
        // epochs (over five seconds apart on gfx1151). Sample the exact
        // same CP clock as the IB markers inside the host time bracket.
        let mut queue = st.calibration.lock().unwrap();
        let mut ib = Ib::new(self.s.dev.info.gfx.is_some_and(|g| g.is_gfx12()));
        let offset = MAX_PAIRS * 16;
        ib.copy_timestamp(st.memory.va + offset, true);
        let ticket = queue.submit(&mut ib, &[], 0).ok()?;
        if !queue.wait(ticket.seq, Duration::from_millis(250)).ok()? { return None; }
        let clock = st.memory.read_u64(offset);
        (clock != 0).then_some(clock)
    }

    pub(crate) fn ib_trace(&self, enable: bool) -> Vec<(Ticket, u64, u64, &'static str, Option<PacketCounts>)> {
        let Some(stamps) = &self.s.stamps else { return Vec::new() };
        let mut records = stamps.records.lock().unwrap();
        stamps.active.store(enable, Ordering::Release);
        if enable {
            records.clear();
            return Vec::new();
        }
        let points: Vec<_> = self.s.lanes.iter().map(|l| l.h.point()).collect();
        let count = records.len();
        let mut spans = Vec::with_capacity(count);
        for (ticket, slot, kind, counts) in records.drain(..) {
            let index = ticket.queue.0 as usize;
            if points[index] < ticket.seq || self.s.lanes[index].failed_from.load(Ordering::Acquire) != 0 {
                continue;
            }
            // SAFETY: slot < MAX_PAIRS, its kernel fence signalled, and a
            // later submission cannot reuse these two aligned u64 words.
            let (a, b) = unsafe {
                let p = stamps.memory.cpu.cast::<u64>().add(slot as usize * 2);
                (p.read_volatile(), p.add(1).read_volatile())
            };
            if a != 0 && a <= b { spans.push((ticket, a, b, kind, counts)); }
        }
        eprintln!("native IB timestamps: {}/{} completed, {} slots used", spans.len(), count, stamps.next.load(Ordering::Relaxed));
        spans
    }

    pub fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        *self.s.sink.lock().unwrap() = Some(sink);
    }

    pub fn set_guest_reader(&self, r: GuestReader) {
        *self.s.reader.lock().unwrap() = Some(r);
    }

    pub fn vm(&self) -> &Arc<VmManager> {
        &self.s.vm
    }

    /// Only reuse a point whose ioctl succeeded. The VM watermark alone
    /// includes reservations published before the kernel accepted the IB.
    pub(crate) fn previous_submission(&self, q: QueueId) -> Option<Ticket> {
        let lane = self.s.lanes.get(q.0 as usize)?;
        let queue = lane.q.lock().unwrap();
        let seq = queue.submitted();
        reusable_point(seq, lane.submitted.load(Ordering::Acquire), queue.failed(seq), crate::watchdog::stopped())
            .then_some(Ticket { queue: q, seq })
    }

    /// The submitted point of every queue: the guard VM tombstones are retired on.
    pub fn submitted(&self) -> TicketSet {
        let mut t = TicketSet::EMPTY;
        for (i, l) in self.s.lanes.iter().enumerate() {
            t.add(Ticket { queue: QueueId(i as u8), seq: l.submitted.load(Ordering::Acquire) });
        }
        t
    }

    /// The completed point of every queue as the retire thread last saw it.
    pub fn completed(&self) -> TicketSet {
        self.s.completed()
    }

    pub fn done(&self, t: Ticket) -> bool {
        let l = &self.s.lanes[t.queue.0 as usize];
        t.seq <= l.completed.load(Ordering::Acquire) || t.seq <= l.h.point()
    }

    /// Waits for `t` (`Ok(true)`: done, failed work included; `Ok(false)`: timed out).
    pub fn wait(&self, t: Ticket, timeout: Duration) -> Result<bool, QueueError> {
        let l = &self.s.lanes[t.queue.0 as usize];
        let ff = l.failed_from.load(Ordering::Acquire);
        if ff != 0 && t.seq >= ff {
            return Ok(true);
        }
        l.h.wait(t.seq, timeout)
    }

    /// A lane's timeline syncobj as an fd (the caller owns and closes it).
    pub fn export_fd(&self, q: QueueId) -> Result<std::os::fd::RawFd, String> {
        self.s.lanes.get(q.0 as usize).ok_or_else(|| format!("no queue {q:?}"))?.h.export_fd()
    }

    /// A lane's timeline point now (0 for a lane that does not exist).
    pub fn point(&self, q: QueueId) -> u64 {
        self.s.lanes.get(q.0 as usize).map_or(0, |l| l.h.point())
    }

    /// The first lane reset, if any.
    pub fn device_lost(&self) -> Option<QueueError> {
        self.s.lanes.iter().find_map(|l| l.h.lost())
    }

    /// The kernel fence of a successfully submitted native ticket. The queue's
    /// VM-visible reservation watermark is published before the ioctl.
    pub fn submitted_dependency(&self, writer: Ticket) -> Result<(u32, u64), String> {
        let lane = self.s.lanes.get(writer.queue.0 as usize).ok_or("unknown native writer queue")?;
        if writer.seq == 0 || writer.seq > lane.q.lock().unwrap().submitted() {
            return Err("native label writer has not been submitted".into());
        }
        Ok((lane.h.syncobj(), writer.seq))
    }

    /// Runs `list` on queue `q`; returns the ticket of its last kernel submission (the list's
    /// completion). May block for IB-arena room (back-pressure).
    pub fn submit(&self, q: QueueId, list: &[Entry]) -> Result<Ticket, QueueError> {
        self.submit_with_initial_cache(q, list, CacheInvalidate::CONSERVATIVE)
    }

    /// The caller holds the resource/mapping ordering proof for the first
    /// kernel IB of this list. Later splits and explicit barriers retain
    /// conservative invalidation until their own scopes are supplied.
    pub fn submit_with_initial_cache(&self, q: QueueId, list: &[Entry], cache: CacheInvalidate) -> Result<Ticket, QueueError> {
        self.submit_after(q, list, cache, &[])
    }

    /// As `submit_with_initial_cache`, the list's first kernel submission waiting GPU-side for
    /// `after` (syncobj handle, timeline point), syncobjs of other APIs included.
    pub fn submit_after(&self, q: QueueId, list: &[Entry], cache: CacheInvalidate, after: &[(u32, u64)]) -> Result<Ticket, QueueError> {
        self.submit_after_inner(q, list, cache, after, None, &mut false)
    }

    /// Composite supplies all guest spans, including any memory-backed PM4
    /// operations. An outer error is safe to fall back from before the first ioctl.
    pub(crate) fn submit_after_access(
        &self, q: QueueId, list: &[Entry], cache: CacheInvalidate,
        after: &[(u32, u64)], spans: &[(u64, u64)],
    ) -> Result<Result<Ticket, QueueError>, String> {
        let mut published = false;
        let result = self.submit_after_inner(q, list, cache, after, Some(spans), &mut published);
        match result {
            Err(QueueError::Submit(reason)) if !published => Err(reason),
            result => Ok(result),
        }
    }

    fn submit_after_inner(
        &self, q: QueueId, list: &[Entry], cache: CacheInvalidate, after: &[(u32, u64)],
        spans: Option<&[(u64, u64)]>, published: &mut bool,
    ) -> Result<Ticket, QueueError> {
        let s = &self.s;
        let lane = s.lanes.get(q.0 as usize).ok_or_else(|| QueueError::Submit(format!("no queue {q:?}")))?;
        let gfx12 = s.dev.info.gfx.is_some_and(|g| g.is_gfx12());
        let mut queue = lane.q.lock().unwrap();
        let access_list = spans.map(|spans| s.vm.prepare_access_bo_list(spans, &[], false))
            .transpose().map_err(QueueError::Submit)?;
        let fresh = |gfx12| {
            let mut ib = Ib::for_ring(gfx12, lane.mec);
            ib.acquire_inv();
            ib
        };
        let mut ib = Ib::for_ring(gfx12, lane.mec);
        static COMBINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let combine = *COMBINE.get_or_init(|| std::env::var("DS_NATIVE_LEAD_ACQUIRE").as_deref() == Ok("1"));
        let mut leading = start_list(&mut ib, list, cache, combine);
        let mut body = false;
        let mut last: Option<Ticket> = None;
        let mut waits: Vec<(u32, u64)> = after.to_vec();
        let kinds = std::cell::Cell::new(0u8);
        let mut flush = |ib: &mut Ib, effect: Option<u64>, queue: &mut Queue, last: &mut Option<Ticket>, waits: &mut Vec<(u32, u64)>| -> Result<(), QueueError> {
            // The arena wait happens here, outside the VM lock. Under it the ticket this submit
            // will get is published (a guest unmapping samples it there); the ioctl runs after.
            if let Some(memory) = &lane.breadcrumb {
                // The CP marks each IB as it enters it: a stalled IB without its mark never
                // began (the ring stands in the kernel's own packets before it).
                let mut enter = Ib::new(gfx12);
                enter.write_data(memory.va + 8, &[(queue.submitted() + 1) as u32]);
                ib.w.splice(0..0, enter.w);
                s.poke(queue.submitted());
            }
            let kind = match kinds.replace(0) {
                0 => "sync", 1 => "compute", 2 => "draw", 3 => "mixed", 4 => "cp",
                5 => "compute+cp", 6 => "draw+cp", _ => "mixed+cp",
            };
            let sample = s.stamps.as_ref().filter(|st| st.active.load(Ordering::Acquire)).and_then(|st| {
                let slot = st.next.fetch_add(1, Ordering::Relaxed);
                if slot >= MAX_PAIRS { return None; }
                let counts = packet_counts(&ib.w);
                stamp_ib(ib, gfx12, st.memory.va + slot * 16);
                Some((st, slot, counts))
            });
            let t0 = std::time::Instant::now();
            let r = queue.reserve(ib)?;
            crate::engine::time("submit: reserve", t0.elapsed());
            let t0 = std::time::Instant::now();
            let next = queue.submitted() + 1;
            let publish = || {
                lane.submitted.store(next, Ordering::Release);
                *published = true;
            };
            let mut publication = std::time::Duration::ZERO;
            let submit = |handle| {
                publication = t0.elapsed();
                queue.submit_reserved(r, waits, handle)
            };
            let t = match &access_list {
                Some(list) => s.vm.with_prepared_access_bo_list(list, publish, submit),
                None => s.vm.with_bo_list(publish, submit).map_err(QueueError::Submit)?,
            }?;
            let elapsed = t0.elapsed();
            crate::engine::time("submit: ioctl (+bo list)", elapsed);
            crate::engine::time("submit: BO list and publication", publication);
            debug_assert_eq!(t.seq, next);
            if let Some((st, slot, counts)) = sample {
                st.records.lock().unwrap().push((t, slot, kind, counts));
            }
            waits.clear();
            if let Some(seq) = effect {
                lane.effects.lock().unwrap().push_back((t.seq, seq));
            }
            *last = Some(t);
            Ok(())
        };
        let mut zero = ZeroRun::default();
        // (DS_NATIVE_DRAW_RUNS: which draws keep their acquire and drain.)
        let runs = crate::draw_runs::enabled().then(|| crate::draw_runs::plan(&list.iter().map(|e| match &e.item {
            Item::Draw { run, .. } => run.as_deref(),
            _ => None,
        }).collect::<Vec<_>>()));
        for (at, e) in list.iter().enumerate() {
            let repeated = q.0 == 0 && !lane.mec && crate::engine::reuse_enabled()
                && zero.repeated(&e.item);
            match &e.item {
                Item::Dispatch(d) => ib.dispatch(d),
                Item::DispatchIndirect { d, args } => ib.dispatch_indirect(d, *args, lane.mec),
                Item::Barrier => {
                    ib.cs_partial_flush();
                    acquire_barrier(&mut ib, &mut leading, barrier_cache(list, at));
                }
                Item::CpBarrier { instruction } => {
                    ib.cs_partial_flush();
                    if !lane.mec {
                        ib.ps_partial_flush();
                    }
                    acquire_barrier(&mut ib, &mut leading, CacheInvalidate { instruction: *instruction, ..barrier_cache(list, at) });
                }
                Item::PfpSyncMe => ib.pfp_sync_me(),
                Item::OcclusionSample { va } => ib.occlusion_sample(*va),
                Item::WriteData { va, data } => ib.write_data(*va, data),
                Item::Raw(words) => ib.w.extend_from_slice(words),
                Item::Draw { words, acquire, tail, .. } => {
                    let keep = runs.as_ref().map_or((true, true), |r| r[at]);
                    if keep != (true, true) {
                        crate::engine::time(if keep.1 { "draw run: ended" } else { "draw run: drain left out" }, std::time::Duration::ZERO);
                    }
                    crate::draw_runs::emit(words, (acquire.0 as usize, acquire.1 as usize), *tail as usize, keep, &mut ib.w);
                }
                Item::PredicatedWriteData { va, data, address, control } => ib.predicated_write_data(*va, data, *address, *control),
                Item::CopyData { src, dst, wide } => {
                    ib.copy_data(*src, *dst, *wide);
                    ib.acquire_inv();
                }
                Item::ClockCopy { va, wide } => ib.copy_timestamp(*va, *wide),
                Item::DmaCopy { src, dst, bytes } => {
                    ib.dma_move(*src, *dst, *bytes, lane.mec);
                    ib.acquire_inv();
                }
                Item::DmaFill { dst, bytes, value } => {
                    if !repeated || !s.vm.unaliased(*dst, *bytes) {
                        ib.dma_fill_on_ring(*dst, *bytes, *value, lane.mec);
                    }
                    ib.acquire_inv();
                }
                Item::LabelWrite { va, value, wide, when, .. } => match when {
                    When::EndOfPipe => ib.release(*va, Some(*value), *wide, true),
                    When::Immediate if *wide => ib.write_data(*va, &[*value as u32, (*value >> 32) as u32]),
                    When::Immediate => ib.write_data(*va, &[*value as u32]),
                },
                Item::LabelWait { va, reference, mask, cmp, writer } => match writer {
                    Some(w) if w.queue == q => {
                        ib.wait_mem(*va, *reference, *mask, *cmp);
                        ib.acquire_inv();
                    }
                    Some(w) => {
                        let other = s.lanes.get(w.queue.0 as usize).ok_or_else(|| QueueError::Submit(format!("LabelWait writer on unknown queue {:?}", w.queue)))?;
                        if body {
                            // The kernel wait applies to a whole submission: end the current one.
                            flush(&mut ib, None, &mut queue, &mut last, &mut waits)?;
                            ib = fresh(gfx12);
                        }
                        waits.push((other.h.syncobj(), w.seq));
                        ib.wait_mem(*va, *reference, *mask, *cmp);
                        ib.acquire_inv();
                    }
                    None => {
                        if body {
                            flush(&mut ib, None, &mut queue, &mut last, &mut waits)?;
                            ib = fresh(gfx12);
                            body = false;
                        }
                        let t0 = std::time::Instant::now();
                        s.cpu_wait(q, *va, *reference, *mask, *cmp)?;
                        crate::engine::time("submit: CPU label wait", t0.elapsed());
                        continue;
                    }
                },
                Item::Notify => {}
                Item::Timestamp { va } => ib.release(*va, None, false, true),
            }
            if let Some(memory) = &lane.breadcrumb {
                let id = match &e.item {
                    Item::Dispatch(d) | Item::DispatchIndirect { d, .. } =>
                        Some(crate::watchdog::breadcrumb_dispatch(d.code_va, d.groups)),
                    Item::Raw(words) | Item::Draw { words, .. } if !words.is_empty() => Some(crate::watchdog::breadcrumb_draw(words)),
                    _ => None,
                };
                if let Some(id) = id {
                    ib.release(memory.va, Some(u64::from(id)), false, true);
                }
            }
            if s.stamps.is_some() {
                kinds.set(kinds.get() | match &e.item {
                    Item::Dispatch(_) | Item::DispatchIndirect { .. } => 1,
                    Item::Raw(w) | Item::Draw { words: w, .. } if !w.is_empty() => 2,
                    Item::Barrier | Item::CpBarrier { .. } | Item::PfpSyncMe | Item::Notify => 0,
                    _ => 4,
                });
            }
            body = true;
            if e.item.effect() {
                flush(&mut ib, Some(e.item_seq), &mut queue, &mut last, &mut waits)?;
                ib = fresh(gfx12);
                body = false;
            }
        }
        if body || last.is_none() || !waits.is_empty() {
            flush(&mut ib, None, &mut queue, &mut last, &mut waits)?;
        }
        drop(queue);
        let (m, cv) = &s.kick;
        *m.lock().unwrap() += 1;
        cv.notify_one();
        Ok(last.expect("at least one submission"))
    }

    /// A single drained compute dispatch with imported image BO residency.
    /// An outer error is a pre-publication refusal. Once published, errors
    /// are terminal for the caller because the queue point is already visible
    /// or the device is lost.
    pub(crate) fn submit_image_dispatch(&self, q: QueueId, d: &Dispatch, extra: &[u32], after: &[(u32, u64)], release_va: u64) -> Result<Result<Ticket, QueueError>, String> {
        let s = &self.s;
        let lane = s.lanes.get(q.0 as usize).ok_or_else(|| format!("no queue {q:?}"))?;
        let mut queue = lane.q.try_lock().map_err(|_| "native compute queue busy")?;
        if let Some(error) = queue.lost() {
            return Ok(Err(error));
        }
        if queue.completed() < queue.submitted() {
            return Err("native compute queue not drained".into());
        }
        let mut ib = Ib::for_ring(s.dev.info.gfx.is_some_and(|g| g.is_gfx12()), lane.mec);
        ib.acquire_inv();
        ib.dispatch(d);
        ib.release(release_va, Some(1), false, true);
        let reserved = queue.reserve(&mut ib).map_err(|e| format!("native image compute reservation failed: {e:?}"))?;
        let next = queue.submitted() + 1;
        let mut published = false;
        let result = s.vm.try_with_bo_list_plus(extra, || {
            lane.submitted.store(next, Ordering::Release);
            published = true;
        }, |list| queue.submit_reserved(reserved, after, list));
        drop(queue);
        match result {
            Ok(result) => {
                let (m, cv) = &s.kick;
                *m.lock().unwrap() += 1;
                cv.notify_one();
                Ok(result)
            }
            Err(e) if published => Ok(Err(QueueError::Submit(e))),
            Err(e) => Err(e),
        }
    }

    pub fn status(&self, out: &mut String) {
        use std::fmt::Write;
        for (i, l) in self.s.lanes.iter().enumerate() {
            let _ = write!(out, "q{i}: submitted {} completed {}; ", l.submitted.load(Ordering::Relaxed), l.completed.load(Ordering::Relaxed));
        }
        let _ = write!(out, "cpu-resolved waits {} ({} us); ", self.s.cpu_waits.load(Ordering::Relaxed), self.s.cpu_wait_us.load(Ordering::Relaxed));
        self.s.vm.status(out);
    }
}

impl Shared {
    /// DS_NATIVE_VM_POKE=N (diagnostic): every N graphics submits a small buffer is mapped at a
    /// new address and the last one unmapped, so the kernel flushes the GPU's address
    /// translation before the next job. A GPU client that work left stuck then shows at once,
    /// not when the title next maps memory.
    fn poke(&self, submitted: u64) {
        static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let every = *EVERY.get_or_init(|| std::env::var("DS_NATIVE_VM_POKE").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        if every != 0 && submitted % every == 0 {
            // (GpuBuf's own unmap and free; no GPU work names it.)
            *self.poke.lock().unwrap() = queue::GpuBuf::new(&self.dev, 1 << 16, false, false).ok();
        }
    }

    /// Blocks until the guest label holds (an unhinted LabelWait). Earlier work on this queue is
    /// already submitted; nothing later is. Polls with a growing interval up to 1 ms.
    fn cpu_wait(&self, q: QueueId, va: u64, reference: u32, mask: u32, cmp: Cmp) -> Result<(), QueueError> {
        let reader = self.reader.lock().unwrap().clone().ok_or_else(|| QueueError::Submit("LabelWait without a known writer needs a guest reader".into()))?;
        let t0 = std::time::Instant::now();
        let mut nap = Duration::from_micros(20);
        let mut warned = false;
        loop {
            match reader(va) {
                Some(v) if holds(v, reference, mask, cmp) => break,
                Some(_) => {}
                None => return Err(QueueError::Submit(format!("LabelWait on unmapped guest VA {va:#x}"))),
            }
            if let Some(e) = self.lanes[q.0 as usize].h.lost() {
                return Err(e);
            }
            if !warned && t0.elapsed() > Duration::from_secs(2) {
                warned = true;
                eprintln!("[native] queue {}: LabelWait at {va:#x} (ref {reference:#x} mask {mask:#x} {cmp:?}) still blocked after 2 s", q.0);
            }
            std::thread::sleep(nap);
            nap = (nap * 2).min(Duration::from_millis(1));
        }
        self.cpu_waits.fetch_add(1, Ordering::Relaxed);
        self.cpu_wait_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn completed(&self) -> TicketSet {
        let mut t = TicketSet::EMPTY;
        for (i, l) in self.lanes.iter().enumerate() {
            t.add(Ticket { queue: QueueId(i as u8), seq: l.completed.load(Ordering::Acquire) });
        }
        t
    }

    fn retire_loop(&self) {
        loop {
            let stopping = self.stop.load(Ordering::Acquire);
            let pending: Vec<(u32, u64)> = self
                .lanes
                .iter()
                .filter(|l| l.submitted.load(Ordering::Acquire) > l.completed.load(Ordering::Acquire))
                .map(|l| (l.h.syncobj(), l.completed.load(Ordering::Acquire) + 1))
                .collect();
            if pending.is_empty() {
                if stopping {
                    return;
                }
                let (m, cv) = &self.kick;
                let g = m.lock().unwrap();
                let _ = cv.wait_timeout(g, Duration::from_millis(50)).unwrap();
            } else {
                // Errors (an invalid point after a reset) fall through to the re-read below.
                let _ = queue::wait_any(&self.dev, &pending, Duration::from_millis(50));
            }
            self.advance();
            if stopping && self.lanes.iter().all(|l| l.submitted.load(Ordering::Acquire) <= l.completed.load(Ordering::Acquire)) {
                return;
            }
        }
    }

    /// Reads every lane's point, delivers the effects now complete in queue order, retires VM
    /// tombstones.
    fn advance(&self) {
        let mut moved = false;
        for (i, l) in self.lanes.iter().enumerate() {
            let old = l.completed.load(Ordering::Acquire);
            let mut p = l.h.point().min(l.submitted.load(Ordering::Acquire));
            if p <= old && l.failed_from.load(Ordering::Acquire) == 0 {
                if let Some(QueueError::Lost { guilty, vram_lost }) = l.h.lost() {
                    // The context is gone: nothing after `old` will run (4.5).
                    l.failed_from.store(old + 1, Ordering::Release);
                    l.q.lock().unwrap().fail_from(old + 1);
                    if !self.lost_logged.swap(true, Ordering::AcqRel) {
                        eprintln!("[native] queue {i}: context reset (guilty {guilty}, vram lost {vram_lost}); tickets after {old} failed, their effects delivered after device loss");
                    }
                }
            }
            if l.failed_from.load(Ordering::Acquire) != 0 {
                p = l.submitted.load(Ordering::Acquire);
            }
            if p <= old {
                continue;
            }
            l.completed.store(p, Ordering::Release);
            moved = true;
            let due: Vec<u64> = {
                let mut e = l.effects.lock().unwrap();
                let mut due = Vec::new();
                while e.front().is_some_and(|&(pt, _)| pt <= p) {
                    due.push(e.pop_front().unwrap().1);
                }
                due
            };
            if !due.is_empty() {
                let sink = self.sink.lock().unwrap().clone();
                if let Some(sink) = sink {
                    for seq in due {
                        sink.reached(QueueId(i as u8), seq);
                    }
                }
            }
        }
        if moved {
            self.vm.retire(&self.completed());
        }
    }
}

impl Drop for Queues {
    fn drop(&mut self) {
        self.s.stop.store(true, Ordering::Release);
        self.s.kick.1.notify_one();
        if let Some(t) = self.retire.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_requires_a_live_accepted_point() {
        assert!(reusable_point(7, 7, false, false));
        assert!(!reusable_point(0, 0, false, false));
        assert!(!reusable_point(7, 8, false, false));
        assert!(!reusable_point(7, 7, true, false));
        assert!(!reusable_point(7, 7, false, true));
    }

    #[test]
    fn a_barrier_keeps_gl2_only_between_shaders() {
        let entry = |item| Entry { item_seq: 0, item };
        let barrier = || entry(Item::Barrier);
        let dispatch = || Dispatch { code_va: 0, rsrc1: 0, rsrc2: 0, rsrc3: 0, threads: [1; 3], groups: [1; 3], tmpring: 0, user: Vec::new(), initiator: 1 };
        let shader = || entry(Item::Dispatch(dispatch()));
        assert!(between_shaders(&[shader(), barrier(), shader()], 1));
        // Everything the CP or the geometry engine reads or writes, on either side.
        for item in [
            Item::WriteData { va: 0x1000, data: vec![1] },
            Item::CopyData { src: 0x1000, dst: 0x2000, wide: false },
            Item::DmaCopy { src: 0x1000, dst: 0x2000, bytes: 4 },
            Item::DispatchIndirect { d: dispatch(), args: 0x1000 },
            Item::Raw(vec![0]),
            Item::LabelWait { va: 0x1000, reference: 1, mask: !0, cmp: Cmp::Equal, writer: None },
            Item::LabelWrite { va: 0x2000, value: 1, wide: false, when: When::EndOfPipe, cpu_visible: false },
        ] {
            assert!(!between_shaders(&[shader(), barrier(), entry(item.clone())], 1), "{item:?} after");
            assert!(!between_shaders(&[entry(item.clone()), barrier(), shader()], 1), "{item:?} before");
            // The barrier next to it does it: these are not its neighbours.
            let far = [entry(item.clone()), barrier(), shader(), barrier(), shader(), barrier(), entry(item)];
            assert!(between_shaders(&far, 3));
        }
    }
    #[test]
    fn only_a_leading_barrier_can_absorb_the_initial_acquire() {
        let entry = |item| Entry { item_seq: 0, item };
        for gfx12 in [false, true] {
            let first = CacheInvalidate { instruction: true, vector: false, scalar: false, l2: true };
            let inner = CacheInvalidate { l2: false, ..CacheInvalidate::CONSERVATIVE };
            for item in [Item::Barrier, Item::CpBarrier { instruction: false }] {
                let mut ib = Ib::new(gfx12);
                let mut pending = start_list(&mut ib, &[entry(item)], first, true);
                assert!(ib.w.is_empty());
                ib.cs_partial_flush();
                acquire_barrier(&mut ib, &mut pending, inner);
                assert!(pending.is_none());
                acquire_barrier(&mut ib, &mut pending, inner);
                let mut expected = Ib::new(gfx12);
                expected.cs_partial_flush();
                expected.acquire_cache(CacheInvalidate { instruction: true, ..CacheInvalidate::CONSERVATIVE });
                expected.acquire_cache(inner);
                assert_eq!(ib.w, expected.w);
                assert_eq!(ib.gl2_invalidates, 1);
            }
            let mut original = Ib::new(gfx12);
            original.acquire_cache(first);
            for (list, combine) in [
                (vec![], true),
                (vec![entry(Item::Barrier)], false),
                (vec![entry(Item::PfpSyncMe), entry(Item::Barrier)], true),
                (vec![entry(Item::Notify), entry(Item::Barrier)], true),
            ] {
                let mut ib = Ib::new(gfx12);
                assert!(start_list(&mut ib, &list, first, combine).is_none());
                assert_eq!(ib.w, original.w);
            }
        }
    }
}

#[test]
#[ignore = "GPU: requires DS_NATIVE_IB_TIMES=1 and the GPU lock"]
fn native_ib_timestamps_use_the_device_clock_on_both_rings() {
    use crate::vm::{kernel::SectionFiles, table::Section};
    struct NoSections;
    impl SectionFiles for NoSections {
        fn fd(&self, _: Section) -> Option<std::os::fd::RawFd> { None }
        fn size(&self, _: Section) -> u64 { 0 }
    }
    let dev = Arc::new(Device::open_owned(128).unwrap());
    let vm = Arc::new(VmManager::new_standalone(dev.clone(), Arc::new(NoSections),
        (0x3_0000_0000, 0x800_0000_0000)).unwrap());
    let queues = Queues::new(&dev, vm, &[Engine::Gfx, Engine::Compute { ring: 0 }]).unwrap();
    for _ in 0..2 {
        let start = queues.ib_clock().expect("DS_NATIVE_IB_TIMES=1 and CP calibration");
        assert!(queues.ib_trace(true).is_empty());
        let mut submitted = Vec::new();
        for lane in [QueueId(0), QueueId(1)] {
            for _ in 0..8 {
                submitted.push(queues.submit(lane, &[Entry { item_seq: 0, item: Item::Barrier }]).unwrap());
            }
        }
        for &t in &submitted {
            assert!(queues.wait(t, Duration::from_secs(3)).unwrap());
        }
        let records = queues.ib_trace(false);
        let end = queues.ib_clock().unwrap();
        assert_eq!(records.len(), submitted.len());
        for ((ticket, a, b, kind, counts), expected) in records.into_iter().zip(submitted) {
            assert_eq!(ticket, expected);
            assert!(start <= a && a <= b && b <= end, "{ticket:?} [{start}, {end}] vs [{a}, {b}]");
            assert_eq!(kind, "sync");
            assert_eq!(counts.unwrap().partial, 1);
        }
        assert!(queues.ib_trace(false).is_empty());
    }
    assert!(queues.device_lost().is_none() && dev.new_fault().is_none());
}
