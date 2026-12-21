//! M7a routing (ARCH-SPEC §15, overhaul/M7a-routing.md): `DS_BACKEND=native` with
//! `DS_NATIVE_STAGES=none|compute` runs the process on Vulkan's list consumer and the native
//! backend together. Each work list is cut where the backend changes:
//! - a direct dispatch goes native when the stage is on and native admits it with a declared
//!   write set (§15 (2)); anything else that does work goes to Vulkan;
//! - an ordering node follows the native work before it when the backend can run it.
//!   DS_NATIVE_CP_PIECES=1 also routes bounded CP stores and copies independently.
//!
//! Order between the pieces of one queue: a piece on the other backend than the piece before it
//! starts once that piece completed, waited on the CPU and counted (`composite cpu waits`, §15
//! (1); the GPU-side edge comes later). So each queue's completion items reach the front end in
//! queue order without reordering here.
//!
//! Composite's tickets are its own per-queue sequence, one a list, each the last piece's ticket.
use backend_amd::engine::{Access, CpDma, DescriptorRead, NativeBackend};
use backend_amd::queue::QueueError;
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
const CP_PENDING_EFFECTS: &str = "native CP is still waiting for Vulkan effects";

#[derive(Debug)]
enum NativePieceError {
    Refused(String),
    Terminal(QueueError),
}

struct Piece {
    side: Side,
    cp: bool,
    typed_mip: bool,
    single: bool,
    nodes: std::ops::Range<u32>,
}

/// What Composite needs of the native side beyond the trait.
pub trait Routed: Backend {
    /// Itself, as the source Vulkan's `gpu_wrote` polls.
    fn as_backend(&'static self) -> &'static dyn Backend;
    /// Guest launch registers of dispatch `index`, for diagnostics.
    fn dispatch_key(&self, list: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)>;
    /// Fresh admission for this dispatch, including code identity and its actual access.
    /// `descriptor_read(base, len)` is asked before each descriptor source is read and refuses
    /// one that is not CPU-current (it must not wait).
    fn admit_dispatch(&self, list: &WorkList, index: usize, descriptor_read: &mut DescriptorRead<'_>) -> Result<(u64, Access), String>;
    /// The callback can refuse the actual access before publication. An outer error permits
    /// fallback; an inner queue error means terminal failure because work may have been submitted.
    /// An accepted list waits GPU-side for `after` (imported timeline handle, point).
    fn try_submit_after(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)], descriptor_read: &mut DescriptorRead<'_>) -> Result<Result<Ticket, QueueError>, String>;
    /// Imports another API's timeline fd (kept by the caller) for `after`.
    fn import_timeline(&self, fd: std::os::fd::RawFd) -> Result<u32, String>;
    /// Polls the imported timeline for a fence already installed by the kernel.
    fn timeline_point_available(&self, _handle: u32, _point: u64) -> bool { false }
    /// Queue `q`'s timeline as an fd (the caller owns it); its tickets' seqs are its points.
    fn timeline_fd(&self, q: QueueId) -> Result<std::os::fd::RawFd, String>;
    fn native_image_backend(&self) -> Option<&NativeBackend> { None }
}

impl Routed for NativeBackend {
    fn as_backend(&'static self) -> &'static dyn Backend {
        self
    }
    fn dispatch_key(&self, list: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)> {
        NativeBackend::dispatch_key(list, index)
    }
    fn admit_dispatch(&self, list: &WorkList, index: usize, descriptor_read: &mut DescriptorRead<'_>) -> Result<(u64, Access), String> {
        NativeBackend::admit_dispatch_identity_with_descriptor_reads(self, list, index, descriptor_read)
    }
    fn try_submit_after(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)], descriptor_read: &mut DescriptorRead<'_>) -> Result<Result<Ticket, QueueError>, String> {
        NativeBackend::try_submit_after_with_descriptor_reads(self, q, list, before, after, descriptor_read)
    }
    fn import_timeline(&self, fd: std::os::fd::RawFd) -> Result<u32, String> {
        NativeBackend::import_timeline(self, fd)
    }
    fn timeline_point_available(&self, handle: u32, point: u64) -> bool {
        NativeBackend::timeline_point_available(self, handle, point)
    }
    fn timeline_fd(&self, q: QueueId) -> Result<std::os::fd::RawFd, String> {
        NativeBackend::timeline_fd(self, q)
    }
    fn native_image_backend(&self) -> Option<&NativeBackend> { Some(self) }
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

/// Routing classification from the current dispatch's access or refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Decision {
    /// Not native: the reason's row in the refusal table.
    Refused(usize),
    Unknown,
    /// Admitted, writing nothing.
    Clean,
    /// Admitted, with a declared write set (read again at each dispatch when routed).
    Writes,
    /// Admitted, reading memory through something undeclared (what to make current is not known).
    ReadsUnknown,
}

/// One row of the refusal table (MAIN 01:15Z (4)): a reason with its addresses taken out.
struct Refusal {
    class: String,
    programs: u64,
    dispatches: u64,
    /// The first program refused for it, with the reason in full.
    first: String,
}

/// The reason without its addresses and numbers (`0x316b0030c: compute program 0x3089: 0x30: T#
/// requires …` → `compute program: T# requires …`).
fn reason_class(reason: &str) -> String {
    let mut out = Vec::new();
    for part in reason.split(": ") {
        let words: Vec<&str> = part.split(' ').filter(|w| !(w.starts_with("0x") || w.parse::<i64>().is_ok())).collect();
        if !words.is_empty() {
            out.push(words.join(" "));
        }
    }
    out.join(": ")
}

/// The name of a kind of work node the native backend does not run.
fn op_kind(op: &Op) -> &'static str {
    use guest_gpu::ir::{Dispatch, Draw};
    match op {
        Op::Draw(Draw::Indirect { .. } | Draw::IndirectMulti { .. }) => "indirect draw",
        Op::Draw(_) => "draw",
        Op::Dispatch(Dispatch::Indirect { .. }) => "indirect dispatch",
        Op::Dispatch(_) => "dispatch",
        Op::Frame(_) => "flip/frame",
        Op::Memory(Memory::Write { .. }) => "memory write (register or fixed address)",
        Op::Memory(_) => "memory copy/DMA/fill",
        Op::Sync(_) => "sync (event with counters)",
        Op::Release(_) => "release (data kind > 3)",
        Op::Wait(_) => "wait (register)",
        Op::Control(_) => "control",
        Op::Unmodelled | Op::Unknown { .. } => "unmodelled packet",
        _ => "other",
    }
}

/// `DS_NATIVE_AUDIT_PROGRAMS=1`: each lane's successful admissions are logged once.
fn audit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_AUDIT_PROGRAMS").as_deref() == Ok("1"))
}

#[derive(Default)]
struct Lane {
    /// The queue this lane is (for the audit; set when the lane is made).
    queue: Option<QueueId>,
    /// Work nodes by kind that stay on Vulkan because native has no route for them.
    no_route: HashMap<&'static str, u64>,
    /// Audit-only successful admissions with undeclared reads, by exact plan id.
    unknown_read_plans: HashMap<u64, u64>,
    unknown_write_plans: HashMap<u64, u64>,
    /// Diagnostic bisection by exact code identity and current access category.
    /// Admission is recomputed before consulting this table.
    decisions: HashMap<((u64, u32, u32, u8), u64, Decision), Decision>,
    /// Refusal rows are only diagnostic, never reused for routing admission.
    refusal_rows: HashMap<((u64, u32, u32, u8), String), usize>,
    next: u64,
    /// The backend of the last piece submitted, and whether it held a barrier.
    last: Option<(Side, bool)>,
    /// Each backend's last piece not known complete (by side index): what an edge waits for.
    tails: [Option<Ticket>; 2],
    /// The last Vulkan ticket also orders CPU effects, even after its GPU edge was consumed.
    last_vulkan_effects: Option<Ticket>,
    /// What completes the pieces since the last edges (native pieces' receipts in place of
    /// their tickets): a list is complete when all are.
    open: Vec<(Side, Ticket)>,
    /// Composite seq -> what completes the list, oldest first, until done.
    lists: VecDeque<(u64, Vec<(Side, Ticket)>)>,
}

/// Whether `op` orders the work before it against the work after it on the GPU (the guest's
/// barriers and waits): pieces across one are ordered by an edge.
fn barrier(op: &Op) -> bool {
    matches!(op, Op::Sync(_) | Op::Wait(_))
}

fn side_index(s: Side) -> usize {
    (s == Side::Native) as usize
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
    edges_skipped: AtomicU64,
    gpu_edges: AtomicU64,
    submit_waits: AtomicU64,
    /// Native pieces refused for raw buffer ranges over images; descriptor sources refused.
    image_alias: AtomicU64,
    shader_code_write: AtomicU64,
    descriptor_refusals: AtomicU64,
    /// CPU waits for Vulkan writes in flight to a native piece's reads.
    read_waits: AtomicU64,
    read_wait_us: AtomicU64,
    read_wait_timeouts: AtomicU64,
    read_wait_failed: AtomicU64,
    submit_wait_us: AtomicU64,
    /// Microseconds in routing, native submissions (translation and making reads current
    /// included), Vulkan submissions.
    us: [AtomicU64; 3],
    gpu_wrote_missing: AtomicU64,
    late_refusals: AtomicU64,
}

/// The timelines GPU-side edges wait on.
struct GpuEdges {
    /// Vulkan's main-queue batch timeline, imported by the native backend.
    vulkan_on_native: u32,
    /// Native queues' timelines, imported by Vulkan.
    native_on_vulkan: Mutex<HashMap<QueueId, ash::vk::Semaphore>>,
}

impl GpuEdges {
    fn open(native: &dyn Routed) -> Option<GpuEdges> {
        use std::os::fd::AsRawFd;
        if !crate::gpu::vk::external_edges() {
            return None;
        }
        if crate::gpu::tune::async_compute() >= 2 {
            crate::warn!("composite: GPU edges need Vulkan's work on its main queue (DS_ASYNC_COMPUTE under 2): edges wait on the CPU");
            return None;
        }
        let r = crate::gpu::vk::ctx().export_batches_fd().and_then(|fd| native.import_timeline(fd.as_raw_fd()));
        match r {
            Ok(h) => Some(GpuEdges { vulkan_on_native: h, native_on_vulkan: Mutex::new(HashMap::new()) }),
            Err(e) => {
                crate::warn!("composite: GPU edges unavailable ({e}): edges wait on the CPU");
                None
            }
        }
    }

    /// Vulkan's semaphore for native queue `q`'s timeline.
    fn native_timeline(&self, native: &dyn Routed, q: QueueId) -> Result<ash::vk::Semaphore, String> {
        use std::os::fd::FromRawFd;
        let mut m = self.native_on_vulkan.lock();
        if let Some(&s) = m.get(&q) {
            return Ok(s);
        }
        let fd = native.timeline_fd(q)?;
        // SAFETY: a fresh fd the native backend handed over.
        let s = crate::gpu::vk::ctx().import_timeline(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })?;
        m.insert(q, s);
        Ok(s)
    }

    fn native_wait_on_vulkan(&self, point: u64, main_submitted: u64) -> Option<(u32, u64)> {
        (point <= main_submitted).then_some((self.vulkan_on_native, point))
    }
}

pub struct Composite {
    native: &'static dyn Routed,
    vulkan: &'static dyn Backend,
    stages: Stages,
    cp_pieces: bool,
    uniform_fills: bool,
    cp_published_edge: bool,
    /// `DS_COMPOSITE_EDGES=barrier`: an edge only where a barrier or completion item needs one;
    /// otherwise (the default) at every change of backend.
    edges_all: bool,
    /// `DS_COMPOSITE_EDGES=gpu`: edges wait on the GPU (each backend waits for the other's
    /// timeline in its submission), not the CPU.
    gpu: Option<GpuEdges>,
    caps: Caps,
    lanes: Mutex<HashMap<QueueId, Arc<Mutex<Lane>>>>,
    counts: Counts,
    /// The first refusal reason of each kind, for the status line.
    first_refusal: Mutex<Option<String>>,
    /// The refusal table, by reason class.
    refusals: Mutex<Vec<Refusal>>,
    /// Programs whose refusal was logged (once each, whatever queue).
    logged: Mutex<std::collections::HashSet<(u64, u32, u32, u8)>>,
    /// Cross-lane exclusion (§17 (11)): held around every Vulkan piece's submission and around
    /// a native piece from its descriptor snapshot and currentness checks through its submission
    /// and its `gpu_wrote`, so no Composite-routed Vulkan work is recorded in between.
    exclusion: Mutex<()>,
    /// The latest Vulkan batch Composite handed Vulkan; a native piece waits for it to be
    /// published (handed to the kernel) so `pending_writer` sees its writes.
    vulkan_issued: AtomicU64,
}

impl Composite {
    pub fn new(native: &'static dyn Routed, vulkan: &'static dyn Backend, stages: Stages) -> Self {
        let mut caps = native.caps().clone();
        caps.work_lists = true;
        let gpu = GpuEdges::open(native);
        let cp_pieces = crate::mem::env_is("DS_NATIVE_CP_PIECES", "1");
        let uniform_fills = cp_pieces && crate::mem::env_is("DS_NATIVE_CP_UNIFORM_FILLS", "1");
        let cp_published_edge = cp_pieces && crate::mem::env_is("DS_NATIVE_CP_PUBLISHED_EDGE", "1");
        Self { native, vulkan, stages, gpu, cp_pieces, uniform_fills, cp_published_edge, edges_all: std::env::var("DS_COMPOSITE_EDGES").as_deref() != Ok("barrier"), caps, lanes: Mutex::new(HashMap::new()), counts: Counts::default(), first_refusal: Mutex::new(None), refusals: Mutex::new(Vec::new()), logged: Mutex::new(Default::default()), exclusion: Mutex::new(()), vulkan_issued: AtomicU64::new(0) }
    }

    fn lane(&self, q: QueueId) -> Arc<Mutex<Lane>> {
        self.lanes.lock().entry(q).or_insert_with(|| Arc::new(Mutex::new(Lane { queue: Some(q), ..Default::default() }))).clone()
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

    fn native_cp_runs(&self, q: QueueId, op: Op) -> bool {
        if !self.cp_pieces {
            return false;
        }
        match op {
            Op::Release(r) if matches!(r.data_kind(), 1 | 2) => {
                let width = if r.data_kind() == 1 { 4 } else { 8 };
                r.address & (width - 1) == 0 && crate::gpu::cp::valid(r.address, 8)
            }
            Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address: false, address, data }) => {
                address & 3 == 0 && data.count != 0 && address.checked_add(u64::from(data.count) * 4).is_some()
            }
            // The raw CP DMA emitter has a hardware witness on the GFX ring.
            Op::Memory(Memory::Dma(dma)) => q == QueueId(0) && Self::native_cp_dma(dma, self.uniform_fills),
            _ => false,
        }
    }

    fn native_cp_dma(dma: guest_gpu::ir::Dma, uniform_fills: bool) -> bool {
        if CpDma::from_guest(dma).is_none() {
            return false;
        }
        let known_fill = dma.source() == 2
            && crate::gpu::images::uniform_word(&[dma.from as u32]).is_some();
        !known_fill || (uniform_fills && crate::gpu::cp::uniform_dma_meta_word(dma).is_some())
    }

    fn uniform_fill(&self, op: Op) -> Option<(GuestRange, u32)> {
        let Op::Memory(Memory::Dma(dma)) = op else { return None };
        if !self.uniform_fills || CpDma::from_guest(dma).is_none() {
            return None;
        }
        let word = crate::gpu::cp::uniform_dma_meta_word(dma)?;
        Some((GuestRange { start: dma.to, size: dma.bytes() }, word))
    }

    fn partition(&self, q: QueueId, list: &WorkList, sides: &[(Side, bool)]) -> Vec<Piece> {
        let mut pieces: Vec<Piece> = Vec::new();
        for (i, &(side, typed_mip)) in sides.iter().enumerate() {
            let op = list.work()[i].node.op;
            let cp = side == Side::Native && self.native_cp_runs(q, op);
            // Each typed dispatch and known fill has its own receipt.
            let single = typed_mip || (cp && self.uniform_fill(op).is_some());
            match pieces.last_mut() {
                Some(prior) if prior.side == side && prior.cp == cp && !prior.single && !single => {
                    prior.nodes.end = i as u32 + 1;
                }
                _ => pieces.push(Piece { side, cp, typed_mip, single, nodes: i as u32..i as u32 + 1 }),
            }
        }
        if pieces.is_empty() {
            pieces.push(Piece { side: Side::Vulkan, cp: false, typed_mip: false, single: false, nodes: 0..0 });
        }
        pieces
    }

    /// The backend of each work node.
    fn route(&self, lane: &mut Lane, list: &WorkList) -> Vec<(Side, bool)> {
        let mut sides = Vec::with_capacity(list.work().len());
        let mut prev = Side::Vulkan;
        let typed_mips = super::compute_mips::enabled() && self.native.native_image_backend().is_some();
        for (i, w) in list.work().iter().enumerate() {
            let mut typed_mip = false;
            let side = match w.node.op {
                Op::Dispatch(guest_gpu::ir::Dispatch::Direct { .. } | guest_gpu::ir::Dispatch::Indirect { .. }) if self.stages == Stages::Compute => {
                    let key = self.native.dispatch_key(list, i).expect("a dispatch");
                    // A guest VA alone is not a program identity, and the
                    // same code can use a different descriptor class/access on
                    // its next dispatch. Ask native admission every time.
                    let decision = match self.native.admit_dispatch(list, i, &mut |b, n| self.descriptor_current(b, n)) {
                        Ok((id, access)) => {
                            let d = match access {
                                Access { reads: None, .. } => Decision::ReadsUnknown,
                                Access { writes: None, .. } => Decision::Unknown,
                                Access { writes: Some(w), .. } if w.is_empty() => Decision::Clean,
                                _ => Decision::Writes,
                            };
                            if matches!(d, Decision::ReadsUnknown | Decision::Unknown) && audit() {
                                match d {
                                    Decision::ReadsUnknown => *lane.unknown_read_plans.entry(id).or_default() += 1,
                                    Decision::Unknown => *lane.unknown_write_plans.entry(id).or_default() += 1,
                                    _ => {},
                                }
                            }
                            let new = !lane.decisions.contains_key(&(key, id, d));
                            let d = *lane.decisions.entry((key, id, d)).or_insert_with(|| self.bisect(key, d));
                            if new && audit() && matches!(d, Decision::Clean | Decision::Writes) {
                                // (Joins e037's `native plan audit` rows by id.)
                                crate::info!("composite admitted: lane {:?} id {} base {:#x} rsrc1 {:#x} rsrc2 {:#x} wave {} {:?}", lane.queue.unwrap_or(QueueId::GLOBAL), id, key.0, key.1, key.2, key.3, d);
                            }
                            d
                        }
                        Err(e) => {
                            let class = reason_class(&e);
                            let row = *lane.refusal_rows.entry((key, class)).or_insert_with(|| self.refusal(key, &e));
                            Decision::Refused(row)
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
                        Decision::Refused(row) => {
                            let mut refusals = self.refusals.lock();
                            let reason = &refusals[row].class;
                            typed_mip = typed_mips && key.3 == 64
                                && matches!(w.node.op, Op::Dispatch(guest_gpu::ir::Dispatch::Direct { .. }))
                                && (reason.contains("unsupported image instruction") || reason.contains("T#"));
                            if typed_mip {
                                Side::Native
                            } else {
                                self.counts.refused.fetch_add(1, Relaxed);
                                refusals[row].dispatches += 1;
                                Side::Vulkan
                            }
                        }
                    }
                }
                // (Flips stay with Vulkan, which presents.)
                Op::Frame(Frame::Flip { .. }) => Side::Vulkan,
                op if w.node.predicated() && self.uniform_fill(op).is_some() => Side::Vulkan,
                op if self.native_cp_runs(lane.queue.unwrap_or(QueueId::GLOBAL), op) => Side::Native,
                ref op if prev == Side::Native && Self::native_runs(op) => Side::Native,
                ref op if Self::native_runs(op) => Side::Vulkan,
                ref op => {
                    if self.stages == Stages::Compute {
                        *lane.no_route.entry(op_kind(op)).or_default() += 1;
                    }
                    Side::Vulkan
                }
            };
            match (side, w.node.op) {
                (Side::Native, Op::Dispatch(_)) => self.counts.native_dispatches.fetch_add(1, Relaxed),
                (Side::Vulkan, Op::Dispatch(_)) => self.counts.vulkan_dispatches.fetch_add(1, Relaxed),
                _ => 0,
            };
            sides.push((side, typed_mip));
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
    /// Whether descriptor source [base, base+len) is CPU-current: no Vulkan or native writer in
    /// flight, no GPU-dirty or GPU-protected page, no newer copy in a home. Never waits.
    fn descriptor_current(&self, base: u64, len: u64) -> Result<(), String> {
        let refuse = |why: &str| {
            self.counts.descriptor_refusals.fetch_add(1, Relaxed);
            Err(format!("descriptor source {base:#x}+{len:#x} is not CPU-current: {why}"))
        };
        if len == 0 || !crate::gpu::cp::valid(base, len) {
            return refuse("not a valid guest range");
        }
        // (`pending_writer` reports done on device loss.)
        if self.vulkan.device_lost().is_some() {
            return refuse("the Vulkan device is lost");
        }
        if let Some(pending) = self.vulkan.pending_writer(GuestRange { start: base, size: len }) {
            if pending.tickets().iter().any(|&t| !self.vulkan.done(t)) {
                return refuse("a GPU writer is in flight");
            }
        }
        if crate::gpu::fe2::c4_any_held(base, base + len) {
            return refuse("dirty words held by the front end");
        }
        #[cfg(target_os = "linux")]
        if crate::gpu::vk::try_ctx().is_some() {
            let Some(mapping) = crate::mem::try_shared_mapping_read() else { return refuse("guest mappings busy"); };
            if !mapping.has_unique_section_backing(base, len) {
                return refuse("guest range is physically aliased or has no section backing");
            }
            drop(mapping);
            if let Some(why) = crate::gpu::images::native_buffers_alias_images(&[], &[(base, len)]) {
                return refuse(why);
            }
        }
        if crate::gpu::resident::gpu_protected_or_dirty(base, len) {
            return refuse("GPU-dirty or GPU-protected pages");
        }
        if crate::gpu::homes::any_stale(&[(base, len)]) {
            return refuse("a newer copy in a home");
        }
        Ok(())
    }

    /// A Vulkan piece, under the cross-lane exclusion.
    fn submit_vulkan(&self, q: QueueId, piece: WorkList) -> Ticket {
        let _x = (self.stages == Stages::Compute).then(|| self.exclusion.lock());
        if crate::gpu::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
            return Ticket::global(0);
        }
        let t = self.vulkan.submit(q, piece);
        if !t.queue.is_raw_receipt() && t.queue != QueueId::GLOBAL {
            self.vulkan_issued.fetch_max(t.seq, Relaxed);
        }
        t
    }

    fn check_shader_code_writes(&self, writes: &[(u64, u64)]) -> Result<(), String> {
        if guest_gpu::shader_metadata::writes_registered_shader_code(writes) {
            self.counts.shader_code_write.fetch_add(1, Relaxed);
            return Err("native write overlaps registered shader code".into());
        }
        Ok(())
    }

    /// A previously published main-queue point can order the raw CP packet
    /// once Exec's CPU actions, tracked writes and other queue waits are clear.
    fn cp_published_wait(&self, ticket: Ticket) -> Option<(u32, u64)> {
        let gpu = self.gpu.as_ref()?;
        if !self.cp_published_edge || ticket.queue == QueueId::GLOBAL || ticket.queue.is_raw_receipt()
            || ticket.queue == crate::gpu::native_gfx::PIECE_RECEIPT_QUEUE
            || !crate::gpu::vk::try_ctx().is_some_and(|ctx| ctx.image_export)
            || !crate::gpu::exec::queued_image_handoff_ready(ticket.seq)
        {
            return None;
        }
        let (handle, point) = gpu.native_wait_on_vulkan(ticket.seq, crate::gpu::exec::submitted_seq())?;
        self.native.timeline_point_available(handle, point).then_some((handle, point))
    }

    fn cp_effect_refusal(&self, t: Ticket) -> crate::gpu::flipvk::CpDisposition {
        use crate::gpu::flipvk::{self, CpDisposition};
        if !flipvk::cp_refusal_detail() {
            CpDisposition::PendingVulkanEffects
        } else if self.gpu.is_none() || t.queue == QueueId::GLOBAL || t.queue.is_raw_receipt()
            || t.queue == crate::gpu::native_gfx::PIECE_RECEIPT_QUEUE
            || !crate::gpu::vk::try_ctx().is_some_and(|c| c.image_export)
        {
            CpDisposition::VulkanNoGpuEdge
        } else {
            crate::gpu::exec::cp_handoff_disposition(t.seq)
        }
    }

    fn submit_native(&self, q: QueueId, piece: &WorkList, after: &[(u32, u64)], cp_after: Option<Ticket>) -> Result<(Ticket, Option<Ticket>), NativePieceError> {
        // Held from the descriptor snapshot through submission and `gpu_wrote`.
        let _x = self.exclusion.lock();
        if crate::gpu::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
            return Err(NativePieceError::Terminal(QueueError::Submit("device already lost".into())));
        }
        // The first probe ran under the lane lock. Revalidate after excluding
        // recording on other Composite lanes before passing any wait to AMD.
        let cp_wait = cp_after.filter(|&t| !self.vulkan.done(t)).map(|t| {
            if !after.is_empty() { return Err(NativePieceError::Refused(CP_PENDING_EFFECTS.into())); }
            self.cp_published_wait(t).ok_or_else(|| NativePieceError::Refused(CP_PENDING_EFFECTS.into()))
        }).transpose()?;
        let after = cp_wait.as_ref().map_or(after, std::slice::from_ref);
        if !after.is_empty() {
            let main_submitted = crate::gpu::exec::submitted_seq();
            for &(handle, point) in after {
                let published = self.gpu.as_ref()
                    .and_then(|gpu| gpu.native_wait_on_vulkan(point, main_submitted));
                if published != Some((handle, point)) {
                    return Err(NativePieceError::Refused(format!(
                        "unpublished Vulkan GPU wait at {point} (last main submission: {main_submitted}, timeline: {handle})"
                    )));
                }
            }
        }
        // Composite's Vulkan work so far must be published (handed to the kernel), or
        // `pending_writer` would not see what it writes.
        let issued = self.vulkan_issued.load(Relaxed);
        if crate::gpu::vk::try_ctx().is_some() && crate::gpu::exec::submitted_seq() < issued {
            let t0 = Instant::now();
            let ok = crate::gpu::exec::wait_submitted_for(issued, Duration::from_millis(200));
            self.counts.submit_waits.fetch_add(1, Relaxed);
            self.counts.submit_wait_us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
            if !ok {
                return Err(NativePieceError::Refused("Composite's Vulkan work is not yet published".into()));
            }
        }
        let ordering = Self::ordering_writes(piece);
        let cp_piece = piece.work().iter().any(|w| self.native_cp_runs(q, w.node.op));
        let fill = if cp_piece && piece.work().len() == 1 {
            self.uniform_fill(piece.work()[0].node.op)
        } else {
            None
        };
        let mut writes = Vec::new();
        let descriptor_reads = std::cell::RefCell::new(Vec::new());
        let mut mapping = None;
        let mut reservation = None;
        let repage = crate::mem::repage_seq();
        let t = self.native.try_submit_after(q, piece, &mut |access| {
            let (Some(reads), Some(w)) = (&access.reads, &access.writes) else {
                return Err("the piece's descriptors changed: what it reads or writes is not declared".into());
            };
            // Raw buffer ranges over images Vulkan holds: a write its image copy would not
            // see, or a read under a GPU-written image whose bytes are not in guest memory.
            let all_writes: Vec<(u64, u64)> = w.iter().chain(&ordering).copied().collect();
            if let Some((range, _)) = fill {
                if !reads.is_empty() || all_writes.as_slice() != [(range.start, range.size)] {
                    return Err("native DMA fill access differs from its receipt".into());
                }
            }
            self.check_shader_code_writes(&all_writes)?;
            let alias = || -> Option<&'static str> {
                #[cfg(target_os = "linux")]
                return crate::gpu::vk::try_ctx().and_then(|_| {
                    crate::gpu::images::native_buffers_alias_images(&all_writes, reads)
                        .or_else(|| cp_piece.then(|| crate::gpu::images::native_cp_alias_aux(
                            &all_writes, reads, fill.map(|(r, _)| (r.start, r.size)),
                        )).flatten())
                });
                #[allow(unreachable_code)]
                None
            };
            if let Some(why) = alias() {
                self.counts.image_alias.fetch_add(1, Relaxed);
                return Err(format!("raw buffer range aliases an image: {why}"));
            }
            if !w.is_empty() && !VULKAN_GPU_WROTE {
                return Err("the piece's descriptors changed: it writes, and Vulkan cannot hear of it".into());
            }
            // §15 (2): what the piece reads and what it writes are made current. A store that
            // covers part of a range whose current copy is elsewhere (a dirty home) would leave
            // stale bytes beside it, or the home's later write-back would overwrite it.
            let union: Vec<(u64, u64)> = reads.iter().chain(&all_writes).copied().filter(|&(_, n)| n != 0).collect();
            // (Unit tests have no guest memory.)
            let live = crate::gpu::vk::try_ctx().is_some();
            if fill.is_some() && !live {
                return Err("native uniform fill requires a live raw retirement backend".into());
            }
            if let Some(&(start, size)) = union.iter().find(|&&(a, n)| live && !crate::gpu::cp::valid(a, n)) {
                return Err(format!("native range {start:#x}+{size:#x} is not a valid guest range"));
            }
            if live && !union.is_empty() {
                let mapping = crate::mem::try_mapping_read().ok_or("native access mappings busy")?;
                if !union.iter().all(|&(base, len)| mapping.has_unique_section_backing(base, len)) {
                    return Err("native access contains a physical alias or lacks section backing".into());
                }
            }
            for &(start, size) in &union {
                let range = GuestRange { start, size };
                // A GPU edge orders GPU work only: Vulkan writes still in flight to these ranges
                // may reach guest memory on the CPU (homes written back after completion),
                // which make_current does not cover. Wait for those first (fail closed).
                if let Some(pending) = self.vulkan.pending_writer(range) {
                    for &t in pending.tickets() {
                        if t.queue.is_raw_receipt() {
                            continue;
                        }
                        if !self.vulkan.done(t) {
                            let t0 = Instant::now();
                            let result = self.vulkan.wait(t, Duration::from_secs(10));
                            self.counts.read_waits.fetch_add(1, Relaxed);
                            self.counts.read_wait_us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                            match result {
                                WaitResult::Complete => {}
                                WaitResult::Timeout | WaitResult::Failed => {
                                    let count = if result == WaitResult::Timeout { &self.counts.read_wait_timeouts } else { &self.counts.read_wait_failed };
                                    count.fetch_add(1, Relaxed);
                                    return Err(format!("Vulkan pending writer {result:?} for native range {start:#x}+{size:#x}, ticket {t:?}"));
                                }
                            }
                        }
                    }
                }
                self.vulkan.make_current(q, range, false);
                if self.vulkan.device_lost().is_some() {
                    self.counts.read_wait_failed.fetch_add(1, Relaxed);
                    return Err(format!("Vulkan device lost making native range {start:#x}+{size:#x} current"));
                }
            }
            // (Again, under the exclusion: making ranges current may have changed what Vulkan
            // holds as images.)
            if let Some(why) = alias() {
                self.counts.image_alias.fetch_add(1, Relaxed);
                return Err(format!("raw buffer range aliases an image after making it current: {why}"));
            }
            if let Some(t) = cp_after.filter(|_| cp_wait.is_some()) {
                if self.cp_published_wait(t) != cp_wait && !self.vulkan.done(t) {
                    return Err(CP_PENDING_EFFECTS.into());
                }
            }
            let mut registered = union.clone();
            registered.extend_from_slice(&descriptor_reads.borrow());
            registered.sort_unstable();
            registered.dedup();
            if live && !registered.is_empty() {
                let raw_writes: Vec<_> = all_writes.iter().map(|&(start, size)| GuestRange { start, size }).collect();
                let pending = match fill {
                    Some((range, word)) => self.vulkan.reserve_gpu_uniform_fill(q, range, word),
                    None => self.vulkan.reserve_gpu_access(q, &raw_writes),
                }.ok_or("native access reservation unavailable")?;
                // Recheck after publication. A registration either precedes
                // the reservation or waits for it before publishing its code.
                if let Err(reason) = self.check_shader_code_writes(&all_writes) {
                    pending.cancel();
                    return Err(reason);
                }
                // Recorder reservation precedes the mapping mutex. The
                // snapshot and any writeback were done without the mutex.
                let Some(guard) = crate::mem::try_mapping_read() else {
                    pending.cancel();
                    return Err("native access mappings busy".into());
                };
                if registered.iter().any(|&(a, n)| crate::mem::repaged_since(a, a + n, repage)) {
                    pending.cancel();
                    return Err("native access mapping changed".into());
                }
                // Direct/AMM alias creation checks receipts on the existing
                // physical backing before it can publish any new alias.
                if !registered.iter().all(|&(base, len)| guard.has_unique_section_backing(base, len)) {
                    pending.cancel();
                    return Err("native access contains a physical alias or lacks section backing".into());
                }
                let ranges: Vec<_> = registered.iter().map(|&(start, size)| GuestRange { start, size }).collect();
                if !pending.register_mapping(&ranges) {
                    pending.cancel();
                    return Err("native access mapping reservation failed".into());
                }
                mapping = Some(guard);
                reservation = Some(pending);
            }
            self.counts.made_current.fetch_add(union.len() as u64, Relaxed);
            writes.extend_from_slice(w);
            Ok(())
        }, after, &mut |b, n| {
            self.descriptor_current(b, n)?;
            descriptor_reads.borrow_mut().push((b, n));
            Ok(())
        });
        let t = match t {
            Ok(Ok(ticket)) => ticket,
            Err(error) => {
                if let Some(pending) = reservation { pending.cancel(); }
                return Err(NativePieceError::Refused(error));
            }
            Ok(Err(error)) => {
                // A prior IB may have submitted, or the ioctl may not have
                // returned its ticket. Keep the mapping receipt pending and
                // stop before releasing the cross-lane exclusion.
                crate::gpu::exec::lose_device();
                drop(reservation);
                return Err(NativePieceError::Terminal(error));
            }
        };
        if cp_wait.is_some() {
            self.counts.gpu_edges.fetch_add(1, Relaxed);
        }
        writes.extend(ordering);
        if let Some(pending) = reservation {
            self.counts.reported_writes.fetch_add(writes.len() as u64, Relaxed);
            let mut by = TicketSet::default();
            by.insert(t);
            let receipts = pending.gpu_wrote(self.native.as_backend(), &by);
            drop(mapping);
            return Ok((t, receipts.tickets().first().copied()));
        }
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

    fn submit_native_mip(&self, q: QueueId, piece: &WorkList, after: &[(u32, u64)]) -> Result<(Ticket, Option<Ticket>), NativePieceError> {
        use super::compute_mips::{self, SubmitError};
        let _x = self.exclusion.lock();
        let backend = self.native.native_image_backend().ok_or_else(|| NativePieceError::Refused("no native image backend".into()))?;
        let point = crate::gpu::exec::next_seq().saturating_sub(1);
        let main_submitted = crate::gpu::exec::submitted_seq();
        if after.iter().any(|&(handle, point)| self.gpu.as_ref().and_then(|gpu| gpu.native_wait_on_vulkan(point, main_submitted)) != Some((handle, point))) {
            return Err(NativePieceError::Refused("R32 native mip has an unpublished Vulkan GPU wait".into()));
        }
        let result = compute_mips::direct_dispatch(piece).and_then(|(launch, dispatch)| {
            compute_mips::submit(backend, q, launch, dispatch, point, after, &|base, size| self.descriptor_current(base, size))
        });
        match result {
            Ok((physical, receipt)) => Ok((physical, Some(receipt))),
            Err(SubmitError::Refused(reason)) => Err(NativePieceError::Refused(reason)),
            Err(SubmitError::Terminal(reason)) => Err(NativePieceError::Terminal(QueueError::Submit(reason))),
        }
    }

    /// Bisection of wrong output by program (diagnostic): `DS_NATIVE_PROGRAMS=lo..hi` admits only
    /// the programs admitted in that order (numbered across queues, logged), `DS_NATIVE_WRITES=0`
    /// only those that write nothing.
    fn bisect(&self, key: (u64, u32, u32, u8), d: Decision) -> Decision {
        static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        static WRITES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if !matches!(d, Decision::Clean | Decision::Writes) {
            return d;
        }
        let range = *RANGE.get_or_init(|| {
            let v = std::env::var("DS_NATIVE_PROGRAMS").ok()?;
            let (a, b) = v.split_once("..")?;
            Some((a.parse().ok()?, b.parse().ok()?))
        });
        let writes = *WRITES.get_or_init(|| std::env::var("DS_NATIVE_WRITES").as_deref() != Ok("0"));
        if range.is_none() && writes {
            return d;
        }
        let n = NEXT.fetch_add(1, Relaxed);
        let inside = range.map_or(true, |(a, b)| (a..b).contains(&n)) && (writes || d == Decision::Clean);
        crate::info!("native bisect: program {n} {:#x} ({d:?}) {}", key.0, if inside { "native" } else { "held on Vulkan" });
        if inside {
            d
        } else {
            Decision::Refused(self.refusal(key, "held on Vulkan for bisection"))
        }
    }

    /// Notes a program's refusal in the table (and the log, once a program); its row.
    fn refusal(&self, key: (u64, u32, u32, u8), reason: &str) -> usize {
        self.first_refusal.lock().get_or_insert_with(|| reason.to_string());
        if self.logged.lock().insert(key) {
            crate::info!("native refusal: program {:#x} (rsrc1 {:#x} rsrc2 {:#x} wave{}): {reason}", key.0, key.1, key.2, key.3);
        }
        let class = reason_class(reason);
        let mut rows = self.refusals.lock();
        let row = match rows.iter().position(|r| r.class == class) {
            Some(i) => i,
            None => {
                crate::info!("native refusal class {}: {class}", rows.len());
                rows.push(Refusal { class, programs: 0, dispatches: 0, first: format!("{:#x}: {reason}", key.0) });
                rows.len() - 1
            }
        };
        rows[row].programs += 1;
        row
    }

    /// The refusal table: reason classes by dispatches, then the work native has no route for.
    fn table(&self, out: &mut String) {
        use std::fmt::Write;
        let mut rows: Vec<(u64, u64, String, String)> = self.refusals.lock().iter().map(|r| (r.dispatches, r.programs, r.class.clone(), r.first.clone())).collect();
        let c = &self.counts;
        for (name, n) in [("admitted, writes: Vulkan gpu_wrote missing", &c.gpu_wrote_missing), ("admitted, write set unknown", &c.write_set_unknown), ("admitted, read set unknown", &c.read_set_unknown)] {
            let n = n.load(Relaxed);
            if n > 0 {
                rows.push((n, 0, name.to_string(), String::new()));
            }
        }
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        let _ = writeln!(out, "    native refusal table (direct dispatches; programs are per queue):");
        for (d, p, class, first) in &rows {
            let _ = writeln!(out, "      {d:>9} dispatches {p:>4} programs  {class}{}", if first.is_empty() { String::new() } else { format!("  [first {first}]") });
        }
        let mut kinds: HashMap<&'static str, u64> = HashMap::new();
        let mut unknown_reads = HashMap::<u64, u64>::new();
        let mut unknown_writes = HashMap::<u64, u64>::new();
        for lane in self.lanes.lock().values() {
            let lane = lane.lock();
            for (&id, &count) in &lane.unknown_read_plans {
                *unknown_reads.entry(id).or_default() += count;
            }
            for (&id, &count) in &lane.unknown_write_plans {
                *unknown_writes.entry(id).or_default() += count;
            }
            for (k, n) in &lane.no_route {
                *kinds.entry(k).or_default() += n;
            }
        }
        for (direction, counts) in [("read", unknown_reads), ("write", unknown_writes)] {
            let mut unknown: Vec<_> = counts.into_iter().collect();
            unknown.sort_unstable_by_key(|&(id, count)| (std::cmp::Reverse(count), id));
            for (id, count) in unknown {
                let _ = writeln!(out, "    native unknown {direction} audit: id {id} dispatches {count}");
            }
        }
        let mut kinds: Vec<_> = kinds.into_iter().collect();
        kinds.sort_by(|a, b| b.1.cmp(&a.1));
        let _ = writeln!(out, "    work native has no route for (stays on Vulkan): {}", kinds.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", "));
    }

    /// An edge on the GPU, when GPU edges are on and can be made: from native to Vulkan, Vulkan's
    /// next main-queue work waits for the native point (Some(empty)); from Vulkan to native, the
    /// native piece's GPU waits (Some(them)). None: wait on the CPU.
    fn gpu_edge(&self, q: QueueId, from: Side, t: Ticket) -> Option<Vec<(u32, u64)>> {
        let g = self.gpu.as_ref()?;
        let r = match from {
            Side::Native => match g.native_timeline(self.native, q) {
                Ok(sem) => {
                    crate::gpu::vk::ctx().wait_before_next(sem, t.seq);
                    Some(Vec::new())
                }
                Err(e) => {
                    self.first_refusal.lock().get_or_insert(format!("GPU edge: {e}"));
                    None
                }
            },
            // (Only for work Vulkan has handed to the kernel: a wait for a point not submitted
            // could hold the native submission in the kernel. Vulkan tickets of the receipt
            // queue complete on the CPU.)
            Side::Vulkan if !t.queue.is_raw_receipt() && t.queue != QueueId::GLOBAL => {
                // Vulkan's submitter may not have handed the batch to the kernel yet: wait for
                // that (short), not for the batch to complete.
                let t0 = Instant::now();
                if crate::gpu::exec::submitted_seq() < t.seq {
                    crate::gpu::exec::wait_submitted_for(t.seq, Duration::from_millis(50));
                    self.counts.submit_waits.fetch_add(1, Relaxed);
                    self.counts.submit_wait_us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                }
                // The generic submission notification also advances for skipped jobs.
                // The imported main timeline can only signal work actually submitted there.
                g.native_wait_on_vulkan(t.seq, crate::gpu::exec::submitted_seq()).map(|wait| vec![wait])
            }
            Side::Vulkan => None,
        };
        if r.is_some() {
            self.counts.gpu_edges.fetch_add(1, Relaxed);
        }
        r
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

    /// What completes a Composite ticket; None once it is known done (or never was).
    fn find(&self, t: Ticket) -> Option<Vec<(Side, Ticket)>> {
        let lane = self.lanes.lock().get(&t.queue).cloned()?;
        let lane = lane.lock();
        // A queue completes in order: list `t.seq` is done once it and every list before it
        // are. Done lists have left `lists`; one not there (and none before it) is complete.
        Some(lane.lists.iter().take_while(|e| e.0 <= t.seq).flat_map(|e| e.1.iter().copied()).collect())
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
        if crate::gpu::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
            return Ticket::global(0);
        }
        let lane = self.lane(q);
        let mut lane = lane.lock();
        self.counts.lists.fetch_add(1, Relaxed);
        let t_route = Instant::now();
        let sides = if self.stages == Stages::None { vec![(Side::Vulkan, false); list.work().len()] } else { self.route(&mut lane, &list) };
        self.counts.us[0].fetch_add(t_route.elapsed().as_micros() as u64, Relaxed);
        let pieces = self.partition(q, &list, &sides);
        if pieces.len() > 1 {
            self.counts.split.fetch_add(1, Relaxed);
        }
        let whole = pieces.len() == 1;
        let mut list = Some(list);
        for Piece { mut side, cp: cp_piece, typed_mip, nodes, .. } in pieces {
            let piece = if whole { list.take().unwrap() } else { list.as_ref().unwrap().slice(nodes) };
            let mut after: Vec<(u32, u64)> = Vec::new();
            let pending = lane.last_vulkan_effects.filter(|&t| cp_piece && !self.vulkan.done(t));
            let cp_after = pending.filter(|&t| !typed_mip && self.cp_published_wait(t).is_some());
            if let Some(t) = pending.filter(|_| cp_after.is_none()) {
                // Vulkan's GPU fence can signal before CPU writeback and guest
                // effects. Keep this piece on Vulkan until those have retired.
                // An unpublished CPU signal cannot safely enter the native ioctl.
                crate::gpu::flipvk::cp_piece(&piece, self.cp_effect_refusal(t));
                side = Side::Vulkan;
            }
            let holds_barrier = cp_piece || piece.work().iter().any(|w| barrier(&w.node.op));
            // The edge: the other backend's work before this piece completes first, when a
            // barrier lies between them or this piece reports completion items (which reach the
            // front end in queue order). Without one the guest lets the two overlap.
            if let Some((prev, prev_barrier)) = lane.last {
                if prev != side {
                    let other = side_index(prev);
                    let needed = self.edges_all || prev_barrier || holds_barrier || !piece.items().is_empty();
                    match lane.tails[other] {
                        Some(t) if needed => {
                            lane.tails[other] = None;
                            if !(cp_piece && prev == Side::Vulkan) {
                                match self.gpu_edge(q, prev, t) {
                                    Some(a) => after = a,
                                    None => {
                                        self.edge(prev, t);
                                        // (Complete now: that backend's pieces; receipts complete on their own.)
                                        lane.open.retain(|e| !(e.0 == prev && e.1.queue == t.queue));
                                    }
                                }
                            }
                        }
                        Some(_) => {
                            self.counts.edges_skipped.fetch_add(1, Relaxed);
                        }
                        None => {}
                    }
                }
            }
            let t_piece = Instant::now();
            let (side, t, done) = match side {
                Side::Vulkan => {
                    let t = self.submit_vulkan(q, piece);
                    (Side::Vulkan, t, (Side::Vulkan, t))
                }
                Side::Native => match if typed_mip { self.submit_native_mip(q, &piece, &after) } else { self.submit_native(q, &piece, &after, cp_after) } {
                    Ok((t, receipt)) => {
                        if cp_piece {
                            crate::gpu::flipvk::cp_piece(&piece, crate::gpu::flipvk::CpDisposition::Native);
                        }
                        // (What ran natively in this flip: `flipvk`.)
                        crate::gpu::flipvk::native_dispatches(piece.work().iter().filter(|w| matches!(w.node.op, Op::Dispatch(_))).count() as u64);
                        (Side::Native, t, receipt.map_or((Side::Native, t), |r| (Side::Vulkan, r)))
                    }
                    Err(NativePieceError::Terminal(error)) => {
                        crate::error!("Composite native submission failed on {q:?}: {error:?}");
                        return Ticket::global(0);
                    }
                    Err(NativePieceError::Refused(e)) => {
                        if crate::gpu::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
                            return Ticket::global(0);
                        }
                        if cp_piece {
                            use crate::gpu::flipvk::CpDisposition;
                            let reason = if e == CP_PENDING_EFFECTS {
                                CpDisposition::PendingVulkanEffects
                            } else if e.starts_with("raw buffer range aliases an image") {
                                CpDisposition::image_alias(&e)
                            } else if e.starts_with("native access mapping") || e.starts_with("native access contains a physical alias") {
                                CpDisposition::Mapping
                            } else {
                                CpDisposition::OtherRefusal
                            };
                            crate::gpu::flipvk::cp_piece(&piece, reason);
                        }
                        // (Admitted, then refused in translation: it runs on Vulkan, after the
                        // native work before it.)
                        self.counts.late_refusals.fetch_add(1, Relaxed);
                        self.first_refusal.lock().get_or_insert(e);
                        if let Some(t) = lane.tails[1].take() {
                            self.edge(Side::Native, t);
                        }
                        let t = self.submit_vulkan(q, piece);
                        (Side::Vulkan, t, (Side::Vulkan, t))
                    }
                },
            };
            if crate::gpu::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
                return Ticket::global(0);
            }
            self.counts.pieces[side_index(side)].fetch_add(1, Relaxed);
            self.counts.us[1 + (side == Side::Vulkan) as usize].fetch_add(t_piece.elapsed().as_micros() as u64, Relaxed);
            if side == Side::Vulkan {
                lane.last_vulkan_effects = Some(t);
            }
            lane.tails[side_index(side)] = Some(t);
            lane.last = Some((side, holds_barrier));
            lane.open.push(done);
        }
        // Done lists leave the map; so do completed open pieces.
        while lane.lists.front().is_some_and(|e| e.1.iter().all(|&(s, t)| self.inner_done(s, t))) {
            lane.lists.pop_front();
        }
        let open: Vec<(Side, Ticket)> = std::mem::take(&mut lane.open).into_iter().filter(|&(s, t)| !self.inner_done(s, t)).collect();
        // (Only each backend's (and receipt queue's) latest is needed: each completes in order.)
        let mut latest: Vec<(Side, Ticket)> = Vec::new();
        for (s, t) in open {
            match latest.iter_mut().find(|e| e.0 == s && e.1.queue == t.queue) {
                Some(e) => e.1 = if t.seq > e.1.seq { t } else { e.1 },
                None => latest.push((s, t)),
            }
        }
        lane.open = latest.clone();
        lane.next += 1;
        let seq = lane.next;
        lane.lists.push_back((seq, latest));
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
                if let Some(&(seq, _)) = lane.lock().lists.iter().rev().find(|e| e.1.iter().any(|x| x.0 == Side::Native)) {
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
        self.find(t).is_none_or(|v| v.iter().all(|&(s, inner)| self.inner_done(s, inner)))
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        if t.queue == QueueId::GLOBAL || t.queue.is_raw_receipt() {
            return self.vulkan.wait(t, timeout);
        }
        let until = Instant::now() + timeout;
        for (s, inner) in self.find(t).unwrap_or_default() {
            let left = until.saturating_duration_since(Instant::now());
            let r = match s {
                Side::Vulkan => self.vulkan.wait(inner, left),
                Side::Native => self.native.wait(inner, left),
            };
            if r != WaitResult::Complete {
                return r;
            }
        }
        WaitResult::Complete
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
            "composite: {} programs decided, {} lists ({} split), pieces vulkan {} native {}, dispatches native {} vulkan {}; composite cpu waits {} ({} us), edges skipped {}, GPU edges {} (waits for Vulkan's submission {}, {} us); waits for Vulkan writes to native reads {} ({} us), timeout {}, failed {}; refused for image aliasing {}, descriptor sources not current {}; ms routing {} native submits {} Vulkan submits {}; {} ranges made current, {} writes reported; not routed: refused {}, write set unknown {}, read set unknown {}, vulkan gpu_wrote missing {}, refused after admission {}; first refusal: {}",
            self.lanes.lock().values().map(|l| { let l = l.lock(); l.decisions.len() + l.refusal_rows.len() }).sum::<usize>(),
            n(&c.lists),
            n(&c.split),
            n(&c.pieces[0]),
            n(&c.pieces[1]),
            n(&c.native_dispatches),
            n(&c.vulkan_dispatches),
            n(&c.cpu_waits),
            n(&c.cpu_wait_us),
            n(&c.edges_skipped),
            n(&c.gpu_edges),
            n(&c.submit_waits),
            n(&c.submit_wait_us),
            n(&c.read_waits),
            n(&c.read_wait_us),
            n(&c.read_wait_timeouts),
            n(&c.read_wait_failed),
            n(&c.image_alias),
            n(&c.descriptor_refusals),
            n(&c.us[0]) / 1000,
            n(&c.us[1]) / 1000,
            n(&c.us[2]) / 1000,
            n(&c.made_current),
            n(&c.reported_writes),
            n(&c.refused),
            n(&c.write_set_unknown),
            n(&c.read_set_unknown),
            n(&c.gpu_wrote_missing),
            n(&c.late_refusals),
            self.first_refusal.lock().as_deref().unwrap_or("none")
        );
        if self.stages == Stages::Compute {
            self.table(out);
        }
        if n(&c.shader_code_write) != 0 {
            let _ = writeln!(out, "    native pieces refused for registered shader-code writes: {}", n(&c.shader_code_write));
        }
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
        pending_write: Mutex<Option<Ticket>>,
        wait_result: Mutex<WaitResult>,
        fail_after_submit: std::sync::atomic::AtomicBool,
        events: &'static Mutex<Vec<String>>,
        /// Admission by work index: true admits with no writes.
        admits: fn(usize) -> bool,
    }

    impl Fake {
        fn leak(name: &'static str, kind: BackendKind, events: &'static Mutex<Vec<String>>, admits: fn(usize) -> bool) -> &'static Fake {
            let caps = Caps { backend: kind, device: name.into(), gfx_level: None, profile: String::new(), available: true, work_lists: true };
            Box::leak(Box::new(Fake { name, caps, next: AtomicU64::new(0), done_upto: AtomicU64::new(0), pending_write: Mutex::new(None), wait_result: Mutex::new(WaitResult::Complete), fail_after_submit: std::sync::atomic::AtomicBool::new(false), events, admits }))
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
        fn pending_writer(&self, _: GuestRange) -> Option<TicketSet> {
            let ticket = (*self.pending_write.lock())?;
            let mut tickets = TicketSet::default();
            tickets.insert(ticket);
            Some(tickets)
        }
        fn make_current(&self, _: QueueId, r: GuestRange, _: bool) {
            self.events.lock().push(format!("{} current {:#x}", self.name, r.start));
        }
        fn done(&self, t: Ticket) -> bool { t.seq <= self.done_upto.load(Relaxed) }
        fn wait(&self, t: Ticket, _: Duration) -> WaitResult {
            self.events.lock().push(format!("{} wait {}", self.name, t.seq));
            *self.wait_result.lock()
        }
        fn present(&self, _: &FlipItem, _: Ticket) -> PresentResult { PresentResult::Presented }
        fn budget(&self) -> MemBudget { MemBudget::default() }
        fn device_lost(&self) -> Option<LostInfo> { None }
        fn status(&self, _: &mut String) {}
    }

    impl Routed for Fake {
        fn as_backend(&'static self) -> &'static dyn Backend { self }
        fn dispatch_key(&self, _: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)> { Some((index as u64, 0, 0, 64)) }
        fn admit_dispatch(&self, _: &WorkList, index: usize, _: &mut DescriptorRead<'_>) -> Result<(u64, Access), String> {
            if (self.admits)(index) { Ok((index as u64, Access { reads: Some(vec![(0x4000, 64)]), writes: Some(Vec::new()) })) } else { Err(format!("refused {index}")) }
        }
        fn try_submit_after(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, _: &[(u32, u64)], _: &mut DescriptorRead<'_>) -> Result<Result<Ticket, QueueError>, String> {
            before(&Access { reads: Some(vec![(0x4000, 64)]), writes: Some(Vec::new()) })?;
            let ticket = self.record(q, list);
            if self.fail_after_submit.load(Relaxed) {
                return Ok(Err(QueueError::Submit("ambiguous fake ioctl".into())));
            }
            Ok(Ok(ticket))
        }
        fn import_timeline(&self, _: std::os::fd::RawFd) -> Result<u32, String> { Err("fake".into()) }
        fn timeline_fd(&self, _: QueueId) -> Result<std::os::fd::RawFd, String> { Err("fake".into()) }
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
    fn a_completed_list_is_done_after_it_left_the_map() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| false);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::Compute);
        let q = QueueId(0);
        let t1 = c.submit(q, list());
        let t2 = c.submit(q, list());
        // Vulkan finished the first list only; the next submission drops it from the map.
        vulkan.done_upto.store(1, Relaxed);
        let t3 = c.submit(q, list());
        assert!(c.done(t1), "a list that left the map is complete");
        assert!(!c.done(t2));
        assert!(!c.done(t3));
        assert_eq!(c.wait(t1, Duration::ZERO), WaitResult::Complete);
        vulkan.done_upto.store(3, Relaxed);
        assert!(c.done(t2) && c.done(t3));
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
        assert_eq!(*EVENTS.lock(), ["vulkan current 0x4000", "vulkan current 0x2000", "native submit 2 nodes 1 items", "native wait 1", "vulkan submit 2 nodes 0 items"]);
        assert!(!c.done(t));
        vulkan.done_upto.store(1, Relaxed);
        assert!(c.done(t));
        // The next list starts on native again: it waits for Vulkan's piece first.
        EVENTS.lock().clear();
        let t2 = c.submit(q, list());
        assert_eq!(*EVENTS.lock(), ["vulkan wait 1", "vulkan current 0x4000", "vulkan current 0x2000", "native submit 2 nodes 1 items", "native wait 2", "vulkan submit 2 nodes 0 items"]);
        assert_eq!(t2.seq, t.seq + 1);
        assert!(!c.done(t2));
    }

    #[test]
    fn cp_piece_routes_without_a_native_dispatch_and_respects_deferred_effects() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| false);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let mut composite = Composite::new(native, vulkan, Stages::Compute);
        composite.cp_pieces = true;
        let q = QueueId(0);
        let label_addr = crate::mem::GUEST_BASE + 0x2000;
        let list = || {
            let mut b = Builder::new(64, 1024, 64, &[]);
            b.push(node(Op::Memory(Memory::Write {
                destination: 5, fixed_address: false, address: 0x1000, data: Body { first: 3, count: 2 },
            })), &|_| 7).unwrap();
            let release = Release { event: 0x28, select: 1 << 29, address: label_addr, data: 1, context: 0 };
            let index = b.push(node(Op::Release(release)), &|_| 0).unwrap().unwrap();
            b.item(index, 7);
            b.take(None).0
        };
        // A Vulkan-to-native batch edge could already have consumed this
        // lane's Vulkan tail, while its deferred CPU effects are still pending.
        let pending = Ticket { queue: q, seq: 1 };
        {
            let lane = composite.lane(q);
            let mut lane = lane.lock();
            lane.last = Some((Side::Native, false));
            lane.last_vulkan_effects = Some(pending);
        }
        composite.submit(q, list());
        assert_eq!(*EVENTS.lock(), ["vulkan submit 2 nodes 1 items"]);
        composite.cp_published_edge = true;
        assert!(matches!(composite.submit_native(q, &list(), &[], Some(pending)),
            Err(NativePieceError::Refused(reason)) if reason == CP_PENDING_EFFECTS));
        assert_eq!(*EVENTS.lock(), ["vulkan submit 2 nodes 1 items"]);
        vulkan.done_upto.store(1, Relaxed);
        EVENTS.lock().clear();
        composite.submit(q, list());
        assert_eq!(*EVENTS.lock(), [
            "vulkan current 0x4000".to_string(), "vulkan current 0x1000".to_string(),
            format!("vulkan current {label_addr:#x}"), "native submit 2 nodes 1 items".to_string(),
        ]);
    }

    #[test]
    fn cp_dma_preserves_uniform_fills_for_future_metadata_binds() {
        let fill = guest_gpu::ir::Dma { control: 2 << 29, command: 4096, from: 0, to: 0x2000 };
        assert!(!Composite::native_cp_dma(fill, false));
        assert!(!Composite::native_cp_dma(guest_gpu::ir::Dma { from: 0x4040_4040, ..fill }, false));
        assert!(Composite::native_cp_dma(guest_gpu::ir::Dma { from: 0x1234_5678, ..fill }, false));
        assert!(Composite::native_cp_dma(fill, true));
        assert!(!Composite::native_cp_dma(guest_gpu::ir::Dma { control: fill.control | (3 << 20), ..fill }, true));
        assert!(!Composite::native_cp_dma(guest_gpu::ir::Dma { command: fill.command | (1 << 29), ..fill }, true));
        assert!(!Composite::native_cp_dma(guest_gpu::ir::Dma { command: fill.command | (1 << 27), ..fill }, true));
    }

    #[test]
    fn uniform_fill_isolated_and_predicated_fill_stays_on_vulkan() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| false);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let mut composite = Composite::new(native, vulkan, Stages::Compute);
        composite.cp_pieces = true;
        composite.uniform_fills = true;
        let q = QueueId(0);
        let mut b = Builder::new(64, 1024, 64, &[]);
        let base = crate::mem::GUEST_BASE;
        let literal = node(Op::Memory(Memory::Write {
            destination: 5, fixed_address: false, address: base, data: Body { first: 3, count: 1 },
        }));
        let fill = node(Op::Memory(Memory::Dma(guest_gpu::ir::Dma {
            control: 2 << 29, command: 4096, from: 0x4040_4040, to: base + 0x4000,
        })));
        for op in [literal, fill, literal, Node { header: 1, ..fill }] {
            b.push(op, &|_| 0).unwrap();
        }
        let list = b.take(None).0;
        let sides = composite.route(&mut composite.lane(q).lock(), &list);
        let pieces = composite.partition(q, &list, &sides);
        assert_eq!(pieces.len(), 4);
        assert_eq!(pieces[1].nodes, 1..2);
        assert_eq!(pieces[1].side, Side::Native);
        assert_eq!(pieces[3].side, Side::Vulkan);
        let result = composite.submit_native(q, &list.slice(1..2), &[], None);
        assert!(matches!(result, Err(NativePieceError::Refused(reason)) if reason.contains("differs from its receipt")));
        assert_eq!(native.next.load(Relaxed), 0);
    }

    #[test]
    #[ignore = "isolated CPU fixture sets process-wide device loss"]
    fn uncertain_native_submit_never_replays_the_piece_or_submits_more_work() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |index| index == 0);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let composite = Composite::new(native, vulkan, Stages::Compute);
        native.fail_after_submit.store(true, Relaxed);
        assert_eq!(composite.submit(QueueId(0), list()), Ticket::global(0));
        assert!(crate::gpu::exec::DEVICE_LOST.load(Relaxed));
        assert_eq!(native.next.load(Relaxed), 1);
        assert_eq!(vulkan.next.load(Relaxed), 0);
        assert_eq!(composite.submit(QueueId(0), list()), Ticket::global(0));
        assert_eq!(native.next.load(Relaxed), 1);
        assert_eq!(vulkan.next.load(Relaxed), 0);
    }

    #[test]
    fn pending_vulkan_writer_must_complete_before_native_read() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| true);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::Compute);
        *vulkan.pending_write.lock() = Some(Ticket::global(9));
        for (result, reason) in [(WaitResult::Timeout, "Timeout"), (WaitResult::Failed, "Failed")] {
            *vulkan.wait_result.lock() = result;
            EVENTS.lock().clear();
            let error = c.submit_native(QueueId(0), &list(), &[], None).unwrap_err();
            assert!(matches!(error, NativePieceError::Refused(why) if why.contains(reason)));
            assert_eq!(*EVENTS.lock(), ["vulkan wait 9"]);
        }
        assert_eq!(c.counts.read_wait_timeouts.load(Relaxed), 1);
        assert_eq!(c.counts.read_wait_failed.load(Relaxed), 1);
        *vulkan.wait_result.lock() = WaitResult::Complete;
        EVENTS.lock().clear();
        assert!(c.submit_native(QueueId(0), &list(), &[], None).is_ok());
        assert_eq!(*EVENTS.lock(), ["vulkan wait 9", "vulkan current 0x4000", "vulkan wait 9", "vulkan current 0x2000", "vulkan wait 9", "vulkan current 0x2000", "native submit 4 nodes 1 items"]);
    }

    #[test]
    fn native_wait_requires_a_submitted_main_timeline_point() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| true);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let mut composite = Composite::new(native, vulkan, Stages::Compute);
        composite.gpu = Some(GpuEdges { vulkan_on_native: 7, native_on_vulkan: Mutex::new(HashMap::new()) });
        let gpu = composite.gpu.as_ref().unwrap();
        assert_eq!(gpu.native_wait_on_vulkan(9, 8), None);
        assert_eq!(gpu.native_wait_on_vulkan(9, 9), Some((7, 9)));
        assert_eq!(gpu.native_wait_on_vulkan(9, 10), Some((7, 9)));

        let future = crate::gpu::exec::submitted_seq() + 1;
        let error = composite.submit_native(QueueId(0), &list(), &[(7, future)], None).unwrap_err();
        assert!(matches!(error, NativePieceError::Refused(message) if message.contains("unpublished Vulkan GPU wait")));
        assert!(composite.submit_native(QueueId(0), &list(), &[(8, 0)], None).is_err());
        assert_eq!(native.next.load(Relaxed), 0);
        assert!(EVENTS.lock().is_empty());
    }

    #[test]
    fn native_piece_cannot_write_registered_shader_code() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |_| true);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let composite = Composite::new(native, vulkan, Stages::Compute);
        let base = 0x32_0000_0000;
        guest_gpu::shader_metadata::register_shader(base, 0, 64, || None);
        let list = |address| {
            let mut builder = Builder::new(64, 1024, 64, &[]);
            let release = Release { event: 0x28, select: 1 << 29, address, data: 1, context: 0 };
            builder.push(node(Op::Release(release)), &|_| 0).unwrap();
            builder.take(None).0
        };
        let error = composite.submit_native(QueueId(0), &list(base + 60), &[], None).unwrap_err();
        assert!(matches!(error, NativePieceError::Refused(reason) if reason.contains("registered shader code")));
        assert!(EVENTS.lock().is_empty());
        assert_eq!(composite.counts.shader_code_write.load(Relaxed), 1);
        assert!(composite.submit_native(QueueId(0), &list(base + 64), &[], None).is_ok());
        assert_eq!(native.next.load(Relaxed), 1);
    }

    #[test]
    fn routing_rechecks_admission_at_the_same_guest_launch() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        static ADMIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |i| i == 0 && ADMIT.load(Relaxed));
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::Compute);
        let mut lane = Lane::default();
        let list = list();
        assert_eq!(c.route(&mut lane, &list)[0], (Side::Vulkan, false));
        ADMIT.store(true, Relaxed);
        assert_eq!(c.route(&mut lane, &list)[0], (Side::Native, false));
        ADMIT.store(false, Relaxed);
        assert_eq!(c.route(&mut lane, &list)[0], (Side::Vulkan, false));
    }

    #[test]
    fn refusals_are_classed_without_addresses() {
        assert_eq!(reason_class("0x316b0030c: compute program 0x308956900: 0x30: T# requires a nontrivial host image layout"), "compute program: T# requires a nontrivial host image layout");
        assert_eq!(reason_class("0x10: RELEASE_MEM data kind 5"), "RELEASE_MEM data kind");
    }

    #[test]
    fn refusals_fill_the_table() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |i| i == 0);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let c = Composite::new(native, vulkan, Stages::Compute);
        c.submit(QueueId(0), list());
        c.submit(QueueId(0), list());
        let mut s = String::new();
        c.table(&mut s);
        assert!(s.contains("        2 dispatches    1 programs  refused"), "{s}");
    }

    #[test]
    fn barrier_mode_skips_edges_without_barriers_or_items() {
        static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let native = Fake::leak("native", BackendKind::Native, &EVENTS, |i| i == 0);
        let vulkan = Fake::leak("vulkan", BackendKind::Vulkan, &EVENTS, |_| false);
        let mut c = Composite::new(native, vulkan, Stages::Compute);
        c.edges_all = false;
        let t = c.submit(QueueId(0), list());
        // The Vulkan piece (no barrier, no items) overlaps the native one: no wait.
        assert_eq!(*EVENTS.lock(), ["vulkan current 0x4000", "vulkan current 0x2000", "native submit 2 nodes 1 items", "vulkan submit 2 nodes 0 items"]);
        // The list is complete when both pieces are.
        vulkan.done_upto.store(1, Relaxed);
        assert!(!c.done(t));
        native.done_upto.store(1, Relaxed);
        assert!(c.done(t));
        // The next list's native piece reports an item: it waits for the Vulkan piece.
        EVENTS.lock().clear();
        c.submit(QueueId(0), list());
        assert_eq!(EVENTS.lock()[0], "vulkan wait 1");
        assert_eq!(c.counts.edges_skipped.load(Relaxed), 2);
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
