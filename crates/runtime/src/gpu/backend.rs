//! The guest-work backend boundary. Until the work-list consumer is enabled, the Vulkan
//! queue records the decoded nodes directly, retaining its existing recording strategy.

use gpu_backend::*;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};
use parking_lot::{Mutex, RwLock as RecorderLock, RwLockReadGuard};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::{dmempool, exec, present};

pub(super) mod immediate;
#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(crate) mod metal;
mod raw_writes;
#[cfg(target_os = "linux")]
pub(crate) mod composite;
#[cfg(target_os = "linux")]
mod compute_mips;
#[cfg(target_os = "linux")]
pub(crate) mod native;

/// Immediate recording is statically dispatched on every command. The concrete queue also
/// owns the Vulkan recording strategy (held work, promises, deferred submissions).
pub use super::exec::Exec as VulkanQueue;

/// Publish a raw reservation between complete work-list recordings. Native
/// callers acquire the reservation before taking guest mapping exclusion:
/// a recorder can itself need the mapping lock while it records.
static RAW_RECORDERS: RecorderLock<()> = RecorderLock::new(());

pub struct VulkanBackend {
    caps: OnceLock<Caps>,
    sink: RwLock<Option<Arc<dyn CompletionSink>>>,
    queues: OnceLock<Mutex<HashMap<QueueId, Arc<Mutex<super::cp::Cp>>>>>,
}

impl VulkanBackend {
    const fn new() -> Self {
        Self { caps: OnceLock::new(), sink: RwLock::new(None), queues: OnceLock::new() }
    }

    fn recording_guard(&self, q: QueueId, ranges: Option<&[(u64, u64)]>, kind: raw_writes::WaitKind) -> Result<Option<RwLockReadGuard<'static, ()>>, ()> {
        if !native() { return Ok(None); }
        loop {
            let guard = RAW_RECORDERS.read();
            let pending = raw_writes::pending(ranges);
            if pending.tickets().is_empty() { return Ok(Some(guard)); }
            drop(guard);
            // A recorder must submit its earlier work before deferring,
            // without holding its own lock or the raw publication guard.
            self.queue(q).lock().flush_work_queue();
            if !raw_writes::wait_recording(&pending, kind) { return Err(()); }
        }
    }

    fn queue(&self, id: QueueId) -> Arc<Mutex<super::cp::Cp>> {
        let mut queues = self.queues.get_or_init(|| Mutex::new(HashMap::new())).lock();
        Arc::clone(queues.entry(id).or_insert_with(|| Arc::new(Mutex::new(super::cp::Cp::new_work_queue(id)))))
    }
}

static VULKAN: VulkanBackend = VulkanBackend::new();
/// The process's backend once one other than Vulkan was selected (`native::select`).
static ACTIVE: OnceLock<&'static dyn Backend> = OnceLock::new();

/// The process's backend: Vulkan unless `DS_BACKEND` selected another at start (after the Vulkan
/// device exists, before the title's GPU work). Vulkan also serves memory notifications before.
#[inline]
pub fn active() -> &'static dyn Backend {
    match ACTIVE.get() {
        Some(b) => *b,
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        None => &VULKAN,
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        None => panic!("Metal backend not installed"),
    }
}

/// The backend another than Vulkan when one was selected (`on_backend!`).
#[inline]
pub fn installed() -> Option<&'static dyn Backend> {
    ACTIVE.get().copied()
}

/// The Vulkan backend as its own type: calls on it are direct (`on_backend!`).
#[inline]
pub fn vulkan() -> &'static VulkanBackend {
    &VULKAN
}

/// `on_backend!(b => b.host_wrote(r))`: the call on the process's backend, with the default
/// (Vulkan) called directly rather than through the trait object, for hot call sites.
macro_rules! on_backend {
    ($b:ident => $e:expr) => {
        match $crate::gpu::backend::installed() {
            Some($b) => $e,
            None => {
                let $b = $crate::gpu::backend::vulkan();
                $e
            }
        }
    };
}
pub(crate) use on_backend;

/// Whether the native backend runs this process.
pub fn native() -> bool {
    ACTIVE.get().is_some_and(|b| b.caps().backend == BackendKind::Native)
}

/// Publish a shader registration between native raw-write reservations, and
/// wait for any already-reserved overlapping write before the program can be cached.
pub(crate) fn register_shader_code(base: u64, size: u64, register: impl FnOnce()) -> bool {
    if native() {
        loop {
            let recording = RAW_RECORDERS.read();
            let pending = raw_writes::pending(Some(&[(base, size)]));
            if pending.tickets().is_empty() {
                register();
                return true;
            }
            drop(recording);
            if !raw_writes::wait_recording(&pending, raw_writes::WaitKind::ShaderRegistration) {
                return false;
            }
        }
    }
    register();
    true
}

/// Pending raw writes cannot use Vulkan's cached mirrors. The recorder
/// barrier must have resolved them before a resource is bound.
pub(in crate::gpu) fn pending_raw_write(base: u64, size: u64) -> bool {
    raw_writes::overlaps(base, size)
}

/// Raw-access registrations include reads, unlike raw cache invalidation.
pub(crate) fn raw_mapping_tickets_active() -> bool { raw_writes::mapping_active() }

pub(crate) fn pending_raw_mapping_tickets(base: u64, size: u64) -> TicketSet {
    raw_writes::mapping_pending(base, size)
}

pub(crate) fn raw_mapping_ticket_ranges(ticket: Ticket) -> Vec<(u64, u64)> {
    raw_writes::mapping_ranges(ticket)
}

/// Makes `b` the process's backend, once.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn install(b: &'static dyn Backend) {
    if ACTIVE.set(b).is_err() {
        panic!("the GPU backend was selected twice");
    }
}

impl Backend for VulkanBackend {
    fn caps(&self) -> &Caps {
        static UNOPENED: OnceLock<Caps> = OnceLock::new();
        #[cfg(gpu_metal)]
        return UNOPENED.get_or_init(|| Caps { backend: BackendKind::Vulkan, device: "Metal (gpu::hal::metal)".into(), gfx_level: None, profile: "auto".into(), available: true, work_lists: true });
        #[cfg(gpu_vulkan)]
        if let Some(c) = super::vk::try_ctx() {
            self.caps.get_or_init(|| {
                let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
                let profile = match props.vendor_id {
                    0x1002 => "amd",
                    0x10de => "nvidia",
                    _ => "auto",
                };
                Caps { backend: BackendKind::Vulkan, device: c.device_name.clone(), gfx_level: None, profile: profile.into(), available: true, work_lists: true }
            })
        } else {
            UNOPENED.get_or_init(|| Caps { backend: BackendKind::Vulkan, device: String::new(), gfx_level: None, profile: "auto".into(), available: true, work_lists: true })
        }
    }

    fn describe(&self, out: &mut String) {
        use std::fmt::Write;
        let c = self.caps();
        let _ = writeln!(out, "GPU backend: Vulkan, profile {}, device {}", c.profile, c.device);
    }

    fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        *self.sink.write().unwrap() = Some(sink);
    }

    fn prepare(&self, _p: &ProgramRef, _why: Prepare) -> ProgramStatus {
        // The existing translator prepares a pipeline from the full recording state on first use
        // or through the existing ahead compiler. A program identity alone cannot prove readiness.
        ProgramStatus::Pending
    }

    fn mapped(&self, ev: &MapEvent<'_>) { dmempool::mapped_event(ev); }

    fn unmapping(&self, ev: &UnmapEvent<'_>) { dmempool::unmapping_event(ev); }

    fn host_wrote(&self, range: GuestRange) {
        // The end of an actual host write, in the order HostWrite's guard used before M5.
        // Sparse write-watch samples still use the backend's bulk zk::cpu_written path.
        super::homes::cpu_written(range.start, range.size);
        super::resident::host_write_end(range.start, range.size);
        super::fe2::host_write_end(range.start, range.size);
    }

    fn reserve_gpu_writes(&self, q: QueueId, ranges: &[GuestRange]) -> Option<Box<dyn RawWriteReservation>> {
        if !native() || !super::front::on() || q.0 >= 0x7fff_ffff { return None; }
        let mut writes = super::ranges::Ranges::new();
        for r in ranges {
            if r.size != 0 && !super::cp::valid(r.start, r.size) { return None; }
            writes.insert(r.start, r.size);
        }
        if writes.is_empty() { return None; }
        let _parked = RAW_RECORDERS.write();
        Some(raw_writes::reserve(q, writes))
    }

    fn reserve_gpu_access(&self, q: QueueId, ranges: &[GuestRange]) -> Option<Box<dyn RawWriteReservation>> {
        if !native() || !super::front::on() || q.0 >= 0x7fff_ffff { return None; }
        let mut writes = super::ranges::Ranges::new();
        for r in ranges {
            if r.size != 0 && !super::cp::valid(r.start, r.size) { return None; }
            writes.insert(r.start, r.size);
        }
        let _parked = RAW_RECORDERS.write();
        Some(raw_writes::reserve_access(q, writes))
    }

    fn reserve_gpu_uniform_fill(&self, q: QueueId, range: GuestRange, word: u32) -> Option<Box<dyn RawWriteReservation>> {
        if !native() || !super::front::on() || q != QueueId(0)
            || range.size == 0 || range.start & 3 != 0 || range.size & 3 != 0
            || !super::cp::valid(range.start, range.size)
            || super::images::uniform_word(&[word]).is_none()
        {
            return None;
        }
        let _parked = RAW_RECORDERS.write();
        if !raw_writes::pending(Some(&[(range.start, range.size)])).tickets().is_empty() {
            return None;
        }
        Some(raw_writes::reserve_uniform_fill(q, range, word))
    }

    fn gpu_wrote(&self, ranges: &[GuestRange], source: &'static dyn Backend, by: &TicketSet) -> TicketSet {
        if ranges.iter().all(|r| r.size == 0) { return by.clone(); }
        let &[physical] = by.tickets() else { panic!("raw write notification requires one native segment ticket"); };
        // A mixed caller should reserve before submit, so this direct form
        // requires external exclusion of readers until publication.
        self.reserve_gpu_writes(physical.queue, ranges)
            .expect("native raw writes require a valid mixed work-list segment")
            .gpu_wrote(source, by)
    }

    fn begin_submission(&self, q: QueueId, index: u64, submitted_at: Instant) {
        self.queue(q).lock().begin_work_submission(index, submitted_at);
    }

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        let sink = self.sink.read().unwrap().clone().expect("work-list submission requires a completion sink");
        // Vulkan may cache resources whose access set is not known from the
        // WorkList alone. Wait before any lookup, with the recorder flushed
        // and its lock released (ARCH-SPEC §15 F14/F18).
        let ranges = if raw_writes::any_pending() { raw_writes::list_ranges(&list) } else { None };
        let kind = if ranges.is_some() { raw_writes::WaitKind::KnownList } else { raw_writes::WaitKind::UnresolvedList };
        let Ok(_recording) = self.recording_guard(q, ranges.as_deref(), kind) else {
            // Device loss or shutdown: discard without signalling completion
            // items, whose writes did not run (CompletionSink contract).
            return Ticket { queue: q, seq: exec::completed_seq() };
        };
        let seq = self.queue(q).lock().execute_work_list(q, list, &sink);
        Ticket { queue: q, seq }
    }

    fn satisfied(&self, q: QueueId, cond: &WaitCond) -> bool {
        let recording = native().then(|| RAW_RECORDERS.read());
        if cond.at.compares_memory() {
            let size = if cond.at.wide { 8 } else { 4 };
            if !raw_writes::pending(Some(&[(cond.at.address, size)])).tickets().is_empty() {
                drop(recording);
                raw_writes::defer_label();
                self.queue(q).lock().flush_work_queue();
                return false;
            }
        }
        self.queue(q).lock().work_wait_satisfied(cond)
    }

    fn pending_writer(&self, range: GuestRange) -> Option<TicketSet> {
        let mut tickets = raw_writes::pending(Some(&[(range.start, range.size)]));
        #[cfg(target_os = "linux")]
        for &ticket in super::images::pending_image_recording_tickets(Some(&[(range.start, range.size)])).tickets() {
            tickets.insert(ticket);
        }
        if let Some(seq) = exec::pending_writes(range.start, range.size) {
            tickets.insert(Ticket::global(seq));
        }
        (!tickets.tickets().is_empty()).then_some(tickets)
    }

    fn make_current(&self, q: QueueId, range: GuestRange, commands: bool) {
        if range.size == 0 || !super::cp::valid(range.start, range.size) { return; }
        let ranges = [(range.start, range.size)];
        let kind = if raw_writes::any_pending() && super::homes::any_stale(&ranges) {
            raw_writes::WaitKind::HomeWriteback
        } else {
            raw_writes::WaitKind::MakeCurrent
        };
        let Ok(_recording) = self.recording_guard(q, Some(&ranges), kind) else { return; };
        // In mixed mode guest memory, not a Vulkan mirror, is the native
        // segment's address space. Release held dirty words before native
        // reads or partial stores, including FE4 and resident mirrors.
        if native() {
            super::fe2::c4_release_reads(&[(range.start, range.size)]);
            super::resident::release_range(range.start, range.size);
        }
        // (As `Cp::before_fetch`: no home is made over pages that hold commands.)
        if commands { super::homes::note_cp_code(range.start, range.size); }
        if super::homes::any_stale(&[(range.start, range.size)]) {
            self.queue(q).lock().write_back(range.start, range.size);
        }
    }

    fn done(&self, t: Ticket) -> bool {
        #[cfg(target_os = "linux")]
        if t.queue == super::native_gfx::PIECE_RECEIPT_QUEUE { return super::native_gfx::piece_receipt_done(t.seq); }
        if t.queue.is_raw_receipt() { return raw_writes::done(t); }
        exec::completed_seq() >= t.seq || exec::DEVICE_LOST.load(Ordering::Acquire)
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        #[cfg(target_os = "linux")]
        if t.queue == super::native_gfx::PIECE_RECEIPT_QUEUE { return super::native_gfx::wait_piece_receipt(t.seq, timeout); }
        if t.queue.is_raw_receipt() { return raw_writes::wait(t, timeout); }
        if exec::DEVICE_LOST.load(Ordering::Acquire) { return WaitResult::Failed; }
        let done = exec::wait_done_for(t.seq, timeout);
        if exec::DEVICE_LOST.load(Ordering::Acquire) { WaitResult::Failed }
        else if done { WaitResult::Complete }
        else { WaitResult::Timeout }
    }

    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult {
        if !self.done(after) || !present::ready() { return PresentResult::Deferred; }
        use crate::hle::libs::videoout;
        present::guest_buffer(flip.address, || videoout::display_size(flip.attribute_set), || videoout::display_hdr(flip.attribute_set));
        PresentResult::Presented
    }

    fn budget(&self) -> MemBudget {
        #[cfg(gpu_metal)]
        return MemBudget::default();
        #[cfg(gpu_vulkan)]
        super::vk::try_ctx().map_or_else(MemBudget::default, |c| c.backend_budget())
    }

    fn device_lost(&self) -> Option<LostInfo> {
        exec::DEVICE_LOST.load(Ordering::Acquire).then(|| LostInfo { reason: "Vulkan device lost".into() })
    }

    fn status(&self, out: &mut String) {
        out.push_str(&exec::status());
        raw_writes::status(out);
    }
}
