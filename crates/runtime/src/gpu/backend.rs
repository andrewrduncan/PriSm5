//! The guest-work backend boundary. Until the work-list consumer is enabled, the Vulkan
//! queue records the decoded nodes directly, retaining its existing recording strategy.

use gpu_backend::*;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};
use parking_lot::Mutex;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::{dmempool, exec, present};

pub(super) mod immediate;
#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(crate) mod metal;
#[cfg(target_os = "linux")]
pub(crate) mod native;
#[cfg(target_os = "linux")]
pub(crate) mod removed;

/// Immediate recording is statically dispatched on every command. The concrete queue also
/// owns the Vulkan recording strategy (held work, promises, deferred submissions).
pub use super::exec::Exec as VulkanQueue;

pub struct VulkanBackend {
    caps: OnceLock<Caps>,
    sink: RwLock<Option<Arc<dyn CompletionSink>>>,
    queues: OnceLock<Mutex<HashMap<QueueId, Arc<Mutex<super::cp::Cp>>>>>,
}

impl VulkanBackend {
    const fn new() -> Self {
        Self { caps: OnceLock::new(), sink: RwLock::new(None), queues: OnceLock::new() }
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

/// `on_backend!` for the memory manager's notifications about copies, imports and held writes, and
/// for the runtime's other notifications whose work is in the shared code.
/// (The `metal-native` build answers them from the shared trackers whatever is installed, as it
/// always has.)
macro_rules! on_memory {
    ($b:ident => $e:expr) => {{
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        {
            let $b = $crate::gpu::backend::vulkan();
            $e
        }
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        {
            $crate::gpu::backend::on_backend!($b => $e)
        }
    }};
}
pub(crate) use on_memory;

/// `Backend::write_fault` of the process's backend, for the fault handlers.
pub(crate) fn write_fault(address: u64) -> bool { on_memory!(b => b.write_fault(address)) }

/// `Backend::written_near` of the process's backend, for the crash reports.
pub(crate) fn written_near(address: u64) -> Option<String> { on_memory!(b => b.written_near(address)) }

/// `Backend::cpu_waits` of the process's backend, for the kernel's waits.
pub(crate) fn cpu_waits(call: &'static str, equeue: Option<u64>) { on_memory!(b => b.cpu_waits(call, equeue)) }

/// `Backend::render_size_left` of the process's backend.
pub(crate) fn render_size_left(width: u32, height: u32) { on_memory!(b => b.render_size_left(width, height)) }

/// `Backend::flipped` of the process's backend.
pub(crate) fn flipped() { on_memory!(b => b.flipped()) }

/// `Backend::streamed` of the process's backend.
pub(crate) fn streamed(start: u64, size: u64) { on_memory!(b => b.streamed(GuestRange { start, size })) }

/// Whether the native backend runs this process.
pub fn native() -> bool {
    ACTIVE.get().is_some_and(|b| b.caps().backend == BackendKind::Native)
}

/// Makes `b` the process's backend, once.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn install(b: &'static dyn Backend) {
    if ACTIVE.set(b).is_err() {
        panic!("the GPU backend was selected twice");
    }
}

impl Backend for VulkanBackend {
    fn gdeflate_decoder(&self) -> Option<GDeflateDecode> {
        #[cfg(gpu_vulkan)]
        if super::vk::gdeflate::enabled() {
            return Some(super::vk::gdeflate::decode);
        }
        None
    }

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

    fn remapped(&self, range: GuestRange, kind: RemapKind) {
        use super::track;
        track::remapped(range.start, range.size, match kind {
            RemapKind::Commit => track::REMAP_COMMIT,
            RemapKind::Decommit => track::REMAP_DECOMMIT,
            RemapKind::Protect => track::REMAP_PROTECT,
        });
    }

    fn remap_settled(&self, range: GuestRange) {
        // (Front end 4's held pages there: their pending words died with the mapping; marks and
        // held bits cleared.)
        super::fe2::c4_forgotten(range.start, range.size);
        super::fe2::hash_clear_range(range.start, range.size);
    }

    fn write_protected(&self, address: u64) { super::fe2::adopt_armed(address); }

    fn flipped(&self) {
        // The upscalers' contexts of earlier sizes or of one no longer chosen, issue #26.
        super::upscale::free_retired();
    }

    fn render_size_left(&self, width: u32, height: u32) { super::images::note_left_size(width, height); }

    fn cpu_waits(&self, call: &'static str, equeue: Option<u64>) { super::labelhold::cpu_sync(call, equeue); }

    fn streamed(&self, range: GuestRange) { super::images::stream_chunk_done(range.start, range.size); }

    fn imports(&self, range: GuestRange) -> bool { super::imports_may_cover(range.start, range.size) }

    fn reusing(&self, range: GuestRange, backing: Backing, offset: u64) {
        dmempool::mapped_over_gpu_writes(range.start, range.size, backing == Backing::Direct, offset);
    }

    fn unmapped(&self, range: GuestRange) { dmempool::unmapped(range.start, range.start + range.size); }

    fn before_host_access(&self, range: GuestRange) {
        super::resident::release_range(range.start, range.size);
        // (Linux: held pages (C4) put back before the kernel reads or writes them: a syscall over
        // a no-access page fails, or stops short, rather than faulting. Windows releases them in
        // `recover_kernel_io`, after the call fails.)
        if cfg!(target_os = "linux") {
            super::fe2::c4_release_sync(range.start, range.size, false);
        }
    }

    fn release_held(&self, range: GuestRange) { super::fe2::c4_release_sync(range.start, range.size, false); }

    fn drop_held(&self, range: GuestRange) { super::fe2::c4_drop_sync(range.start, range.size); }

    fn unprotect_for_host(&self, range: GuestRange) { super::resident::disarm_for_host(range.start, range.size); }

    fn write_fault(&self, address: u64) -> bool { super::track::on_write_fault(address) }

    fn written_near(&self, address: u64) -> Option<String> { super::resident::writeback_history(address) }

    fn host_wrote_pages(&self, pages: &[u64]) { super::zk::cpu_written(pages); }

    fn begin_submission(&self, q: QueueId, index: u64, submitted_at: Instant) {
        self.queue(q).lock().begin_work_submission(index, submitted_at);
    }

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        let sink = self.sink.read().unwrap().clone().expect("work-list submission requires a completion sink");
        let seq = self.queue(q).lock().execute_work_list(q, list, &sink);
        Ticket { queue: q, seq }
    }

    fn satisfied(&self, q: QueueId, cond: &WaitCond) -> bool {
        self.queue(q).lock().work_wait_satisfied(cond)
    }

    fn pending_writer(&self, range: GuestRange) -> Option<TicketSet> {
        let mut tickets = TicketSet::default();
        tickets.insert(Ticket::global(exec::pending_writes(range.start, range.size)?));
        Some(tickets)
    }

    fn make_current(&self, q: QueueId, range: GuestRange, commands: bool) {
        if range.size == 0 || !super::cp::valid(range.start, range.size) { return; }
        // (As `Cp::before_fetch`: no home is made over pages that hold commands.)
        if commands { super::homes::note_cp_code(range.start, range.size); }
        if super::homes::any_stale(&[(range.start, range.size)]) {
            self.queue(q).lock().write_back(range.start, range.size);
        }
    }

    fn done(&self, t: Ticket) -> bool {
        exec::completed_seq() >= t.seq || exec::DEVICE_LOST.load(Ordering::Acquire)
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        if exec::DEVICE_LOST.load(Ordering::Acquire) { return WaitResult::Failed; }
        let done = exec::wait_done_for(t.seq, timeout);
        if exec::DEVICE_LOST.load(Ordering::Acquire) { WaitResult::Failed }
        else if done { WaitResult::Complete }
        else { WaitResult::Timeout }
    }

    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult {
        if !self.done(after) || !present::ready() { return PresentResult::Deferred; }
        use crate::hle::libs::videoout;
        present::guest_buffer(flip.address, || videoout::display_size(flip.attribute_set), || videoout::display_hdr(flip.attribute_set), || videoout::display_red_high(flip.attribute_set));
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
        out.push_str(&super::pagetable::page_in_line());
        out.push_str(&super::pagetable::clears_line());
    }
}
