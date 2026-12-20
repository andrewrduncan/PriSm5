//! The guest-work backend boundary. Until the work-list consumer is enabled, the Vulkan
//! queue records the decoded nodes directly, retaining its existing recording strategy.

use gpu_backend::*;
use std::sync::{Arc, OnceLock, RwLock};
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::{dmempool, exec, present};

/// Immediate recording is statically dispatched on every command. The concrete queue also
/// owns the Vulkan recording strategy (held work, promises, deferred submissions).
pub use super::exec::Exec as VulkanQueue;

pub struct VulkanBackend {
    caps: OnceLock<Caps>,
    sink: RwLock<Option<Arc<dyn CompletionSink>>>,
}

impl VulkanBackend {
    const fn new() -> Self {
        Self { caps: OnceLock::new(), sink: RwLock::new(None) }
    }
}

static VULKAN: VulkanBackend = VulkanBackend::new();

/// Runtime startup validates DS_BACKEND before launching any guest code. Vulkan is the only
/// available engine at M5. This also serves memory notifications before the GPU is opened.
#[inline]
pub fn active() -> &'static dyn Backend { &VULKAN }

impl Backend for VulkanBackend {
    fn caps(&self) -> &Caps {
        static UNOPENED: OnceLock<Caps> = OnceLock::new();
        if let Some(c) = super::vk::try_ctx() {
            self.caps.get_or_init(|| {
                let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
                let profile = match props.vendor_id {
                    0x1002 => "amd",
                    0x10de => "nvidia",
                    _ => "auto",
                };
                Caps { backend: BackendKind::Vulkan, device: c.device_name.clone(), gfx_level: None, profile: profile.into(), available: true }
            })
        } else {
            UNOPENED.get_or_init(|| Caps { backend: BackendKind::Vulkan, device: String::new(), gfx_level: None, profile: "auto".into(), available: true })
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

    fn gpu_wrote(&self, _range: GuestRange, _by: &TicketSet) {
        panic!("cross-backend GPU writes require same-VA Vulkan mode");
    }

    fn submit(&self, _q: QueueId, _list: WorkList) -> Ticket {
        panic!("Vulkan work-list consumer is not installed yet");
    }

    fn satisfied(&self, _q: QueueId, _cond: &WaitCond) -> bool {
        // The immediate CP still owns queue-local promises and ordering. Moving waits separately
        // would lose those dependencies; the list consumer must install its own queue state.
        panic!("Vulkan work-list wait is not installed yet");
    }

    fn pending_writer(&self, range: GuestRange) -> Option<TicketSet> {
        let seq = exec::pending_writes(range.start, range.size)?;
        let mut tickets = TicketSet::default();
        tickets.insert(Ticket::global(seq));
        Some(tickets)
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
        present::guest_buffer(flip.address, || videoout::display_size(flip.attribute_set), || videoout::display_hdr(flip.attribute_set));
        PresentResult::Presented
    }

    fn budget(&self) -> MemBudget {
        let Some(c) = super::vk::try_ctx() else { return MemBudget::default(); };
        let heaps = [c.device_budget(), c.host_budget()].into_iter().flatten().map(|(usage, budget)| HeapBudget { budget, usage }).collect();
        MemBudget { heaps }
    }

    fn device_lost(&self) -> Option<LostInfo> {
        exec::DEVICE_LOST.load(Ordering::Acquire).then(|| LostInfo { reason: "Vulkan device lost".into() })
    }

    fn status(&self, out: &mut String) { out.push_str(&exec::status()); }
}
