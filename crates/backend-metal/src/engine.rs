//! `gpu_backend::Backend` on Metal: queues by guest queue id (`queue`), the command processor's
//! operations on the CPU (`cp`), GPU work through a [`Gpu`] (`metal::MetalGpu`).

use crate::cp;
use crate::queue::{Gpu, Queue, Shared};
use gpu_backend::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// What the backend asks of the runtime.
pub trait MetalHost: cp::Guest {
    /// Optional title-specific Metal pipeline cache directory.
    fn metal_cache_dir(&self) -> Option<std::path::PathBuf> {
        let title = self.metal_title_id()?;
        if title.is_empty()
            || !title.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return None;
        }
        Some(std::path::PathBuf::from(std::env::var_os("HOME")?)
            .join("Library/Caches/PriSm5/metal")
            .join(title))
    }
    fn metal_title_id(&self) -> Option<&str> {
        None
    }
    /// Registered display attributes resolved by the host.
    #[cfg(target_os = "macos")]
    fn metal_display(&self, _flip: &FlipItem) -> Option<crate::metal::DisplaySurface> {
        None
    }
    /// Host-owned CAMetalLayer. The host sets drawable size and displaySyncEnabled.
    /// Drawable acquisition runs on a rendering thread. The backend sets device,
    /// pixel format and color space.
    #[cfg(target_os = "macos")]
    fn metal_layer(&self) -> Option<objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>> {
        None
    }
    /// Optional offscreen display target supplied by the host, with render-target usage.
    #[cfg(target_os = "macos")]
    fn metal_present_target(
        &self,
    ) -> Option<objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLTexture>>> {
        None
    }
    /// Legacy host presentation for hosts without registered Metal display attributes.
    fn present(&self, flip: &FlipItem) -> PresentResult;
    /// Stops the run: the title needs something this backend does not do yet.
    fn refuse(&self, reason: &str) -> !;
}

pub struct MetalBackend {
    caps: Caps,
    host: Arc<dyn MetalHost>,
    shared: Arc<Shared>,
    queues: Mutex<HashMap<QueueId, Arc<Queue>>>,
    /// Guest mappings (start -> size, kind): what GPU buffers will view.
    mappings: Mutex<BTreeMap<u64, (u64, MappingKind)>>,
    memory: Box<dyn Fn() -> (u64, u64) + Send + Sync>,
    submissions: AtomicU64,
    #[cfg(target_os = "macos")]
    label_promises: AtomicU64,
}

/// `Arc<dyn MetalHost>` as the command processor's `Guest`.
struct AsGuest(Arc<dyn MetalHost>);
impl cp::Guest for AsGuest {
    fn valid(&self, a: u64, n: u64) -> bool {
        self.0.valid(a, n)
    }
    fn gpu_clock(&self) -> u64 {
        self.0.gpu_clock()
    }
    #[cfg(target_os = "macos")]
    fn label_written(&self, address: u64, value: u64, words: usize) {
        self.0.label_written(address, value, words);
    }
    #[cfg(target_os = "macos")]
    fn would_hold_label(&self, queue: QueueId, address: u64, value: u64, words: usize) -> bool {
        self.0.would_hold_label(queue, address, value, words)
    }
    #[cfg(target_os = "macos")]
    fn publish_label(&self, queue: QueueId, address: u64, value: u64, words: usize, eop: bool, publish: crate::queue::Completion) {
        self.0.publish_label(queue, address, value, words, eop, publish);
    }
}

impl MetalBackend {
    /// The backend on the system's Metal device.
    #[cfg(target_os = "macos")]
    pub fn open(host: Arc<dyn MetalHost>) -> Result<MetalBackend, String> {
        let gpu = Arc::new(crate::metal::MetalGpu::open(host.metal_cache_dir())?);
        let (name, g) = (gpu.name(), gpu.clone());
        Ok(Self::with_gpu(host, gpu, name, Box::new(move || g.memory())))
    }

    /// The backend on any [`Gpu`] (tests: one that runs nothing).
    pub fn with_gpu(host: Arc<dyn MetalHost>, gpu: Arc<dyn Gpu>, device: String, memory: Box<dyn Fn() -> (u64, u64) + Send + Sync>) -> MetalBackend {
        let shared = Arc::new(Shared {
            gpu,
            guest: Arc::new(AsGuest(host.clone())),
            gds: cp::Gds::default(),
            counts: cp::Counts::default(),
            sink: RwLock::new(None),
            lists: AtomicU64::new(0),
            gpu_runs: AtomicU64::new(0),
            cp_ops: AtomicU64::new(0),
            cp_ns: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
        });
        let caps = Caps { backend: BackendKind::Metal, device, gfx_level: None, profile: "metal".into(), available: true, work_lists: true };
        MetalBackend {
            caps, host, shared, queues: Mutex::new(HashMap::new()), mappings: Mutex::new(BTreeMap::new()),
            memory, submissions: AtomicU64::new(0),
            #[cfg(target_os = "macos")]
            label_promises: AtomicU64::new(0),
        }
    }

    fn queue(&self, q: QueueId) -> Arc<Queue> {
        self.queues.lock().unwrap().entry(q).or_insert_with(|| Queue::start(q, self.shared.clone())).clone()
    }

    fn known(&self, q: QueueId) -> Option<Arc<Queue>> {
        self.queues.lock().unwrap().get(&q).cloned()
    }

    /// The guest command processor sees the effects of its own prior
    /// shaders, and other queues publish shader results through guest
    /// synchronization. An unrelated queue's hypothetical shader store
    /// must not hold the command processor behind a wait it has yet to release.
    pub fn command_writers(&self, queue: QueueId, range: GuestRange) -> Option<TicketSet> {
        self.pending_writers(range, Some(queue))
    }

    /// A submitted same-queue literal can satisfy a wait before it retires.
    /// The recorder orders later work after the literal's write.
    #[cfg(target_os = "macos")]
    pub fn front_end_wait_passes(&self, queue: QueueId, range: GuestRange, wait: &WaitCond) -> bool {
        let queued = self.known(queue).and_then(|q| q.own_label_pass(range, wait));
        if let Some(passed) = queued {
            if passed {
                self.label_promises.fetch_add(1, Ordering::Relaxed);
            }
            return passed;
        }
        self.satisfied(queue, wait)
    }

    /// A promise from another queue carries a producer ticket to the next
    /// list. An overlapping unknown writer defeats the proof.
    #[cfg(target_os = "macos")]
    pub fn cross_queue_promise(&self, queue: QueueId, range: GuestRange, wait: &WaitCond) -> Option<Ticket> {
        let queues = self.queues.lock().unwrap();
        if queues.get(&queue).is_some_and(|q| q.own_label_pass(range, wait).is_some()) {
            return None;
        }
        let mut producer = None;
        for (&id, other) in queues.iter().filter(|(id, _)| **id != queue) {
            if let Some((seq, passes)) = other.label_producer(range, wait) {
                if !passes || producer.is_some() {
                    return None;
                }
                producer = Some(Ticket { queue: id, seq });
            }
        }
        producer
    }

    #[cfg(target_os = "macos")]
    pub fn submit_after(&self, queue: QueueId, list: WorkList, dependencies: &TicketSet) -> Ticket {
        let _mappings = self.mappings.lock().unwrap();
        let dependencies = dependencies.tickets().iter().filter_map(|ticket| {
            (ticket.queue != queue).then(|| self.known(ticket.queue)).flatten().map(|q| (q, ticket.seq))
        }).collect();
        self.queue(queue).submit_after(list, dependencies)
    }

    fn pending_writers(&self, range: GuestRange, commands: Option<QueueId>) -> Option<TicketSet> {
        let mut set = TicketSet::default();
        for (&id, q) in self.queues.lock().unwrap().iter() {
            if let Some(ticket) = q.pending_writer(range, commands.is_none_or(|queue| queue == id)) {
                set.insert(ticket);
            }
        }
        (!set.tickets().is_empty()).then_some(set)
    }

    /// Ends the queue threads (the lists sent are run first).
    pub fn shut_down(&self) {
        for q in self.queues.lock().unwrap().values() {
            q.shut_down();
        }
        self.shared.gpu.shut_down();
    }
}

impl Backend for MetalBackend {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn describe(&self, out: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(out, "GPU backend: Metal, device {} (compute and mesh recorder)", self.caps.device);
    }

    fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        *self.shared.sink.write().unwrap() = Some(sink);
    }

    fn prepare(&self, _p: &ProgramRef, _why: Prepare) -> ProgramStatus {
        ProgramStatus::Pending
    }

    fn mapped(&self, ev: &MapEvent<'_>) {
        let mut mappings = self.mappings.lock().unwrap();
        self.shared.gpu.mapped(ev);
        let end = ev.range.start.saturating_add(ev.range.size);
        let covered: Vec<_> = mappings.range(ev.range.start..end)
            .filter_map(|(&start, &(size, _))| (size <= end - start).then_some(start))
            .collect();
        for start in covered {
            mappings.remove(&start);
        }
        mappings.insert(ev.range.start, (ev.range.size, ev.kind));
    }

    fn unmapping(&self, ev: &UnmapEvent<'_>) {
        let mut mappings = self.mappings.lock().unwrap();
        let pending: Vec<_> = self.queues.lock().unwrap().values().map(|q| {
            (Arc::downgrade(q), q.submitted())
        }).collect();
        self.shared.gpu.unmapping(ev, Box::new(move || pending.iter().all(|(q, seq)| {
            q.upgrade().is_none_or(|q| q.completed() >= *seq)
        })));
        mappings.remove(&ev.mapping.range.start);
    }

    fn host_wrote(&self, range: GuestRange) {
        self.shared.gpu.host_wrote(range);
    }

    /// Another backend's raw writes. Metal is the only backend on macOS, so none reach it;
    /// nothing is added to `by`.
    fn gpu_wrote(&self, _ranges: &[GuestRange], _source: &'static dyn Backend, by: &TicketSet) -> TicketSet {
        by.clone()
    }

    fn begin_submission(&self, _q: QueueId, _index: u64, _submitted_at: Instant) {
        self.submissions.fetch_add(1, Ordering::Relaxed);
    }

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        let _mappings = self.mappings.lock().unwrap();
        self.queue(q).submit(list)
    }

    fn satisfied(&self, _q: QueueId, cond: &WaitCond) -> bool {
        // (Unified memory: the value is where the guest and the queues put it.)
        cp::Cp { guest: &*self.shared.guest, gds: &self.shared.gds, counts: &self.shared.counts }.wait_met(cond)
    }

    fn pending_writer(&self, range: GuestRange) -> Option<TicketSet> {
        self.pending_writers(range, None)
    }

    fn make_current(&self, q: QueueId, range: GuestRange, commands: bool) {
        if let Some(writers) = self.pending_writers(range, commands.then_some(q)) {
            for &ticket in writers.tickets() {
                while self.wait(ticket, Duration::from_secs(1)) == WaitResult::Timeout {}
            }
        }
        if let Err(reason) = self.shared.gpu.make_current(q, range) {
            self.host.refuse(&reason);
        }
    }

    fn done(&self, t: Ticket) -> bool {
        t.seq == 0 || self.known(t.queue).is_none_or(|q| q.completed() >= t.seq)
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        match self.known(t.queue) {
            Some(q) if t.seq != 0 => q.wait(t.seq, timeout),
            _ => WaitResult::Complete,
        }
    }

    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult {
        let dependency = if self.done(after) {
            Ticket { queue: after.queue, seq: 0 }
        } else {
            after
        };
        if let Some(result) = self.shared.gpu.clone().present(&*self.host, flip, dependency) {
            return result;
        }
        if !self.done(after) {
            return PresentResult::Deferred;
        }
        self.host.present(flip)
    }

    fn budget(&self) -> MemBudget {
        let (budget, usage) = (self.memory)();
        MemBudget { heaps: vec![HeapBudget { budget, usage }] }
    }

    fn device_lost(&self) -> Option<LostInfo> {
        None
    }

    fn status(&self, out: &mut String) {
        use std::fmt::Write;
        let s = &self.shared;
        let m = self.mappings.lock().unwrap();
        let _ = write!(
            out,
            "metal: {} submissions, {} lists, {} GPU spans, {} label waits ({} ms), {} CPU CP operations ({} ms), {} mappings ({} MiB); {}; ",
            self.submissions.load(Ordering::Relaxed),
            s.lists.load(Ordering::Relaxed),
            s.gpu_runs.load(Ordering::Relaxed),
            s.waits.load(Ordering::Relaxed),
            s.wait_ns.load(Ordering::Relaxed) / 1_000_000,
            s.cp_ops.load(Ordering::Relaxed),
            s.cp_ns.load(Ordering::Relaxed) / 1_000_000,
            m.len(),
            m.values().map(|v| v.0).sum::<u64>() >> 20,
            s.counts.line()
        );
        #[cfg(target_os = "macos")]
        let _ = write!(out, "{} same-queue label promises; ", self.label_promises.load(Ordering::Relaxed));
        s.gpu.status(out);
    }
}
