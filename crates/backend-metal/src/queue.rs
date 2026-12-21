//! One guest queue: a thread that runs its work lists in order. The GPU's work between two of
//! the command processor's operations goes to the GPU as one piece ([`Gpu::execute`]); the
//! command processor's operations (`cp`) run on this thread once the work before them is done;
//! waits on memory hold the queue as they hold the console's; completion items are reported as
//! they are reached. A list's ticket is complete when its last node is.

use crate::cp::{self, Cp};
use gpu_backend::{CompletionSink, GuestRange, QueueId, Ticket, WaitResult, WorkList};
use guest_gpu::ir::{Memory, Op};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::time::{Duration, Instant};

/// Where the GPU's work goes: draws and dispatches.
pub trait Gpu: Send + Sync {
    fn mapped(&self, _mapping: &gpu_backend::MapEvent<'_>) {}
    /// Keep the mapping until every queue submitted before this notification is complete.
    fn unmapping(&self, _mapping: &gpu_backend::UnmapEvent<'_>, _ready: Box<dyn Fn() -> bool + Send + Sync>) {}
    fn collect_mappings(&self) {}
    /// The list has retired, including its CPU operations and GPU writebacks.
    fn complete_ticket(&self, _ticket: Ticket) {}
    fn present(
        self: Arc<Self>,
        _host: &dyn crate::engine::MetalHost,
        _flip: &gpu_backend::FlipItem,
        _after: Ticket,
    ) -> Option<gpu_backend::PresentResult> {
        None
    }
    fn make_current(&self) {}
    fn status(&self, _out: &mut String) {}
    fn shut_down(&self) {}
    /// Runs nodes `nodes` of `list` (draws, dispatches and the state they read), returning
    /// once the GPU has finished them.
    fn execute(&self, queue: QueueId, list: &WorkList, nodes: Range<usize>);
}

/// What the queues share.
pub struct Shared {
    pub gpu: Arc<dyn Gpu>,
    pub guest: Arc<dyn cp::Guest>,
    pub gds: cp::Gds,
    pub counts: cp::Counts,
    pub sink: RwLock<Option<Arc<dyn CompletionSink>>>,
    pub lists: AtomicU64,
    pub gpu_runs: AtomicU64,
    pub waits: AtomicU64,
    pub wait_ns: AtomicU64,
}

pub struct Queue {
    id: QueueId,
    send: Mutex<Option<mpsc::Sender<(u64, WorkList)>>>,
    submitted: AtomicU64,
    completed: Mutex<u64>,
    writers: Mutex<VecDeque<(u64, Writes)>>,
    progress: Condvar,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

enum Writes {
    Shader,
    Memory(Vec<GuestRange>),
}

impl Writes {
    fn of(list: &WorkList) -> Self {
        if !list.runs().is_empty() {
            return Self::Shader;
        }
        Self::Memory(list.work().iter().filter_map(|work| {
            let (start, size) = match work.node.op {
                Op::Release(r) => match r.data_kind() {
                    1 => (r.address, 4),
                    2..=4 => (r.address, 8),
                    5 => (r.address, 4 * ((r.data >> 16) & 0xffff).max(1)),
                    _ => return None,
                },
                Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address, address, data }) if data.count != 0 => {
                    (address, if fixed_address { 4 } else { 4 * u64::from(data.count) })
                }
                Op::Memory(Memory::Copy { destination: 1 | 2 | 5, wide, to, .. }) => (to, if wide { 8 } else { 4 }),
                Op::Memory(Memory::Dma(d)) if d.destination() != 1 && !d.to_register() && d.bytes() != 0 => {
                    (d.to, if d.to_fixed() { 4 } else { (d.bytes() / 4).max(1) * 4 })
                }
                _ => return None,
            };
            Some(GuestRange { start, size })
        }).collect())
    }

    fn intersects(&self, range: GuestRange) -> bool {
        match self {
            Self::Shader => true,
            Self::Memory(writes) => writes.iter().any(|write| {
                write.start < range.start.saturating_add(range.size)
                    && range.start < write.start.saturating_add(write.size)
            }),
        }
    }
}

/// The command processor's own nodes, and the GPU's: which ends a span of GPU work.
fn gpu_work(op: &Op) -> bool {
    matches!(op, Op::Draw(_) | Op::Dispatch(_))
}

impl Queue {
    pub fn start(id: QueueId, shared: Arc<Shared>) -> Arc<Queue> {
        let (send, recv) = mpsc::channel::<(u64, WorkList)>();
        let stop = Arc::new(AtomicBool::new(false));
        let q = Arc::new(Queue { id, send: Mutex::new(Some(send)), submitted: AtomicU64::new(0), completed: Mutex::new(0), writers: Mutex::default(), progress: Condvar::new(), stop: stop.clone(), thread: Mutex::new(None) });
        let me = Arc::downgrade(&q);
        let thread = std::thread::Builder::new()
            .name(format!("metal-q{}", id.0))
            .spawn(move || {
                while let Ok((seq, list)) = recv.recv() {
                    run(id, &shared, &list, &stop);
                    let Some(q) = me.upgrade() else { return };
                    shared.gpu.complete_ticket(Ticket { queue: id, seq });
                    *q.completed.lock().unwrap() = seq;
                    let mut writers = q.writers.lock().unwrap();
                    if writers.front().is_some_and(|(ticket, _)| *ticket == seq) {
                        writers.pop_front();
                    }
                    drop(writers);
                    shared.gpu.collect_mappings();
                    q.progress.notify_all();
                }
            })
            .expect("metal queue thread");
        *q.thread.lock().unwrap() = Some(thread);
        q
    }

    pub fn submit(&self, list: WorkList) -> Ticket {
        let send = self.send.lock().unwrap();
        let seq = self.submitted.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(s) = send.as_ref() {
            let writes = Writes::of(&list);
            if !matches!(&writes, Writes::Memory(ranges) if ranges.is_empty()) {
                self.writers.lock().unwrap().push_back((seq, writes));
            }
            let _ = s.send((seq, list));
        }
        Ticket { queue: self.id, seq }
    }

    pub fn pending_writer(&self, range: GuestRange) -> Option<Ticket> {
        self.writers.lock().unwrap().iter().rev().find_map(|(seq, writes)| {
            writes.intersects(range).then_some(Ticket { queue: self.id, seq: *seq })
        })
    }

    pub fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::SeqCst)
    }

    pub fn completed(&self) -> u64 {
        *self.completed.lock().unwrap()
    }

    pub fn wait(&self, seq: u64, timeout: Duration) -> WaitResult {
        let end = Instant::now() + timeout;
        let mut done = self.completed.lock().unwrap();
        while *done < seq {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return WaitResult::Timeout;
            }
            done = self.progress.wait_timeout(done, left).unwrap().0;
        }
        WaitResult::Complete
    }

    /// Ends the thread once the lists sent are run (waits pending on memory give up).
    pub fn shut_down(&self) {
        self.stop.store(true, Ordering::SeqCst);
        drop(self.send.lock().unwrap().take());
        if let Some(t) = self.thread.lock().unwrap().take() {
            let _ = t.join();
        }
    }
}

/// Runs one list.
fn run(id: QueueId, s: &Shared, list: &WorkList, stop: &AtomicBool) {
    s.lists.fetch_add(1, Ordering::Relaxed);
    let cp = Cp { guest: &*s.guest, gds: &s.gds, counts: &s.counts };
    let work = list.work();
    let mut items = list.items().iter().peekable();
    let mut span: Option<usize> = None;
    let flush = |span: &mut Option<usize>, end: usize| {
        if let Some(start) = span.take() {
            s.gpu_runs.fetch_add(1, Ordering::Relaxed);
            s.gpu.execute(id, list, start..end);
        }
    };
    for (k, w) in work.iter().enumerate() {
        match &w.node.op {
            op if gpu_work(op) => _ = span.get_or_insert(k),
            // (State between draws belongs to the span: the GPU reads it with them.)
            Op::State(_) | Op::Marker(_) | Op::Nop | Op::Control(_) => {}
            Op::Wait(wait) => {
                flush(&mut span, k);
                if !cp.wait_met(wait) {
                    let t = Instant::now();
                    s.waits.fetch_add(1, Ordering::Relaxed);
                    let mut spins = 0u32;
                    while !cp.wait_met(wait) && !stop.load(Ordering::Relaxed) {
                        spins += 1;
                        if spins < 64 { std::thread::yield_now() } else { std::thread::sleep(Duration::from_micros(50)) }
                    }
                    s.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
            _ => {
                flush(&mut span, k);
                cp.run(list, w);
            }
        }
        while let Some(&&(node, number)) = items.peek() {
            if node as usize != k {
                break;
            }
            // (An item is reached once the GPU work before it is done.)
            flush(&mut span, k + 1);
            if let Some(sink) = s.sink.read().unwrap().as_ref() {
                sink.reached(id, number);
            }
            items.next();
        }
    }
    flush(&mut span, work.len());
}
