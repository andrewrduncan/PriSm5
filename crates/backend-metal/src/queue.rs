//! Each guest queue records lists in order and retires their tickets and completion items
//! after the GPU and any CPU writeback have finished.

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
    fn host_wrote(&self, _range: GuestRange) {}
    fn make_current(&self, _queue: QueueId, _range: GuestRange) -> Result<(), String> { Ok(()) }
    fn status(&self, _out: &mut String) {}
    fn shut_down(&self) {}
    /// Runs nodes `nodes` of `list` (draws, dispatches and the state they read), returning
    /// once the GPU has finished them.
    fn execute(&self, queue: QueueId, list: &WorkList, nodes: Range<usize>);
    fn recorder(&self, _queue: QueueId) -> Option<Box<dyn Recorder + '_>> { None }
}

pub type Completion = Box<dyn FnOnce() + Send>;

/// A recorder is owned by one guest queue thread.
pub trait Recorder {
    fn execute(&mut self, list: &WorkList, nodes: Range<usize>);
    fn encode_cp(&mut self, guest: &Arc<dyn cp::Guest>, list: &WorkList, work: &guest_gpu::worklist::Work) -> bool;
    fn encode_wait(&mut self, guest: Arc<dyn cp::Guest>, wait: guest_gpu::ir::Wait, stop: Arc<AtomicBool>);
    /// Finish prior work whose results a CPU operation can read.
    fn synchronize(&mut self, reason: &'static str);
    fn on_complete(&mut self, complete: Completion);
    #[cfg(target_os = "macos")]
    fn on_gpu_complete(&mut self, complete: Completion) { self.on_complete(complete); }
    fn flush(&mut self);
}

enum Retire {
    Item(u64),
    List(u64),
}

type Retirement = (Retire, mpsc::Receiver<()>);

fn enqueue_retirement(
    recorder: &mut dyn Recorder,
    retirement: &mpsc::SyncSender<Retirement>,
    entry: Retire,
    flush: bool,
) {
    let (ready, done) = mpsc::channel();
    recorder.on_complete(Box::new(move || { let _ = ready.send(()); }));
    if flush {
        recorder.flush();
    }
    if let Err(mpsc::TrySendError::Full(pending)) = retirement.try_send((entry, done)) {
        // The retire thread can be waiting for the open command buffer.
        recorder.flush();
        let _ = retirement.send(pending);
    }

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
    pub waiting_promises: AtomicU64,
    pub wait_ns: AtomicU64,
    pub cp_ops: AtomicU64,
    pub cp_ns: AtomicU64,
}

#[derive(Default)]
struct Dependencies {
    #[cfg(target_os = "macos")]
    labels: Vec<LabelPromise>,
}

type QueuedList = (u64, WorkList, Dependencies, Arc<Writes>);

#[cfg(target_os = "macos")]
#[derive(Debug, Default)]
struct LabelPoint {
    ready: Mutex<bool>,
    progress: Condvar,
}

#[cfg(target_os = "macos")]
impl LabelPoint {
    fn release(&self) {
        *self.ready.lock().unwrap() = true;
        self.progress.notify_all();
    }
}

/// GPU completion at the literal write, independent of held CPU publication.
#[cfg(target_os = "macos")]
#[derive(Clone, Debug)]
pub struct LabelPromise {
    pub ticket: Ticket,
    point: Arc<LabelPoint>,
}

#[cfg(target_os = "macos")]
impl LabelPromise {
    pub fn ready(&self) -> bool { *self.point.ready.lock().unwrap() }

    fn wait(&self, stop: &AtomicBool) {
        let mut ready = self.point.ready.lock().unwrap();
        while !*ready && !stop.load(Ordering::Acquire) {
            ready = self.point.progress.wait_timeout(ready, Duration::from_millis(10)).unwrap().0;
        }
    }
}

pub struct Queue {
    id: QueueId,
    send: Mutex<Option<mpsc::Sender<QueuedList>>>,
    submitted: AtomicU64,
    completed: Mutex<u64>,
    writers: Mutex<VecDeque<(u64, Arc<Writes>)>>,
    progress: Condvar,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

struct Writes {
    shaders: bool,
    memory: Vec<MemoryWrite>,
}

struct MemoryWrite {
    range: GuestRange,
    #[cfg(target_os = "macos")]
    literal: Option<u64>,
    #[cfg(target_os = "macos")]
    followed_by_shader: bool,
    #[cfg(target_os = "macos")]
    node: usize,
    #[cfg(target_os = "macos")]
    point: Option<Arc<LabelPoint>>,
}

pub(crate) fn cp_write_range(work: &guest_gpu::worklist::Work) -> Option<GuestRange> {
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
}

impl Writes {
    fn of(list: &WorkList) -> Self {
        let mut shaders = false;
        let mut memory = Vec::new();
        for (_node, work) in list.work().iter().enumerate().rev() {
            shaders |= gpu_work(&work.node.op);
            if let Some(range) = cp_write_range(work) {
                #[cfg(target_os = "macos")]
                let literal = match work.node.op {
                    Op::Release(r) => r.plain_label().map(|(_, value, _)| value),
                    Op::Memory(Memory::Write { fixed_address, .. }) => match list.body(work) {
                        [.., last] if fixed_address => Some(u64::from(*last)),
                        [low] => Some(u64::from(*low)),
                        [low, high] => Some(u64::from(*low) | u64::from(*high) << 32),
                        _ => None,
                    },
                    _ => None,
                };
                memory.push(MemoryWrite {
                    range,
                    #[cfg(target_os = "macos")]
                    literal,
                    #[cfg(target_os = "macos")]
                    followed_by_shader: shaders,
                    #[cfg(target_os = "macos")]
                    node: _node,
                    #[cfg(target_os = "macos")]
                    point: (literal.is_some() && !shaders).then(Arc::default),
                });
            }
        }
        Self { shaders, memory }
    }

    fn last_write(&self, range: GuestRange) -> Option<&MemoryWrite> {
        self.memory.iter().find(|write| {
            write.range.start < range.start.saturating_add(range.size)
                && range.start < write.range.start.saturating_add(write.range.size)
        })
    }

    fn intersects(&self, range: GuestRange, include_shaders: bool) -> bool {
        (include_shaders && self.shaders) || self.last_write(range).is_some()
    }

    #[cfg(target_os = "macos")]
    fn label_pass(&self, range: GuestRange, wait: &guest_gpu::ir::Wait) -> Option<bool> {
        if let Some(write) = self.last_write(range) {
            return Some(!write.followed_by_shader
                && write.range.start == range.start
                && range.start % 4 == 0
                && write.range.size >= range.size
                && write.literal.is_some_and(|value| {
                    wait.test.satisfied(if wait.at.wide { value } else { u64::from(value as u32) })
                }));
        }
        self.shaders.then_some(false)
    }
}

/// The command processor's own nodes, and the GPU's: which ends a span of GPU work.
fn gpu_work(op: &Op) -> bool {
    matches!(op, Op::Draw(_) | Op::Dispatch(_))
}

impl Queue {
    pub fn start(id: QueueId, shared: Arc<Shared>) -> Arc<Queue> {
        let (send, recv) = mpsc::channel::<QueuedList>();
        let stop = Arc::new(AtomicBool::new(false));
        let q = Arc::new(Queue { id, send: Mutex::new(Some(send)), submitted: AtomicU64::new(0), completed: Mutex::new(0), writers: Mutex::default(), progress: Condvar::new(), stop: stop.clone(), thread: Mutex::new(None) });
        let me = Arc::downgrade(&q);
        let thread = std::thread::Builder::new()
            .name(format!("metal-q{}", id.0))
            .spawn(move || {
                let mut recorder = shared.gpu.recorder(id);
                std::thread::scope(|scope| {
                    let retirement = recorder.is_some().then(|| {
                        let (send, receive) = mpsc::sync_channel::<Retirement>(128);
                        let shared = &*shared;
                        let me = &me;
                        scope.spawn(move || {
                            for (entry, ready) in receive {
                                if ready.recv().is_err() {
                                    break;
                                }
                                let Some(queue) = me.upgrade() else { break };
                                queue.retire(shared, entry);
                            }
                        });
                        send
                    });
                    while let Ok(first) = recv.recv() {
                        // Coalesce lists the front end has already supplied. Bound
                        // the number so a busy producer cannot defer commits.
                        let more = if recorder.is_some() { 15 } else { 0 };
                        for (seq, list, _dependencies, writes) in std::iter::once(first).chain(recv.try_iter().take(more)) {
                            #[cfg(target_os = "macos")]
                            if !_dependencies.labels.is_empty() {
                                // The producer can depend on work preceding this
                                // wait. Commit it before blocking this queue.
                                if let Some(recorder) = &mut recorder { recorder.flush(); }
                                for promise in _dependencies.labels {
                                    if !promise.ready() {
                                        shared.waiting_promises.fetch_add(1, Ordering::Relaxed);
                                        promise.wait(&stop);
                                        shared.waiting_promises.fetch_sub(1, Ordering::Relaxed);
                                    }
                                }
                                if stop.load(Ordering::Acquire) { return; }
                            }
                            let context = recorder.as_mut().zip(retirement.as_ref());
                            run(id, &shared, &list, &stop, context, &writes);
                            let entry = Retire::List(seq);
                            if let Some((recorder, retirement)) = recorder.as_mut().zip(retirement.as_ref()) {
                                enqueue_retirement(&mut **recorder, retirement, entry, false);
                            } else {
                                let Some(queue) = me.upgrade() else { return };
                                queue.retire(&shared, entry);
                            }
                        }
                        if let Some(recorder) = &mut recorder {
                            recorder.flush();
                        }
                    }
                });
            })
            .expect("metal queue thread");
        *q.thread.lock().unwrap() = Some(thread);
        q
    }

    fn retire(&self, shared: &Shared, entry: Retire) {
        match entry {
            Retire::Item(number) => {
                if let Some(sink) = shared.sink.read().unwrap().as_ref() {
                    sink.reached(self.id, number);
                }
            }
            Retire::List(seq) => {
                shared.gpu.complete_ticket(Ticket { queue: self.id, seq });
                let mut done = self.completed.lock().unwrap();
                let mut writers = self.writers.lock().unwrap();
                if writers.front().is_some_and(|(ticket, _)| *ticket == seq) {
                    writers.pop_front();
                }
                *done = seq;
                drop(writers);
                drop(done);
                self.progress.notify_all();
                shared.gpu.collect_mappings();
            }
        }
    }

    pub fn submit(&self, list: WorkList) -> Ticket {
        self.enqueue(list, Dependencies::default())
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn submit_after(&self, list: WorkList, labels: Vec<LabelPromise>) -> Ticket {
        self.enqueue(list, Dependencies { labels })
    }

    fn enqueue(&self, list: WorkList, dependencies: Dependencies) -> Ticket {
        let send = self.send.lock().unwrap();
        let seq = self.submitted.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(s) = send.as_ref() {
            let writes = Arc::new(Writes::of(&list));
            if writes.shaders || !writes.memory.is_empty() {
                self.writers.lock().unwrap().push_back((seq, writes.clone()));
            }
            let _ = s.send((seq, list, dependencies, writes));
        }
        Ticket { queue: self.id, seq }
    }

    pub fn pending_writer(&self, range: GuestRange, include_shaders: bool) -> Option<Ticket> {
        self.writers.lock().unwrap().iter().rev().find_map(|(seq, writes)| {
            writes.intersects(range, include_shaders).then_some(Ticket { queue: self.id, seq: *seq })
        })
    }

    /// The newest possibly overlapping operation decides whether the walk can
    /// pass before its own queue retires the write. No pending writer means
    /// the caller may test the live word.
    #[cfg(target_os = "macos")]
    pub(crate) fn own_label_pass(&self, range: GuestRange, wait: &guest_gpu::ir::Wait) -> Option<bool> {
        self.writers.lock().unwrap().iter().rev()
            .find_map(|(_, writes)| writes.label_pass(range, wait))
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn label_producer(&self, range: GuestRange, wait: &guest_gpu::ir::Wait) -> Option<Option<LabelPromise>> {
        self.writers.lock().unwrap().iter().rev().find_map(|(seq, writes)| {
            writes.label_pass(range, wait).map(|passes| {
                passes.then(|| LabelPromise {
                    ticket: Ticket { queue: self.id, seq: *seq },
                    point: writes.last_write(range).unwrap().point.as_ref().unwrap().clone(),
                })
            })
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
fn run(
    id: QueueId,
    s: &Shared,
    list: &WorkList,
    stop: &Arc<AtomicBool>,
    mut recording: Option<(&mut Box<dyn Recorder + '_>, &mpsc::SyncSender<Retirement>)>,
    _writes: &Writes,
) {
    s.lists.fetch_add(1, Ordering::Relaxed);
    let cp = Cp { guest: &*s.guest, gds: &s.gds, counts: &s.counts };
    let work = list.work();
    let mut items = list.items().iter().peekable();
    let mut span: Option<usize> = None;
    let flush = |span: &mut Option<usize>, end: usize, recorder: Option<&mut Box<dyn Recorder>>| {
        if let Some(start) = span.take() {
            s.gpu_runs.fetch_add(1, Ordering::Relaxed);
            if let Some(recorder) = recorder {
                recorder.execute(list, start..end);
            } else {
                s.gpu.execute(id, list, start..end);
            }
        }
    };
    #[cfg(target_os = "macos")]
    let mut points = _writes.memory.iter().rev().filter_map(|w| w.point.as_ref().map(|point| (w.node, point))).peekable();
    for (k, w) in work.iter().enumerate() {
        match &w.node.op {
            op if gpu_work(op) => _ = span.get_or_insert(k),
            Op::State(_) | Op::Marker(_) | Op::Nop | Op::Control(_) => {}
            Op::Wait(wait) => {
                flush(&mut span, k, recording.as_mut().map(|(r, _)| &mut **r));
                if let Some((recorder, _)) = recording.as_mut() {
                    recorder.encode_wait(s.guest.clone(), *wait, stop.clone());
                } else if !cp.wait_met(wait) {
                    let t = Instant::now();
                    s.waits.fetch_add(1, Ordering::Relaxed);
                    cp.wait_until_met(wait, stop);
                    s.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
            _ => {
                flush(&mut span, k, recording.as_mut().map(|(r, _)| &mut **r));
                if let Some((recorder, _)) = recording.as_mut() {
                    if !recorder.encode_cp(&s.guest, list, w) {
                        let reason = match w.node.op {
                            Op::Release(_) => "CPU RELEASE_MEM",
                            Op::Memory(Memory::Copy { .. }) => "CPU COPY_DATA",
                            Op::Memory(Memory::Dma(_)) => "CPU DMA_DATA",
                            Op::Memory(Memory::Write { .. }) => "CPU WRITE_DATA",
                            _ => "CPU CP effect",
                        };
                        recorder.synchronize(reason);
                        run_cp(s, &cp, list, w);
                    }
                } else {
                    run_cp(s, &cp, list, w);
                }
            }
        }
        #[cfg(target_os = "macos")]
        if points.peek().is_some_and(|(node, _)| *node == k) {
            let point = points.next().unwrap().1;
            if let Some((recorder, _)) = recording.as_mut() {
                let point = point.clone();
                recorder.on_gpu_complete(Box::new(move || point.release()));
            } else {
                point.release();
            }
        }
        while let Some(&&(node, number)) = items.peek() {
            if node as usize != k {
                break;
            }
            flush(&mut span, k + 1, recording.as_mut().map(|(r, _)| &mut **r));
            if let Some((recorder, retirement)) = recording.as_mut() {
                let flip = matches!(w.node.op, Op::Frame(_));
                enqueue_retirement(&mut ***recorder, retirement, Retire::Item(number), flip);
            } else if let Some(sink) = s.sink.read().unwrap().as_ref() {
                sink.reached(id, number);
            }
            items.next();
        }
    }
    flush(&mut span, work.len(), recording.map(|(r, _)| r));
}

fn run_cp(
    shared: &Shared,
    cp: &Cp<'_, dyn cp::Guest>,
    list: &WorkList,
    work: &guest_gpu::worklist::Work,
) {
    let started = Instant::now();
    cp.run(list, work);
    shared.cp_ops.fetch_add(1, Ordering::Relaxed);
    shared.cp_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}
