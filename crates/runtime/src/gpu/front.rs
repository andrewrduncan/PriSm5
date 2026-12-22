//! The front end's own path (`DS_WORK_LISTS=1`, ARCH-SPEC §13.2): each queue's thread walks the
//! title's command buffers into work lists (`guest_gpu::walk`) and hands them to the backend. The
//! other path, the default on Vulkan, is the backend's immediate executor (`cp`). One of the two
//! for the whole process.

use super::cp;
use super::retire::{self, Effect};
use gpu_backend::{Backend, GuestRange, QueueId, Ticket, WaitResult, WorkList};
use super::timeline;
use guest_gpu::ir::{Frame, Node, Op, Wait};
use guest_gpu::registers::{Bank, Registers};
use guest_gpu::state::GuestState;
use guest_gpu::walk::{Host, Item, Problem, Range, Refusal, Seal, Stop, Walk, Walked};
use guest_gpu::worklist::{Builder, SubmittedWait, TrackedRegisters};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Work nodes of a list at most: work reaches the GPU only once its list is sealed.
const LONGEST: usize = 1 << 12;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // (The native backend runs on work lists only, ARCH-SPEC §13.)
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        if std::env::var("DS_WORK_LISTS").ok().as_deref() != Some("1") && !super::backend::native() {
            return false;
        }
        let b = super::backend::active();
        assert!(b.caps().work_lists, "DS_WORK_LISTS=1: the {:?} backend takes no work lists", b.caps().backend);
        // The runtime retire singleton installs itself as the selected backend's sink.
        retire::sink();
        crate::info!("DS_WORK_LISTS=1: frame capture, replay and immediate CP probes are unavailable");
        true
    })
}

/// Lists by why they ended; register loads that ended one only because a shader of it might
/// write the pairs.
static SEALED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static NODES: AtomicU64 = AtomicU64::new(0);
// Aggregate time across queue threads, excluding translation and submission.
static PAUSE_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static FOR_SHADERS: AtomicU64 = AtomicU64::new(0);
/// Why waits and command reads went to the CPU, by [`Refusal`] (B0, overhaul/GPU-SIDE-CP.md).
static REFUSED: [AtomicU64; Refusal::ALL.len()] = [const { AtomicU64::new(0) }; Refusal::ALL.len()];

fn refusals_text(per: f64) -> String {
    Refusal::ALL.iter().map(|&r| format!("{r:?} {:.2}", REFUSED[r as usize].load(Ordering::Relaxed) as f64 / per)).collect::<Vec<_>>().join(", ")
}

#[cfg(all(target_os = "macos", feature = "metal-native"))]
static METAL_FRONT_LABEL_NS: AtomicU64 = AtomicU64::new(0);
#[cfg(all(target_os = "macos", feature = "metal-native"))]
static METAL_FRONT_LABEL_WAITS: AtomicU64 = AtomicU64::new(0);

#[cfg(all(target_os = "macos", feature = "metal-native"))]
static METAL_LABELS: std::sync::Mutex<std::collections::BTreeMap<(u32, u64), (u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(super) fn metal_label_waits() -> (u64, u64, String) {
    let mut labels: Vec<_> = METAL_LABELS.lock().unwrap().iter()
        .map(|(&(queue, address), &(count, ns))| (ns, queue, address, count))
        .collect();
    labels.sort_unstable_by(|a, b| b.cmp(a));
    let top = labels.into_iter().take(12).map(|(ns, queue, address, count)| {
        format!("q{queue} {address:#x} {count} waits {} ms", ns / 1_000_000)
    }).collect::<Vec<_>>().join(", ");
    (METAL_FRONT_LABEL_WAITS.load(Ordering::Relaxed),
        METAL_FRONT_LABEL_NS.load(Ordering::Relaxed) / 1_000_000, top)
}

#[cfg(all(target_os = "macos", feature = "metal-native"))]
fn record_label_wait(queue: QueueId, waiting: Option<((Stop, Option<Ticket>), Instant, u32)>) {
    if let Some(((stop, _), started, _)) = waiting
        && queue.0 == 0
        && backend_metal::metal::label_trace_enabled()
        && started.elapsed() >= Duration::from_millis(2)
    {
        backend_metal::metal::trace_label(started, queue, 0, format_args!(
            "producer front end spent {:.3} ms at {stop:x?}", started.elapsed().as_secs_f64() * 1000.0));
    }
    if let Some(((Stop::Wait(wait), _), started, _)) = waiting {
        if backend_metal::metal::traces_label(wait.at.address) {
            backend_metal::metal::trace_label(Instant::now(), queue, wait.at.address, format_args!("front end resumed after {wait:?}"));
        }
        METAL_FRONT_LABEL_WAITS.fetch_add(1, Ordering::Relaxed);
        let ns = started.elapsed().as_nanos() as u64;
        METAL_FRONT_LABEL_NS.fetch_add(ns, Ordering::Relaxed);
        let mut labels = METAL_LABELS.lock().unwrap();
        let key = (queue.0, wait.at.address);
        if labels.len() < 4096 || labels.contains_key(&key) {
            let (count, total) = labels.entry(key).or_default();
            *count += 1;
            *total += ns;
        }
    }
}

/// Sum of pause durations across queue threads, not elapsed frame time.
pub(super) fn movie_sample(playing: bool, flip: u64) {
    static WINDOW: std::sync::Mutex<Option<(u64, [u64; 5], [u64; 5])>> = std::sync::Mutex::new(None);
    static REFUSED_AT: std::sync::Mutex<[u64; Refusal::ALL.len()]> = std::sync::Mutex::new([0; Refusal::ALL.len()]);
    let mut window = WINDOW.lock().unwrap();
    if playing {
        let [memory, label, display] = PAUSE_NS.each_ref().map(|v| v.load(Ordering::Relaxed));
        let sample = [memory, label, display, SEALED[Seal::Wait as usize].load(Ordering::Relaxed),
            SEALED[Seal::Load as usize].load(Ordering::Relaxed)];
        if window.is_none() {
            *REFUSED_AT.lock().unwrap() = REFUSED.each_ref().map(|c| c.load(Ordering::Relaxed));
        }
        window.get_or_insert((flip, sample, sample)).2 = sample;
    } else if let Some((first, start, end)) = window.take() {
        let n = flip.saturating_sub(first + 1);
        if n == 0 { return; }
        let delta = |i: usize| end[i].saturating_sub(start[i]) as f64 / n as f64;
        eprintln!("native movie queue pauses per flip (thread ms) memory {:.3}, label {:.3}, display {:.3}. Seals per flip Wait {:.2}, Load {:.2}",
            delta(0) / 1e6, delta(1) / 1e6, delta(2) / 1e6, delta(3), delta(4));
        let at = *REFUSED_AT.lock().unwrap();
        let why: Vec<String> = Refusal::ALL.iter().map(|&r| {
            format!("{r:?} {:.2}", REFUSED[r as usize].load(Ordering::Relaxed).saturating_sub(at[r as usize]) as f64 / n as f64)
        }).collect();
        eprintln!("native movie CPU waits and reads per flip, by first refusal: {}", why.join(", "));
    }
}

pub fn status() -> String {
    const KINDS: [Seal; 9] = [Seal::Wait, Seal::Load, Seal::Branch, Seal::Conditional, Seal::Rewind, Seal::Display, Seal::Buffer, Seal::BufferEnd, Seal::Length];
    let by: Vec<String> = KINDS.iter().map(|&k| format!("{k:?} {}", SEALED[k as usize].load(Ordering::Relaxed))).collect();
    let n: u64 = SEALED.iter().map(|c| c.load(Ordering::Relaxed)).sum();
    format!("work lists: {n} of {} nodes, ended by: {}; {} ended for what their own shaders might write; CPU waits and reads by first refusal: {}",
        NODES.load(Ordering::Relaxed), by.join(", "), FOR_SHADERS.load(Ordering::Relaxed), refusals_text(1.0))
}

struct Guest {
    name: String,
    queue: QueueId,
    backend: &'static dyn Backend,
    last: Option<Ticket>,
    stream: Option<Box<dyn gpu_backend::SubmitStream>>,
    wait_flag: &'static AtomicBool,
    trace_stop: std::cell::Cell<Option<(Stop, i64)>>,
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    submitted_at: std::cell::Cell<Instant>,
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    submission: std::cell::Cell<u64>,
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    wait_reached: std::cell::Cell<Option<Instant>>,
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    promises: std::cell::RefCell<gpu_backend::TicketSet>,
}

fn resume_stop(active: &std::cell::Cell<Option<(Stop, i64)>>, stop: Stop) -> Option<i64> {
    let (old, start) = active.get()?;
    if old != stop { return None; }
    active.set(None);
    Some(start)
}

#[test]
fn trace_resume_matches_exact_range_once() {
    let stop = |bytes| Stop::Memory(Range { start: 0x1000, bytes });
    let active = std::cell::Cell::new(Some((stop(8), 123)));
    assert_eq!(resume_stop(&active, stop(4)), None);
    assert_eq!(resume_stop(&active, stop(8)), Some(123));
    assert_eq!(resume_stop(&active, stop(8)), None);
}

impl Guest {
    // Close at the successful test. The walk can submit many more lists before
    // returning, so waiting for its return would charge those lists to this stop.
    fn trace_resume(&self, stop: Stop) {
        if let Some(start) = resume_stop(&self.trace_stop, stop) {
            timeline::end(&self.name, Some(start), || format!("stop {stop:x?}"));
        }
    }

    fn drain(&mut self) {
        let drain = timeline::mark();
        if let Some(ticket) = self.stream.as_mut().and_then(|s| s.drain()) {
            timeline::end(&self.name, drain, || format!("drain {ticket:?}"));
            self.last = Some(ticket);
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    fn read_command_words(at: u64, words: &mut [u32]) {
        let bytes = std::mem::size_of_val(words);
        if !cp::valid(at, bytes as u64)
            || unsafe { crate::platform::sys::read_memory(at, words.as_mut_ptr().cast(), bytes) }
                != bytes as isize
        {
            words.fill(0);
        }
    }

    fn pending_commands(&self, range: GuestRange) -> Option<gpu_backend::TicketSet> {
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        {
            let mut promised = self.promises.borrow_mut();
            let mut pending = super::backend::metal::command_writers(self.queue, range).unwrap_or_default();
            let mut remaining = gpu_backend::TicketSet::default();
            for &ticket in promised.tickets() {
                if self.backend.wait(ticket, Duration::ZERO) == WaitResult::Timeout {
                    remaining.insert(ticket);
                    pending.insert(ticket);
                }
            }
            *promised = remaining;
            return (!pending.tickets().is_empty()).then_some(pending);
        }
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        self.backend.pending_command_writer(range)
    }
}

struct View<'a>(&'a GuestState<TrackedRegisters>);

impl super::shaders::RegRead for View<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.0.registers.read(Bank::Shader, i as usize)
    }
    fn ctx(&self, a: u32) -> u32 {
        self.0.registers.read(Bank::Context, ((a - cp::CTX_BASE) / 4) as usize)
    }
}

impl Host for Guest {
    fn stream_batches(&self) -> bool { self.stream.is_some() }
    fn feed(&self, age: Duration) -> bool { self.stream.as_ref().is_some_and(|s| s.feed(age)) }
    fn entering(&self, _r: Range) {
        // Metal's submitted resources share the guest mapping. Indirect
        // command buffers already wait for outstanding writes in pending().
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        self.backend.make_current(self.queue, GuestRange { start: _r.start, size: _r.bytes }, true);
    }
    fn readable(&self, r: Range) -> bool {
        cp::guest_readable(r.start, r.bytes)
    }
    fn word(&self, at: u64) -> u32 {
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        {
            // The guest can unmap a command or register list after the
            // walk's readability check, including while prior work retires.
            let mut word = 0;
            Self::read_command_words(at, std::slice::from_mut(&mut word));
            word
        }
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        unsafe { std::ptr::read_volatile(at as *const u32) }
    }
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    fn words(&self, at: u64, n: u64, to: &mut Vec<u32>) {
        let start = to.len();
        to.resize(start + n as usize, 0);
        Self::read_command_words(at, &mut to[start..]);
    }
    fn pending(&self, r: Range) -> bool {
        let range = GuestRange { start: r.start, size: r.bytes };
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        self.backend.make_current(self.queue, range, false);
        let pending = self.pending_commands(range).is_some();
        if !pending {
            self.trace_resume(Stop::Memory(r));
        }
        pending
    }
    fn shaders_write(&self, _: &WorkList, _: Range) -> bool {
        // (What a shader writes is known only once the backend has read its descriptors.)
        FOR_SHADERS.fetch_add(1, Ordering::Relaxed);
        true
    }
    fn batch_proved_waits(&self) -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("DS_NATIVE_BATCH_WAITS").as_deref() != Ok("0"))
    }
    fn load_may_change(&self, open: &WorkList, r: Range) -> bool {
        if self.backend.open_load_may_write(open, GuestRange { start: r.start, size: r.bytes }) {
            FOR_SHADERS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }
    fn passes(&self, w: &Wait) -> bool {
        let range = GuestRange { start: w.at.address, size: if w.at.wide { 8 } else { 4 } };
        let passed = if cp::guest_readable(range.start, range.size) {
            #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
            {
                self.backend.make_current(self.queue, range, true);
                self.backend.satisfied(self.queue, w)
            }
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            {
                let reached = self.wait_reached.get().unwrap_or_else(|| {
                    let reached = Instant::now();
                    self.wait_reached.set(Some(reached));
                    super::labelhold::metal_reached(&self.name, w, self.submission.get());
                    cp::metal_wait_reached(w);
                    reached
                });
                // The preceding work has already been sealed. A known
                // writer can satisfy the wait in queue order.
                if super::backend::metal::front_end_wait_passes(self.queue, range, w) {
                    true
                } else if let Some(ticket) = super::backend::metal::cross_queue_promise(self.queue, range, w) {
                    self.promises.borrow_mut().insert(ticket);
                    true
                } else {
                    cp::metal_missed_wait(w, self.submitted_at.get(), reached)
                }
            }
        } else {
            true
        };
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        if passed {
            self.wait_reached.set(None);
        } else {
            super::labelhold::blocked(&self.name, 0, w.at.address);
        }
        // Guest submitters must be able to submit the work that releases this queue's label.
        self.wait_flag.store(!passed, Ordering::SeqCst);
        if passed {
            self.trace_resume(Stop::Wait(*w));
        }
        passed
    }
    fn in_list_waits(&self) -> bool {
        // backend-amd proves such a wait from the list's own label write and polls on the ring
        // (engine/cp.rs); DS_NATIVE_IN_LIST_WAITS=0 restores the seal and CPU test.
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            super::backend::native() && *ON.get_or_init(|| std::env::var("DS_NATIVE_IN_LIST_WAITS").as_deref() != Ok("0"))
        }
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        false
    }
    fn submitted_wait(&self, w: &Wait) -> Option<SubmittedWait> {
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        if self.in_list_waits() {
            let t = self.backend.submitted_wait(self.queue, w)?;
            return Some(SubmittedWait { queue: t.queue.0, seq: t.seq });
        }
        let _ = w;
        None
    }
    fn shown(&self, handle: i32, buffer: i32) -> bool {
        crate::hle::libs::videoout::buffer_busy(handle, buffer)
    }
    fn item(&mut self, node: &Node) -> Item {
        use crate::hle::libs::videoout;
        let effect = match node.op {
            Op::Release(r) => {
                if r.data_kind() == 5 || (matches!(r.data_kind(), 1..=4) && !cp::valid(r.address, 8)) {
                    return Item::None;
                }
                Effect::Interrupt { context: r.context }
            }
            Op::Frame(Frame::Flip { handle, buffer, argument, .. }) => match videoout::reserve_flip(handle, buffer, argument) {
                Ok(ticket) => Effect::Flip { ticket },
                Err(videoout::ERR_FLIP_QUEUE_FULL) => return Item::Later,
                Err(e) => {
                    crate::warn!("gpu[{}]: flip of buffer {buffer} (handle {handle:#x}) failed ({e:#x})", self.name);
                    return Item::None;
                }
            },
            _ => return Item::None,
        };
        Item::Number(retire::sink().item(self.queue, effect).into_sequence())
    }
    fn start_instance_register(&self, state: &GuestState<TrackedRegisters>) -> Option<u32> {
        crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&View(state))).map(|s| 0x8C + s)
    }
    fn submit(&mut self, list: WorkList, why: Seal) -> Option<WorkList> {
        SEALED[why as usize].fetch_add(1, Ordering::Relaxed);
        NODES.fetch_add(list.work().len() as u64, Ordering::Relaxed);
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        backend_metal::metal::audit_queued_label_writers(self.queue, &list);
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        for work in list.work() {
            match work.node.op {
                Op::Draw(_) => { cp::DRAWS.fetch_add(1, Ordering::Relaxed); }
                Op::Dispatch(_) => { cp::DISPATCHES.fetch_add(1, Ordering::Relaxed); }
                _ => {}
            }
            let address = match work.node.op {
                Op::Release(r) => r.address,
                Op::Memory(guest_gpu::ir::Memory::Write { address, .. }) => address,
                Op::Memory(guest_gpu::ir::Memory::Copy { to, .. }) => to,
                Op::Memory(guest_gpu::ir::Memory::Dma(d)) => d.to,
                _ => 0,
            };
            if backend_metal::metal::traces_label(address) {
                backend_metal::metal::trace_label(self.submitted_at.get(), self.queue, address, format_args!("guest submitted {:?}", work.node.op));
                backend_metal::metal::trace_label(Instant::now(), self.queue, address, format_args!("front end sealed"));
            }
        }
        let defer = timeline::mark();
        if self.stream.as_mut().is_some_and(|s| s.defer(&list)) {
            timeline::end(&self.name, defer, || format!("defer {why:?}"));
            return Some(list.recycle());
        }
        self.drain();
        let submit = timeline::mark();
        let item = submit.and_then(|_| list.items().last().map(|&(_, seq)| seq));
        let ends_frame = list.work().last().is_some_and(|w| matches!(w.node.op, Op::Frame(Frame::Flip { .. })));
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        let ticket = super::backend::metal::submit_after(self.queue, list, &self.promises.take());
        #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
        let ticket = if list.submitted_waits().is_empty() {
            self.backend.submit(self.queue, list)
        } else {
            self.backend.submit_with_waits(self.queue, list, &mut |wait| {
                let inline = timeline::mark();
                let deadline = Instant::now() + Duration::from_secs(3);
                let mut warned = false;
                while !super::shutting_down() {
                    if self.passes(wait) {
                        timeline::end(&self.name, inline, || format!("inline wait {:#x}", wait.at.address));
                        return true;
                    }
                    if !warned && Instant::now() >= deadline {
                        warned = true;
                        crate::warn!("gpu[{}]: waiting > 3 s for {wait:x?}", self.name);
                    }
                    crate::thread::short_sleep(Duration::from_micros(100));
                }
                false
            })
        };
        timeline::end(&self.name, submit, || format!("submit {why:?} {ticket:?} last item {item:?}"));
        if ticket.seq != 0 {
            self.last = Some(ticket);
        }
        if ends_frame && !super::shutting_down() {
            let frame = super::FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
            if frame % 300 == 0 && super::backend::native() {
                let [memory, label, display] = PAUSE_NS.each_ref().map(|v| v.load(Ordering::Relaxed) / 1_000_000);
                eprintln!("native flip {frame} {}. Queue pauses in ms, memory {memory}, label {label}, display {display}", status());
            }
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            let _ = frame;
            cp::note_flip_clock();
        }
        None
    }
    fn refused(&mut self, why: Refusal) {
        REFUSED[why as usize].fetch_add(1, Ordering::Relaxed);
    }
    fn problem(&mut self, p: Problem) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 100 {
            crate::warn!("gpu[{}]: {p:x?}", self.name);
        }
    }
}

/// One queue's front end.
pub struct Front {
    walk: Walk,
    guest: Guest,
}

impl Front {
    pub fn new(name: &str, wait_flag: &'static AtomicBool) -> Self {
        let builder = Builder::new(cp::CTX_DWORDS, cp::SH_DWORDS, cp::UC_DWORDS, cp::context_defaults());
        let queue = QueueId(cp::eop_source(name));
        let backend = super::backend::active();
        let guest = Guest { name: name.into(), queue, backend, stream: backend.submit_stream(queue), last: None, wait_flag,
            trace_stop: std::cell::Cell::new(None),
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            submitted_at: std::cell::Cell::new(Instant::now()),
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            submission: std::cell::Cell::new(0),
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            wait_reached: std::cell::Cell::new(None),
            #[cfg(all(target_os = "macos", feature = "metal-native"))]
            promises: std::cell::RefCell::default(),
        };
        Self { walk: Walk::new(builder, LONGEST), guest }
    }

    /// The boundary between title submissions may carry CPU writes, even when the preceding
    /// submission left a queue idle. Announce it before walking its first command buffer.
    pub fn begin_submission(&self, index: u64, submitted_at: Instant) {
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        {
            self.guest.submitted_at.set(submitted_at);
            self.guest.submission.set(index);
            self.guest.wait_reached.set(None);
        }
        self.guest.backend.begin_submission(self.guest.queue, index, submitted_at);
    }

    /// Walks a submitted command buffer to its end, waiting where the queue has to. False: the
    /// process is shutting down.
    pub fn run(&mut self, address: u64, words: u32, more: bool) -> bool {
        self.walk.enter(&self.guest, address, words);
        // What it waits for after which list, since when, and how often the walk looked.
        let mut waiting: Option<((Stop, Option<Ticket>), Instant, u32)> = None;
        let mut said = false;
        loop {
            // Display and rewind retries have no common success callback.
            let retry = self.guest.trace_stop.get().and_then(|_| timeline::mark());
            let result = self.walk.run_buffer(&mut self.guest, more);
            if let Some((old, start)) = self.guest.trace_stop.get()
                && (result != Walked::Stopped(old) || super::shutting_down())
            {
                self.guest.trace_stop.set(None);
                if let Some(end) = retry {
                    timeline::host_span(&self.guest.name, start, end, format!("stop {old:x?}"));
                }
            }
            let step = result;
            if !more || matches!(step, Walked::Stopped(_)) || super::shutting_down() {
                self.guest.drain();
            }
            let Walked::Stopped(stop) = step else {
                #[cfg(all(target_os = "macos", feature = "metal-native"))]
                record_label_wait(self.guest.queue, waiting);
                self.guest.wait_flag.store(false, Ordering::SeqCst);
                return !super::shutting_down();
            };
            if super::shutting_down() {
                #[cfg(all(target_os = "macos", feature = "metal-native"))]
                record_label_wait(self.guest.queue, waiting);
                self.guest.wait_flag.store(false, Ordering::SeqCst);
                return false;
            }
            if self.guest.trace_stop.get().is_none() && timeline::on() {
                self.guest.trace_stop.set(Some((stop, timeline::now())));
            }
            let polls = match &mut waiting {
                Some(w) if w.0 == (stop, self.guest.last) => {
                    w.2 += 1;
                    if !said && w.1.elapsed() > Duration::from_secs(3) {
                        said = true;
                        crate::warn!("gpu[{}]: waiting > 3 s for {stop:x?}", self.guest.name);
                        #[cfg(all(target_os = "macos", feature = "metal-native"))]
                        if let Stop::Wait(wait) = stop {
                            backend_metal::metal::audit_stalled_label(
                                self.guest.queue, wait.at.address, if wait.at.wide { 8 } else { 4 },
                            );
                        }
                    }
                    w.2
                }
                // (Another stop: the queue went on meanwhile.)
                w => {
                    #[cfg(all(target_os = "macos", feature = "metal-native"))]
                    record_label_wait(self.guest.queue, *w);
                    let started = Instant::now();
                    #[cfg(all(target_os = "macos", feature = "metal-native"))]
                    if let Stop::Wait(wait) = stop
                        && backend_metal::metal::traces_label(wait.at.address)
                    {
                        backend_metal::metal::trace_label(started, self.guest.queue, wait.at.address, format_args!("front end stopped for {wait:?}"));
                    }
                    *w = Some(((stop, self.guest.last), started, 0));
                    said = false;
                    0
                }
            };
            #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
            if super::backend::native() {
                let kind = match stop { Stop::Memory(_) => 0, Stop::Wait(_) => 1, _ => 2 };
                let start = Instant::now();
                self.pause(stop, polls);
                PAUSE_NS[kind].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                continue;
            }
            self.pause(stop, polls);
        }
    }

    /// Some time before the walk looks at `stop` again.
    fn pause(&self, stop: Stop, polls: u32) {
        #[cfg(all(target_os = "macos", feature = "metal-native"))]
        if matches!(stop, Stop::Wait(_)) && super::backend::metal::wait_for_label_progress() {
            return;
        }
        if let Stop::Memory(r) = stop {
            for t in self.guest.pending_commands(GuestRange { start: r.start, size: r.bytes }).iter().flat_map(|s| s.tickets()) {
                let start = timeline::mark();
                self.guest.backend.wait(*t, Duration::from_millis(100));
                timeline::end(&self.guest.name, start, || format!("memory fence {t:?}"));
            }
        } else if polls < 200 {
            std::hint::spin_loop();
        } else {
            crate::thread::short_sleep(Duration::from_micros(100));
        }
    }

    /// Everything submitted so far is done (or the device lost).
    pub fn finish(&self) {
        let Some(t) = self.guest.last else { return };
        let start = timeline::mark();
        while self.guest.backend.wait(t, Duration::from_millis(100)) == WaitResult::Timeout && !super::shutting_down() {}
        timeline::end(&self.guest.name, start, || format!("finish {t:?}"));
    }
}

#[cfg(all(test, target_os = "macos", feature = "metal-native"))]
#[test]
fn command_snapshot_handles_revoked_mapping() {
    crate::hle::kernel::time::init();
    let page = crate::mem::PAGE;
    let base = crate::mem::arena_alloc(page, page);
    let ptr = base as *mut libc::c_void;
    unsafe { ptr.cast::<[u32; 2]>().write([19, 23]) };
    let mut words = [0; 2];
    Guest::read_command_words(base, &mut words);
    assert_eq!(words, [19, 23]);

    assert_eq!(unsafe { libc::mprotect(ptr, page as usize, libc::PROT_NONE) }, 0);
    Guest::read_command_words(base, &mut words);
    assert_eq!(unsafe { libc::mprotect(ptr, page as usize, libc::PROT_READ | libc::PROT_WRITE) }, 0);
    assert_eq!(words, [0; 2]);
}
