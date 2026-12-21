//! Label writes held until their queued waiter reaches its wait (`DS_HOLD_WRITES`), and the
//! measurement that sized it (`DS_HOLD_PROBE=1`).
//!
//! On a PS5 a command processor's front end runs far ahead of the end-of-pipe work behind it: a
//! queue that waits on a label another queue writes is usually parked at the WAIT_REG_MEM before
//! the write lands, and sees it the moment it does. Our command processors record and submit
//! work, and fall behind by milliseconds. A write then lands before its waiter gets to the wait,
//! and a title that resets the label once it saw it (a CPU thread polling memory) resets it before
//! our waiter looks. The waiter misses a value it would have seen on the console (`Cp::wait`'s M
//! pass and the 1 s cold history recover such misses after the fact).
//!
//! The rule: a label write that satisfies a WAIT_REG_MEM another queue has queued (submitted, its
//! command processor not there yet) is not written to guest memory yet. Its waiters' GPU work is
//! ordered after it by the promise made at submission (`cp::promise`, `Exec::depend_on`), so
//! holding the write only delays when the guest CPU can see it. It is written, with its EOP
//! interrupt, when
//! - a waiter's command processor reaches the wait (all waiters are released together);
//! - a waiter's command processor blocks at an earlier wait (`DS_HOLD_WRITES=2`: unless a GPU
//!   queue has a write to that label in a submission it has not finished, so the block ends by GPU
//!   progress alone);
//! - a waiter's command processor finishes the submission without reaching the wait (a branch, a
//!   REWIND, or a buffer the title rewrote: the scan read a stream the CP did not run);
//! - the guest CPU waits on an equeue that the write's EOP event goes to;
//! - another write to the label comes (writes to one label stay in order);
//! - it has been held `DS_HOLD_MAX_MS` (default 50 ms): logged and counted.
//!
//! Deadlock freedom: holding a write never makes a command processor wait (its waiters pass on the
//! promise or are released by reaching the wait), so a GPU queue never waits on a hold. A guest
//! CPU thread depends on a held label only by polling memory, or by an equeue wait for its EOP
//! event, which releases the hold. Semaphore and event-flag waits are CPU-to-CPU. Every hold has a
//! release that needs no CPU progress: its waiter's command processor reaches the wait, blocks
//! before it, or ends the submission, and in the worst case the timeout. So a CPU thread polling a
//! held label is delayed by at most the timeout, and never waits forever.
//!
//! The probe (`DS_HOLD_PROBE=1`) holds nothing: it times how long each write would have been held
//! under the rule.
//!
//! Waits are found by scanning each submission at submit time (top-level buffers, indirect buffers
//! and chains); a wait reached that the scan did not see is counted.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static HOLD: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();

#[cfg(all(target_os = "macos", feature = "metal"))]
static METAL: AtomicBool = AtomicBool::new(false);

#[cfg(all(target_os = "macos", feature = "metal"))]
pub(super) fn enable_metal() {
    METAL.store(true, Ordering::Release);
}

fn probe_on() -> bool {
    *PROBE.get_or_init(|| std::env::var("DS_HOLD_PROBE").ok().as_deref() == Some("1"))
}

/// `DS_HOLD_WRITES`: 0 off, 1 the rule, 2 the rule without releasing on a block that GPU progress
/// ends.
pub fn hold_mode() -> u8 {
    let default = 0;
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let default = u8::from(METAL.load(Ordering::Acquire));
    HOLD.get_or_init(|| std::env::var("DS_HOLD_WRITES").ok().and_then(|v| v.parse().ok())).unwrap_or(default)
}

/// Queued waits are tracked (the probe or the rule).
pub fn on() -> bool {
    probe_on() || hold_mode() != 0
}

fn hold_max() -> Duration {
    static MAX: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| Duration::from_millis(std::env::var("DS_HOLD_MAX_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(50)))
}

/// A queued wait found by the scan.
struct Queued {
    queue: String,
    sub: u64,
    /// The packet's address (`Cp::wait`'s `at`).
    at: u64,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    address: u64,
    func: u32,
    reference: u64,
    mask: u64,
    wide: bool,
    /// (Probe) a write that satisfies it landed while it was queued: (when, writer).
    held: Option<(Instant, String)>,
    /// (Probe) the first guest CPU wait call during the hold: when, and which.
    cpu: Option<(Instant, &'static str)>,
}

impl Queued {
    fn satisfied_by(&self, value: u64) -> bool {
        let v = if self.wide { value } else { value & 0xFFFF_FFFF };
        compare(self.func, v & self.mask, self.reference & self.mask)
    }
}

/// A write being held.
struct Held {
    addr: u64,
    writer: String,
    since: Instant,
    /// Its waiters: (queue, submission, packet).
    waiters: Vec<(String, u64, u64)>,
    /// The EOP event source it raises, if any.
    eop: Option<u32>,
    perform: Box<dyn FnOnce() + Send>,
}

#[derive(Default)]
struct State {
    /// Queued waits by label (8-byte aligned).
    waits: HashMap<u64, Vec<Queued>>,
    /// Label writes in submitted, unfinished submissions, by label: (queue, submission).
    writes: HashMap<u64, Vec<(String, u64)>>,
    /// Writes held (`DS_HOLD_WRITES`), in the order they came.
    held: Vec<Held>,
    /// Hold times (µs) by (writer, waiter) and by how the hold ended.
    holds: HashMap<(String, String), Vec<u64>>,
    ends: HashMap<&'static str, u64>,
    /// (Probe) holds a guest CPU wait call came during: the time from the hold's start to the
    /// call (µs), by call.
    cpu_first: HashMap<&'static str, Vec<u64>>,
    /// Timeouts by (writer, waiters).
    timeouts: HashMap<(String, String), u64>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// [writes landing on a waited label, of them with a queued waiter, waits reached that the scan
/// had not seen, waits scanned, (probe) holds a CPU call came during, writes held, timeouts].
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static STARTED: AtomicBool = AtomicBool::new(false);

fn compare(func: u32, v: u64, r: u64) -> bool {
    match func {
        0 => true,
        1 => v < r,
        2 => v <= r,
        3 => v == r,
        4 => v != r,
        5 => v >= r,
        6 => v > r,
        _ => false,
    }
}

fn rd(a: u64) -> Option<u32> {
    super::cp::guest_readable(a, 4).then(|| unsafe { std::ptr::read_volatile(a as *const u32) })
}

#[derive(Default)]
struct Found {
    /// (label, packet, func, reference, mask, wide)
    waits: Vec<(u64, u64, u32, u64, u64, bool)>,
    /// Labels written (WRITE_DATA of one or two dwords, RELEASE_MEM with data).
    writes: Vec<u64>,
}

/// Scans `size` dwords at `addr` (depth: indirect-buffer nesting) for label waits and writes.
fn scan(addr: u64, size: u32, depth: u8, out: &mut Found) {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let snapshot = if METAL.load(Ordering::Acquire) {
        // The title can revoke its command mapping while the submit scan is
        // reading it. Take the same guarded snapshot the Metal walker uses.
        let mut snapshot = vec![0u32; size as usize];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().cast::<u8>(), snapshot.len() * 4)
        };
        if !super::backend::metal::read_guest_snapshot(addr, bytes) {
            return;
        }
        Some(snapshot)
    } else {
        None
    };
    let read = |i: u64| {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let Some(snapshot) = &snapshot {
            return snapshot.get(i as usize).copied();
        }
        rd(addr + 4 * i)
    };
    let mut i = 0u64;
    while i < size as u64 {
        let a = addr + 4 * i;
        let Some(h) = read(i) else { return };
        if h >> 30 != 3 {
            i += 1;
            continue;
        }
        let n = ((h >> 16) & 0x3FFF) as u64 + 1;
        let p = |k: u64| read(i + 1 + k).unwrap_or(0);
        let a64 = |k: u64| (p(k) as u64) | (p(k + 1) as u64) << 32;
        match (h >> 8) & 0xFF {
            0x3C if (p(0) >> 4) & 3 == 1 => out.waits.push((a64(1) & !3, a, p(0) & 7, p(3) as u64, p(4) as u64, false)),
            0x93 if (p(0) >> 4) & 3 == 1 => out.waits.push((a64(1) & !3, a, p(0) & 7, a64(3), a64(5), true)),
            0x37 if matches!((p(0) >> 8) & 0xF, 1 | 2 | 5) && n <= 5 => out.writes.push(a64(1) & !7),
            0x49 if matches!((p(1) >> 29) & 7, 1 | 2) => out.writes.push(a64(2) & !7),
            0x3F if depth < 4 => {
                let ib = (p(0) & !3) as u64 | (p(1) as u64) << 32;
                let c = p(2);
                scan(ib, c & 0xF_FFFF, depth + 1, out);
                if c & (1 << 20) != 0 {
                    // (A chain: the rest of this buffer is not run.)
                    return;
                }
            }
            _ => {}
        }
        i += n + 1;
    }
}

fn start_reporter() {
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new().name("label-hold".into()).spawn(|| {
        let mut last = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(2));
            if hold_mode() != 0 {
                let max = hold_max();
                release_where(|h| h.since.elapsed() >= max, "timeout");
            }
            if last.elapsed() >= Duration::from_secs(10) {
                last = Instant::now();
                crate::info!("label hold: {}", summary());
            }
        }
    });
}

/// A submission of `queue` (the title's submit): its waits are queued.
pub fn submitted(queue: &str, sub: u64, bufs: &[(u64, u32)]) {
    if !on() {
        return;
    }
    start_reporter();
    let mut found = Found::default();
    for &(a, n) in bufs {
        scan(a, n, 0, &mut found);
    }
    if found.waits.is_empty() && found.writes.is_empty() {
        return;
    }
    COUNTS[3].fetch_add(found.waits.len() as u64, Ordering::Relaxed);
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    for (label, at, func, reference, mask, wide) in found.waits {
        st.waits.entry(label & !7).or_default().push(Queued { queue: queue.to_string(), sub, at,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            address: label,
            func, reference, mask, wide, held: None, cpu: None });
    }
    if hold_mode() == 2 {
        for label in found.writes {
            let v = st.writes.entry(label).or_default();
            if !v.iter().any(|(q, s)| q == queue && *s == sub) {
                v.push((queue.to_string(), sub));
            }
        }
    }
}

/// The queued waits of other queues than `writer` on `addr` that `value` satisfies.
fn waiters(st: &State, writer: &str, addr: u64, value: u64) -> Vec<(String, u64, u64)> {
    st.waits.get(&(addr & !7)).map(|ws| ws.iter().filter(|w| w.queue != writer && w.satisfied_by(value)).map(|w| (w.queue.clone(), w.sub, w.at)).collect()).unwrap_or_default()
}

/// At recording: whether a write of `value` to `addr` by `writer` would be held now (it is then
/// left to the CPU after the work before it, which the GPU cannot hold).
pub fn would_hold(writer: &str, addr: u64, value: u64) -> bool {
    if hold_mode() == 0 {
        return false;
    }
    let g = STATE.lock();
    g.as_ref().is_some_and(|st| !waiters(st, writer, addr, value).is_empty())
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_match(wait: &Queued, address: u64, words: usize) -> bool {
    wait.address == address && (!wait.wide || words == 2)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
pub(super) fn metal_would_hold(writer: &str, address: u64, value: u64, words: usize) -> bool {
    if hold_mode() == 0 {
        return false;
    }
    let aligned = address & !7;
    STATE.lock().as_ref().is_some_and(|state| {
        // Route a later literal through the same publication path so it
        // releases an earlier held write before changing the word again.
        state.held.iter().any(|held| held.addr == aligned)
            || state.waits.get(&aligned).is_some_and(|waits| {
                waits.iter().any(|wait| wait.queue != writer && metal_match(wait, address, words) && wait.satisfied_by(value))
            })
    })
}

#[cfg(all(target_os = "macos", feature = "metal"))]
pub(super) fn metal_write_or_hold(
    writer: &str, address: u64, value: u64, words: usize, eop: Option<u32>, perform: Box<dyn FnOnce() + Send>,
) {
    write_or_hold_with(writer, address, value, eop, perform, |wait| metal_match(wait, address, words));
}

/// A label write of `writer` (`value` to `addr`; `eop`: the EOP event source it raises) whose
/// effects `perform` makes: performed now, or held until its waiters see it.
pub fn write_or_hold(writer: &str, addr: u64, value: u64, eop: Option<u32>, perform: Box<dyn FnOnce() + Send>) {
    write_or_hold_with(writer, addr, value, eop, perform, |_| true);
}

fn write_or_hold_with(
    writer: &str, addr: u64, value: u64, eop: Option<u32>, perform: Box<dyn FnOnce() + Send>,
    matches: impl Fn(&Queued) -> bool,
) {
    if hold_mode() == 0 {
        perform();
        return;
    }
    let a = addr & !7;
    // (A command processor polling the label now waits for it, scanned or not.)
    let polled = super::cp::polled(a);
    let earlier = {
        let mut g = STATE.lock();
        let st = g.get_or_insert_with(State::default);
        // Writes to one label stay in order: one held before this one is written first.
        let earlier = take_where(st, |h| h.addr == a, "next write");
        let ws = if polled {
            Vec::new()
        } else {
            st.waits.get(&a).into_iter().flatten()
                .filter(|w| w.queue != writer && w.satisfied_by(value) && matches(w))
                .map(|w| (w.queue.clone(), w.sub, w.at)).collect()
        };
        if ws.is_empty() {
            earlier.push_back_perform(perform)
        } else {
            COUNTS[5].fetch_add(1, Ordering::Relaxed);
            st.held.push(Held { addr: a, writer: writer.to_string(), since: Instant::now(), waiters: ws, eop, perform });
            earlier
        }
    };
    earlier.run();
}

/// Held writes taken out to be performed (outside the lock), in order.
struct Released(Vec<Box<dyn FnOnce() + Send>>);

impl Released {
    fn push_back_perform(mut self, f: Box<dyn FnOnce() + Send>) -> Self {
        self.0.push(f);
        self
    }
    fn run(self) {
        for f in self.0 {
            f();
        }
    }
}

fn take_where(st: &mut State, f: impl Fn(&Held) -> bool, why: &'static str) -> Released {
    let mut out = Vec::new();
    let mut k = 0;
    while k < st.held.len() {
        if f(&st.held[k]) {
            let h = st.held.remove(k);
            *st.ends.entry(why).or_default() += 1;
            let waiters: Vec<&str> = h.waiters.iter().map(|w| w.0.as_str()).collect();
            let key = (h.writer.clone(), waiters.join("+"));
            if why == "timeout" {
                COUNTS[6].fetch_add(1, Ordering::Relaxed);
                *st.timeouts.entry(key.clone()).or_default() += 1;
                static LOGGED: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED.fetch_add(1, Ordering::Relaxed);
                if n < 50 || n % 1000 == 0 {
                    crate::warn!("label hold: write to {:#x} by {} held {} ms for {} (timeout {} of them)", h.addr, key.0, h.since.elapsed().as_millis(), key.1, n + 1);
                }
            }
            st.holds.entry(key).or_default().push(h.since.elapsed().as_micros() as u64);
            out.push(h.perform);
        } else {
            k += 1;
        }
    }
    Released(out)
}

fn release_where(f: impl Fn(&Held) -> bool, why: &'static str) {
    let r = {
        let mut g = STATE.lock();
        let Some(st) = g.as_mut() else { return };
        if st.held.is_empty() {
            return;
        }
        take_where(st, f, why)
    };
    r.run();
}

/// A label write landed in guest memory (a CP's CPU-performed write or a GPU-performed one
/// published at its batch's completion).
pub fn landed(writer: &str, addr: u64, value: u64) {
    if !probe_on() {
        return;
    }
    let a = addr & !7;
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    let Some(ws) = st.waits.get_mut(&a) else { return };
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let mut any = false;
    for w in ws.iter_mut().filter(|w| w.queue != writer && w.held.is_none()) {
        if w.satisfied_by(value) {
            w.held = Some((Instant::now(), writer.to_string()));
            any = true;
        }
    }
    if any {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }
}

fn end(st: &mut State, w: Queued, why: &'static str) {
    if let Some((t, writer)) = w.held {
        *st.ends.entry(why).or_default() += 1;
        st.holds.entry((writer, w.queue)).or_default().push(t.elapsed().as_micros() as u64);
        if let Some((c, call)) = w.cpu {
            st.cpu_first.entry(call).or_default().push(c.duration_since(t).as_micros() as u64);
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
pub(super) fn metal_reached(queue: &str, wait: &guest_gpu::ir::Wait, sub: u64) {
    if !on() {
        return;
    }
    let label = wait.at.address;
    let packet = STATE.lock().as_ref().and_then(|state| {
        state.waits.get(&(label & !7))?.iter().find(|w| {
            w.queue == queue && w.sub == sub && w.address == label && w.func == wait.test.function
                && w.reference == wait.test.reference && w.mask == wait.test.mask && w.wide == wait.at.wide
        }).map(|w| w.at)
    });
    reached(queue, packet.unwrap_or(0), label);
}

/// `queue`'s command processor reached the wait at packet `at` on `label`: writes held for it
/// are performed (before it reads the label).
pub fn reached(queue: &str, at: u64, label: u64) {
    if !on() {
        return;
    }
    let a = label & !7;
    let r = {
        let mut g = STATE.lock();
        let Some(st) = g.as_mut() else { return };
        match st.waits.get_mut(&a).and_then(|ws| ws.iter().position(|w| w.queue == queue && w.at == at).map(|k| (ws.remove(k), ws.is_empty()))) {
            // (The earliest queued one of this queue at that packet: a buffer run again matches
            // again.)
            Some((w, empty)) => {
                if empty {
                    st.waits.remove(&a);
                }
                end(st, w, "reached");
            }
            None => {
                COUNTS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
        take_where(st, |h| h.addr == a, "reached")
    };
    r.run();
}

/// `queue`'s command processor blocks at the wait at packet `at` on `label`: holds for its later
/// waits end (on a PS5 it would be parked there, and the write visible), unless (mode 2) a GPU
/// queue's unfinished submission writes the label.
pub fn blocked(queue: &str, at: u64, label: u64) {
    if !on() {
        return;
    }
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    if probe_on() {
        let mut gone = Vec::new();
        for ws in st.waits.values_mut() {
            for w in ws.iter_mut().filter(|w| w.queue == queue && w.held.is_some() && w.at != at) {
                // (The wait stays queued; only its hold ends.)
                gone.push(Queued { queue: w.queue.clone(), sub: w.sub, at: w.at,
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    address: w.address,
                    func: w.func, reference: w.reference, mask: w.mask, wide: w.wide, held: w.held.take(), cpu: w.cpu.take() });
            }
        }
        for w in gone {
            end(st, w, "waiter blocked earlier");
        }
    }
    if st.held.is_empty() {
        return;
    }
    if hold_mode() == 2 && st.writes.get(&(label & !7)).is_some_and(|v| v.iter().any(|(q, _)| q != queue)) {
        *st.ends.entry("block kept (GPU writer pending)").or_default() += 1;
        return;
    }
    let r = take_where(st, |h| h.waiters.iter().any(|w| w.0 == queue && w.2 != at), "waiter blocked earlier");
    drop(g);
    r.run();
}

/// `queue` finished submission `sub`: its waits not reached end (a REWIND, a branch or a chain
/// the scan read past, or a buffer the title rewrote), and so do writes held for them.
pub fn sub_done(queue: &str, sub: u64) {
    if !on() {
        return;
    }
    let r = {
        let mut g = STATE.lock();
        let Some(st) = g.as_mut() else { return };
        let mut gone = Vec::new();
        for ws in st.waits.values_mut() {
            let mut k = 0;
            while k < ws.len() {
                if ws[k].queue == queue && ws[k].sub <= sub {
                    gone.push(ws.remove(k));
                } else {
                    k += 1;
                }
            }
        }
        st.waits.retain(|_, v| !v.is_empty());
        for v in st.writes.values_mut() {
            v.retain(|(q, s)| !(q == queue && *s <= sub));
        }
        st.writes.retain(|_, v| !v.is_empty());
        for w in gone {
            end(st, w, "submission ended");
        }
        take_where(st, |h| h.waiters.iter().any(|w| w.0 == queue && w.1 <= sub), "submission ended")
    };
    r.run();
}

/// The guest CPU entered a kernel wait (`call`; `equeue`: the equeue's handle, for an equeue
/// wait). An equeue wait releases the held writes whose EOP event goes to that equeue; other
/// waits are CPU-to-CPU and release nothing (the probe records when they came).
pub fn cpu_sync(call: &'static str, equeue: Option<u64>) {
    if !on() {
        return;
    }
    if probe_on() {
        if let Some(st) = STATE.lock().as_mut() {
            let now = Instant::now();
            for w in st.waits.values_mut().flatten().filter(|w| w.held.is_some() && w.cpu.is_none()) {
                w.cpu = Some((now, call));
                COUNTS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    if let Some(eq) = equeue.filter(|_| hold_mode() != 0) {
        release_where(|h| h.eop.is_some_and(|s| crate::hle::libs::agcdriver::eop_goes_to(s, eq)), "equeue wait");
    }
}

fn pct(v: &mut [u64], p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// The counts and hold-time percentiles so far.
pub fn summary() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return "no submissions scanned".into() };
    let mut all: Vec<u64> = st.holds.values().flatten().copied().collect();
    let (p50, p99, max) = (pct(&mut all, 0.5), pct(&mut all, 0.99), all.iter().copied().max().unwrap_or(0));
    let mut pairs: Vec<String> = st
        .holds
        .iter_mut()
        .map(|((w, q), v)| {
            let n = v.len();
            format!("{w}->{q} {n} (p50 {} us, p99 {} us, max {} us)", pct(v, 0.5), pct(v, 0.99), v.iter().max().unwrap_or(&0))
        })
        .collect();
    pairs.sort();
    let mut ends: Vec<String> = st.ends.iter().map(|(k, v)| format!("{k} {v}")).collect();
    ends.sort();
    let mut tos: Vec<String> = st.timeouts.iter().map(|((w, q), n)| format!("{w}->{q} {n}")).collect();
    tos.sort();
    let queued: usize = st.waits.values().map(|v| v.len()).sum();
    let mut cpu: Vec<String> = st.cpu_first.iter_mut().map(|(k, v)| format!("{k} {} (after p50 {} us, p99 {} us)", v.len(), pct(v, 0.5), pct(v, 0.99))).collect();
    cpu.sort();
    format!(
        "{} writes held now, {} held in all, timeouts {} ({}); probe: {} writes on queued-wait labels, {} with a satisfied queued waiter; holds {}: p50 {p50} us, p99 {p99} us, max {max} us; by pair: {}; holds ended: {}; scanned {}, reached unscanned {}, queued now {queued}; holds a CPU wait call came during {} ({})",
        st.held.len(),
        c[5],
        c[6],
        tos.join(", "),
        c[0],
        c[1],
        all.len(),
        pairs.join(", "),
        ends.join(", "),
        c[3],
        c[2],
        c[4],
        cpu.join(", ")
    )
}
