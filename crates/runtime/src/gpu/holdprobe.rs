//! `DS_HOLD_PROBE=1` (measurement, step 1 of the label hold rule): how often a label write lands
//! while another queue has a WAIT_REG_MEM on that label queued (submitted, its command processor
//! not there yet) that the value satisfies, and how long the write would be held under the rule
//! "a write becomes visible when its queued waiter reaches the wait": until that command processor
//! reaches the wait, blocks at an earlier wait, finishes the submission without reaching it, or
//! (counted apart) the guest CPU enters a call that may synchronize on it. Nothing is held: the
//! probe only records. Waits are found by scanning each submission at submit time (top-level
//! buffers, indirect buffers and chains); a wait reached that the scan did not see is counted.
//! The summary (`summary`, logged every 10 s and at exit): writes landing with a queued waiter,
//! their would-be hold times (p50, p99, max), by writer and waiter, and why each hold ended.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub fn on() -> bool {
    *ON.get_or_init(|| std::env::var("DS_HOLD_PROBE").ok().as_deref() == Some("1"))
}

/// A queued wait found by the scan.
struct Queued {
    queue: String,
    sub: u64,
    /// The packet's address (`Cp::wait`'s `at`).
    at: u64,
    func: u32,
    reference: u64,
    mask: u64,
    wide: bool,
    /// A write that satisfies it landed while it was queued: (when, writer).
    held: Option<(Instant, String)>,
    /// The first guest CPU wait call during the hold: when, and which.
    cpu: Option<(Instant, &'static str)>,
}

#[derive(Default)]
struct State {
    /// Queued waits by label (8-byte aligned).
    waits: HashMap<u64, Vec<Queued>>,
    /// Hold times (µs) by (writer, waiter) and by how the hold ended.
    holds: HashMap<(String, String), Vec<u64>>,
    ends: HashMap<&'static str, u64>,
    /// Holds a guest CPU wait call came during: the time from the hold's start to the call (µs),
    /// by call.
    cpu_first: HashMap<&'static str, Vec<u64>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// [writes landing on a waited label, of them with a queued waiter, waits reached that the scan
/// had not seen, waits scanned, holds that a CPU call would have ended first].
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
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

/// Scans `size` dwords at `addr` (depth: indirect-buffer nesting) for WAIT_REG_MEM packets.
fn scan(addr: u64, size: u32, depth: u8, out: &mut Vec<(u64, u64, u32, u64, u64, bool)>) {
    let mut i = 0u64;
    while i < size as u64 {
        let a = addr + 4 * i;
        let Some(h) = rd(a) else { return };
        if h >> 30 != 3 {
            i += 1;
            continue;
        }
        let n = ((h >> 16) & 0x3FFF) as u64 + 1;
        let p = |k: u64| rd(a + 4 * (1 + k)).unwrap_or(0);
        let a64 = |k: u64| (p(k) as u64) | (p(k + 1) as u64) << 32;
        match (h >> 8) & 0xFF {
            0x3C if (p(0) >> 4) & 3 == 1 => out.push((a64(1) & !3, a, p(0) & 7, p(3) as u64, p(4) as u64, false)),
            0x93 if (p(0) >> 4) & 3 == 1 => out.push((a64(1) & !3, a, p(0) & 7, a64(3), a64(5), true)),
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

/// A submission of `queue` (the title's submit): its waits are queued.
pub fn submitted(queue: &str, sub: u64, bufs: &[(u64, u32)]) {
    if !on() {
        return;
    }
    if !STARTED.swap(true, Ordering::Relaxed) {
        let _ = std::thread::Builder::new().name("hold-probe".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                crate::info!("hold probe: {}", summary());
            }
        });
    }
    let mut found = Vec::new();
    for &(a, n) in bufs {
        scan(a, n, 0, &mut found);
    }
    if found.is_empty() {
        return;
    }
    COUNTS[3].fetch_add(found.len() as u64, Ordering::Relaxed);
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    for (label, at, func, reference, mask, wide) in found {
        st.waits.entry(label & !7).or_default().push(Queued { queue: queue.to_string(), sub, at, func, reference, mask, wide, held: None, cpu: None });
    }
}

/// A label write landed in guest memory (a CP's CPU-performed write or a GPU-performed one
/// published at its batch's completion).
pub fn landed(writer: &str, addr: u64, value: u64) {
    if !on() {
        return;
    }
    let a = addr & !7;
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    let Some(ws) = st.waits.get_mut(&a) else { return };
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let mut any = false;
    for w in ws.iter_mut().filter(|w| w.queue != writer && w.held.is_none()) {
        let v = if w.wide { value } else { value & 0xFFFF_FFFF };
        if compare(w.func, v & w.mask, w.reference & w.mask) {
            w.held = Some((Instant::now(), writer.to_string()));
            any = true;
        }
    }
    if any {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }
}

fn end(st: &mut State, w: Queued, why: &'static str) {
    *st.ends.entry(why).or_default() += 1;
    if let Some((t, writer)) = w.held {
        st.holds.entry((writer, w.queue)).or_default().push(t.elapsed().as_micros() as u64);
        if let Some((c, call)) = w.cpu {
            st.cpu_first.entry(call).or_default().push(c.duration_since(t).as_micros() as u64);
        }
    }
}

/// `queue`'s command processor reached the wait at packet `at` on `label`.
pub fn reached(queue: &str, at: u64, label: u64) {
    if !on() {
        return;
    }
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    let a = label & !7;
    let Some(ws) = st.waits.get_mut(&a) else {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return;
    };
    // (The earliest queued one of this queue at that packet: a buffer run again matches again.)
    match ws.iter().position(|w| w.queue == queue && w.at == at) {
        Some(k) => {
            let w = ws.remove(k);
            if ws.is_empty() {
                st.waits.remove(&a);
            }
            end(st, w, "reached");
        }
        None => {
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `queue`'s command processor blocks at a wait (on a PS5 it would be parked there): the holds
/// for its later waits end.
pub fn blocked(queue: &str, at: u64) {
    if !on() {
        return;
    }
    release(|w| w.queue == queue && w.held.is_some() && w.at != at, "waiter blocked earlier");
}

/// `queue` finished submission `sub`: its waits not reached end (a REWIND, a branch or a
/// chain the scan read past, or a buffer the title rewrote).
pub fn sub_done(queue: &str, sub: u64) {
    if !on() {
        return;
    }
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
    for w in gone {
        end(st, w, "submission ended");
    }
}

/// The guest CPU entered a call that may synchronize on a label (kernel waits): under the rule
/// every hold ends here; counted, not ended (the probe measures the rule without it too).
pub fn cpu_sync(call: &'static str) {
    if !on() {
        return;
    }
    if let Some(st) = STATE.lock().as_mut() {
        let now = Instant::now();
        for w in st.waits.values_mut().flatten().filter(|w| w.held.is_some() && w.cpu.is_none()) {
            w.cpu = Some((now, call));
            COUNTS[4].fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn release(f: impl Fn(&Queued) -> bool, why: &'static str) {
    let mut g = STATE.lock();
    let Some(st) = g.as_mut() else { return };
    let mut gone = Vec::new();
    for ws in st.waits.values_mut() {
        for w in ws.iter_mut().filter(|w| f(w)) {
            // (The wait stays queued; only its hold ends.)
            gone.push(Queued { queue: w.queue.clone(), sub: w.sub, at: w.at, func: w.func, reference: w.reference, mask: w.mask, wide: w.wide, held: w.held.take(), cpu: w.cpu.take() });
        }
    }
    for w in gone {
        end(st, w, why);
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
    let queued: usize = st.waits.values().map(|v| v.len()).sum();
    let mut cpu: Vec<String> = st.cpu_first.iter_mut().map(|(k, v)| format!("{k} {} (after p50 {} us, p99 {} us)", v.len(), pct(v, 0.5), pct(v, 0.99))).collect();
    cpu.sort();
    format!(
        "{} writes on queued-wait labels, {} with a satisfied queued waiter; holds {}: p50 {p50} us, p99 {p99} us, max {max} us; by pair: {}; waits ended: {}; scanned {}, reached unscanned {}, queued now {queued}; holds a CPU wait call came during {} ({})",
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
