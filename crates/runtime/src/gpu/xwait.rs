//! Measurement (`DS_PROBE_XWAIT=1`): could the graphics queue's command
//! processor record past its waits for labels a compute queue writes? At
//! the gate the graphics CP stops at a label queue 0x50 writes after a burst
//! of work and goes on once 0x50 has recorded that write (`promises`): ~13
//! ms per frame of one thread waiting while another records (FINDINGS.md
//! 2026-10-20). Recording on speculatively (its batches held back until the
//! label's write is recorded) only pays if the commands after such a wait do
//! not read on the CPU what the writer queue's work during the wait writes.
//!
//! A window opens when the graphics CP starts waiting on a label a compute
//! queue wrote last; the writes that queue's bindings record until the wait
//! ends are collected; after it, the CPU reads the graphics queue's
//! recorders check against pending GPU writes (`Exec::sync_for`) are tested
//! against them until the graphics CP's next such wait. Per wait: its
//! length, and the time and commands from its end to the first dependent
//! read (none: the whole window). `status` sums them up.
//!
//! `DS_PROBE_XWAIT=2` asks the same of the other direction (docs/design/async-compute.md, stage
//! 0): compute queue 0x50's waits for labels another GPU queue wrote last, the writer queue's
//! written bindings during them, and 0x50's CPU reads after them.
//!
//! `DS_CRITPATH=1` (measurement only, no read hooks): every blocking label wait of a command
//! processor, classed where it began by where the awaited write was (recorded in a batch not yet
//! submitted, or not recorded yet with its writer running or itself blocked), with how much of it
//! the writer spent blocked and how long until the write's promise came (`critpath_status`).

use super::ranges::Ranges;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// A window is open (fast check for the hooks).
static ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    mode() != 0
}

/// `DS_PROBE_XWAIT`: 1 the graphics CP's waits for compute labels, 2 compute queue 0x50's waits
/// for other queues' labels.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS_PROBE_XWAIT").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether the waits of command processor `name` are probed.
pub fn probes(name: &str) -> bool {
    match mode() {
        1 => name == "gpu-gfx",
        2 => name == "gpu-acb0x50",
        _ => false,
    }
}

struct Window {
    /// The waiting queue.
    waiter: String,
    /// The queue that wrote the awaited label last.
    writer: String,
    started: Instant,
    /// The wait ended (then reads are tested), and its length in us.
    ended: Option<Instant>,
    wait_us: u64,
    /// The writer queue's written bindings during the wait.
    writes: Ranges,
    /// Graphics CP commands recorded since the wait ended.
    cmds: u64,
    /// The first dependent read after the wait: (us after its end, commands, why).
    first_dep: Option<(u64, u64, usize)>,
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// Per writer queue: [waits, wait us, waits with a dependent read, us of the
/// waits before their first dependent read (overlappable), unused, commands
/// before the first dependent read (summed over the waits with one), waits
/// whose window held no writes].
static STATS: Mutex<Vec<(String, [u64; 7])>> = Mutex::new(Vec::new());
/// Dependent reads by kind (`Exec::sync_for`'s why).
static DEP_WHY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn close(w: Window) {
    let mut g = STATS.lock();
    let i = match g.iter().position(|e| e.0 == w.writer) {
        Some(i) => i,
        None => {
            g.push((w.writer.clone(), [0; 7]));
            g.len() - 1
        }
    };
    let s = &mut g[i].1;
    s[0] += 1;
    s[1] += w.wait_us;
    if w.writes.is_empty() {
        s[6] += 1;
    }
    match w.first_dep {
        Some((us, cmds, _)) => {
            s[2] += 1;
            s[3] += us.min(w.wait_us);
            s[5] += cmds;
        }
        None => s[3] += w.wait_us,
    }
}

/// The probed CP `waiter` starts waiting on a label `writer` wrote last.
pub fn wait_start(waiter: &str, writer: &str) {
    let probed = match mode() {
        1 => writer.starts_with("gpu-acb"),
        2 => writer.starts_with("gpu-") && writer != waiter,
        _ => false,
    };
    if !probed {
        return;
    }
    let mut g = WINDOW.lock();
    if let Some(w) = g.take() {
        if w.ended.is_some() {
            close(w);
        }
    }
    *g = Some(Window { waiter: waiter.to_string(), writer: writer.to_string(), started: Instant::now(), ended: None, wait_us: 0, writes: Ranges::default(), cmds: 0, first_dep: None });
    ACTIVE.store(true, Ordering::Release);
}

/// The graphics CP's wait ended.
pub fn wait_end() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut g = WINDOW.lock();
    if let Some(w) = g.as_mut() {
        if w.ended.is_none() {
            w.wait_us = w.started.elapsed().as_micros() as u64;
            w.ended = Some(Instant::now());
        }
    }
}

/// A binding of queue `name` writes [base, base+size).
pub fn note_write(name: &str, base: u64, size: u64) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut g = WINDOW.lock();
    if let Some(w) = g.as_mut() {
        if w.ended.is_none() && name.starts_with(w.writer.as_str()) {
            w.writes.insert(base, size);
        }
    }
}

/// The probed CP records a draw or dispatch.
pub fn note_command(name: &str) {
    if !ACTIVE.load(Ordering::Acquire) || !probes(name) {
        return;
    }
    if let Some(w) = WINDOW.lock().as_mut() {
        if w.ended.is_some() && w.first_dep.is_none() && w.waiter == name {
            w.cmds += 1;
        }
    }
}

/// A recorder of the probed queue (`name` "gpu-gfx..." or "gpu-acb0x50...") checks CPU reads
/// against pending GPU writes (`why`: `Exec::sync_for`'s reason).
pub fn note_reads(name: &str, reads: &[(u64, u64)], why: usize) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut g = WINDOW.lock();
    let Some(w) = g.as_mut() else { return };
    if !name.starts_with(w.waiter.as_str()) {
        return;
    }
    let Some(end) = w.ended else { return };
    if w.writes.is_empty() || !w.writes.overlaps_any(reads) {
        return;
    }
    DEP_WHY[why.min(5)].fetch_add(1, Ordering::Relaxed);
    if w.first_dep.is_none() {
        w.first_dep = Some((end.elapsed().as_micros() as u64, w.cmds, why));
    }
}

/// Starts the totals again (`profile reset`).
pub fn reset() {
    STATS.lock().clear();
    for c in &DEP_WHY {
        c.store(0, Ordering::Relaxed);
    }
}

/// For the status report and profile windows.
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    let g = STATS.lock();
    let mut out = String::new();
    for (q, s) in g.iter() {
        let avg_cmds = if s[2] > 0 { s[5] as f64 / s[2] as f64 } else { 0.0 };
        out.push_str(&format!(
            "    {} waits for labels of {q}: {} ({:.1} ms), {} with a CPU read of the queue's writes during the wait in the commands after it (~{avg_cmds:.0} commands in first), {} with no writes; overlappable before the first such read {:.1} ms ({:.0}%)\n",
            if mode() == 2 { "compute queue 0x50" } else { "graphics CP" },
            s[0],
            s[1] as f64 / 1000.0,
            s[2],
            s[6],
            s[3] as f64 / 1000.0,
            100.0 * s[3] as f64 / s[1].max(1) as f64
        ));
    }
    let why: Vec<u64> = DEP_WHY.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    out.push_str(&format!("    dependent reads by kind [CP read, dispatch shader read, dispatch texture, draw shader read, draw texture, draw indices]: {why:?}\n"));
    out
}

/// `DS_CRITPATH=1` (see the module's header).
pub fn critpath_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CRITPATH").ok().as_deref() == Some("1"))
}

/// Where the awaited write was when a blocking wait began.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Recorded GPU-side in a batch its queue had not submitted.
    Unsubmitted,
    /// Not recorded yet; its writer was recording (or idle for the title).
    WriterRunning,
    /// Not recorded yet; its writer was itself blocked in a label wait.
    WriterBlocked,
    /// The CPU (title) wrote the label last.
    Cpu,
}

impl Class {
    fn name(self) -> &'static str {
        match self {
            Class::Unsubmitted => "recorded, unsubmitted",
            Class::WriterRunning => "unrecorded, writer running",
            Class::WriterBlocked => "unrecorded, writer blocked",
            Class::Cpu => "CPU label",
        }
    }
}

/// A command processor blocked in a label wait.
struct Blocked {
    waiter: String,
    writer: String,
    since: Instant,
    class: Class,
    /// The writer's own wait ended at (`Class::WriterBlocked`).
    writer_resumed: Option<Instant>,
}

static BLOCKED: Mutex<Vec<Blocked>> = Mutex::new(Vec::new());
/// (waiter, writer, class, the blocked writer's own writer) -> [waits, ns, ns the writer spent
/// blocked, waits ended on a promise, ns from the wait's start to the promise].
type Key = (String, String, Class, String);
static CHAINS: Mutex<Option<std::collections::HashMap<Key, [u64; 5]>>> = Mutex::new(None);

/// CP `waiter` blocks on a label `writer` wrote last (`unsubmitted`: recorded in a batch not
/// yet submitted). Returns the class, for the timeline span's name.
pub fn chain_begin(waiter: &str, writer: &str, unsubmitted: bool) -> Class {
    let mut g = BLOCKED.lock();
    let class = if !writer.starts_with("gpu-") {
        Class::Cpu
    } else if unsubmitted {
        Class::Unsubmitted
    } else if g.iter().any(|b| writer.starts_with(b.waiter.as_str())) {
        Class::WriterBlocked
    } else {
        Class::WriterRunning
    };
    g.retain(|b| b.waiter != waiter);
    g.push(Blocked { waiter: waiter.to_string(), writer: writer.to_string(), since: Instant::now(), class, writer_resumed: None });
    class
}

/// CP `waiter`'s blocking wait ended (`promise_at`: when the promise it passed on was made).
pub fn chain_end(waiter: &str, promise_at: Option<Instant>) {
    let now = Instant::now();
    let mut g = BLOCKED.lock();
    let Some(i) = g.iter().position(|b| b.waiter == waiter) else { return };
    let b = g.swap_remove(i);
    // Waits on this CP's writes whose writer was blocked: it runs again.
    for o in g.iter_mut() {
        if o.class == Class::WriterBlocked && o.writer_resumed.is_none() && o.writer.starts_with(waiter) {
            o.writer_resumed = Some(now);
        }
    }
    let writer_wait = if b.class == Class::WriterBlocked { b.writer_resumed.unwrap_or(now).duration_since(b.since).as_nanos() as u64 } else { 0 };
    let blocked_on = if b.class == Class::WriterBlocked { g.iter().find(|o| b.writer.starts_with(o.waiter.as_str())).map(|o| o.writer.clone()).unwrap_or_else(|| "-".into()) } else { String::new() };
    drop(g);
    let mut c = CHAINS.lock();
    let e = c.get_or_insert_with(Default::default).entry((b.waiter, b.writer, b.class, blocked_on)).or_default();
    e[0] += 1;
    e[1] += now.duration_since(b.since).as_nanos() as u64;
    e[2] += writer_wait;
    if let Some(p) = promise_at {
        e[3] += 1;
        e[4] += p.saturating_duration_since(b.since).as_nanos() as u64;
    }
}

/// Starts the wait-chain totals again (`profile reset`).
pub fn critpath_reset() {
    *CHAINS.lock() = None;
}

/// The wait-chain totals (status report and profile windows), longest first.
pub fn critpath_status() -> String {
    if !critpath_on() {
        return String::new();
    }
    let g = CHAINS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|(_, e)| std::cmp::Reverse(e[1]));
    let mut out = String::from("    blocking label waits by waiter <- writer, where the write was when they began (`DS_CRITPATH`):\n");
    for ((w, by, class, on), e) in v.iter().take(16) {
        let blocked = if *class == Class::WriterBlocked { format!(", writer blocked {:.1} ms of it (on {on})", e[2] as f64 / 1e6) } else { String::new() };
        let promise = if e[3] > 0 { format!(", {} on a promise made {:.2} ms in on average", e[3], e[4] as f64 / e[3] as f64 / 1e6) } else { String::new() };
        out.push_str(&format!("      {w} <- {by} [{}]: {} waits {:.1} ms{blocked}{promise}\n", class.name(), e[0], e[1] as f64 / 1e6));
    }
    out
}

/// The class's name (timeline spans).
pub fn class_name(c: Class) -> &'static str {
    c.name()
}
