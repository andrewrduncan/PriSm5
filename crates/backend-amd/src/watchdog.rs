//! Hang watchdog for native queues (MAIN 19:49 native-only track; ARCH owns it).
//!
//! A queue that has work submitted and whose timeline has not advanced for `limit` trips it:
//! every later submit is refused (`stopped`), and the trip hook gets the stalled queues with
//! their last `RECENT` IBs (dwords as submitted). The hook (the runtime's) writes them out and
//! ends the process cleanly. A lost context is not a stall: the device-lost path owns it.
//!
//! Off unless `start`ed: queues always register (a few atomics), IBs are copied only while it
//! runs.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, Weak};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::queue::QueueHandle;
use crate::sync::QueueId;

/// IBs kept per queue for the dump.
pub const RECENT: usize = 3;

static RUNNING: AtomicBool = AtomicBool::new(false);
static STOPPED: AtomicBool = AtomicBool::new(false);
static QUEUES: Mutex<Vec<Weak<Watched>>> = Mutex::new(Vec::new());
/// Placed host programs by host address: which guest programs they are (for the dump).
static PROGRAMS: Mutex<Option<std::collections::HashMap<u64, Vec<String>>>> = Mutex::new(None);

struct Breadcrumbs {
    memory: Weak<crate::queue::GpuBuf>,
    next: u32,
    recent: VecDeque<(u32, String)>,
}

static BREADCRUMBS: Mutex<Option<Breadcrumbs>> = Mutex::new(None);

pub(crate) fn register_breadcrumbs(memory: &Arc<crate::queue::GpuBuf>) {
    *BREADCRUMBS.lock().unwrap() = Some(Breadcrumbs { memory: Arc::downgrade(memory), next: 0, recent: VecDeque::new() });
}

fn breadcrumb(description: String) -> u32 {
    let mut state = BREADCRUMBS.lock().unwrap();
    let state = state.as_mut().expect("GFX queue registered its breadcrumb buffer");
    state.next = state.next.wrapping_add(1);
    if state.recent.len() == 4096 {
        state.recent.pop_front();
    }
    state.recent.push_back((state.next, description));
    state.next
}

pub(crate) fn breadcrumb_dispatch(va: u64, groups: [u32; 3]) -> u32 {
    let address = va & ((1 << 48) - 1);
    let names = PROGRAMS.lock().unwrap().as_ref().and_then(|programs| programs.get(&address)).map(|names| names.join(" / "));
    breadcrumb(format!("dispatch {va:#x} groups {groups:?} {}", names.unwrap_or_default()))
}

pub(crate) fn breadcrumb_draw(words: &[u32]) -> u32 {
    let programs = PROGRAMS.lock().unwrap();
    let names = programs_in(words, &|va| programs.as_ref().and_then(|map| map.get(&va)).map(|names| names.join(" / ")));
    drop(programs);
    breadcrumb(format!("draw {names:x?}"))
}

/// DS_NATIVE_DIAG_OFF=a,b (hang isolation only): classes of native work refused.
pub(crate) fn diag_off(class: &str) -> bool {
    static OFF: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    OFF.get_or_init(|| std::env::var("DS_NATIVE_DIAG_OFF").unwrap_or_default().split(',').map(|s| s.trim().to_string()).collect())
        .iter().any(|c| c == class)
}

/// The engine placed a host program at `va` for `what` (a guest stage and code address):
/// a dump names it where an IB's shader registers point at it. Kept only while the watchdog runs.
pub fn note_program(va: u64, what: impl FnOnce() -> String) {
    if !RUNNING.load(Relaxed) {
        return;
    }
    let mut g = PROGRAMS.lock().unwrap();
    // (Keyed by the 48-bit address the registers carry: host code sits in the high VA range.)
    let v = g.get_or_insert_with(Default::default).entry(va & ((1 << 48) - 1)).or_default();
    if v.len() < 4 {
        let w = what();
        if !v.contains(&w) {
            v.push(w);
        }
    }
}

/// Guest code of placed programs by host address (`note_program_code`), for the dump.
static CODE: Mutex<Option<std::collections::HashMap<u64, Vec<u32>>>> = Mutex::new(None);

/// The guest words of the program placed at `va` (while the watchdog runs): a dump writes them
/// beside the IBs that run it, `program-<va>.bin`, to replay the hang offline.
pub fn note_program_code(va: u64, words: &[u32]) {
    if !RUNNING.load(Relaxed) {
        return;
    }
    CODE.lock().unwrap().get_or_insert_with(Default::default).entry(va & ((1 << 48) - 1)).or_insert_with(|| words.to_vec());
}

static TABLES: Mutex<Option<std::collections::HashMap<u64, Vec<u32>>>> = Mutex::new(None);

/// The descriptors of the host image table made at `va` (while the watchdog runs; tables are
/// made once per content): a dump writes each table a stalled IB's shader registers point at,
/// `table-<va>.txt`, one 8-word descriptor a line (rig R1: the stalled dispatch read its
/// images through one).
pub fn note_table(va: u64, words: &[u32]) {
    if !RUNNING.load(Relaxed) {
        return;
    }
    TABLES.lock().unwrap().get_or_insert_with(Default::default).entry(va & ((1 << 48) - 1)).or_insert_with(|| words.to_vec());
}

/// The known addresses an IB's SET_SH_REG writes carry as (lo, hi) register pairs read as a
/// 64-bit address (low 48 bits) (pure, given `known`).
pub fn addresses_in(words: &[u32], known: &dyn Fn(u64) -> bool) -> Vec<u64> {
    let mut found = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let h = words[i];
        if h >> 30 != 3 {
            i += 1;
            continue;
        }
        let (op, n) = ((h >> 8) & 0xff, (((h >> 16) & 0x3fff) + 1) as usize);
        if op == 0x76 {
            let body = &words[(i + 2).min(words.len())..(i + 1 + n).min(words.len())];
            for p in body.windows(2) {
                let va = (u64::from(p[0]) | u64::from(p[1]) << 32) & ((1 << 48) - 1);
                if known(va) && !found.contains(&va) {
                    found.push(va);
                }
            }
        }
        i += n + 1;
    }
    found
}

/// The programs an IB's SET_SH_REG writes point at (pure, given `known`): each consecutive
/// register pair read as a PGM_LO/PGM_HI address ((lo | (hi & 0xff) << 32) << 8).
/// GFX12 graphics writes the low word of an address alone (SH registers 8, PS, and 89h, ES), its
/// high word being set once for the IB in register pairs.
pub fn programs_in(words: &[u32], known: &dyn Fn(u64) -> Option<String>) -> Vec<(u64, String)> {
    let mut found: Vec<(u64, String)> = Vec::new();
    let mut high = None;
    let mut i = 0;
    while i < words.len() {
        let h = words[i];
        if h >> 30 != 3 {
            i += 1;
            continue;
        }
        let (op, n) = ((h >> 8) & 0xff, (((h >> 16) & 0x3fff) + 1) as usize);
        if op == 0xba {
            let body = &words[(i + 1).min(words.len())..(i + 1 + n).min(words.len())];
            high = body.chunks_exact(2).find(|p| p[0] == 9).map(|p| p[1] & 0xff).or(high);
        }
        if op == 0x76 && let Some(&first) = words.get(i + 1) {
            for lo in [8u32, 0x89] {
                let value = lo.checked_sub(first).filter(|k| (*k as usize) + 1 < n).and_then(|k| words.get(i + 2 + k as usize));
                if let (Some(&value), Some(high)) = (value, high) {
                    let va = (u64::from(value) | u64::from(high) << 32) << 8;
                    if let Some(w) = known(va) && !found.iter().any(|(a, _)| *a == va) {
                        found.push((va, w));
                    }
                }
            }
        }
        if op == 0x76 {
            let body = &words[(i + 2).min(words.len())..(i + 1 + n).min(words.len())];
            for p in body.windows(2) {
                let va = (u64::from(p[0]) | u64::from(p[1] & 0xff) << 32) << 8;
                if let Some(w) = known(va)
                    && !found.iter().any(|(a, _)| *a == va)
                {
                    found.push((va, w));
                }
            }
        }
        i += 1 + n;
    }
    found
}

/// One queue as the watchdog sees it (the queue holds the `Arc`).
pub(crate) struct Watched {
    id: QueueId,
    fatal: AtomicBool,
    submitted: AtomicU64,
    /// The queue's timeline; `None` once the queue is being dropped (taken under this lock
    /// before its context and syncobj go).
    handle: Mutex<Option<QueueHandle>>,
    recent: Mutex<VecDeque<(u64, Vec<u32>)>>,
}

impl Watched {
    pub(crate) fn register(id: QueueId, handle: QueueHandle) -> Arc<Watched> {
        let w = Arc::new(Watched { id, fatal: AtomicBool::new(false), submitted: AtomicU64::new(0), handle: Mutex::new(Some(handle)), recent: Mutex::new(VecDeque::new()) });
        let mut g = QUEUES.lock().unwrap();
        g.retain(|q| q.strong_count() > 0);
        g.push(Arc::downgrade(&w));
        w
    }

    /// A submit was accepted as `seq`, its IB `words` (read only while the watchdog runs).
    pub(crate) fn submitted(&self, seq: u64, words: impl FnOnce() -> Vec<u32>) {
        self.submitted.store(seq, Release);
        if RUNNING.load(Relaxed) {
            let mut r = self.recent.lock().unwrap();
            if r.len() == RECENT {
                r.pop_front();
            }
            r.push_back((seq, words()));
        }
    }

    /// An accepted private IB did not retire within its deadline or the
    /// completion query failed. Leave its mapping guard and allocations on
    /// the waiting stack until process teardown. Never unwind into a retry.
    pub(crate) fn fatal_wait(&self) -> ! {
        STOPPED.store(true, Release);
        self.fatal.store(true, Release);
        if running() {
            // The watchdog polls every 250 ms. Give its normal dump and
            // shutdown path (10 s backstop) time to finish, even if this
            // ticket happens to signal between the timeout and the poll.
            std::thread::sleep(Duration::from_secs(12));
        }
        // No watchdog (fixtures), or its dump/shutdown itself blocked.
        // SAFETY: _exit runs no destructors on GPU-owned memory.
        unsafe { libc::_exit(19) } // runtime EXIT_NATIVE_HANG
    }

    /// The queue is going: the watchdog stops querying it.
    pub(crate) fn retire(&self) {
        self.handle.lock().unwrap().take();
    }
}

#[test]
fn private_timeout_exits_without_releasing_the_borrow() {
    const CHILD: &str = "PRISM_TEST_PRIVATE_WATCHDOG_CHILD";
    if std::env::var_os(CHILD).is_some() {
        struct Borrow;
        impl Drop for Borrow {
            fn drop(&mut self) { std::process::exit(99); }
        }
        let _borrow = Borrow;
        let watch = Watched {
            id: QueueId(15), fatal: AtomicBool::new(false), submitted: AtomicU64::new(1),
            handle: Mutex::new(None), recent: Mutex::new(VecDeque::new()),
        };
        watch.fatal_wait();
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .env(CHILD, "1").args(["--exact", "watchdog::private_timeout_exits_without_releasing_the_borrow"])
        .status().unwrap();
    assert_eq!(result.code(), Some(19));
}

/// Whether the watchdog stopped submissions.
pub fn stopped() -> bool {
    STOPPED.load(Acquire)
}

/// A queue's progress as last seen: its completed point and since when it stood there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub completed: u64,
    pub since: Instant,
}

/// One watchdog step for a queue (pure): the new progress record and whether it stalled.
/// An idle queue (nothing outstanding) and one whose timeline moved never stall; one with work
/// outstanding stalls when its completed point stood still for `limit`.
pub fn step(prev: Option<Seen>, submitted: u64, completed: u64, now: Instant, limit: Duration) -> (Seen, bool) {
    match prev {
        Some(p) if completed == p.completed && completed < submitted => (p, now.duration_since(p.since) >= limit),
        _ => (Seen { completed, since: now }, false),
    }
}

/// A stalled queue at the trip.
#[derive(Debug)]
pub struct Stall {
    pub queue: QueueId,
    pub submitted: u64,
    pub completed: u64,
    pub stalled_for: Duration,
    /// The queue's last IBs, oldest first: (seq, dwords).
    pub recent: Vec<(u64, Vec<u32>)>,
}

/// The watchdog's finding: the stalled queues and every other queue's (submitted, completed).
#[derive(Debug)]
pub struct Trip {
    pub stalled: Vec<Stall>,
    pub others: Vec<(QueueId, u64, u64)>,
}

/// Whether the watchdog runs (and so keeps every queue's last IBs).
pub fn running() -> bool {
    RUNNING.load(Relaxed)
}

/// Every live queue's state and last IBs now, for a post-mortem: the kernel's own job timeout
/// (about 2 s on the gfx ring) can reset a hung context before the watchdog's limit, which a
/// lost context then never trips. `stalled_for` is zero.
pub fn snapshot() -> Trip {
    let queues: Vec<Arc<Watched>> = QUEUES.lock().unwrap().iter().filter_map(Weak::upgrade).collect();
    let stalled = queues.iter().filter_map(|q| {
        let h = q.handle.lock().unwrap();
        let h = h.as_ref()?;
        Some(Stall {
            queue: q.id,
            submitted: q.submitted.load(Acquire),
            completed: h.point(),
            stalled_for: Duration::ZERO,
            recent: q.recent.lock().unwrap().iter().cloned().collect(),
        })
    }).filter(|s| !s.recent.is_empty()).collect();
    Trip { stalled, others: Vec::new() }
}

/// At exit: a queue whose work was outstanding (`before`: submitted, completed) and whose
/// completed point has not moved since (`now`) is stalled (pure).
pub fn still_stalled(before: (u64, u64), now: u64) -> bool {
    let (submitted, completed) = before;
    completed < submitted && now == completed
}

/// The queues stalled when the process is asked to quit: work outstanding and no progress for
/// `wait`. A runner that stops the game on kernel fault lines can quit before the watchdog's
/// limit (rig 921b2aa6-000904: quit about 1.8 s after the last flip, no dump); this keeps the
/// IBs of that hang. None when nothing stalled or the watchdog is off.
pub fn stalled_at_exit(wait: Duration) -> Option<Trip> {
    if !running() {
        return None;
    }
    let queues: Vec<Arc<Watched>> = QUEUES.lock().unwrap().iter().filter_map(Weak::upgrade).collect();
    let point = |q: &Watched| q.handle.lock().unwrap().as_ref().map(|h| h.point());
    let before: Vec<Option<(u64, u64)>> = queues.iter().map(|q| point(q).map(|c| (q.submitted.load(Acquire), c))).collect();
    let started = Instant::now();
    let stalled = |now: &[Option<u64>]| -> Vec<usize> {
        (0..queues.len()).filter(|&i| matches!((before[i], now[i]), (Some(b), Some(n)) if still_stalled(b, n))).collect()
    };
    loop {
        let now: Vec<Option<u64>> = queues.iter().map(|q| point(q)).collect();
        let stuck = stalled(&now);
        if stuck.is_empty() {
            return None;
        }
        if started.elapsed() >= wait {
            let stalled = stuck.into_iter().map(|i| Stall {
                queue: queues[i].id,
                submitted: before[i].map_or(0, |b| b.0),
                completed: now[i].unwrap_or(0),
                stalled_for: wait,
                recent: queues[i].recent.lock().unwrap().iter().cloned().collect(),
            }).collect();
            return Some(Trip { stalled, others: Vec::new() });
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `step`, except that a lost (kernel-reset) context trips at once.
pub fn verdict(prev: Option<Seen>, submitted: u64, completed: u64, lost: bool, now: Instant, limit: Duration) -> (Seen, bool) {
    let (s, stall) = step(prev, submitted, completed, now, limit);
    (s, stall || lost)
}

/// Starts the watchdog thread: `limit` without timeline progress, checked every `period`.
/// `on_trip` runs once, on the watchdog thread, after submissions were stopped.
pub fn start(limit: Duration, period: Duration, on_trip: Box<dyn FnOnce(Trip) + Send>) {
    if RUNNING.swap(true, AcqRel) {
        return;
    }
    std::thread::Builder::new()
        .name("native-watchdog".into())
        .spawn(move || {
            let mut seen: Vec<(QueueId, Seen)> = Vec::new();
            loop {
                std::thread::sleep(period);
                let now = Instant::now();
                let queues: Vec<Arc<Watched>> = QUEUES.lock().unwrap().iter().filter_map(Weak::upgrade).collect();
                let mut stalled = Vec::new();
                let mut others = Vec::new();
                for q in &queues {
                    let h = q.handle.lock().unwrap();
                    let Some(h) = h.as_ref() else { continue };
                    // The kernel's job timeout (about 2 s on gfx11) resets a hung context before
                    // our limit, so a hang usually shows first as a lost context. Nothing on it
                    // completes again: trip at once (the evo's first runs hung silently there).
                    let lost = h.lost().is_some();
                    let submitted = q.submitted.load(Acquire);
                    let completed = h.point();
                    let i = seen.iter().position(|s| s.0 == q.id);
                    let (s, stall) = verdict(i.map(|i| seen[i].1), submitted, completed, lost, now, limit);
                    match i {
                        Some(i) => seen[i].1 = s,
                        None => seen.push((q.id, s)),
                    }
                    if stall || q.fatal.load(Acquire) {
                        stalled.push((q.clone(), submitted, completed, now.duration_since(s.since)));
                    } else {
                        others.push((q.id, submitted, completed));
                    }
                }
                if !stalled.is_empty() {
                    STOPPED.store(true, Release);
                    let stalled = stalled
                        .into_iter()
                        .map(|(q, submitted, completed, stalled_for)| Stall {
                            queue: q.id,
                            submitted,
                            completed,
                            stalled_for,
                            recent: q.recent.lock().unwrap().iter().cloned().collect(),
                        })
                        .collect();
                    on_trip(Trip { stalled, others });
                    return;
                }
            }
        })
        .expect("native watchdog thread");
}

/// The hang dump: one text file per stalled queue, each IB as seq, size and dwords.
pub fn dump_text(st: &Stall) -> String {
    let mut s = format!(
        "queue {:?}: submitted {} completed {} (no progress for {:.1} s); last {} IBs, oldest first\n",
        st.queue, st.submitted, st.completed, st.stalled_for.as_secs_f64(), st.recent.len()
    );
    for (seq, w) in &st.recent {
        let state = if *seq <= st.completed { "complete" } else if *seq == st.completed + 1 { "RUNNING (stalled here)" } else { "queued" };
        let _ = writeln!(s, "\nIB seq {seq} ({state}), {} dwords:", w.len());
        let programs = PROGRAMS.lock().unwrap();
        let known = |va: u64| programs.as_ref().and_then(|m| m.get(&va)).map(|v| v.join(" / "));
        for (va, what) in programs_in(w, &known) {
            let _ = writeln!(s, "  program {va:#x}: {what}");
        }
        drop(programs);
        for (i, c) in w.chunks(8).enumerate() {
            let _ = write!(s, "{:06x}:", i * 32);
            for d in c {
                let _ = write!(s, " {d:08x}");
            }
            s.push('\n');
        }
    }
    s
}

/// What the process says about a guest label address at a dump: its memory value now and the
/// native VM state of its page (set once by the backend; rig R1 043536 stalled polling one).
/// Label pages of the backend itself (address, words), which the guest reader does not know.
static OWN_LABELS: Mutex<Vec<(u64, &'static [std::sync::atomic::AtomicU32])>> = Mutex::new(Vec::new());

/// Notes a page of the backend's own labels for the hang dumps.
///
/// # Safety
/// `words` stays mapped and unmoved until the process ends.
pub(crate) unsafe fn note_own_labels(va: u64, words: *const u8, bytes: usize) {
    // SAFETY: the caller's promise; the words are only ever read here, atomically.
    let words = unsafe { std::slice::from_raw_parts(words.cast(), bytes / 4) };
    OWN_LABELS.lock().unwrap().push((va, words));
}

fn own_label(va: u64) -> Option<String> {
    OWN_LABELS.lock().unwrap().iter().find_map(|&(base, words)| {
        let word = words.get(usize::try_from(va.checked_sub(base)?).ok()? / 4)?;
        Some(format!("backend label {:#010x}", word.load(std::sync::atomic::Ordering::Acquire)))
    })
}

static LABEL_READER: std::sync::OnceLock<Box<dyn Fn(u64) -> String + Send + Sync>> = std::sync::OnceLock::new();

/// Sets how a dump describes a label address (first call wins).
pub fn set_label_reader(f: Box<dyn Fn(u64) -> String + Send + Sync>) {
    let _ = LABEL_READER.set(f);
}

type IndexProbe = Box<dyn Fn(u64, u64) -> Option<bool> + Send + Sync>;
static INDEX_PROBE: std::sync::OnceLock<IndexProbe> = std::sync::OnceLock::new();

pub(crate) fn set_index_probe(probe: IndexProbe) {
    let _ = INDEX_PROBE.set(probe);
}

/// Recheck exactly the index spans emitted by Ib::draw_indexed, without
/// dereferencing guest memory. This describes dump time, not submission.
fn index_text(t: &Trip, live: &dyn Fn(u64, u64) -> Option<bool>) -> String {
    let mut out = String::new();
    for st in &t.stalled {
        for (seq, w) in &st.recent {
            if *seq <= st.completed { continue; }
            let mut i = 0;
            while i < w.len() {
                let h = w[i];
                if h >> 30 != 3 { i += 1; continue; }
                // SET_UCONFIG_REG_INDEX (VGT_INDEX_TYPE), NUM_INSTANCES, DRAW_INDEX_2.
                if let [0xc0017a00, 0x20000243, ty, 0xc0002f00, _, 0xc0042700, max, lo, hi, count, 0, ..] = &w[i..] {
                    let size = match ty { 0 => 2u64, 1 => 4, 2 => 1, _ => 0 };
                    let va = u64::from(*lo) | u64::from(*hi) << 32;
                    let bytes = u64::from(*max.max(count)) * size;
                    if bytes != 0 {
                        let state = match live(va, bytes) {
                            Some(true) => "live", Some(false) => "not live", None => "unknown",
                        };
                        let _ = writeln!(out, "queue {:?} IB {seq} +{:#x} DRAW_INDEX_2 {count}/{max} x {size} at {va:#x}+{bytes:#x} VM at dump {state}", st.queue, 4 * (i + 5));
                    }
                }
                i += 2 + ((h >> 16) & 0x3fff) as usize;
            }
        }
    }
    out
}

/// A label an IB writes or polls: (dword offset, what, address).
#[derive(Debug, PartialEq, Eq)]
pub struct LabelUse {
    pub at: usize,
    pub what: String,
    pub va: u64,
}

/// Every memory label an IB's PM4 writes (WRITE_DATA to memory, RELEASE_MEM) or polls
/// (WAIT_REG_MEM on memory), in order (pure).
pub fn labels_in(words: &[u32]) -> Vec<LabelUse> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let h = words[i];
        if h >> 30 != 3 {
            i += 1;
            continue;
        }
        let n = ((h >> 16) & 0x3fff) as usize + 1;
        let op = (h >> 8) & 0xff;
        let p = |k: usize| words.get(i + 1 + k).copied();
        let va = |lo: usize| Some(u64::from(p(lo)?) | u64::from(p(lo + 1)?) << 32);
        match op {
            0x37 if p(0).is_some_and(|c| (c >> 8) & 15 == 5) => {
                if let (Some(a), Some(v)) = (va(1), p(3)) {
                    out.push(LabelUse { at: i, what: format!("WRITE_DATA = {v:#x}"), va: a });
                }
            }
            // (DATA_SEL 0 writes nothing: an event alone, no label.)
            0x49 if p(1).is_some_and(|sel| sel >> 29 != 0) => {
                if let (Some(e), Some(sel), Some(a), Some(v)) = (p(0), p(1), va(2), p(4)) {
                    out.push(LabelUse { at: i, what: format!("RELEASE_MEM event {:#x} index {} data_sel {} = {v:#x}", e & 0x3f, (e >> 8) & 15, sel >> 29), va: a });
                }
            }
            0x3c if p(0).is_some_and(|c| c & 0x10 != 0) => {
                if let (Some(c), Some(a), Some(r), Some(m)) = (p(0), va(1), p(3), p(4)) {
                    out.push(LabelUse { at: i, what: format!("WAIT_REG_MEM function {} ref {r:#x} mask {m:#x}", c & 7), va: a });
                }
            }
            _ => {}
        }
        i += 1 + n;
    }
    out
}

/// The labels of the stalled and queued IBs, each with what `describe` says of it now (pure).
fn labels_text(t: &Trip, describe: &dyn Fn(u64) -> String) -> String {
    let mut s = String::new();
    for st in &t.stalled {
        for (seq, w) in &st.recent {
            if *seq <= st.completed {
                continue;
            }
            for l in labels_in(w) {
                let _ = writeln!(s, "queue {:?} IB {seq} +{:#x}: {} at {:#x}: {}", st.queue, 4 * l.at, l.what, l.va, describe(l.va));
            }
        }
    }
    s
}

/// Writes each stalled queue's dump to `dir/native-hang/queue-N.txt`; the paths written.
pub fn write_dumps(t: &Trip, dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let d = dir.join("native-hang");
    let _ = std::fs::create_dir_all(&d);
    let mut paths: Vec<_> = t.stalled.iter().filter_map(|st| {
        let p = d.join(format!("queue-{}.txt", st.queue.0));
        std::fs::write(&p, dump_text(st)).ok().map(|()| p)
    }).collect();
    if let Some(state) = BREADCRUMBS.lock().unwrap().as_ref() {
        if let Some(memory) = state.memory.upgrade() {
            let mut text = format!("GFX queue last GPU-completed work id: {}\nGFX queue last IB the CP entered (low 32 bits of seq): {}\n", memory.read_u64(0) as u32, memory.read_u64(8) as u32);
            for (id, description) in &state.recent {
                let _ = writeln!(text, "{id} {description}");
            }
            let path = d.join("gfx-work-breadcrumbs.txt");
            if std::fs::write(&path, text).is_ok() { paths.push(path); }
        }
    }
    // The guest code of every program the stalled IBs run.
    let code = CODE.lock().unwrap();
    let known = |va: u64| code.as_ref().and_then(|m| m.get(&va)).map(|_| String::new());
    let mut seen = Vec::new();
    for st in &t.stalled {
        for (_, w) in &st.recent {
            for (va, _) in programs_in(w, &known) {
                if seen.contains(&va) {
                    continue;
                }
                seen.push(va);
                let words = &code.as_ref().unwrap()[&va];
                let p = d.join(format!("program-{va:x}.bin"));
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                if std::fs::write(&p, bytes).is_ok() {
                    paths.push(p);
                }
            }
        }
    }
    drop(code);
    // The host image tables they read through.
    let tables = TABLES.lock().unwrap();
    let known = |va: u64| tables.as_ref().is_some_and(|m| m.contains_key(&va));
    let mut seen = Vec::new();
    for st in &t.stalled {
        for (_, w) in &st.recent {
            for va in addresses_in(w, &known) {
                if seen.contains(&va) {
                    continue;
                }
                seen.push(va);
                let words = &tables.as_ref().unwrap()[&va];
                let mut text = format!("host image table {va:#x}: {} descriptors\n", words.len() / 8);
                for (k, d) in words.chunks(8).enumerate() {
                    let row: Vec<String> = d.iter().map(|w| format!("{w:08x}")).collect();
                    text.push_str(&format!("{k:3}: {}\n", row.join(" ")));
                }
                let p = d.join(format!("table-{va:x}.txt"));
                if std::fs::write(&p, text).is_ok() {
                    paths.push(p);
                }
            }
        }
    }
    if let Some(probe) = INDEX_PROBE.get() {
        let text = index_text(t, probe.as_ref());
        let p = d.join("indices.txt");
        if !text.is_empty() && std::fs::write(&p, text).is_ok() {
            paths.push(p);
        }
    }
    // What the labels the unfinished IBs write or poll hold now (last: the VM query may wait).
    if let Some(describe) = LABEL_READER.get() {
        let p = d.join("labels.txt");
        if std::fs::write(&p, labels_text(t, &|va| own_label(va).unwrap_or_else(|| describe(va)))).is_ok() {
            paths.push(p);
        }
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Duration = Duration::from_secs(3);

    #[test]
    fn a_queue_stalls_only_with_work_outstanding_and_no_progress_for_the_limit() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_millis(s);
        // First sight: never a stall.
        let (s, stall) = step(None, 5, 2, at(0), LIMIT);
        assert!(!stall);
        // No progress, under the limit.
        let (s, stall) = step(Some(s), 5, 2, at(2999), LIMIT);
        assert!(!stall);
        assert_eq!(s.since, at(0));
        // No progress for the limit: stall.
        let (_, stall) = step(Some(s), 6, 2, at(3000), LIMIT);
        assert!(stall);
        // Progress resets the clock.
        let (s, stall) = step(Some(s), 6, 3, at(3000), LIMIT);
        assert!(!stall);
        assert_eq!(s, Seen { completed: 3, since: at(3000) });
        let (_, stall) = step(Some(s), 6, 3, at(5999), LIMIT);
        assert!(!stall);
        // Idle (all complete) never stalls, however long.
        let idle = Seen { completed: 6, since: at(0) };
        let (s, stall) = step(Some(idle), 6, 6, at(60_000), LIMIT);
        assert!(!stall);
        assert_eq!(s.since, at(60_000));
        // Work submitted after a long idle gets its own full limit.
        let (s, stall) = step(Some(s), 7, 6, at(60_001), LIMIT);
        assert!(!stall);
        let (_, stall) = step(Some(s), 7, 6, at(62_999), LIMIT);
        assert!(!stall);
    }

    #[test]
    fn the_hang_dump_marks_the_stalled_ib() {
        let st = Stall {
            queue: QueueId(1),
            submitted: 7,
            completed: 5,
            stalled_for: Duration::from_millis(3250),
            recent: vec![(5, vec![0xc0001000; 2]), (6, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]), (7, vec![0])],
        };
        let t = dump_text(&st);
        assert!(t.starts_with("queue QueueId(1): submitted 7 completed 5 (no progress for 3.2 s); last 3 IBs"), "{t}");
        assert!(t.contains("IB seq 5 (complete), 2 dwords:\n000000: c0001000 c0001000\n"), "{t}");
        assert!(t.contains("IB seq 6 (RUNNING (stalled here)), 9 dwords:\n000000: 00000001 00000002 00000003 00000004 00000005 00000006 00000007 00000008\n000020: 00000009\n"), "{t}");
        assert!(t.contains("IB seq 7 (queued), 1 dwords:"), "{t}");
    }

    #[test]
    fn a_post_mortem_dump_marks_the_first_incomplete_ib() {
        // As after a kernel reset: the hung IB is the first not complete.
        let st = Stall { queue: QueueId(0), submitted: 9, completed: 7, stalled_for: Duration::ZERO, recent: vec![(7, vec![1]), (8, vec![2]), (9, vec![3])] };
        let t = dump_text(&st);
        assert!(t.contains("IB seq 8 (RUNNING (stalled here))"), "{t}");
        assert!(t.contains("IB seq 9 (queued)"), "{t}");
    }


    #[test]
    fn a_lost_context_trips_at_once() {
        let t = Instant::now();
        let limit = Duration::from_secs(3);
        // Pending work, first sample: not yet a stall unless the kernel already reset the context.
        assert!(!verdict(None, 5, 4, false, t, limit).1);
        assert!(verdict(None, 5, 4, true, t, limit).1);
        // Idle but lost: still a trip (nothing completes on it again).
        assert!(verdict(None, 4, 4, true, t, limit).1);
    }


    #[test]
    fn a_queue_with_outstanding_work_and_no_progress_at_exit_is_stalled() {
        // Outstanding (6 submitted, 3 done) and still at 3: stalled.
        assert!(still_stalled((6, 3), 3));
        // Progress during the wait, or all done: not.
        assert!(!still_stalled((6, 3), 4));
        assert!(!still_stalled((6, 6), 6));
        // Idle from the start.
        assert!(!still_stalled((0, 0), 0));
    }


    #[test]
    fn a_dump_writes_the_guest_code_of_the_programs_it_runs() {
        // (The flag is the process's: set it only for the note, as `start` would.)
        let was = RUNNING.swap(true, Relaxed);
        let va = (0x0106_9000u64 | 0x80 << 32) << 8;
        note_program_code(va, &[0xbf81_0000]);
        RUNNING.store(was, Relaxed);
        let ib = vec![0xc0027600u32, 0x20c, 0x0106_9000, 0x00ff_ff80];
        let st = Stall { queue: QueueId(7), submitted: 2, completed: 1, stalled_for: Duration::from_secs(1), recent: vec![(2, ib)] };
        let dir = std::env::temp_dir().join(format!("watchdog-code-{}", std::process::id()));
        let paths = write_dumps(&Trip { stalled: vec![st], others: Vec::new() }, &dir);
        let bin = dir.join(format!("native-hang/program-{va:x}.bin"));
        assert!(paths.contains(&bin), "{paths:?}");
        assert_eq!(std::fs::read(&bin).unwrap(), 0xbf81_0000u32.to_le_bytes());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Rig R1 6f6e95e7-023415: the stalled dispatch's user data carried host image table
    /// 0xffff8001_05940000; the dump writes that table's descriptors beside the IBs.
    #[test]
    fn a_dump_writes_the_host_image_tables_its_shader_registers_point_at() {
        let was = RUNNING.swap(true, Relaxed);
        let va = 0x8001_0594_0000u64;
        let t: Vec<u32> = (0..16).collect();
        note_table(0xffff_0000_0000_0000 | va, &t);
        RUNNING.store(was, Relaxed);
        let ib = vec![0xc0047600u32, 0x240, 0x68a0_18a0, 0x4, 0x0594_0000, 0xffff_8001];
        assert_eq!(addresses_in(&ib, &|a| a == va), [va]);
        assert!(addresses_in(&[0xc0004600, 0x407], &|_| true).is_empty());
        let st = Stall { queue: QueueId(7), submitted: 2, completed: 1, stalled_for: Duration::from_secs(1), recent: vec![(2, ib)] };
        let dir = std::env::temp_dir().join(format!("watchdog-table-{}", std::process::id()));
        let paths = write_dumps(&Trip { stalled: vec![st], others: Vec::new() }, &dir);
        let txt = dir.join(format!("native-hang/table-{va:x}.txt"));
        assert!(paths.contains(&txt), "{paths:?}");
        let text = std::fs::read_to_string(&txt).unwrap();
        assert!(text.contains("2 descriptors"), "{text}");
        assert!(text.contains("  1: 00000008 00000009 0000000a 0000000b 0000000c 0000000d 0000000e 0000000f"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unfinished_direct_draws_probe_the_full_index_range() {
        let mut ib = crate::pm4::Ib::for_ring(true, false);
        ib.draw_indexed(0x3_751a_71c0, 0x1d40, 0x1c80, 2, 1);
        ib.draw_indexed(0x3000, 4, 4, 4, 1);
        ib.draw_indexed(0x4000, 8, 8, 1, 1);
        ib.w.extend_from_slice(&[0xc0017a00, 0x20000243, 0, 0xc0002f00, 1, 0xc0042700]);
        let st = Stall { queue: QueueId(0), submitted: 2, completed: 1, stalled_for: Duration::ZERO,
            recent: vec![(1, ib.w.clone()), (2, ib.w)] };
        let text = index_text(&Trip { stalled: vec![st], others: vec![] }, &|va, len| match (va, len) {
            (0x3_751a_71c0, 0x3a80) => Some(true),
            (0x3000, 16) => Some(false),
            (0x4000, 8) => None,
            _ => panic!("unexpected index span"),
        });
        assert_eq!(text.lines().count(), 3);
        assert!(text.contains("IB 2 +0x14 DRAW_INDEX_2 7296/7488 x 2 at 0x3751a71c0+0x3a80 VM at dump live"));
        assert!(text.contains("VM at dump not live"));
        assert!(text.contains("VM at dump unknown"));
    }

    #[test]
    fn a_dump_names_the_programs_of_a_gfx12_draw() {
        // Menu hang 1cd7308d-052022, IB 184421: SET_SH_REG_PAIRS (code high word), then PS and ES.
        let ib = [0xc003ba04, 0x30, 7, 9, 0x80, 0xc0027600, 7, 0x207ff, 0x0106a8b4, 0xc0047600, 0x88, 0x5ff0bff, 0x0106a88f, 0xc0002, 4];
        let found = programs_in(&ib, &|va| Some(format!("{va:x}")).filter(|_| va == 0x8001_06a8_b400 || va == 0x8001_06a8_8f00));
        assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), [0x8001_06a8_b400, 0x8001_06a8_8f00]);
    }

    #[test]
    fn a_dump_reads_the_backends_own_labels() {
        static PAGE: [std::sync::atomic::AtomicU32; 4] = [const { std::sync::atomic::AtomicU32::new(0x4368) }; 4];
        let base = 0xffff_8001_1234_0000;
        // SAFETY: a static.
        unsafe { note_own_labels(base, PAGE.as_ptr().cast(), 16) };
        assert_eq!(own_label(base + 12).as_deref(), Some("backend label 0x00004368"));
        assert_eq!(own_label(base + 16), None);
        assert_eq!(own_label(base - 4), None);
    }

    /// Rig R1 043536: the stalled IB reset a label, released 1 to it at end of pipe and polled it.
    /// The dump lists the three with what the label holds now, for unfinished IBs only.
    #[test]
    fn a_dump_reads_the_labels_its_unfinished_ibs_write_and_poll() {
        let ib = vec![
            0xc0065800, 0, 0xffffffff, 0x00ffffff, 0, 0, 0x0a, 0xc180,
            0xc0033700, 0x00100500, 0x6da00c00, 4, 0,
            0xc0064900, 0x528, 0x20000000, 0x6da00c00, 4, 1, 0, 0,
            0xc0053c00, 0x13, 0x6da00c00, 4, 1, 0xffffffff, 4,
            0xc0033700, 0x00100200, 0x1000, 0, 7, // WRITE_DATA to a register: not a label
            0xc0064900, 0x80000528, 0, 0, 0, 0, 0, 0, // a release with no data: not a label
            0xffff1000,
        ];
        let uses = labels_in(&ib);
        assert_eq!(uses.iter().map(|u| (u.at, u.va)).collect::<Vec<_>>(), [(8, 0x4_6da0_0c00), (13, 0x4_6da0_0c00), (21, 0x4_6da0_0c00)]);
        assert_eq!(uses[0].what, "WRITE_DATA = 0x0");
        assert_eq!(uses[1].what, "RELEASE_MEM event 0x28 index 5 data_sel 1 = 0x1");
        assert_eq!(uses[2].what, "WAIT_REG_MEM function 3 ref 0x1 mask 0xffffffff");
        let st = |seq: u64| Stall { queue: QueueId(0), submitted: 3, completed: 1, stalled_for: Duration::ZERO, recent: vec![(seq, ib.clone())] };
        let describe = |va: u64| format!("memory {:#x}", va & 0xff);
        let text = labels_text(&Trip { stalled: vec![st(2)], others: Vec::new() }, &describe);
        assert_eq!(text.lines().count(), 3);
        assert_eq!(text.lines().last().unwrap(), "queue QueueId(0) IB 2 +0x54: WAIT_REG_MEM function 3 ref 0x1 mask 0xffffffff at 0x46da00c00: memory 0x0");
        // A completed IB's labels are history.
        assert_eq!(labels_text(&Trip { stalled: vec![st(1)], others: Vec::new() }, &describe), "");
    }

    #[test]
    fn a_dump_names_the_programs_its_shader_registers_point_at() {
        // Rig 921b2aa6-001201's stalled IB: SET_SH_REG COMPUTE_PGM_LO/HI = 01069000 00ffff80.
        let ib = [0xc0027600u32, 0x20c, 0x0106_9000, 0x00ff_ff80, 0xc0031500, 0x8000, 1, 1, 0x45];
        let va = (0x0106_9000u64 | 0x80 << 32) << 8;
        let known = |a: u64| (a == va).then(|| "compute guest 0x308884900".to_string());
        assert_eq!(programs_in(&ib, &known), [(va, "compute guest 0x308884900".to_string())]);
        // Other packets and unknown addresses: nothing.
        assert!(programs_in(&ib, &|_| None).is_empty());
        assert!(programs_in(&[0xc0004600, 0x407], &known).is_empty());
        // The registers carry 48 bits: a canonical high host address is found by its low 48.
        assert_eq!(va, 0xffff_8001_0690_0000u64 & ((1 << 48) - 1));
    }

}
