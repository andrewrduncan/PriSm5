//! Frame replay (`replay <iterations> [<switch> <a> <b>]` in the control
//! file): a repeatable benchmark of the GPU front end on one frame of the
//! running title, without the title's CPU work and with the same commands in
//! every measurement.
//!
//! 1. After a submission with a flip (a frame's end; for a title that flips
//!    from the CPU, `sceVideoOutSubmitFlip`, `note_cpu_flip`), the title's next
//!    submission is held (its submit call waits) until every queue has
//!    completed its work, GPU work and deferred effects included
//!    (`Ctl::Finish`).
//! 2. The title then runs one frame as usual: its submissions are recorded
//!    in each queue's order up to the next one with a flip, and the
//!    submission after that is held until the queues are idle again. For
//!    every location a CP write of the frame targets (labels, CP data writes
//!    up to `MAX_WRITE` bytes) its contents before the frame's first write
//!    to it are kept. If the queues do not go idle within `QUIET` (a wait
//!    the title releases only after the held submission), the hold is
//!    lifted and the next frame is tried.
//! 3. Each iteration restores those locations and each queue's register
//!    state of the frame's start, queues the frame's submissions again and
//!    waits until all queues have completed them. Flips, display-buffer
//!    waits and EOP interrupts are skipped. Waits the title's CPU released
//!    while the frame ran are not released now: a wait on a label no CP
//!    write of the frame targets passes at once (only the CPU writes it: as
//!    if the CPU were done), and one on a label the frame writes that still
//!    blocks after `WAIT_LIMIT` passes ("forced", listed) and passes at once
//!    in later iterations.
//! 4. The locations get their contents of step 2's end back, the queues
//!    their register states, and the held submission proceeds.
//!
//! Each iteration reports its wall time from queueing to completion, the
//! CPU time of the front end's threads by kind (`threadcpu`), its commands,
//! and the GPU time inside batches when batch stamps are on
//! (`DS_PROFILE_GPU=1`). `timeline=<k>` records the `timeline` of the last k
//! iterations, each iteration's end standing in for a flip (GPU spans with
//! `DS_PROFILE_GPU=1`, best `DS_PROFILE_GPU_STAMPS=0`; `tools/timeline.py`).
//! With `<switch> <a> <b>` the switch alternates per
//! iteration (a first); the summary compares medians without each value's
//! first iteration (pipelines of a new setting compile there). The frame's
//! command buffers (top levels) get their contents at submission back
//! before each iteration (some change after it: the differences are listed
//! once) and their contents at the hold afterwards; other memory the frame
//! reads is replayed as it is then (the title does not run while it is
//! held).

use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::{threadcpu, Ctl};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Off,
    /// Waiting for a submission with a flip.
    Armed,
    /// The title's next submission waits: the frame to record starts there.
    Start,
    /// The title's submissions are recorded up to one with a flip.
    Recording,
    /// The title's next submission waits until the replay ends.
    End,
}

struct State {
    phase: Phase,
    /// Title submissions waiting in `hold`.
    held: u32,
    /// The recorded frame: (queue, command buffers, their contents at
    /// submission).
    frame: Vec<(u32, Vec<(u64, u32)>, Vec<Vec<u8>>)>,
}

static ST: Mutex<State> = Mutex::new(State { phase: Phase::Off, held: 0, frame: Vec::new() });
static CV: Condvar = Condvar::new();
/// A replay is armed or running (checked without the lock per submission).
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// CP writes are noted (step 2).
static RECORDING: AtomicBool = AtomicBool::new(false);
/// Iterations are running (step 3).
static REPLAYING: AtomicBool = AtomicBool::new(false);
/// Locations CP writes of the recorded frame target and their contents
/// before its first write to each, in the order first written.
static BEFORE: Mutex<(Vec<(u64, Vec<u8>)>, Option<std::collections::HashSet<(u64, u64)>>)> = Mutex::new((Vec::new(), None));
/// CP writes of the recorded frame too large to restore (DMA copies).
static UNRESTORED: AtomicU64 = AtomicU64::new(0);
/// The 8-byte words the restored locations cover (iterations).
static RESTORED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
/// Waits forced in an iteration: (packet address, what it waited for).
static FORCED: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
/// Labels only the CPU writes that waits passed on: (packet, label).
static CPU_PASSED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Waits forced, waits passed as forced before, and waits passed on labels
/// only the CPU writes, so far.
static FORCED_N: AtomicU64 = AtomicU64::new(0);
static PASSED_N: AtomicU64 = AtomicU64::new(0);
static CPU_N: AtomicU64 = AtomicU64::new(0);

/// Largest CP write restored per iteration.
const MAX_WRITE: u64 = 256;
/// How long the queues may take to go idle while the title is held.
const QUIET: Duration = Duration::from_secs(5);
/// How long a wait on a label the frame writes may block in an iteration
/// before it passes.
const WAIT_LIMIT: Duration = Duration::from_secs(2);

/// Canonical FNV-1a digest of recorded fields. Every variable-length field has a
/// length prefix; integer fields have an explicit width and byte order.
pub(super) struct Digest(u64);

impl Digest {
    pub(super) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.update(&value.to_le_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.update(&value.to_le_bytes());
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.update(bytes);
    }

    pub(super) fn words(&mut self, words: &[u32]) {
        self.u64(words.len() as u64);
        for &word in words {
            self.u32(word);
        }
    }

    pub(super) fn finish(self) -> u64 {
        self.0
    }

    pub(super) fn value(&self) -> u64 {
        self.0
    }
}

pub(super) fn digest_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HAL_DIGEST").ok().as_deref() == Some("1"))
}

/// `DS_REPLAY_PICTURE=1` (diagnosis): after each iteration the display buffer shown last (the
/// frame's own, which the iteration renders again) is read back and hashed; each new hash's
/// picture is written as `replay-<iteration>.png` (the first 8 new ones, and every new one of the last 10 iterations). Equal hashes over all iterations:
/// the GPU work of the frame repeats itself; different ones: something in it does not.
fn picture_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REPLAY_PICTURE").ok().as_deref() == Some("1"))
}

/// `DS_REPLAY_PLAN` (diagnosis, with `DS_REPLAY_PICTURE=1`): settings separated by `;`, each
/// `-` (as the start has them) or `name=value` pairs joined by `+` (`tune` switches). The
/// replay runs its iterations once per setting on the same recorded frame, the switches set
/// before each block and put back after it. With pictures on, an iteration whose coarse
/// signature (`videoout::shown_picture`) differs from the one before it in `JUMP_BLOCKS` blocks
/// or more by more than `JUMP_LUMA` is a jump; jumps are counted per setting and the first 16
/// pictures of jumps (and the one before each) written. Empty: one block as the start has it.
fn plan() -> Vec<Vec<(String, u64)>> {
    let Ok(v) = std::env::var("DS_REPLAY_PLAN") else { return vec![Vec::new()] };
    let mut out = Vec::new();
    for item in v.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let mut set = Vec::new();
        if item != "-" {
            for kv in item.split('+') {
                match kv.split_once('=').map(|(k, v)| (k.trim(), v.trim().parse::<u64>())) {
                    Some((k, Ok(v))) if super::tune::value(k).is_some() => set.push((k.to_string(), v)),
                    _ => crate::warn!("replay plan: '{kv}' is not a known switch=value: left out"),
                }
            }
        }
        out.push(set);
    }
    if out.is_empty() {
        out.push(Vec::new());
    }
    out
}
/// A jump: at least this many coarse blocks changed by more than `JUMP_LUMA` (of 576).
const JUMP_BLOCKS: usize = 8;
const JUMP_LUMA: u8 = 24;
/// An all-dark picture: the coarse blocks' mean luma below this (counted apart from jumps
/// in giant pieces: a jump into or out of a dark picture is not one).
const DARK_LUMA: u64 = 13;

fn sig_mean(sig: &[u8]) -> u64 {
    sig.iter().map(|&v| v as u64).sum::<u64>() / sig.len().max(1) as u64
}

/// Start register snapshots, keyed by queue ID. Save(0) is queued before the
/// recorded title submissions; all snapshots have arrived by quiesce().
static INPUT_REGS: Mutex<std::collections::BTreeMap<u32, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

pub(super) fn input_regs(queue: u32, state: &super::cp::ChunkState) {
    if digest_enabled() {
        INPUT_REGS.lock().insert(queue, state.replay_digest());
    }
}

type Submission = (u32, Vec<(u64, u32)>, Vec<Vec<u8>>);

/// Fingerprint the portion of the input that the current replay actually
/// restores. Independent queues may arrive in different order; retain the
/// order within each queue. The order of CP memory restores is significant.
fn input_fingerprint(
    frame: &[Submission],
    before: &[(u64, Vec<u8>)],
    regs: &std::collections::BTreeMap<u32, u64>,
) -> u64 {
    let mut digest = Digest::new();
    digest.bytes(b"replay-input-v1");
    let mut queues = std::collections::BTreeMap::<u32, Vec<&Submission>>::new();
    for submission in frame {
        queues.entry(submission.0).or_default().push(submission);
    }
    digest.u64(queues.len() as u64);
    for (queue, submissions) in queues {
        digest.u32(queue);
        digest.u64(submissions.len() as u64);
        for (_, bufs, copies) in submissions {
            digest.u64(bufs.len() as u64);
            for (&(addr, size), bytes) in bufs.iter().zip(copies) {
                digest.u64(addr);
                digest.u32(size);
                digest.bytes(bytes);
            }
        }
    }
    digest.u64(before.len() as u64);
    for (addr, bytes) in before {
        digest.u64(*addr);
        digest.bytes(bytes);
    }
    digest.u64(regs.len() as u64);
    for (queue, state) in regs {
        digest.u32(*queue);
        digest.u64(*state);
    }
    digest.finish()
}

#[cfg(test)]
mod digest_tests {
    use super::*;

    #[test]
    fn a_flip_starts_the_frame_when_armed_and_ends_it_when_recording() {
        assert_eq!(after_flip(Phase::Armed), Phase::Start);
        assert_eq!(after_flip(Phase::Recording), Phase::End);
        for p in [Phase::Off, Phase::Start, Phase::End] {
            assert_eq!(after_flip(p), p);
        }
    }

    #[test]
    fn replay_input_fingerprint_preserves_order_within_queue() {
        let a = (1, vec![(0x1000, 1)], vec![vec![1, 0, 0, 0]]);
        let b = (2, vec![(0x2000, 1)], vec![vec![2, 0, 0, 0]]);
        let c = (1, vec![(0x3000, 1)], vec![vec![3, 0, 0, 0]]);
        let regs = std::collections::BTreeMap::from([(1, 42), (2, 7)]);
        let writes = vec![(0x4000, vec![4])];
        let first = input_fingerprint(&[a.clone(), b.clone(), c.clone()], &writes, &regs);
        assert_eq!(
            first,
            input_fingerprint(&[b.clone(), a.clone(), c.clone()], &writes, &regs)
        );
        assert_ne!(
            first,
            input_fingerprint(&[c.clone(), b.clone(), a.clone()], &writes, &regs)
        );
        let mut changed = c.clone();
        changed.2[0][0] = 9;
        assert_ne!(first, input_fingerprint(&[a.clone(), b.clone(), changed], &writes, &regs));
        assert_ne!(first, input_fingerprint(&[a.clone(), b.clone(), c.clone()], &[], &regs));
        assert_ne!(
            first,
            input_fingerprint(&[a, b, c], &writes, &std::collections::BTreeMap::new())
        );
    }
}

/// Whether replay iterations are running: the command processors skip
/// flips, display-buffer waits and EOP interrupts.
pub fn replaying() -> bool {
    REPLAYING.load(Ordering::Relaxed)
}

/// The title's submission path: waits while the replay holds the title.
pub fn hold() {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    let phase = g.phase;
    if !matches!(phase, Phase::Start | Phase::End) {
        return;
    }
    g.held += 1;
    CV.notify_all();
    while g.phase == phase && !super::shutting_down() {
        CV.wait_for(&mut g, Duration::from_millis(100));
    }
    g.held -= 1;
}

/// A title submission being queued (under its queue's lock: in queue order).
pub fn note_submitted(queue: u32, bufs: &[(u64, u32)]) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    match g.phase {
        Phase::Armed => {
            if super::has_flip(bufs) {
                g.phase = after_flip(g.phase);
                CV.notify_all();
            }
        }
        // Submissions that passed the hold before it began belong to the frame.
        Phase::Recording | Phase::End => {
            let copies = bufs.iter().map(|&(a, n)| if super::cp::guest_readable(a, 4 * n as u64) { read(a, 4 * n as usize) } else { Vec::new() }).collect();
            g.frame.push((queue, bufs.to_vec(), copies));
            if g.phase == Phase::Recording && super::has_flip(bufs) {
                g.phase = after_flip(g.phase);
                CV.notify_all();
            }
        }
        _ => {}
    }
}

/// Where a flip moves the capture: armed, the next submission of any queue
/// starts the frame; recording, the frame ends there. Other phases stay.
fn after_flip(p: Phase) -> Phase {
    match p {
        Phase::Armed => Phase::Start,
        Phase::Recording => Phase::End,
        p => p,
    }
}

/// A flip the title submits from the CPU (`sceVideoOutSubmitFlip`): its
/// frames carry no flip packet, and the submissions before the call are the
/// frame's GPU work, so the call is the frame's end as a flip packet is.
pub fn note_cpu_flip() {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    let next = after_flip(g.phase);
    if next != g.phase {
        g.phase = next;
        CV.notify_all();
    }
}

/// A CP write of `len` bytes at `a` (recorded or performed): while a frame
/// is recorded, the location's contents before the frame's first write.
/// The last CP writes (address, bytes, first word after it, queue thread,
/// when): a window for naming the writer of words a dispatch read wrong
/// (`recent_writes_near`).
static RECENT: parking_lot::Mutex<std::collections::VecDeque<(u64, u64, u32, String, std::time::Instant)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
const RECENT_MAX: usize = 4096;

/// The recent CP writes overlapping [a, a + len), newest last.
pub fn recent_writes_near(a: u64, len: u64) -> Vec<String> {
    let now = std::time::Instant::now();
    RECENT
        .lock()
        .iter()
        .filter(|w| w.0 < a + len && a < w.0 + w.1)
        .map(|w| format!("{:#x}+{} (first word then {:#x}) by {} {} ms ago", w.0, w.1, w.2, w.3, now.duration_since(w.4).as_millis()))
        .collect()
}

pub fn note_cp_write(a: u64, len: u64) {
    {
        let first = if len >= 4 && super::cp::guest_readable(a, 4) { unsafe { (::platform::guestspace::host(a as u64) as *const u32).read_unaligned() } } else { 0 };
        let name = std::thread::current().name().unwrap_or("?").to_string();
        let mut r = RECENT.lock();
        if r.len() >= RECENT_MAX {
            r.pop_front();
        }
        r.push_back((a, len, first, name, std::time::Instant::now()));
    }
    if !RECORDING.load(Ordering::Relaxed) {
        return;
    }
    if len > MAX_WRITE {
        UNRESTORED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut g = BEFORE.lock();
    let (list, seen) = &mut *g;
    if !seen.get_or_insert_with(Default::default).insert((a, len)) || !super::cp::guest_readable(a, len) {
        return;
    }
    list.push((a, read(a, len as usize)));
}

/// A wait at packet `at` on `label` about to block in an iteration: passes
/// if it was forced before or no CP write of the frame targets the label.
pub fn pass_wait(at: u64, label: u64) -> bool {
    if !replaying() {
        return false;
    }
    if FORCED.lock().iter().any(|f| f.0 == at) {
        PASSED_N.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if RESTORED.lock().as_ref().is_some_and(|r| r.contains(&(label & !7))) {
        return false;
    }
    CPU_N.fetch_add(1, Ordering::Relaxed);
    let mut g = CPU_PASSED.lock();
    if g.len() < 64 && !g.iter().any(|x| x.0 == at) {
        g.push((at, label));
    }
    true
}

/// A wait blocking in an iteration since `since`: passes after `WAIT_LIMIT`.
pub fn force_wait(at: u64, since: Instant, what: &str) -> bool {
    if !replaying() || since.elapsed() < WAIT_LIMIT {
        return false;
    }
    FORCED_N.fetch_add(1, Ordering::Relaxed);
    let mut g = FORCED.lock();
    if !g.iter().any(|f| f.0 == at) {
        g.push((at, what.to_string()));
    }
    true
}

fn read(a: u64, len: usize) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u8, len) }.to_vec()
}

/// Writes locations back, the earlier first-written last (their contents
/// stand where locations overlap).
fn write_back(list: &[(u64, Vec<u8>)]) {
    for (a, b) in list.iter().rev() {
        let n = b.len() as u64;
        super::precache::invalidate(*a, n);
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), *a as *mut u8, b.len()) };
        super::homes::cpu_written(*a, n);
    }
}

/// The command buffers' contents as (address, bytes): from the copies, or
/// as they are now.
fn buffers(frame: &[(u32, Vec<(u64, u32)>, Vec<Vec<u8>>)], now: bool) -> Vec<(u64, Vec<u8>)> {
    let mut v = Vec::new();
    for (_, bufs, copies) in frame {
        for (&(a, n), c) in bufs.iter().zip(copies) {
            if !c.is_empty() {
                v.push((a, if now { read(a, 4 * n as usize) } else { c.clone() }));
            }
        }
    }
    v
}

/// The dwords of the command buffers that differ from their copies (a few).
fn buffer_changes(rec: &[(u64, Vec<u8>)], now: &[(u64, Vec<u8>)]) -> (usize, Vec<String>) {
    let (mut n, mut first) = (0, Vec::new());
    for ((a, r), (_, c)) in rec.iter().zip(now) {
        for (k, (x, y)) in r.chunks_exact(4).zip(c.chunks_exact(4)).enumerate() {
            if x != y {
                n += 1;
                if first.len() < 8 {
                    let (x, y) = (u32::from_le_bytes(x.try_into().unwrap()), u32::from_le_bytes(y.try_into().unwrap()));
                    first.push(format!("{:#x} {x:#x}->{y:#x}", a + 4 * k as u64));
                }
            }
        }
    }
    (n, first)
}

fn set_phase(p: Phase) {
    ST.lock().phase = p;
    CV.notify_all();
}

/// Waits until `phase` holds a title submission.
fn wait_held(phase: Phase, limit: Duration) -> bool {
    let t0 = Instant::now();
    let mut g = ST.lock();
    while !(g.phase == phase && g.held > 0) {
        if t0.elapsed() > limit || super::shutting_down() {
            return false;
        }
        CV.wait_for(&mut g, Duration::from_millis(50));
    }
    true
}

fn wait_idle(limit: Duration) -> bool {
    let t0 = Instant::now();
    while !super::queues_idle() {
        if t0.elapsed() > limit || super::shutting_down() {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    true
}

/// Every queue completes its work, GPU work and deferred effects included.
fn quiesce(limit: Duration) -> bool {
    for q in super::queue_ids() {
        super::enqueue(q, Vec::new(), Some(Ctl::Finish));
    }
    wait_idle(limit)
}

fn to_queues(c: Ctl) {
    for q in super::queue_ids() {
        super::enqueue(q, Vec::new(), Some(c));
    }
}

#[derive(Clone, Copy)]
struct Sample {
    at: Instant,
    cycles: [u64; threadcpu::KINDS.len()],
    draws: u64,
    dispatches: u64,
    packets: u64,
    batch_ns: u64,
    forced: u64,
    passed: u64,
    cpu_passed: u64,
}

fn sample() -> Sample {
    Sample {
        at: Instant::now(),
        cycles: threadcpu::snapshot(),
        draws: super::cp::DRAWS.load(Ordering::Relaxed),
        dispatches: super::cp::DISPATCHES.load(Ordering::Relaxed),
        packets: super::cp::PACKETS.load(Ordering::Relaxed),
        batch_ns: super::exec::batch_ns(),
        forced: FORCED_N.load(Ordering::Relaxed),
        passed: PASSED_N.load(Ordering::Relaxed),
        cpu_passed: CPU_N.load(Ordering::Relaxed),
    }
}

/// One iteration's measurements.
struct Run {
    value: Option<u64>,
    wall_ms: f64,
    /// Thread CPU ms by kind (`threadcpu::KINDS`).
    cpu: [f64; threadcpu::KINDS.len()],
    commands: u64,
    /// GPU time in batches (profiled runs; 0 otherwise).
    gpu_ms: f64,
}

impl Run {
    fn cpu_all(&self) -> f64 {
        self.cpu.iter().sum()
    }
    fn us_per_command(&self) -> f64 {
        self.cpu_all() * 1000.0 / self.commands.max(1) as f64
    }
}

/// Arms a replay of `iterations` iterations (see the module documentation).
pub fn start(iterations: u32, ab: Option<(String, u64, u64)>, timeline: u32) -> Result<(), String> {
    if !super::exec::enabled() {
        return Err("GPU execution is off".into());
    }
    if let Some((name, _, _)) = &ab {
        if super::tune::value(name).is_none() {
            return Err(format!("unknown switch '{name}'"));
        }
    }
    {
        let mut g = ST.lock();
        if g.phase != Phase::Off || ACTIVE.load(Ordering::SeqCst) {
            return Err("a replay is in progress".into());
        }
        g.phase = Phase::Armed;
        g.frame.clear();
    }
    ACTIVE.store(true, Ordering::SeqCst);
    let r = crate::thread::spawn_host(
        "gpu-replay",
        1 << 20,
        Box::new(move || {
            crate::log::set_thread_name("gpu-replay");
            drive(iterations, ab, timeline.min(iterations));
            RECORDING.store(false, Ordering::SeqCst);
            REPLAYING.store(false, Ordering::SeqCst);
            set_phase(Phase::Off);
            ACTIVE.store(false, Ordering::SeqCst);
        }),
    );
    if let Err(e) = r {
        set_phase(Phase::Off);
        ACTIVE.store(false, Ordering::SeqCst);
        return Err(format!("no replay thread: {e}"));
    }
    Ok(())
}

/// Steps 1 and 2: a frame recorded between two idle points; false if none.
fn record() -> bool {
    for attempt in 1..=3 {
        if !wait_held(Phase::Start, Duration::from_secs(30)) {
            crate::warn!("replay: no flip (packet or CPU) followed by a submission within 30 s: stopped");
            return false;
        }
        if !quiesce(QUIET) {
            crate::warn!("replay: attempt {attempt}: the queues did not go idle within {} s while the title was held; trying the next frame", QUIET.as_secs());
            set_phase(Phase::Armed);
            continue;
        }
        if digest_enabled() {
            INPUT_REGS.lock().clear();
        }
        to_queues(Ctl::Save(0));
        {
            let mut g = BEFORE.lock();
            g.0.clear();
            g.1 = None;
        }
        UNRESTORED.store(0, Ordering::Relaxed);
        ST.lock().frame.clear();
        RECORDING.store(true, Ordering::SeqCst);
        set_phase(Phase::Recording);
        if !wait_held(Phase::End, Duration::from_secs(30)) {
            RECORDING.store(false, Ordering::SeqCst);
            crate::warn!("replay: the recorded frame did not end with a flip within 30 s: stopped");
            return false;
        }
        let quiet = quiesce(QUIET);
        RECORDING.store(false, Ordering::SeqCst);
        if quiet {
            return true;
        }
        crate::warn!("replay: attempt {attempt}: the recorded frame did not complete within {} s while the title was held; trying the next frame", QUIET.as_secs());
        set_phase(Phase::Armed);
    }
    crate::warn!("replay: no frame recorded in 3 attempts: stopped");
    false
}

fn drive(iterations: u32, ab: Option<(String, u64, u64)>, timeline: u32) {
    crate::info!("replay: armed for {iterations} iteration(s){}", ab.as_ref().map(|(n, a, b)| format!(", {n} alternating {a} / {b}")).unwrap_or_default());
    if !record() {
        return;
    }
    let frame = ST.lock().frame.clone();
    let before = std::mem::take(&mut BEFORE.lock().0);
    if digest_enabled() {
        let regs = INPUT_REGS.lock();
        let missing = frame.iter().filter(|(_, bufs, copies)| {
            bufs.len() != copies.len()
                || bufs.iter().zip(copies).any(|((_, size), bytes)| bytes.len() as u64 != u64::from(*size) * 4)
        }).count();
        crate::info!(
            "replay input digest v1: {:016x}; {} saved register states, {missing} submissions with missing buffer bytes, {} unrestored large CP writes; coverage partial (top-level PM4 and saved state)",
            input_fingerprint(&frame, &before, &regs),
            regs.len(),
            UNRESTORED.load(Ordering::Relaxed)
        );
    }
    let end: Vec<(u64, Vec<u8>)> = before.iter().map(|(a, b)| (*a, read(*a, b.len()))).collect();
    let bufs_rec = buffers(&frame, false);
    let bufs_end = buffers(&frame, true);
    let (changed, first) = buffer_changes(&bufs_rec, &bufs_end);
    if changed > 0 {
        crate::info!("replay: {changed} dwords of the frame's command buffers changed after their submission (restored for each iteration): {}", first.join(", "));
    }
    to_queues(Ctl::Save(1));
    let mut per_queue: Vec<(u32, usize, u64)> = Vec::new();
    for (q, bufs, _) in &frame {
        let dw: u64 = bufs.iter().map(|b| b.1 as u64).sum();
        match per_queue.iter_mut().find(|x| x.0 == *q) {
            Some(x) => {
                x.1 += 1;
                x.2 += dw;
            }
            None => per_queue.push((*q, 1, dw)),
        }
    }
    let queues: Vec<String> = per_queue.iter().map(|(q, n, dw)| format!("{} {n} ({} KiB)", if *q == super::GFX { "gfx".to_string() } else { format!("acb{q:#x}") }, dw * 4 >> 10)).collect();
    crate::info!(
        "replay: frame recorded at flip {}: {} submissions ({}); {} locations restored per iteration, {} larger CP writes not",
        super::FRAMES.load(Ordering::Relaxed),
        frame.len(),
        queues.join(", "),
        before.len(),
        UNRESTORED.load(Ordering::Relaxed)
    );
    let orig = ab.as_ref().and_then(|(n, _, _)| super::tune::value(n));
    FORCED.lock().clear();
    CPU_PASSED.lock().clear();
    *RESTORED.lock() = Some(before.iter().flat_map(|(a, b)| (*a & !7..*a + b.len() as u64).step_by(8)).collect());
    let mut runs: Vec<Run> = Vec::new();
    let mut pictures: Vec<u64> = Vec::new();
    let mut last_sig: Option<Vec<u8>> = None;
    let blocks = plan();
    let per_block = iterations;
    let iterations = per_block * blocks.len() as u32;
    let mut block_jumps = vec![0u32; blocks.len()];
    let mut block_dark = vec![0u32; blocks.len()];
    // Programs translated per block from its 11th iteration on, by read_order [off, on], and the
    // block's own setting (`tune read_order`; diagnosis, sports/mw4-faultb).
    let ro_now = || rdna::translate::READ_ORDER_TRANSLATED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let mut ro_at = vec![[0u64; 2]; blocks.len()];
    let mut ro_end = vec![[0u64; 2]; blocks.len()];
    let mut ro_set = vec![false; blocks.len()];
    let mut jump_pictures = 0u32;
    let mut put_back: Vec<(String, u64)> = Vec::new();
    if picture_enabled() {
        match crate::hle::libs::videoout::shown_picture(Some("replay-0")) {
            Ok((h, w, hh, sig)) => {
                crate::info!("replay picture 0 (as recorded): {h:016x} ({w}x{hh})");
                pictures.push(h);
                last_sig = Some(sig);
            }
            Err(e) => crate::warn!("replay picture 0: {e}"),
        }
    }
    super::shaders::prep_memo_clear();
    REPLAYING.store(true, Ordering::SeqCst);
    for i in 0..iterations {
        let block = (i / per_block) as usize;
        if i % per_block == 10 {
            ro_at[block] = ro_now();
        }
        if block > 0 && i % per_block == 0 {
            ro_end[block - 1] = ro_now();
        }
        if blocks.len() > 1 && i % per_block == 0 {
            for (n, v) in put_back.drain(..) {
                super::tune::set(&n, v);
            }
            for (n, v) in &blocks[block] {
                if let Some(old) = super::tune::value(n) {
                    put_back.push((n.clone(), old));
                }
                super::tune::set(n, *v);
            }
            let s: Vec<String> = blocks[block].iter().map(|(n, v)| format!("{n}={v}")).collect();
            crate::info!("replay plan block {}: {} from iteration {}", block + 1, if s.is_empty() { "as is".to_string() } else { s.join(" + ") }, i + 1);
        }
        if i % per_block == 0 {
            ro_set[block] = super::tune::read_order();
        }
        let value = ab.as_ref().map(|(name, a, b)| {
            let v = if i % 2 == 0 { *a } else { *b };
            super::tune::set(name, v);
            v
        });
        write_back(&bufs_rec);
        write_back(&before);
        to_queues(Ctl::Restore(0));
        if timeline > 0 && i == iterations - timeline {
            if let Err(e) = super::timeline::start(timeline) {
                crate::warn!("replay: no timeline ({e})");
            }
        }
        #[cfg(gpu_vulkan)]
        if digest_enabled() {
            super::vk::defer::digest::begin_iteration();
        }
        if digest_enabled() {
            super::replay_guest::begin();
        }
        super::replay_hash::begin_iteration(i + 1);
        super::exec::serial_frame_begin();
        if i == 0 {
            super::replay_hash::access_begin();
        }
        let s0 = sample();
        for (q, bufs, _) in &frame {
            super::enqueue(*q, bufs.clone(), None);
        }
        let done = quiesce(Duration::from_secs(60));
        super::replay_hash::end_iteration();
        super::replay_hash::access_end();
        let s1 = sample();
        if digest_enabled() {
            super::replay_guest::end(i + 1, done, i + 1 == iterations);
        }
        #[cfg(gpu_vulkan)]
        if digest_enabled() {
            super::vk::defer::digest::end_iteration(i + 1, done);
        }
        // An iteration's end is a flip to the timeline (it ends after the last).
        super::timeline::flipped(i as u64 + 1);
        if !done {
            crate::warn!("replay: iteration {} did not complete within 60 s: stopped", i + 1);
            // Waits still pass after WAIT_LIMIT while the queues drain.
            wait_idle(Duration::from_secs(60));
            break;
        }
        let mut cpu = [0.0; threadcpu::KINDS.len()];
        for (k, c) in cpu.iter_mut().enumerate() {
            *c = threadcpu::ms(s1.cycles[k].saturating_sub(s0.cycles[k]));
        }
        let draws = s1.draws - s0.draws;
        let dispatches = s1.dispatches - s0.dispatches;
        let gpu = s1.batch_ns - s0.batch_ns;
        let r = Run { value, wall_ms: (s1.at - s0.at).as_secs_f64() * 1000.0, cpu, commands: draws + dispatches, gpu_ms: gpu as f64 / 1e6 };
        let kinds: Vec<String> = threadcpu::KINDS.iter().zip(&r.cpu).map(|(k, c)| format!("{k} {c:.1}")).collect();
        crate::info!(
            "replay {}/{iterations}{}: {:.1} ms; thread CPU ms {} (all {:.1}; {:.2} us per command); {draws} draws, {dispatches} dispatches, {} packets{}{}",
            i + 1,
            value.map(|v| format!(" ({}={v})", ab.as_ref().unwrap().0)).unwrap_or_default(),
            r.wall_ms,
            kinds.join(", "),
            r.cpu_all(),
            r.us_per_command(),
            s1.packets - s0.packets,
            if gpu > 0 { format!("; GPU in batches {:.1} ms", gpu as f64 / 1e6) } else { String::new() },
            format!("; waits passed on CPU-written labels {}, forced {}, passed as forced before {}", s1.cpu_passed - s0.cpu_passed, s1.forced - s0.forced, s1.passed - s0.passed)
        );
        runs.push(r);
        if picture_enabled() {
            let name = format!("replay-{}", i + 1);
            match crate::hle::libs::videoout::shown_picture(None) {
                Ok((h, w, hh, sig)) => {
                    let new = !pictures.contains(&h);
                    let changed = last_sig.as_ref().map_or(0, |l| l.iter().zip(&sig).filter(|(a, b)| a.abs_diff(**b) > JUMP_LUMA).count());
                    let mean = sig_mean(&sig);
                    let dark = mean < DARK_LUMA;
                    let was_dark = last_sig.as_ref().is_some_and(|l| sig_mean(l) < DARK_LUMA);
                    let counted = i % per_block >= 10;
                    let jump = changed >= JUMP_BLOCKS && counted && !dark && !was_dark;
                    if jump {
                        block_jumps[block] += 1;
                    }
                    if dark && counted {
                        block_dark[block] += 1;
                    }
                    // The jump catcher (`tune hash_draws` 2): good iterations set each draw's value,
                    // the first counted jump names the draw whose inputs differ.
                    super::replay_hash::picture(i + 1, jump);
                    // The jump catcher by output (`tune hash_draws` 3).
                    super::replay_points::picture(i + 1, jump, &sig, last_sig.as_deref());
                    if (jump || (dark && !was_dark && counted)) && jump_pictures < 16 {
                        jump_pictures += 1;
                        let _ = crate::hle::libs::videoout::shown_picture(Some(&format!("jump-{}", i + 1)));
                    } else if blocks.len() == 1 && new && (pictures.len() < 8 || i + 10 >= iterations) {
                        let _ = crate::hle::libs::videoout::shown_picture(Some(&name));
                    }
                    last_sig = Some(sig);
                    crate::info!("replay picture {}: {h:016x} ({w}x{hh}){}; mean luma {mean}, {changed} coarse blocks changed{}{}", i + 1, if new { " NEW" } else { "" }, if jump { " JUMP" } else { "" }, if dark { " DARK" } else { "" });
                    if new {
                        pictures.push(h);
                    }
                }
                Err(e) => crate::warn!("replay picture {}: {e}", i + 1),
            }
        }
    }
    if let Some(last) = ro_end.last_mut() {
        *last = ro_now();
    }
    for (n, v) in put_back.drain(..) {
        super::tune::set(&n, v);
    }
    for b in 0..blocks.len() {
        let d = |k: usize| ro_end[b][k].saturating_sub(ro_at[b][k]);
        let (own, other) = if ro_set[b] { (d(1), d(0)) } else { (d(0), d(1)) };
        crate::info!("replay plan block {}: read_order {}: programs translated after iteration 10: {own} with it, {other} with the other setting{}", b + 1, ro_set[b] as u8, if other > 0 { " (the block does not count)" } else { "" });
    }
    let fb = super::exec::FE2_CPU_BYTES.each_ref().map(|c| c.load(Ordering::Relaxed));
    crate::info!("replay: fe2_cpu_bytes uploads (all blocks): {} pages compared with their shadow, {} dwords sent of them, {} pages sent whole the first time, {} whole past the shadows' limit", fb[0], fb[1], fb[2], fb[3]);
    if picture_enabled() {
        for (b, set) in blocks.iter().enumerate() {
            let s: Vec<String> = set.iter().map(|(n, v)| format!("{n}={v}")).collect();
            crate::info!("replay plan block {}: {}: {} jumps in giant pieces, {} all-dark pictures in iterations 11-{per_block} of the block", b + 1, if s.is_empty() { "as is".to_string() } else { s.join(" + ") }, block_jumps[b], block_dark[b]);
        }
        crate::info!("replay pictures: {} distinct over {} iterations and the recorded frame", pictures.len(), runs.len());
    }
    REPLAYING.store(false, Ordering::SeqCst);
    super::replay_hash::report(runs.len() as u32);
    super::replay_points::report();
    // The title's view as at the hold.
    write_back(&bufs_end);
    write_back(&end);
    to_queues(Ctl::Restore(1));
    wait_idle(QUIET);
    if let (Some((name, _, _)), Some(v)) = (&ab, orig) {
        super::tune::set(name, v);
    }
    for (at, what) in FORCED.lock().iter() {
        crate::info!("replay: forced wait at packet {at:#x}: {what}");
    }
    let cpu: Vec<String> = CPU_PASSED.lock().iter().map(|(at, l)| format!("{l:#x} (packet {at:#x})")).collect();
    if !cpu.is_empty() {
        crate::info!("replay: waits passed on labels no CP write of the frame targets: {}", cpu.join(", "));
    }
    *RESTORED.lock() = None;
    summary(&runs, ab.as_ref().map(|x| x.0.as_str()));
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Medians per value, without each value's first iteration when it has more.
fn summary(runs: &[Run], name: Option<&str>) {
    let mut values: Vec<Option<u64>> = Vec::new();
    for r in runs {
        if !values.contains(&r.value) {
            values.push(r.value);
        }
    }
    let mut medians: Vec<(Option<u64>, f64, f64, f64)> = Vec::new();
    for v in &values {
        let all: Vec<&Run> = runs.iter().filter(|r| r.value == *v).collect();
        let used: Vec<&Run> = if all.len() > 1 { all[1..].to_vec() } else { all.clone() };
        let wall = median(used.iter().map(|r| r.wall_ms).collect());
        let cpu: Vec<String> = threadcpu::KINDS.iter().enumerate().map(|(k, kind)| format!("{kind} {:.1}", median(used.iter().map(|r| r.cpu[k]).collect()))).collect();
        let us = median(used.iter().map(|r| r.us_per_command()).collect());
        let gpu = median(used.iter().map(|r| r.gpu_ms).collect());
        let label = match (name, v) {
            (Some(n), Some(x)) => format!("{n}={x}"),
            _ => "frame".to_string(),
        };
        crate::info!(
            "replay summary {label}: median of {} iteration(s): {wall:.1} ms (min {:.1}, max {:.1}); thread CPU ms {} (all {:.1}); {us:.2} us per command{}",
            used.len(),
            used.iter().map(|r| r.wall_ms).fold(f64::MAX, f64::min),
            used.iter().map(|r| r.wall_ms).fold(0.0, f64::max),
            cpu.join(", "),
            median(used.iter().map(|r| r.cpu_all()).collect()),
            if gpu > 0.0 { format!("; GPU in batches {gpu:.1} ms") } else { String::new() }
        );
        medians.push((*v, wall, us, gpu));
    }
    if let (Some(n), [a, b]) = (name, medians.as_slice()) {
        crate::info!(
            "replay summary {n}: {}/{}: wall {:.3}, CPU per command {:.3}{}",
            b.0.unwrap_or(0),
            a.0.unwrap_or(0),
            b.1 / a.1.max(1e-9),
            b.2 / a.2.max(1e-9),
            if a.3 > 0.0 { format!(", GPU in batches {:.3}", b.3 / a.3) } else { String::new() }
        );
    }
}
