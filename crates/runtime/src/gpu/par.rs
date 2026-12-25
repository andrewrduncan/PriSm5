//! Parallel recording of synchronization-free runs (STATUS: Next steps 1,
//! parallel recording).
//!
//! A long run of commands without synchronization packets between them is
//! split at command boundaries into chunks. (The graphics queue's runs also
//! hold the title's GPU timestamps, label waits that held when the run was
//! planned and multi-draws, `Cp::run_pass`, `Cp::run_multi`: none of them
//! orders later commands after earlier ones on the hardware.) The main command processor
//! executes the first chunk itself; the others form a queue (`Run`) that the
//! workers take in program order: a worker is a command processor of its own
//! (`Cp`, started from a copy of the register state at the chunk's start)
//! whose executor is deferred (`Exec::deferred`): it records the chunk's
//! draws and dispatches with the same code into batches that it closes, then
//! waits for the chunk's turn, submits them, posts the state at the chunk's
//! end and takes the next chunk not taken. The main command processor gives
//! a chunk its turn once its own work before the chunk went to the GPU
//! (`Cp::par_collect`) and continues with the state at the chunk's end; a
//! chunk that ran to its end passes the turn to the next itself, so the GPU
//! starts on a run while its later chunks are still being recorded (`tune
//! par_split`: chunks per recorder). A command the worker cannot record
//! without flushing or waiting for its own unsubmitted work stops the chunk
//! there; the main command processor executes the rest of that chunk itself
//! and then gives the next chunk its turn. (Long runs through the title's
//! GPU-side synchronization, `tune long_runs`, chained, parked and sealed
//! work and runs past label waits were level and are removed: FINDINGS.md
//! 2026-11-01.) Inside a stretch the graphics command processor records past
//! a label wait, runs are held (`Run::held`, `tune held_runs`, since
//! 2026-11-13): the workers post each chunk once recorded and keep its
//! batches until the stretch settles, when the command processor submits
//! them in program order (`Cp::held_collect`, `Cp::held_commit`).

use super::cp::{ChunkState, Cp};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Whole synchronization-free graphics runs on workers, including their first chunk.
/// Experimental and incorrect: reviewer saw flicker, green geometry and black pops.
/// Keep off; whole-run resource/state handoff needs investigation before another A/B.
pub fn whole_run() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PAR_WHOLE_RUN").ok().as_deref() == Some("1"))
}
pub static WHOLE_RUNS: AtomicU64 = AtomicU64::new(0);
pub static WHOLE_COMMANDS: AtomicU64 = AtomicU64::new(0);

/// Chunk workers wanted (`tune par`; 0: runs are recorded by the command
/// processor alone). By default half the logical CPUs, 2 to 8: on 24 logical
/// CPUs 6, 7 and 8 workers recorded +2.0%, +2.2% and +2.4% against 5
/// (FINDINGS.md 2026-10-14) and 12 no more than 8; on 8 logical CPUs 4
/// workers +6% against 2 and 8 none more (2026-10-21, with the title's idle
/// job workers asleep: a third was for CPUs shared with their polling).
pub fn workers() -> usize {
    if super::nan_probe::early_on() { return 0; }
    match super::tune::par() {
        1000 => {
            static AUTO: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *AUTO.get_or_init(|| super::prio::logical_cpus().map_or(5, |n| (n / 2).clamp(2, 8)))
        }
        v => (v as usize).min(16),
    }
}

/// The fewest commands a graphics run is split at (`tune par_min`; 0:
/// automatic): 64 with eight workers or more, else 128. On 24 logical CPUs
/// 64 against 128 gave +1.6% flips/s at +5.4% CPU per command (more, smaller
/// chunks; FINDINGS.md 2026-10-16): worth it while CPUs are spare, a loss
/// once they are not.
/// The shortest run split into parallel chunks whatever `par_min` and
/// `par_min_compute` say (`tune par_floor`, default 48).
pub fn floor() -> usize {
    super::tune::par_floor().max(2) as usize
}

pub fn min_run() -> usize {
    match super::tune::par_min() {
        0 => {
            if workers() >= 8 {
                64
            } else {
                128
            }
        }
        v => v as usize,
    }
}

/// The fewest commands a graphics run is split at (`min_run` and `floor`). With `tune par_min`
/// 0 (automatic) and eight workers or more it follows the bottleneck: 32 while the GPU is busy
/// under 70% of the frames (`hitch::gpu_busy_share`: the command processors leave it waiting;
/// TowerL Top x1.013 against 64, its CP 14.5 against 15.1 ms a flip), the 64 again once it is
/// busy over 85% (where the GPU limits, the more chunks' seams cost it: x0.98 at the swamp;
/// FINDINGS.md 2026-11-13).
pub fn graphics_min() -> usize {
    let fixed = min_run().max(floor());
    if super::tune::par_min() != 0 || workers() < 8 {
        return fixed;
    }
    static CP_LIMITED: AtomicBool = AtomicBool::new(false);
    let share = super::hitch::gpu_busy_share();
    let was = CP_LIMITED.load(Ordering::Relaxed);
    let limited = if share < 0.70 {
        true
    } else if share > 0.85 {
        false
    } else {
        was
    };
    if limited != was {
        CP_LIMITED.store(limited, Ordering::Relaxed);
        MIN_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }
    if limited {
        MIN_LOW.fetch_add(1, Ordering::Relaxed);
        32.min(fixed)
    } else {
        MIN_HIGH.fetch_add(1, Ordering::Relaxed);
        fixed
    }
}

/// `graphics_min`'s answers: [32 (the GPU waiting), the fixed threshold, switches between them].
static MIN_LOW: AtomicU64 = AtomicU64::new(0);
static MIN_HIGH: AtomicU64 = AtomicU64::new(0);
static MIN_SWITCHES: AtomicU64 = AtomicU64::new(0);

/// Chunks per recorder (the main command processor and each worker) a run
/// is split into (`tune par_split`; 1: one each, all submitted when the
/// main command processor's own chunk is done).
pub fn split() -> usize {
    (super::tune::par_split() as usize).clamp(1, 16)
}

/// The chunks a run is split into at most, the command processor's among them: `tune par_steal`'s
/// for a graphics run, else `split` for each of the `k` workers and it.
pub fn most_chunks(k: usize, compute: bool) -> usize {
    most_of(k, compute, super::tune::par_steal() as usize, split())
}

fn most_of(k: usize, compute: bool, steal: usize, split: usize) -> usize {
    if compute || steal == 0 { (k + 1) * split } else { steal.min(64).max(k) + 1 }
}

/// The main command processor's chunk relative to one of the workers' `m`: with more chunks than
/// workers (`tune par_steal`) its part of the run stays what it is with one chunk each.
pub fn main_weight_of(m: usize, compute: bool) -> f64 {
    let more = if compute || super::tune::par_steal() == 0 { 1.0 } else { (m as f64 / workers().max(1) as f64).max(1.0) };
    main_weight() * more
}

/// The main command processor's chunk relative to a worker's.
pub fn main_weight() -> f64 {
    let fixed = super::tune::par_weight();
    if fixed > 0 {
        fixed.min(4000) as f64 / 1000.0
    } else {
        1.0
    }
}

/// When a run's chunks were recorded, against what the split expected of each: which chunk ends
/// last, and whether it began late or took long.
#[derive(Default)]
pub struct Laps {
    /// What the split went by (0 measured costs, 1 draws, 2 commands) and each chunk's share of it.
    by: usize,
    est: Vec<f64>,
    /// The chunks recorded so far, and when the command processor was through with its own part.
    got: Mutex<(Vec<Lap>, Option<u64>)>,
}

/// A chunk recorded: from and to (ns since the run was planned), what was expected of it, its
/// dearest command's share of its commands' time and whether that was its first.
#[derive(Clone, Copy)]
struct Lap {
    from: u64,
    to: u64,
    est: f64,
    dearest: f64,
    first: bool,
}

/// By what the split went by, held runs after the others: [runs, chunks, mean start, the last
/// chunk's start, mean length, its length, the length expected of it, mean end, its end, the
/// command processor's own part done, that before the last chunk's end by, its dearest command's
/// time, that being its first command (runs)] (ns, summed over the runs).
static LATE: Mutex<[[f64; 13]; 6]> = Mutex::new([[0.0; 13]; 6]);

/// `LATE`'s values of one run.
fn late_chunk(laps: &[Lap], main: Option<u64>) -> Option<[f64; 13]> {
    let last = laps.iter().max_by_key(|l| l.to)?;
    let n = laps.len() as f64;
    let mean = |f: &dyn Fn(&Lap) -> f64| laps.iter().map(f).sum::<f64>() / n;
    let len = |l: &Lap| (l.to - l.from) as f64;
    let (est, mean_len) = (mean(&|l| l.est), mean(&len));
    Some([
        1.0,
        n,
        mean(&|l| l.from as f64),
        last.from as f64,
        mean_len,
        len(last),
        if est > 0.0 { mean_len * last.est / est } else { mean_len },
        mean(&|l| l.to as f64),
        last.to as f64,
        main.unwrap_or(0) as f64,
        main.map_or(0.0, |m| last.to.saturating_sub(m) as f64),
        last.dearest * len(last),
        last.first as u64 as f64,
    ])
}

impl Laps {
    pub fn new((by, est): (usize, Vec<f64>)) -> Laps {
        Laps { by, est, got: Default::default() }
    }

    fn main_done(&self, at: u64, held: bool) {
        let mut g = self.got.lock();
        if g.1.is_none() {
            g.1 = Some(at);
            self.count(&g, held);
        }
    }

    fn chunk(&self, i: usize, from: u64, to: u64, costs: &[u32], held: bool) {
        let Some(&est) = self.est.get(i) else { return };
        let sum: u64 = costs.iter().map(|&c| c as u64).sum();
        let (at, &most) = costs.iter().enumerate().max_by_key(|c| c.1).unwrap_or((0, &0));
        let mut g = self.got.lock();
        g.0.push(Lap { from, to, est, dearest: most as f64 / sum.max(1) as f64, first: at == 0 });
        self.count(&g, held);
    }

    /// Counted once all is known (a held run's own part has no end of its own).
    fn count(&self, g: &(Vec<Lap>, Option<u64>), held: bool) {
        if g.0.len() != self.est.len() || (g.1.is_none() && !held) {
            return;
        }
        if let Some(v) = late_chunk(&g.0, g.1.filter(|_| !held)) {
            let mut l = LATE.lock();
            for (a, b) in l[self.by.min(2) + 3 * held as usize].iter_mut().zip(v) {
                *a += b;
            }
        }
    }
}

fn late_line() -> String {
    let names = ["split at measured costs", "split by draws", "split by commands", "held, at measured costs", "held, by draws", "held, by commands"];
    let l = *LATE.lock();
    let mut s = String::new();
    for (name, v) in names.iter().zip(l.iter()).filter(|(_, v)| v[0] > 0.0) {
        let us = |k: usize| v[k] / v[0] / 1e3;
        s.push_str(&format!(
            "    the chunk that ends last, {name}: {} runs of {:.1} chunks, {:.1} ms from the mean chunk's end to its end in all; a run: it began {:.0} us after the plan (mean {:.0}), took {:.0} us (mean {:.0}, expected of it {:.0}), ended at {:.0} (mean {:.0}); its dearest command {:.0} us (its first in {:.0}%); the command processor's own part done at {:.0}, before that end by {:.0}\n",
            v[0],
            v[1] / v[0],
            (v[8] - v[7]) / 1e6,
            us(3),
            us(2),
            us(5),
            us(4),
            us(6),
            us(8),
            us(7),
            us(11),
            100.0 * v[12] / v[0],
            us(9),
            us(10)
        ));
    }
    s
}

/// A place in a command stream: a packet's address and, of a multi-draw packet, one of its draws.
pub type Place = (u64, u32);

/// A chunk as its worker left it.
pub struct Done {
    /// Where it stopped (None: it ran to its end).
    pub stopped: Option<Place>,
    /// The command-processor state where it stopped or ended.
    pub state: ChunkState,
    /// The sequence of its last batch (None: it submitted none).
    pub last: Option<u64>,
    /// Why it stopped ("" when it ran to its end).
    pub why: &'static str,
    /// The image whose overwrite stopped it (`tune cp_classes`; else 0).
    pub image: u64,
    /// TSC cycles each command recorded took, in order (`tune par_cost`;
    /// the first one with the chunk's setup).
    pub costs: Vec<u32>,
    /// What its batches write (`DS_RUN_PROBE` only).
    pub writes: super::ranges::Ranges,
    /// A held run's chunk (`Run::held`): its record (None: failed, its batches dropped), and
    /// the worker whose executor keeps its batches (`Pool::get`).
    pub held: Option<Box<super::exec::HeldChunk>>,
    pub worker: usize,
}

struct Posted {
    done: Done,
    /// Taken under the result lock just before storing the result, during a CPU profile.
    #[cfg(gpu_metal)]
    at: Option<std::time::Instant>,
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy, Default)]
struct CollectProfile {
    ready: u64,
    unposted: u64,
    before_post_ns: u64,
    after_post_ns: u64,
    take_ns: u64,
    missing_stamp: u64,
}

#[cfg(gpu_metal)]
static COLLECT_PROFILE: Mutex<[CollectProfile; 2]> = Mutex::new([CollectProfile {
    ready: 0,
    unposted: 0,
    before_post_ns: 0,
    after_post_ns: 0,
    take_ns: 0,
    missing_stamp: 0,
}; 2]);

/// The chunks of a parallel run that the workers record (all but the main
/// command processor's), in program order.
pub struct Run {
    /// Chunk i: its start state (taken by the worker that records it), its
    /// first packet and the packet after it.
    chunks: Vec<(Mutex<Option<Box<ChunkState>>>, Place, Place)>,
    /// The next chunk not taken.
    next: AtomicUsize,
    /// Chunks whose turn came: chunk i submits once this exceeds i.
    turn: AtomicUsize,
    /// Chunks posted (in order: chunk i's once this exceeds i).
    posted: AtomicUsize,
    results: Mutex<Vec<Option<Posted>>>,
    cancelled: AtomicBool,
    /// Workers started on the run that have not left it.
    active: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    /// When the run was planned (the workers' start latency).
    born: std::time::Instant,
    /// The workers time each command (`tune par_cost`).
    pub timed: bool,
    /// Front end 2: the command processor's view when it planned the run
    /// (`fe2::gfx_views`; NO_VIEW: the epoch now).
    pub fe2_view: u32,
    /// Front end 2: the run's id for uploads its parts share (`Exec::
    /// fe2_share`): the main command processor's own part before the
    /// workers' chunks is part 0, chunk i part i + 1.
    pub id: u64,
    /// The label waits the run holds (their packets' addresses, ascending):
    /// they held in guest memory when it was planned (`Cp::run_pass`), or
    /// on a label write earlier in the run (`Cp::compute_pass`).
    pub passed_waits: std::sync::Arc<[u64]>,
    /// The CP writes the run holds (`Cp::compute_pass`): packet address,
    /// guest address, bytes.
    pub cp_writes: std::sync::Arc<[(u64, u64, u64)]>,
    /// The graphics queue's handshake census: the run's segment
    /// (`gpu::hscensus`; 0: not counted).
    pub hs_seg: u64,
    /// Planned inside a stretch recorded past a label wait (`tune held_runs`): its workers
    /// record each chunk held (`Exec::held_chunk_begin`) and post it as recorded without
    /// waiting for a turn, its batches left in their executors until the stretch settles
    /// (`Cp::held_collect`, `Cp::held_commit`); `id` is the stretch's share and chunk i its
    /// part `part_base` + i + 1. `held_writes` and `held_keys`: what the held work before it
    /// writes and the images that work notes (a chunk's CPU read or use of one stops it).
    pub held: bool,
    pub part_base: u32,
    pub held_writes: Arc<super::ranges::Ranges>,
    pub held_keys: Arc<std::collections::HashMap<super::images::ImageKey, u8>>,
    /// The blocks that work filled, metadata of no image known then (`Exec::held_filled`).
    pub held_fills: Arc<[(u64, u64)]>,
    /// What the run's parts submitted so far write (the main command processor's batches and the
    /// chunks, in program order): a chunk's uploads are checked against them at its turn
    /// (`commit`).
    pub writes: Arc<Mutex<super::ranges::Ranges>>,
    /// Diagnosis (`gpu::parstale`): the same by program.
    pub stale_writes: Mutex<Vec<super::parstale::Write>>,
    /// A held run's chunks recorded (posted in any order: `collect_held`).
    recorded: Vec<AtomicBool>,
    /// Its steps wake the thread they are for (`tune par_wake`, as it was when the run was
    /// made): chunk i's worker sleeps on `gates[i]`, moved when its turn comes or the run is
    /// cancelled, the command processor on `main_gate`, moved when a chunk it has to act on is
    /// posted. (Through the condition variable every post and every turn woke all the run's
    /// sleepers, each behind the one before it on the run's lock: the worker whose turn it was
    /// woke last as often as first, and the command processor once a chunk.)
    direct: bool,
    gates: Vec<AtomicU32>,
    main_gate: AtomicU32,
    /// When each chunk was recorded, against what the split expected.
    pub laps: Laps,
    /// More chunks than workers (`tune par_steal`, as it was when the run was made): a worker
    /// leaves a chunk recorded before its turn and takes the next (`take_chunks`).
    pub steal: bool,
    /// When the last turn was given (ns since `born`; `tune par_steal`: how long it waited for a
    /// worker busy with a later chunk).
    turn_at: AtomicU64,
}

/// Sleeps while `word` is `seen` (at most `ms`): false when the time ran out.
fn sleep_on(word: &AtomicU32, seen: u32, ms: u32) -> bool {
    unsafe { crate::platform::os::Win32::System::Threading::WaitOnAddress(word as *const AtomicU32 as *const core::ffi::c_void, &seen as *const u32 as *const core::ffi::c_void, 4, ms) != 0 }
}

/// Moves `word` and wakes its sleepers (`sleep_on`).
fn wake_on(word: &AtomicU32) {
    word.fetch_add(1, Ordering::AcqRel);
    unsafe { crate::platform::os::Win32::System::Threading::WakeByAddressAll(word as *const AtomicU32 as *const core::ffi::c_void) };
}

/// The graphics queue's parallel run last handed to its workers (`announce`).
static ANNOUNCED: Mutex<std::sync::Weak<Run>> = Mutex::new(std::sync::Weak::new());

/// The graphics queue's command processor handed `run` to its workers: `parts_due` answers
/// for it until the next one.
pub fn announce(run: &Arc<Run>) {
    *ANNOUNCED.lock() = Arc::downgrade(run);
}

/// Whether the graphics queue's parallel run has chunks not posted yet: their batches are
/// about to be handed to the submission thread (`tune submit_hold_run`). Not a held run's:
/// its batches wait for their stretch.
pub fn parts_due() -> bool {
    let Some(run) = ANNOUNCED.lock().upgrade() else { return false };
    !run.held && !run.cancelled.load(Ordering::Acquire) && run.posted.load(Ordering::Acquire) < run.chunks.len()
}

/// Run ids (`Run::id`; 0: none).
static RUN_IDS: AtomicU64 = AtomicU64::new(1);

/// A new id in the runs' space (`Run::id`): a stretch's share of front end 2's uploads
/// (`Cp::past_wait_start`, `tune held_runs`).
pub fn new_run_id() -> u64 {
    RUN_IDS.fetch_add(1, Ordering::Relaxed)
}

impl Run {
    /// The run of `chunks` ([start state, first packet, end]).
    pub fn new(chunks: Vec<(Box<ChunkState>, Place, Place)>) -> Run {
        let n = chunks.len();
        Run {
            chunks: chunks.into_iter().map(|(s, a, b)| (Mutex::new(Some(s)), a, b)).collect(),
            next: AtomicUsize::new(0),
            turn: AtomicUsize::new(0),
            posted: AtomicUsize::new(0),
            results: Mutex::new((0..n).map(|_| None).collect()),
            cancelled: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            born: std::time::Instant::now(),
            timed: false,
            fe2_view: super::fe2::NO_VIEW,
            id: RUN_IDS.fetch_add(1, Ordering::Relaxed),
            passed_waits: std::sync::Arc::from(Vec::new()),
            cp_writes: std::sync::Arc::from(Vec::new()),
            hs_seg: 0,
            held: false,
            part_base: 0,
            held_writes: Arc::new(super::ranges::Ranges::new()),
            held_keys: Arc::new(std::collections::HashMap::new()),
            held_fills: Arc::from([]),
            writes: Default::default(),
            stale_writes: Default::default(),
            recorded: (0..n).map(|_| AtomicBool::new(false)).collect(),
            direct: super::tune::par_wake(),
            gates: (0..n).map(|_| AtomicU32::new(0)).collect(),
            main_gate: AtomicU32::new(0),
            laps: Laps::default(),
            steal: false,
            turn_at: AtomicU64::new(0),
        }
    }

    /// The command processor's sleep until `ready` (`direct`): a wait of more than 3 s is
    /// reported by `stuck`, once.
    fn main_sleep(&self, ready: impl Fn() -> bool, stuck: impl Fn()) {
        let t = std::time::Instant::now();
        let mut logged = false;
        loop {
            let seen = self.main_gate.load(Ordering::Acquire);
            if ready() {
                return;
            }
            sleep_on(&self.main_gate, seen, 3000);
            if !logged && t.elapsed() > std::time::Duration::from_secs(3) && !ready() {
                logged = true;
                stuck();
            }
        }
    }

    /// Waits for chunk `i` of a held run to be recorded (`Run::held`): it and how long the
    /// wait took (ns).
    pub fn collect_held(&self, i: usize) -> (Done, u64) {
        let ready = || self.recorded[i].load(Ordering::Acquire);
        self.collect_result(i, ready, || {
            crate::warn!(
                "gpu: waiting > 3 s for chunk {i} of a held run of {} chunks: taken {}, workers on it {}, cancelled {}",
                self.chunks.len(),
                self.next.load(Ordering::Acquire),
                self.active.load(Ordering::Acquire),
                self.cancelled.load(Ordering::Acquire)
            );
        })
    }

    fn collect_result(&self, i: usize, ready: impl Fn() -> bool, stuck: impl Fn()) -> (Done, u64) {
        #[cfg(gpu_metal)]
        let sampled = super::cpu_profile::active().then(std::time::Instant::now);
        let ns = if ready() {
            0
        } else {
            let t = std::time::Instant::now();
            let mut spins = 0;
            let limit = super::tune::par_spins();
            while spins < limit && !ready() {
                std::hint::spin_loop();
                spins += 1;
            }
            if self.direct {
                self.main_sleep(ready, stuck);
            } else {
                let mut g = self.lock.lock();
                let mut logged = false;
                while !ready() {
                    if self.cv.wait_for(&mut g, std::time::Duration::from_secs(3)).timed_out() && !logged && !ready() {
                        logged = true;
                        stuck();
                    }
                }
            }
            t.elapsed().as_nanos() as u64
        };
        #[cfg(gpu_metal)]
        let observed = sampled.map(|_| std::time::Instant::now());
        WAIT_NS.fetch_add(ns, Ordering::Relaxed);
        let result = self.results.lock()[i].take().expect("parallel chunk collected twice");
        #[cfg(gpu_metal)]
        if let Some((start, observed)) = sampled.zip(observed).filter(|_| super::cpu_profile::active()) {
            let take_ns = observed.elapsed().as_nanos() as u64;
            let mut profile = COLLECT_PROFILE.lock();
            let sample = &mut profile[usize::from(self.held)];
            sample.take_ns += take_ns;
            if ns == 0 {
                sample.ready += 1;
            } else {
                sample.unposted += 1;
                if let Some(at) = result.at {
                    // The worker may have stored the result before collection began.
                    let at = at.clamp(start, observed);
                    sample.before_post_ns += (at - start).as_nanos() as u64;
                    sample.after_post_ns += (observed - at).as_nanos() as u64;
                } else {
                    sample.missing_stamp += 1;
                }
            }
        }
        (result.done, ns)
    }

    fn post_result(&self, i: usize, done: Done) {
        let mut results = self.results.lock();
        results[i] = Some(Posted {
            done,
            #[cfg(gpu_metal)]
            at: super::cpu_profile::pending().then(std::time::Instant::now),
        });
    }

    fn notify(&self) {
        let _g = self.lock.lock();
        self.cv.notify_all();
    }

    /// Waits until `ready` holds (spinning briefly first: the chunks of a run
    /// are handed over within microseconds of each other); how long (ns).
    fn wait_until(&self, i: usize, ready: impl Fn() -> bool) -> u64 {
        if ready() {
            return 0;
        }
        let t = std::time::Instant::now();
        let mut spins = 0;
        let limit = super::tune::par_spins();
        while spins < limit && !ready() {
            std::hint::spin_loop();
            spins += 1;
        }
        if self.direct {
            // (Chunk `i`'s worker, on the chunk's own word.)
            loop {
                let seen = self.gates[i].load(Ordering::Acquire);
                if ready() {
                    break;
                }
                sleep_on(&self.gates[i], seen, crate::platform::os::Win32::System::Threading::INFINITE);
            }
        } else if !ready() {
            let mut g = self.lock.lock();
            while !ready() {
                self.cv.wait(&mut g);
            }
        }
        t.elapsed().as_nanos() as u64
    }

    /// Chunk `i`'s turn came (`direct`): wakes its worker if it sleeps for it.
    fn wake_chunk(&self, i: usize) {
        if let Some(g) = self.gates.get(i) {
            wake_on(g);
        }
    }

    /// Chunk `i` may submit (the main command processor's work before it went
    /// to the GPU).
    pub fn grant(&self, i: usize) {
        if i == 0 {
            self.laps.main_done(self.born.elapsed().as_nanos() as u64, self.held);
        }
        if self.turn.load(Ordering::Acquire) <= i {
            self.turn_at.store(self.born.elapsed().as_nanos() as u64, Ordering::Release);
        }
        if self.turn.fetch_max(i + 1, Ordering::AcqRel) <= i {
            if self.direct {
                self.wake_chunk(i);
            } else {
                self.notify();
            }
        }
    }

    /// Waits for chunk `i` to be posted: it and how long the wait took (ns).
    /// (A wait of more than 3 s logs the run's state once: a run that cannot
    /// go on.)
    pub fn collect(&self, i: usize, track: &str, name: impl FnOnce() -> String) -> (Done, u64) {
        let ready = || self.posted.load(Ordering::Acquire) > i;
        // Take an available result directly when tracing and profiling are off.
        if ready() && !super::timeline::on() && !super::cpu_profile::active() {
            if let Some(mut results) = self.results.try_lock() {
                return (results[i].take().expect("parallel chunk posted twice").done, 0);
            }
        }
        let tw = super::timeline::wait_start();
        let (d, ns) = self.collect_result(i, ready, || {
            crate::warn!(
                "gpu: waiting > 3 s for chunk {i} of a parallel run of {} chunks: posted {}, turn {}, taken {}, workers on it {}, cancelled {}",
                self.chunks.len(),
                self.posted.load(Ordering::Acquire),
                self.turn.load(Ordering::Acquire),
                self.next.load(Ordering::Acquire),
                self.active.load(Ordering::Acquire),
                self.cancelled.load(Ordering::Acquire)
            );
        });
        tw.end(track, name);
        (d, ns)
    }

    /// Abandons the run: chunks not yet submitted are dropped by their
    /// workers; returns once every worker left it.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if self.direct {
            for g in &self.gates {
                wake_on(g);
            }
        }
        self.notify();
        let t = std::time::Instant::now();
        let mut logged = false;
        while self.active.load(Ordering::SeqCst) != 0 {
            let mut g = self.lock.lock();
            if self.active.load(Ordering::SeqCst) == 0 {
                break;
            }
            let _ = self.cv.wait_for(&mut g, std::time::Duration::from_millis(100));
            if !logged && t.elapsed() > std::time::Duration::from_secs(3) {
                logged = true;
                crate::warn!("gpu: a cancelled run waits > 3 s for its workers to leave ({} on it, posted {} of {}, turn {}, taken {})", self.active.load(Ordering::Acquire), self.posted.load(Ordering::Acquire), self.chunks.len(), self.turn.load(Ordering::Acquire), self.next.load(Ordering::Acquire));
            }
        }
    }

    fn leave(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify();
        }
    }
}

pub struct Worker {
    /// Its index in its pool (`Pool::get`).
    idx: usize,
    /// The command processor it records chunks with (its own executor).
    cp: Mutex<Cp>,
    /// Runs given it, taken in order, and whether there is one (what a
    /// spinning worker looks at).
    job: Mutex<std::collections::VecDeque<Arc<Run>>>,
    has_job: AtomicBool,
    /// Its pool's wake word (`Pool::wake`): an idle worker sleeps on it.
    wake: Arc<AtomicU64>,
}

/// Statistics: runs split, chunks handed to workers, chunks that stopped,
/// commands per chunk..., main command processor's waits for workers (ns),
/// workers' waits for their chunks' turns (ns).
pub static RUNS: AtomicU64 = AtomicU64::new(0);
pub static CHUNKS: AtomicU64 = AtomicU64::new(0);
pub static STOPS: AtomicU64 = AtomicU64::new(0);
pub static COMMANDS: AtomicU64 = AtomicU64::new(0);
pub static WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static TURN_NS: AtomicU64 = AtomicU64::new(0);
/// Workers' time per phase (ns): from the run's planning to their first
/// chunk of it (per worker and run), setting a chunk's state up, recording
/// it, closing its batch, submitting and posting it; and the count of first
/// chunks.
static PHASE_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static STARTS: AtomicU64 = AtomicU64::new(0);
pub static CANCELLED: AtomicU64 = AtomicU64::new(0);
/// Runs cut where a chunk was dropped at its turn before (`tune par_cut`): [cuts noted, runs
/// planned up to one].
pub static CUTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The workers' idle census ([graphics, compute] x [wake-ups from their idle
/// sleep, of them finding no run (the pool's word wakes every idle worker),
/// their own cycles in runs, of them waiting for chunks' turns]; the cycles
/// with `DS_IDLE_CENSUS=1`), and the kinds' thread cycles and the flip count at
/// the window's start (`reset_stats`).
static IDLE: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];
static IDLE_BASE: Mutex<([u64; 2], u64)> = Mutex::new(([0; 2], 0));
static STOP_WHY: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Recording past runs (`tune past_runs`): [runs gone past, committed,
/// dropped, commands recorded past them, ns from going past to the stop,
/// ns waited at the stop for the chunks]; stops and drops by reason.
pub static PAST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static PAST_STOPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static PAST_DROPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// A stretch recorded past a run ended at a stop (`why`); `dropped`: why
/// it was dropped.
pub fn note_past(why: &'static str, dropped: Option<&'static str>) {
    let bump = |l: &Mutex<Vec<(&'static str, u64)>>, w: &'static str| {
        let mut g = l.lock();
        match g.iter_mut().find(|e| e.0 == w) {
            Some(e) => e.1 += 1,
            None => g.push((w, 1)),
        }
    };
    bump(&PAST_STOPS, why);
    if let Some(d) = dropped {
        bump(&PAST_DROPS, d);
    }
}

/// Runs the planner saw, by length (commands): [<32, <64, <192, <512,
/// <2048, more] x [runs, commands]; and by what ended them (PM4 opcode,
/// 0x100 + private operation, 0x130 buffer end, 0x131 limit, 0x133
/// predicated) x [runs, commands].
static LENGTHS: Mutex<[[u64; 2]; 6]> = Mutex::new([[0; 2]; 6]);
static ENDS: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());
/// The same for the compute queues' runs (`cp::compute_workers`).
static LENGTHS_C: Mutex<[[u64; 2]; 6]> = Mutex::new([[0; 2]; 6]);
static ENDS_C: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());
/// The graphics queue's runs of fewer than 32 commands by what ended them.
static ENDS_SHORT: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());

/// A run of `n` commands ended by `why` (planner statistics); `compute`: of
/// a compute queue.
pub fn note_run(n: usize, why: usize, compute: bool) {
    let (lengths, ends) = if compute { (&LENGTHS_C, &ENDS_C) } else { (&LENGTHS, &ENDS) };
    let b = match n {
        0..32 => 0,
        32..64 => 1,
        64..192 => 2,
        192..512 => 3,
        512..2048 => 4,
        _ => 5,
    };
    let mut g = lengths.lock();
    g[b][0] += 1;
    g[b][1] += n as u64;
    let note = |ends: &Mutex<Vec<(usize, u64, u64)>>| {
        let mut e = ends.lock();
        match e.iter_mut().find(|x| x.0 == why) {
            Some(x) => {
                x.1 += 1;
                x.2 += n as u64;
            }
            None => e.push((why, 1, n as u64)),
        }
    };
    note(ends);
    if !compute && n < 32 {
        note(&ENDS_SHORT);
    }
}

/// A chunk stopped early for `why`.
pub fn note_stop(why: &'static str) {
    let mut g = STOP_WHY.lock();
    match g.iter_mut().find(|e| e.0 == why) {
        Some(e) => e.1 += 1,
        None => g.push((why, 1)),
    }
}

/// The workers of a queue's command processor (created on first use).
pub struct Pool {
    workers: Vec<Arc<Worker>>,
    /// Moves when runs were handed out (`Worker::give`, `wake`): the idle
    /// workers sleep on it (`WaitOnAddress`), so one call wakes them all
    /// (a condition variable each took ~21 us of the planner per run,
    /// FINDINGS.md 2026-10-16).
    wake: Arc<AtomicU64>,
}

impl Pool {
    pub fn new() -> Pool {
        Pool { workers: Vec::new(), wake: Arc::new(AtomicU64::new(0)) }
    }

    /// Wakes the idle workers to the runs given them (`Worker::give`).
    pub fn wake(&self) {
        self.wake.fetch_add(1, Ordering::AcqRel);
        unsafe { crate::platform::os::Win32::System::Threading::WakeByAddressAll(Arc::as_ptr(&self.wake) as *const core::ffi::c_void) };
    }

    /// Worker `i` of the command processor `name` (started on first use);
    /// None if it cannot be made.
    pub fn worker(&mut self, i: usize, name: &str, compute: bool) -> Option<Arc<Worker>> {
        while self.workers.len() <= i {
            let n = self.workers.len();
            let wname = format!("{name}-par{n}");
            let mut cp = Cp::new(&wname, compute);
            if let Err(e) = cp.make_worker_exec() {
                crate::warn!("gpu[{wname}]: no executor for a parallel worker ({e})");
                return None;
            }
            let w = Arc::new(Worker { idx: n, cp: Mutex::new(cp), job: Mutex::new(Default::default()), has_job: AtomicBool::new(false), wake: self.wake.clone() });
            let w2 = w.clone();
            let tname = wname.clone();
            let qname = name.to_string();
            let r = crate::thread::spawn_host(
                &wname,
                8 << 20,
                Box::new(move || {
                    crate::log::set_thread_name(&tname);
                    crate::exception::arm_watch_current_thread(false);
                    // (The compute queues' workers sample as their own kind; their
                    // CPU counts as "par" in `threadcpu`.)
                    super::profile_this_thread(if compute { "cpar" } else { "par" });
                    if !compute || super::forward::compute_reads() {
                        super::forward::enable_here();
                    }
                    if !compute {
                        // (Graphics workers: no priority of their own.)
                    } else if let Some(id) = qname.strip_prefix("gpu-acb").and_then(|h| u32::from_str_radix(h.trim_start_matches("0x"), 16).ok()) {
                        super::prio::set_compute_worker(id);
                    }
                    #[cfg(unix)]
                    if let Some(watch) = crate::platform::hang::slow_chunk::register(&tname) {
                        return run_worker(&w2, &tname, compute, |run, chunk| watch.enter(run, chunk));
                    }
                    run_worker(&w2, &tname, compute, |_, _| ());
                }),
            );
            if let Err(e) = r {
                crate::warn!("gpu[{wname}]: no thread for a parallel worker ({e})");
                return None;
            }
            self.workers.push(w);
        }
        Some(self.workers[i].clone())
    }
}

impl Default for Pool {
    fn default() -> Pool {
        Pool::new()
    }
}

impl Pool {
    /// Worker `i`, if it was started.
    pub fn get(&self, i: usize) -> Option<Arc<Worker>> {
        self.workers.get(i).cloned()
    }

    /// Workers started.
    pub fn count(&self) -> usize {
        self.workers.len()
    }
}

fn run_worker<G>(w: &Worker, name: &str, compute: bool, enter: impl Fn(u64, usize) -> G) {
    let k = compute as usize;
    let census = super::threadcpu::idle_census();
    loop {
        super::prio::apply();
        let mut woke = false;
        let run = loop {
            // The word before looking: a run given after this wakes the
            // sleep below (or it does not start).
            let seen = w.wake.load(Ordering::Acquire);
            {
                let mut job = w.job.lock();
                if let Some(r) = job.pop_front() {
                    w.has_job.store(!job.is_empty(), Ordering::Release);
                    break r;
                }
            }
            if woke {
                IDLE[k][1].fetch_add(1, Ordering::Relaxed);
            }
            unsafe {
                crate::platform::os::Win32::System::Threading::WaitOnAddress(
                    Arc::as_ptr(&w.wake) as *const core::ffi::c_void,
                    &seen as *const u64 as *const core::ffi::c_void,
                    8,
                    crate::platform::os::Win32::System::Threading::INFINITE,
                )
            };
            IDLE[k][0].fetch_add(1, Ordering::Relaxed);
            woke = true;
        };
        let c0 = if census { super::threadcpu::own_cycles() } else { 0 };
        // (Counted on the run from here: a cancel waits for the workers
        // recording or committing its chunks, not for those given it that
        // are still busy with earlier runs.)
        run.active.fetch_add(1, Ordering::SeqCst);
        take_chunks(w, &run, name, k, census, &enter);
        run.leave();
        if census {
            IDLE[k][2].fetch_add(super::threadcpu::own_cycles().wrapping_sub(c0), Ordering::Relaxed);
        }
    }
}

/// Records, submits and posts chunks of `run` until none is left or the run
/// is cancelled.
fn take_chunks<G>(w: &Worker, run: &Run, name: &str, k: usize, census: bool, enter: &impl Fn(u64, usize) -> G) {
    let mut first = true;
    let mut left = LeftChunks::default();
    let lap = |k: usize, t: &mut std::time::Instant| {
        let now = std::time::Instant::now();
        PHASE_NS[k].fetch_add((now - *t).as_nanos() as u64, Ordering::Relaxed);
        *t = now;
    };
    loop {
        if run.steal && !left.settle(w, run, name, false) {
            return;
        }
        let Some(i) = left.next(w, run, name) else { return };
        let (state, from, to) = &run.chunks[i];
        let recording = enter(run.id, i);
        let Some(state) = state.lock().take() else {
            left.settle(w, run, name, true);
            return;
        };
        let (from, to) = (*from, *to);
        let mut t = std::time::Instant::now();
        if std::mem::take(&mut first) {
            PHASE_NS[0].fetch_add((t - run.born).as_nanos() as u64, Ordering::Relaxed);
            STARTS.fetch_add(1, Ordering::Relaxed);
        }
        let mut cp = w.cp.lock();
        cp.set_chunk_state(&state);
        cp.set_hs_seg(run.hs_seg);
        cp.chunk_waits = run.passed_waits.clone();
        cp.set_run_writes(run.cp_writes.iter().filter(|w| w.0 < from.0).map(|w| (w.1, w.2)).collect());
        cp.fe2_set_view(run.fe2_view);
        cp.fe2_set_run(run.id, if run.held { run.part_base as usize + i + 1 } else { i + 1 });
        cp.chunk_start();
        if run.held {
            cp.held_chunk_begin(run.held_writes.clone(), run.held_keys.clone(), run.held_fills.clone());
        }
        cp.chunk_costs = run.timed.then(|| Vec::with_capacity(512));
        let before = cp.closed_count();
        lap(1, &mut t);
        let began = (t - run.born).as_nanos() as u64;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cp.run_chunk(from, to)));
        let failed = r.is_err();
        let stopped = r.unwrap_or(Some(from));
        lap(2, &mut t);
        run.laps.chunk(i, began, (t - run.born).as_nanos() as u64, cp.chunk_costs.as_deref().unwrap_or_default(), run.held);
        cp.chunk_finish();
        cp.fe2_set_run(0, 0);
        if run.held {
            let held = cp.held_chunk_end();
            lap(3, &mut t);
            drop(recording);
            post_held(run, i, cp, stopped, failed, state, held, w.idx);
            continue;
        }
        lap(3, &mut t);
        drop(recording);
        if run.steal {
            // (Its turn, come or not, is looked at before the next chunk is taken.)
            left.push(run, i, &mut cp, before, stopped, failed, state);
            continue;
        }
        let ready = || run.turn.load(Ordering::Acquire) > i || run.cancelled.load(Ordering::Acquire);
        if !ready() {
            let tl = super::timeline::mark();
            let c0 = if census { super::threadcpu::own_cycles() } else { 0 };
            TURN_NS.fetch_add(run.wait_until(i, ready), Ordering::Relaxed);
            if census {
                IDLE[k][3].fetch_add(super::threadcpu::own_cycles().wrapping_sub(c0), Ordering::Relaxed);
            }
            super::timeline::end(name, tl, || "wait: chunk turn".into());
        }
        commit(run, i, cp, stopped, failed, state);
    }
}

/// Chunk `i` of `run` at its turn, recorded in `cp` (or the run cancelled
/// before its turn: discarded, not posted): submitted and posted, or
/// discarded and posted for the main command processor to record again;
/// one that ran to its end gives the next chunk its turn.
///
/// A chunk recorded before an earlier one finds the pages that one writes as guest memory last
/// left them, and has them copied into the mirror ahead of its commands (`Exec::fe2_upload`):
/// over what the earlier chunk's GPU work wrote. Whole pages are copied, so the two need not even
/// use the same bytes. Its turn is the first moment every earlier write is known: such a chunk is
/// dropped and recorded again by the main command processor, which finds those pages current. So
/// is one whose descriptors or sizes the CPU read before an earlier chunk's work wrote them.
/// (Ratchet & Clank's tree builds, whose steps follow each other behind barriers inside one
/// compute run, 2026-12-16.)
fn commit(run: &Run, i: usize, mut cp: parking_lot::MutexGuard<'_, Cp>, stopped: Option<Place>, failed: bool, state: Box<ChunkState>) {
    let mut t = std::time::Instant::now();
    let granted = run.turn.load(Ordering::Acquire) > i;
    let stale = if granted && !failed { cp.worker_stale(&run.writes.lock()) } else { None };
    if let (Some(why), true) = (stale, super::parstale::on()) {
        cp.worker_note_stale(why, &run.stale_writes.lock());
    }
    if !granted || failed || stale.is_some() {
        // Cancelled before its turn or failed (the main command processor
        // executes it from its start): never submitted.
        cp.worker_discard();
    }
    if !granted {
        return;
    }
    let done = if failed {
        Done { stopped, state: *state, last: None, why: "failed", image: 0, costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
    } else if let Some(why) = stale {
        Done { stopped: Some(run.chunks[i].1), state: *state, last: None, why, image: 0, costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
    } else {
        run.writes.lock().extend(&cp.worker_writes());
        if super::parstale::on() {
            run.stale_writes.lock().extend(cp.take_stale_writes());
        }
        let writes = if super::runprobe::on() || super::tune::past_runs() { cp.worker_writes() } else { Default::default() };
        let last = cp.worker_submit();
        let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
        let state = cp.chunk_state();
        Done { stopped, state, last, why, image: cp.worker_stop_image(), costs: cp.chunk_costs.take().unwrap_or_default(), writes, held: None, worker: 0 }
    };
    drop(cp);
    post(run, i, done);
    lap4(&mut t);
}

/// Hands chunk `i`, submitted or dropped, to the command processor; one that ran to its end gives
/// the next its turn. Whether it did.
fn post(run: &Run, i: usize, done: Done) -> bool {
    let ended = done.stopped.is_none();
    run.post_result(i, done);
    run.posted.store(i + 1, Ordering::Release);
    if ended {
        // The next chunk follows this one's end directly.
        run.turn_at.store(run.born.elapsed().as_nanos() as u64, Ordering::Release);
        run.turn.fetch_max(i + 2, Ordering::AcqRel);
    }
    if run.direct {
        if ended {
            run.wake_chunk(i + 1);
        }
        // (The command processor takes the chunks in order and has nothing to do between two
        // that ran to their ends but to take them: it is woken for one that stopped, which it
        // goes on from, and for the last. A chunk that ended has given the next its turn, so
        // one of those two follows every chunk it is not woken for.)
        if !ended || i + 1 == run.chunks.len() {
            wake_on(&run.main_gate);
        }
    } else {
        run.notify();
    }
    ended
}

/// `tune par_steal`: [chunks left before their turn, chunks submitted between two others, chunks
/// dropped because one of the same worker before them was, their commands, commands of the chunks
/// dropped at their turn, ns from a chunk's turn (or its recorded end, if later) to its worker's
/// taking it up].
static STEAL: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A chunk recorded before its turn, its batches still closed in its worker's executor.
struct Left {
    i: usize,
    exec: super::exec::LeftChunk,
    stopped: Option<Place>,
    failed: bool,
    /// Its start state (a chunk dropped is recorded again from there), and the one at its end.
    start: Box<ChunkState>,
    end: ChunkState,
    costs: Vec<u32>,
    /// When it was recorded (ns since `Run::born`).
    at: u64,
}

/// The chunks a worker recorded ahead of their turns (`tune par_steal`), oldest first: the order
/// their batches lie in its executor and their turns come in. Only the worker itself touches the
/// executor.
#[derive(Default)]
struct LeftChunks {
    q: std::collections::VecDeque<Left>,
    /// One was dropped: those recorded after it here saw its batches as done.
    dropped: bool,
}

impl LeftChunks {
    /// Chunks a worker leaves at most: then it waits for the oldest's turn.
    const MOST: usize = 4;

    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, run: &Run, i: usize, cp: &mut Cp, before: usize, stopped: Option<Place>, failed: bool, start: Box<ChunkState>) {
        let exec = cp.worker_leave(before);
        let (end, costs) = (cp.chunk_state(), cp.chunk_costs.take().unwrap_or_default());
        if run.turn.load(Ordering::Acquire) <= i {
            STEAL[0].fetch_add(1, Ordering::Relaxed);
        }
        self.q.push_back(Left { i, exec, stopped, failed, start, end, costs, at: run.born.elapsed().as_nanos() as u64 });
    }

    /// The next chunk of `run` for this worker. None: the run was cancelled (perhaps only since
    /// `settle` looked) or has no more, and nothing is left here: nothing may outlive the run.
    fn next(&mut self, w: &Worker, run: &Run, name: &str) -> Option<usize> {
        if !run.cancelled.load(Ordering::SeqCst) {
            let i = run.next.fetch_add(1, Ordering::AcqRel);
            if i < run.chunks.len() {
                return Some(i);
            }
        }
        self.settle(w, run, name, true);
        None
    }

    /// Submits, in order, the chunks whose turn came (`all`: every one, waiting for each turn).
    /// False: the run was cancelled, and all left here is dropped.
    fn settle(&mut self, w: &Worker, run: &Run, name: &str, all: bool) -> bool {
        while let Some(l) = self.q.front() {
            let i = l.i;
            let ready = || run.turn.load(Ordering::Acquire) > i || run.cancelled.load(Ordering::Acquire);
            if !ready() {
                if !all && self.q.len() < Self::MOST {
                    return true;
                }
                let tl = super::timeline::mark();
                TURN_NS.fetch_add(run.wait_until(i, ready), Ordering::Relaxed);
                super::timeline::end(name, tl, || "wait: chunk turn".into());
            }
            if run.turn.load(Ordering::Acquire) <= i {
                w.cp.lock().worker_discard();
                self.q.clear();
                return false;
            }
            let l = self.q.pop_front().unwrap();
            if !all {
                STEAL[1].fetch_add(1, Ordering::Relaxed);
            }
            self.commit(w, run, l);
        }
        self.dropped = false;
        true
    }

    /// Chunk `l` at its turn: `commit`'s checks, then its batches submitted or dropped, and posted.
    fn commit(&mut self, w: &Worker, run: &Run, mut l: Left) {
        let mut t = std::time::Instant::now();
        let i = l.i;
        let due = run.turn_at.load(Ordering::Acquire).max(l.at);
        STEAL[5].fetch_add((run.born.elapsed().as_nanos() as u64).saturating_sub(due), Ordering::Relaxed);
        let mut cp = w.cp.lock();
        let n = l.exec.batches;
        let behind = cp.worker_left_in(&mut l.exec);
        let stale = if l.failed {
            None
        } else if self.dropped {
            Some("after a dropped chunk of its worker")
        } else {
            let stale = cp.worker_stale(&run.writes.lock());
            if let (Some(why), true) = (stale, super::parstale::on()) {
                cp.worker_note_stale(why, &run.stale_writes.lock());
            }
            stale
        };
        let drop_it = l.failed || stale.is_some();
        let (writes, stop_why, image) = (cp.worker_writes(), cp.worker_stop_why(), cp.worker_stop_image());
        let stale_writes = if super::parstale::on() { cp.take_stale_writes() } else { Vec::new() };
        cp.worker_left_out(behind);
        let done = if drop_it {
            cp.worker_discard_first(n);
            STEAL[4].fetch_add(l.costs.len() as u64, Ordering::Relaxed);
            if self.dropped {
                STEAL[2].fetch_add(1, Ordering::Relaxed);
                STEAL[3].fetch_add(l.costs.len() as u64, Ordering::Relaxed);
            }
            self.dropped = true;
            // (From where the chunk began: its start state.)
            let why = stale.unwrap_or("failed");
            let stopped = if l.failed { l.stopped } else { Some(run.chunks[i].1) };
            Done { stopped, state: *l.start, last: None, why, image: 0, costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
        } else {
            run.writes.lock().extend(&writes);
            if super::parstale::on() {
                run.stale_writes.lock().extend(stale_writes);
            }
            let last = cp.worker_submit_first(n);
            let why = if l.stopped.is_some() { stop_why } else { "" };
            Done { stopped: l.stopped, state: l.end, last, why, image, costs: l.costs, writes, held: None, worker: 0 }
        };
        drop(cp);
        post(run, i, done);
        lap4(&mut t);
    }
}

/// `tune par_steal`'s status line ("" before any chunk was left).
pub fn steal_line() -> String {
    let v = STEAL.each_ref().map(|c| c.load(Ordering::Relaxed));
    if v[0] == 0 {
        return String::new();
    }
    format!(
        "    more chunks than workers (`tune par_steal` {}): {} chunks recorded before their turn and left, {} submitted between two chunks; {} dropped after a dropped one of the same worker ({} commands), {} commands dropped at their turn in all; turns waited {} ms for a worker busy with a later chunk\n",
        super::tune::par_steal(), v[0], v[1], v[2], v[3], v[4], v[5] / 1_000_000
    )
}

/// Chunk `i` of a held run (`Run::held`), recorded in `cp`: posted as recorded with what the
/// stretch's checks need, its batches left closed in `cp`'s executor for the stretch's commit
/// (`Cp::held_commit`); cancelled, its batches are dropped and it is not posted; failed, they
/// are dropped and it is posted for the main command processor to record from its start.
#[allow(clippy::too_many_arguments)]
fn post_held(run: &Run, i: usize, mut cp: parking_lot::MutexGuard<'_, Cp>, stopped: Option<Place>, failed: bool, state: Box<ChunkState>, held: super::exec::HeldChunk, worker: usize) {
    let mut t = std::time::Instant::now();
    let cancelled = run.cancelled.load(Ordering::SeqCst);
    if failed || cancelled {
        let keep = cp.closed_count().saturating_sub(held.batches);
        cp.discard_closed_tail(keep);
        if cancelled {
            return;
        }
    }
    let done = if failed {
        Done { stopped, state: *state, last: None, why: "failed", image: 0, costs: Vec::new(), writes: Default::default(), held: None, worker }
    } else {
        let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
        let state = cp.chunk_state();
        Done { stopped, state, last: None, why, image: cp.worker_stop_image(), costs: cp.chunk_costs.take().unwrap_or_default(), writes: Default::default(), held: Some(Box::new(held)), worker }
    };
    drop(cp);
    run.post_result(i, done);
    run.recorded[i].store(true, Ordering::Release);
    if run.direct {
        wake_on(&run.main_gate);
    } else {
        run.notify();
    }
    lap4(&mut t);
}

fn lap4(t: &mut std::time::Instant) {
    PHASE_NS[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

impl Worker {
    /// Runs `f` on its command processor (waiting while it records a chunk): the commit or
    /// drop of a held run's batches its executor keeps (`Cp::held_commit`).
    pub fn with_cp<R>(&self, f: impl FnOnce(&mut Cp) -> R) -> R {
        f(&mut self.cp.lock())
    }

    /// Gives it `run` to take chunks of; it starts once its pool wakes
    /// (`Pool::wake`; `Run::active` counts it from then on).
    pub fn give(&self, run: Arc<Run>) {
        let mut job = self.job.lock();
        job.push_back(run);
        self.has_job.store(true, Ordering::Release);
    }
}

/// Clears the statistics (`profile reset`: the status line and the profile
/// report then cover the window).
pub fn reset_stats() {
    #[cfg(gpu_metal)]
    {
        *COLLECT_PROFILE.lock() = Default::default();
    }
    for c in [&RUNS, &CHUNKS, &STOPS, &COMMANDS, &WAIT_NS, &TURN_NS, &CANCELLED, &STARTS, &super::cp::PAR_COSTED, &CUTS[0], &CUTS[1]] {
        c.store(0, Ordering::Relaxed);
    }
    for c in &PHASE_NS {
        c.store(0, Ordering::Relaxed);
    }
    STOP_WHY.lock().clear();
    *LATE.lock() = [[0.0; 13]; 6];
    super::parstale::reset();
    for c in &PAST {
        c.store(0, Ordering::Relaxed);
    }
    PAST_STOPS.lock().clear();
    PAST_DROPS.lock().clear();
    for c in IDLE.iter().flatten() {
        c.store(0, Ordering::Relaxed);
    }
    *IDLE_BASE.lock() = ([super::threadcpu::kind_cycles("par"), super::threadcpu::kind_cycles("cpar")], super::FRAMES.load(Ordering::Relaxed));
    *LENGTHS.lock() = [[0; 2]; 6];
    ENDS.lock().clear();
    *LENGTHS_C.lock() = [[0; 2]; 6];
    ENDS_C.lock().clear();
    ENDS_SHORT.lock().clear();
}

/// The workers' idle census line (`DS_IDLE_CENSUS=1`), per flip since the
/// window's start.
fn idle_line() -> String {
    if !super::threadcpu::idle_census() {
        return String::new();
    }
    let (base, f0) = *IDLE_BASE.lock();
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(f0).max(1) as f64;
    let now = [super::threadcpu::kind_cycles("par"), super::threadcpu::kind_cycles("cpar")];
    let ms = |c: u64| super::threadcpu::ms(c) / flips;
    let v = |k: usize, i: usize| IDLE[k][i].load(Ordering::Relaxed);
    let thread = [ms(now[0].saturating_sub(base[0])), ms(now[1].saturating_sub(base[1]))];
    let runs = [ms(v(0, 2)), ms(v(1, 2))];
    format!(
        "    chunk workers' CPU (graphics, compute queues' workers; ms a flip over {flips:.0} flips): threads {:.1}, {:.1}; in runs {:.1}, {:.1} (of it waiting for chunks' turns {:.1}, {:.1}); outside runs {:.1}, {:.1}; wake-ups {:.0}, {:.0} a flip ({:.0}, {:.0} finding no run)\n",
        thread[0],
        thread[1],
        runs[0],
        runs[1],
        ms(v(0, 3)),
        ms(v(1, 3)),
        thread[0] - runs[0],
        thread[1] - runs[1],
        v(0, 0) as f64 / flips,
        v(1, 0) as f64 / flips,
        v(0, 1) as f64 / flips,
        v(1, 1) as f64 / flips
    )
}

#[cfg(gpu_metal)]
fn collect_profile_line() -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let profile = *COLLECT_PROFILE.lock();
    for (kind, sample) in ["normal", "held"].into_iter().zip(profile) {
        if sample.ready + sample.unposted != 0 {
            let ms = |ns: u64| ns as f64 / 1e6;
            let _ = writeln!(
                out,
                "    graphics {kind} chunk collection: {} ready, {} unposted ({} without a post time); {:.3} ms before post, {:.3} ms from post to observation, {:.3} ms taking results",
                sample.ready,
                sample.unposted,
                sample.missing_stamp,
                ms(sample.before_post_ns),
                ms(sample.after_post_ns),
                ms(sample.take_ns)
            );
        }
    }
    out
}

/// Status lines (empty before any parallel run).
pub fn status() -> String {
    let runs = RUNS.load(Ordering::Relaxed);
    if runs == 0 && ENDS.lock().is_empty() && ENDS_C.lock().is_empty() {
        return String::new();
    }
    let names = ["<32", "<64", "<192", "<512", "<2048", ">=2048"];
    let lens_of = |l: &Mutex<[[u64; 2]; 6]>| -> Vec<String> { names.iter().zip(l.lock().iter()).map(|(n, x)| format!("{n} {}/{}", x[0], x[1])).collect() };
    let lens = lens_of(&LENGTHS);
    let lens_c = lens_of(&LENGTHS_C);
    let mut ends = ENDS.lock().clone();
    ends.sort_by(|a, b| b.2.cmp(&a.2));
    let mut ends_c = ENDS_C.lock().clone();
    ends_c.sort_by(|a, b| b.2.cmp(&a.2));
    let mut ends_s = ENDS_SHORT.lock().clone();
    ends_s.sort_by(|a, b| b.2.cmp(&a.2));
    let end_name = |w: usize| match w {
        0x130 => "buffer end".to_string(),
        0x131 => "limit".to_string(),
        0x133 => "predicated".to_string(),
        w if w >= 0x200 => format!("event {:#x}", w - 0x200),
        w if w >= 0x100 => format!("private {:#x}", w - 0x100),
        w => format!("{w:#x}"),
    };
    let ends: Vec<String> = ends.iter().take(10).map(|(w, r, c)| format!("{} {r}/{c}", end_name(*w))).collect();
    let ends_c: Vec<String> = ends_c.iter().take(10).map(|(w, r, c)| format!("{} {r}/{c}", end_name(*w))).collect();
    let ends_s: Vec<String> = ends_s.iter().take(10).map(|(w, r, c)| format!("{} {r}/{c}", end_name(*w))).collect();
    let mut why = STOP_WHY.lock().clone();
    why.sort_by(|a, b| b.1.cmp(&a.1));
    let why: Vec<String> = why.iter().map(|(w, n)| format!("{w} {n}")).collect();
    let past = if PAST[0].load(Ordering::Relaxed) > 0 {
        let list = |l: &Mutex<Vec<(&'static str, u64)>>| {
            let mut v = l.lock().clone();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
        };
        let p = |i: usize| PAST[i].load(Ordering::Relaxed);
        format!(
            "    recording past runs: {} runs gone past, {} committed, {} dropped ({}), {} commands recorded past them ({:.1} each), {:.0} us from going past to the stop, then {:.0} us waited for the chunks; stops: {}\n",
            p(0),
            p(1),
            p(2),
            list(&PAST_DROPS),
            p(3),
            p(3) as f64 / p(0).max(1) as f64,
            p(4) as f64 / 1e3 / p(0).max(1) as f64,
            p(5) as f64 / 1e3 / p(0).max(1) as f64,
            list(&PAST_STOPS)
        )
    } else {
        String::new()
    };
    let whole = format!("    whole-run recording: enabled {}, runs {}, commands {} (first chunk handed to workers; ordered primary batches)\n",
        whole_run(), WHOLE_RUNS.load(Ordering::Relaxed), WHOLE_COMMANDS.load(Ordering::Relaxed));
    let multi = format!("    runs begun at a multi-draw: {} (`tune run_multi_start` {})\n", super::cp::RUNS_AT_MULTI.load(Ordering::Relaxed), super::tune::run_multi_start());
    past + &whole + &multi + &format!(
        "    parallel runs: {runs} runs ({} split at equal recording cost), {} chunks to workers ({} commands; {} per recorder), {} stopped early ({}), {} cancelled, {} cut where a chunk was dropped before ({} such places noted); main waited {} ms for workers (its chunk {:.2}x a worker's), workers {} ms for their turns ({} batch slots added), per chunk: start latency {:.0} us (first chunks), setup {:.1} us, recording {:.0} us ({:.0} commands), closing {:.0} us, submitting and posting {:.1} us; runs seen by length (runs/commands) {}; by end {}; runs under 32 commands by end {}; compute queues' runs by length {}; by end {}{}\n",
        super::cp::PAR_COSTED.load(Ordering::Relaxed),
        CHUNKS.load(Ordering::Relaxed),
        COMMANDS.load(Ordering::Relaxed),
        split(),
        STOPS.load(Ordering::Relaxed),
        why.join(", "),
        CANCELLED.load(Ordering::Relaxed),
        CUTS[1].load(Ordering::Relaxed),
        CUTS[0].load(Ordering::Relaxed),
        WAIT_NS.load(Ordering::Relaxed) / 1_000_000,
        main_weight(),
        TURN_NS.load(Ordering::Relaxed) / 1_000_000,
        super::exec::WORKER_SLOTS.load(Ordering::Relaxed),
        PHASE_NS[0].load(Ordering::Relaxed) as f64 / STARTS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        PHASE_NS[1].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        PHASE_NS[2].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        COMMANDS.load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64,
        PHASE_NS[3].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        PHASE_NS[4].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        lens.join(", "),
        ends.join(", "),
        ends_s.join(", "),
        lens_c.join(", "),
        ends_c.join(", "),
        super::cp::run_passed_line()
    ) + &late_line()
        + &super::parstale::line()
        + &super::hscensus::line()
        + &idle_line()
        + &{
            #[cfg(gpu_metal)]
            { collect_profile_line() }
            #[cfg(not(gpu_metal))]
            { String::new() }
        }
        + &{
            let (lo, hi) = (MIN_LOW.load(Ordering::Relaxed), MIN_HIGH.load(Ordering::Relaxed));
            if lo + hi == 0 {
                String::new()
            } else {
                format!(
                    "    graphics split threshold (automatic, `graphics_min`): 32 for {lo} plans while the GPU waited, the fixed one for {hi}, {} switches; the GPU's busy share of the frames now {:.2}
",
                    MIN_SWITCHES.load(Ordering::Relaxed),
                    super::hitch::gpu_busy_share()
                )
            }
        }
}

#[cfg(test)]
mod lap_tests {
    use super::*;

    #[test]
    fn more_chunks_than_workers_only_where_asked() {
        // Off: one each and the command processor's own (times `par_split`).
        assert_eq!((most_of(8, false, 0, 1), most_of(8, false, 0, 2)), (9, 18));
        // On: the workers' count is the value's, never below one each nor above 64.
        assert_eq!((most_of(8, false, 24, 1), most_of(8, false, 3, 1), most_of(8, false, 1000, 1)), (25, 9, 65));
        // Compute queues' runs are left as they are.
        assert_eq!(most_of(4, true, 24, 1), 5);
    }

    #[test]
    fn a_run_cancelled_after_the_look_at_the_turn_leaves_no_chunk_behind() {
        let mut cp = Cp::new("test-left", false);
        let chunk = |cp: &Cp| (Box::new(cp.chunk_state()), Place::default(), Place::default());
        let run = Run::new(vec![chunk(&cp), chunk(&cp), chunk(&cp)]);
        run.next.store(2, Ordering::SeqCst);
        // Chunk 1 is recorded, chunk 0's worker has not posted: it stays.
        let mut left = LeftChunks::default();
        let start = Box::new(cp.chunk_state());
        left.push(&run, 1, &mut cp, 0, None, false, start);
        let w = Worker { idx: 0, cp: Mutex::new(cp), job: Default::default(), has_job: AtomicBool::new(false), wake: Default::default() };
        assert!(left.settle(&w, &run, "test", false));
        assert_eq!(left.q.len(), 1);
        // Cancelled now, before the next chunk is taken: none is, and nothing stays.
        run.cancelled.store(true, Ordering::SeqCst);
        assert_eq!(left.next(&w, &run, "test"), None);
        assert_eq!((left.q.len(), run.next.load(Ordering::SeqCst)), (0, 2));
    }

    #[test]
    fn the_last_chunk_is_late_by_its_start_or_its_length() {
        let lap = |from, to, est| Lap { from, to, est, dearest: 0.5, first: false };
        // Began late: its start differs, its length does not.
        let v = late_chunk(&[lap(0, 100, 1.0), lap(300, 400, 1.0)], Some(150)).unwrap();
        assert_eq!((v[3] - v[2], v[5] - v[4], v[10]), (150.0, 0.0, 250.0));
        // Took long: half of it expected by the split.
        let v = late_chunk(&[lap(0, 100, 1.0), lap(0, 300, 1.5)], Some(400)).unwrap();
        assert_eq!((v[3] - v[2], v[5], v[6], v[10], v[11]), (0.0, 300.0, 240.0, 0.0, 150.0));
        assert!(late_chunk(&[], None).is_none());
    }
}

#[cfg(all(test, target_os = "linux", gpu_vulkan))]
mod steal_card_tests {
    use super::*;
    use crate::mem::{MEM, PAGE, VmaKind};

    /// Runs whose first chunk comes late: the other worker leaves up to `LeftChunks::MOST` chunks
    /// closed behind it and submits them at their turns. Every command stored what it read, in
    /// each round from pages the CPU wrote anew; in every other round one chunk reads what the
    /// first one writes (dropped at its turn, with those its worker recorded after it, and
    /// recorded again here). With `DS_NAMES_CHECK=1` nothing submitted names an object that is
    /// gone.
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn chunks_left_behind_a_late_one_read_and_store_as_in_order() {
        const CHUNKS: usize = 9;
        const EACH: usize = 12;
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        // (As a title's start does: a CPU write to a page the GPU's stores are tracked on faults.)
        crate::platform::signals::install(2).unwrap();
        // (As a title's start does: front end 2 and its mirror with it.)
        super::super::exec::default_on();
        assert!(super::super::exec::enabled(), "no GPU execution");
        let n = CHUNKS * EACH;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        // (A page of its own for each command's input; outputs, packets and the program apart.)
        let (inputs, small) = ((n as u64 * 0x1_0000).next_multiple_of(PAGE), 0x1_0000u64.next_multiple_of(PAGE));
        let at = crate::mem::MMAP_BASE + 0x9000_0000;
        let (input, out, code, packets) = (at, at + 0x1000_0000, at + 0x2000_0000, at + 0x3000_0000);
        let phys = MEM.lock().dmem_allocate(0, crate::mem::DMEM_SIZE, inputs + 3 * small, PAGE, 3).unwrap();
        for (a, len, off) in [(input, inputs, 0), (out, small, inputs), (code, small, inputs + small), (packets, small, inputs + 2 * small)] {
            MEM.lock().map(a, len, VmaKind::Direct, prot, phys + off, 0, "left chunks test").unwrap();
        }
        let put = |a: u64, v: u32| unsafe { (a as *mut u32).write_volatile(v) };
        let get = |a: u64| unsafe { (a as *const u32).read_volatile() };
        // buffer_load_dword v2, off, s[0:3], 0; s_waitcnt 0; buffer_store_dword v2, off, s[4:7], 0; s_endpgm
        for (k, w) in [0xE030_0000u32, 0x8000_0200, 0xBF8C_0000, 0xE070_0000, 0x8001_0200, 0xBF81_0000].into_iter().enumerate() {
            put(code + 4 * k as u64, w);
        }
        let raw = |a: u64, bytes: u64| [a as u32, (a >> 32) as u32, bytes as u32, 3 << 28 | 20 << 12 | 0xFAC];
        let (from, to) = (|c: usize| input + c as u64 * 0x1_0000, |c: usize| out + 256 * c as u64);
        // Command `c` reads its own input, or (`c` = `late`) what command 0 stores.
        let late = 4 * EACH;
        let write_packets = |crossed: bool| {
            let mut a = packets;
            let mut starts = Vec::new();
            for c in 0..n {
                if c % EACH == 0 {
                    starts.push(a);
                    // SET_SH_REG (compute): the group's size, the program and its RSRC1 and 2.
                    for (r, v) in [(0x207, [1, 1]), (0x209, [1, 0]), (0x20C, [(code >> 8) as u32, (code >> 40) as u32]), (0x212, [0, 8 << 1])] {
                        for w in [3 << 30 | 2 << 16 | 0x76 << 8 | 2, r, v[0], v[1]] {
                            put(a, w);
                            a += 4;
                        }
                    }
                }
                let src = if crossed && c == late { to(0) } else { from(c) };
                // SET_SH_REG (compute): the eight user registers; DISPATCH_DIRECT 1x1x1.
                let words = [3 << 30 | 8 << 16 | 0x76 << 8 | 2, 0x240].into_iter().chain(raw(src, 256)).chain(raw(to(c), 256)).chain([3 << 30 | 3 << 16 | 0x15 << 8 | 2, 1, 1, 1, 1 | 1 << 15]);
                for w in words {
                    put(a, w);
                    a += 4;
                }
            }
            starts.push(a);
            starts
        };
        let mut main = Cp::new("left-main", false);
        main.make_worker_exec().unwrap();
        let workers: Vec<Worker> = (0..2)
            .map(|idx| {
                let mut cp = Cp::new(&format!("left-par{idx}"), false);
                cp.make_worker_exec().unwrap();
                Worker { idx, cp: Mutex::new(cp), job: Default::default(), has_job: AtomicBool::new(false), wake: Default::default() }
            })
            .collect();
        let (left0, dropped0) = (STEAL[0].load(Ordering::Relaxed), STEAL[2].load(Ordering::Relaxed));
        let mut again = 0;
        const ROUNDS: u32 = 200;
        // (Rounds count from the first whose every command stored: until then its pipeline is made.)
        let (t0, mut round, mut warm) = (std::time::Instant::now(), 0u32, None);
        while warm.is_none_or(|w| round < w + ROUNDS) {
            round += 1;
            let crossed = round % 2 == 0;
            let starts = write_packets(crossed);
            for c in 0..n {
                put(from(c), round << 16 | c as u32);
                put(to(c), 0xDEAD);
            }
            // (A title's submission starts: pages are checked again for what the CPU wrote since.)
            super::super::precache::end_scope(0);
            let place = |k: usize| (starts[k], 0);
            let mut run = Run::new((0..CHUNKS).map(|k| (Box::new(main.chunk_state()), place(k), place(k + 1))).collect());
            run.steal = true;
            run.timed = true;
            let run = run;
            std::thread::scope(|s| {
                for w in &workers {
                    let run = &run;
                    run.active.fetch_add(1, Ordering::SeqCst);
                    s.spawn(move || {
                        super::super::forward::enable_here();
                        take_chunks(w, run, "left-par", 0, false, &|_, i| {
                            if i == 0 {
                                std::thread::sleep(std::time::Duration::from_millis(6));
                            }
                        });
                        run.leave();
                    });
                }
                run.grant(0);
                for k in 0..CHUNKS {
                    let (d, _) = run.collect(k, "test", String::new);
                    // (What a chunk left is recorded here, as the main command processor does.)
                    if let Some(at) = d.stopped {
                        again += 1;
                        main.set_chunk_state(&d.state);
                        main.chunk_start();
                        assert_eq!(main.run_chunk(at, place(k + 1)), None, "round {round}: chunk {k} stops here too ({})", d.why);
                        main.chunk_finish();
                        main.worker_submit();
                        run.grant(k + 1);
                    }
                }
            });
            for w in &workers {
                w.cp.lock().wait_submitted();
            }
            main.wait_submitted();
            if warm.is_none() {
                assert!(t0.elapsed().as_secs() < 20, "the commands never stored");
                if (0..n).all(|c| get(to(c)) != 0xDEAD) {
                    warm = Some(round);
                }
                continue;
            }
            for c in 0..n {
                let want = if crossed && c == late { round << 16 } else { round << 16 | c as u32 };
                assert_eq!(get(to(c)), want, "round {round}, command {c} (chunk {})", c / EACH);
            }
            assert_eq!(super::super::vk::alive::found(), 0, "round {round}: a submitted command buffer names what is gone");
        }
        let (left, dropped) = (STEAL[0].load(Ordering::Relaxed) - left0, STEAL[2].load(Ordering::Relaxed) - dropped0);
        println!("{ROUNDS} rounds: {left} chunks left before their turn, {again} recorded again, {dropped} of them behind a dropped one\n{}", super::super::vk::alive::status());
        assert!(left >= 3 * ROUNDS as u64, "too few chunks left behind: {left}, nothing tested");
        assert!(dropped > 0, "no chunk dropped behind another: nothing tested");
    }
}
