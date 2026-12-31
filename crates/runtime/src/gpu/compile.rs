//! Pipelines compiled ahead of their first use (`tune compile_ahead`).
//!
//! The first use of a pipeline stalls its command processor while the
//! driver compiles it: 0.2-2.9 s for the title's large compute programs
//! (40,000-450,000 SPIR-V words; the user's play test of 2026-10-16 stalled
//! 27 s in four minutes), and such uses come in bursts: the programs of an
//! effect or an area appear together in one command stream, each compiled
//! only when execution reaches it. When a dispatch's pipeline is missing,
//! its command processor (or a parallel run's chunk worker, over its chunk)
//! scans the commands after it
//! (`Cp::prefetch_compiles`) and hands their compute stages to these
//! workers, which prepare each with the registers the scan saw (as
//! `gpu::ahead` does) and create its pipeline if it is missing
//! (`exec::precompile`). Meanwhile the command processor creates its own,
//! and later waits for the ones in flight instead of compiling them again
//! (`exec::compute_pipe`). Compute stages that a command processor prepares
//! while it waits on a label (`tune wait_ahead`) and whose pipeline is
//! missing are handed over too, already prepared (`submit_prepared`). A
//! preparation made from inputs that differ at execution only costs a
//! compile: execution prepares its stages itself.
//!
//! (Graphics pipelines the same way, `tune compile_gfx`, saw too little in
//! their scans: removed on 2026-11-01.) Since 2026-11-19 a draw that waits for its
//! missing pipeline (one that writes memory, clears depth or stencil, or draws into a target
//! not drawn lately: the rest are left out while theirs is made in the background) scans the
//! commands after it (`Cp::prefetch_gfx`): their draws' stages are prepared here and their
//! pipelines queued for the background graphics workers (`submit_draws`, `DS_GFX_AHEAD=0`
//! off).

use super::ahead::Slot;
use super::shaders::{self, Prepared, RegRead, StageKind};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

mod work_order;

/// A stage to prepare from scanned registers, one prepared already, or a
/// program's batched form to prepare and make (`submit_batched`).
enum Job {
    /// (With the flip it was found at, `still_ahead`.)
    Regs(Arc<Slot>, u64),
    /// (With whether its pipeline was in no store when it was queued, `builds`.)
    Prepared(Box<Prepared>, bool),
    Batched(Arc<Slot>),
    /// A scanned draw: its stages and baked-state registers (`submit_draws`).
    Draw(Box<(Arc<Slot>, Option<Arc<Slot>>, super::exec::GfxRegs)>),
}

struct Pool {
    jobs: Mutex<VecDeque<Job>>,
    cv: Condvar,
    /// The helpers' own (`helper`): one woken in play goes back to sleep, and would take a
    /// worker's `notify_one` with it.
    help: Condvar,
}

impl Pool {
    fn wake(&self, all: bool) {
        if all {
            self.cv.notify_all();
        } else {
            self.cv.notify_one();
        }
        if all_cpus() {
            self.help.notify_all();
        }
    }
}

static POOL: Pool = Pool { jobs: Mutex::new(VecDeque::new()), cv: Condvar::new(), help: Condvar::new() };
/// Translations of the prepared stages queued (`submit_prepared`).
static QUEUED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static WORKERS: AtomicUsize = AtomicUsize::new(0);

/// `DS_PAUSE_ALL_CPUS=0`: while the title's time stands still for its shaders (`shaderpause`) they
/// are made with the threads and limits of play, as before 2026-12-29 (for a comparison).
///
/// The title does nothing meanwhile, and a third of the CPUs made its shaders: GTA VI's first start
/// stood still for 93 s with 5 to 8 of 16 threads building, 775 programs queued for the 5 workers
/// and 609 more over the scans' limit. So helpers take from the queue then, up to one thread a
/// CPU, as far as memory goes (`helper_room`), and scans hand over all they find. In play they
/// sleep; an in-flight job keeps normal priority because recording may wait for it.
fn pause_all_cpus() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PAUSE_ALL_CPUS").ok().as_deref() != Some("0"))
}

/// Whether the whole machine makes shaders now.
pub fn all_cpus() -> bool {
    (super::shaderpause::paused() || super::buildfirst::held()) && pause_all_cpus()
}

/// Serialize the phase change with helper dequeue: no new job starts after this returns.
pub(super) fn end_pause(release: impl FnOnce()) {
    let _q = POOL.jobs.lock();
    release();
}

/// A UI continuation changes the gate even when no compiler is completing to wake it.
pub(super) fn build_pause_changed() { BIG_GATE.look_again(); }

/// The title's time stands still from now on (`shaderpause::tick`).
pub fn pause_began() {
    if !enabled() || !pause_all_cpus() {
        return;
    }
    ensure_workers();
    ensure_helpers();
    // (Under their locks: none misses it between its look and its sleep.)
    drop(POOL.jobs.lock());
    POOL.help.notify_all();
    BIG_GATE.look_again();
}

static HELPERS: AtomicUsize = AtomicUsize::new(0);
/// Helpers at a job now.
static HELPING: AtomicUsize = AtomicUsize::new(0);
/// [jobs helpers took, most at once, times one left a job for want of memory].
static HELPED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn cpus() -> usize {
    static CPUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CPUS.get_or_init(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
}

/// Helpers beside `workers`: one thread a CPU in all, but for one: a recording thread makes the
/// program it is at.
fn helpers_wanted(cpus: usize, workers: usize) -> usize {
    cpus.saturating_sub(workers + 1).min(32)
}

/// Memory one helper's job is taken to need: a program below `BIG_COMPILE_WORDS`, its translation
/// included. (Larger ones wait for memory of their own, `big_permit`.)
const HELPER_BYTES: u64 = 512 << 20;

/// Whether one more helper may start a job beside `helping`, with `free` bytes free (None: not
/// known, and none does).
fn helper_room(helping: usize, free: Option<u64>) -> bool {
    free.is_some_and(|f| f >= BIG_SPARE + (helping as u64 + 1) * HELPER_BYTES)
}

fn ensure_helpers() {
    let want = helpers_wanted(cpus(), super::tune::compile_ahead().min(16) as usize);
    // (Called by the vblank thread alone.)
    for n in HELPERS.load(Ordering::Acquire)..want {
        // (Named as the workers are: `Rank::of` and others go by it.)
        let name = format!("gpu-compile-help{n}");
        let r = crate::thread::spawn_host(
            &name.clone(),
            8 << 20,
            Box::new(move || {
                crate::log::set_thread_name(&name);
                crate::exception::arm_watch_current_thread(false);
                super::profile_this_thread("compile");
                helper_priority();
                helper();
            }),
        );
        if let Err(e) = r {
            crate::warn!("gpu: no compile helper ({e})");
            break;
        }
        HELPERS.fetch_add(1, Ordering::AcqRel);
    }
}

fn helper() {
    loop {
        let job = {
            let mut q = POOL.jobs.lock();
            loop {
                if all_cpus() && !super::buildfirst::held() && !q.is_empty() {
                    if helper_room(HELPING.load(Ordering::Relaxed), free_memory()) {
                        break;
                    }
                    HELPED[2].fetch_add(1, Ordering::Relaxed);
                    POOL.help.wait_for(&mut q, std::time::Duration::from_millis(100));
                    continue;
                }
                POOL.help.wait(&mut q);
            }
            HELPED[1].fetch_max(HELPING.fetch_add(1, Ordering::Relaxed) as u64 + 1, Ordering::Relaxed);
            RUNNING.fetch_add(1, Ordering::Relaxed);
            work_order::pop(&mut q, all_cpus(), |_| work_order::Hint::default()).expect("not empty, under its lock")
        };
        HELPED[0].fetch_add(1, Ordering::Relaxed);
        take(job);
        HELPING.fetch_sub(1, Ordering::Relaxed);
    }
}

fn helper_priority() {
    // Keep the spawning thread's priority: recording can wait on this exact pipeline.
    // Linux cannot undo nice 10 without privilege, and the Win32 shim cannot boost it.
}

pub(super) fn scan_rewind_allowed(whole: bool) -> bool {
    work_order::rewind(whole, true, all_cpus())
}

/// Statistics: indices into STATS.
const SCANS: usize = 0;
const SCAN_NS: usize = 1;
const JOBS: usize = 2;
const PREPARED: usize = 3;
const FAILED: usize = 4;
const COMPILED: usize = 5;
const COMPILE_NS: usize = 6;
const PRESENT: usize = 7;
const DROPPED: usize = 8;
const AT_WAITS: usize = 9;
/// Draws: handed over, over the limit, prepared, pipelines created, their
/// ns, present already, failed or recording nothing.
/// Programs with a pipeline already handed over again (another spec of
/// them is a first use too).
const AGAIN: usize = 10;
/// Batched forms handed over (`submit_batched`), and those made.
const BATCHED: usize = 11;
const BATCHED_MADE: usize = 12;
/// Batched programs' run-time variants made beside them (`run_batched`).
const BATCHED_RT: usize = 13;
/// Optional stages handed over (`submit_optional`: dispatches' LOD-measuring variants).
const OPTIONAL: usize = 14;
/// Scanned stages whose descriptors cannot be those of their dispatch (`shaders::scanned_fits`).
const UNWRITTEN: usize = 15;
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// Compute programs whose pipeline was created or found present: scans skip
/// them before their per-scan limit (it filled with programs compiled
/// already and dropped the new ones further on).
static KNOWN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// A compute program has a pipeline now (`exec`).
pub fn note_program(addr: u64) {
    KNOWN.lock().get_or_insert_with(Default::default).insert(addr);
}

/// Whether compute program `addr` has a pipeline (made or found present).
pub fn has_pipeline(addr: u64) -> bool {
    KNOWN.lock().as_ref().is_some_and(|k| k.contains(&addr))
}

/// Most compute programs one scan hands over (16 lost the gain: a level's
/// first frames meet hundreds of programs; of those compiled ahead with 64,
/// 93% were used, run 20261016-214851).
const MAX_JOBS: usize = 64;

/// Whether missing pipelines are compiled ahead (`tune compile_ahead`:
/// worker threads; 0 off).
pub fn enabled() -> bool {
    super::tune::compile_ahead() > 0
}

/// `DS_COMPILE_AHEAD_MODE` (diagnosis): bit 0 scans at first uses, bit 1
/// stages prepared at label waits (default 3: both); bit 2 drops what a
/// scan found, bit 3 prepares it without creating pipelines.
fn mode() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("DS_COMPILE_AHEAD_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

/// Scans at first uses wanted.
pub fn at_first_uses() -> bool {
    enabled() && mode() & 1 != 0
}

/// Stages prepared at label waits handed over.
pub fn at_waits() -> bool {
    enabled() && mode() & 2 != 0
}

fn ensure_workers() {
    let want = super::tune::compile_ahead().min(16) as usize;
    while WORKERS.load(Ordering::Acquire) < want {
        let n = WORKERS.fetch_add(1, Ordering::AcqRel);
        if n >= want {
            WORKERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
        let name = format!("gpu-compile{n}");
        let r = crate::thread::spawn_host(
            &name.clone(),
            8 << 20,
            Box::new(move || {
                crate::log::set_thread_name(&name);
                crate::exception::arm_watch_current_thread(false);
                super::profile_this_thread("compile");
                worker();
            }),
        );
        if let Err(e) = r {
            crate::warn!("gpu: no compile worker ({e})");
            WORKERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
    }
}

/// Jobs finished by the workers (`work`).
static FINISHED: AtomicU64 = AtomicU64::new(0);
/// Jobs being run by the workers now.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// The workers' work for the shader progress (`crate::shaderprog`): (jobs queued, jobs being
/// run, jobs finished).
pub fn work() -> (usize, usize, u64) {
    (POOL.jobs.lock().len(), RUNNING.load(Ordering::Relaxed), FINISHED.load(Ordering::Relaxed))
}

/// Queued stages whose pipeline must be built from source, as far as that is known before their
/// turn (`crate::shaderprog`): a scanned stage's key is known only once a worker has prepared it.
pub fn queued_builds() -> u64 {
    POOL.jobs.lock().iter().filter(|j| matches!(j, Job::Prepared(_, true))).count() as u64
}

/// Whether no store holds the pipeline of `p`, asked as it is queued.
fn builds(p: &Prepared) -> bool {
    #[cfg(gpu_vulkan)]
    return !super::exec::compute_key_stored(p.tr.key);
    #[cfg(not(gpu_vulkan))]
    {
        let _ = p;
        false
    }
}

fn worker() {
    loop {
        let job = {
            let mut q = POOL.jobs.lock();
            loop {
                if let Some(s) = q.pop_front() {
                    RUNNING.fetch_add(1, Ordering::Relaxed);
                    break s;
                }
                POOL.cv.wait(&mut q);
            }
        };
        take(job);
    }
}

/// Scanned programs dropped because their dispatch had gone by (`still_ahead`).
static PASSED: AtomicU64 = AtomicU64::new(0);

/// Whether a program scanned at flip `found` is still ahead of its dispatch at flip `now`. A job
/// reads its descriptors when a worker comes to it, and a few flips later the memory they lay in
/// holds other data: with 3,000 to 4,000 jobs waiting all through GTA VI's opening (2026-12-30)
/// that made 1,693 versions of junk buffer formats, 2 s each, none of which a dispatch used, and
/// the workers never caught up. (While a dispatch waits for its pipeline no flip passes.)
fn still_ahead(found: u64, now: u64, kept: u64) -> bool {
    kept == 0 || now.saturating_sub(found) <= kept
}

/// `DS_AHEAD_KEEP`: for how many flips (default 2; 0: for ever, as before 2026-12-30).
fn kept_flips() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_AHEAD_KEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

#[cfg(test)]
#[test]
fn a_scanned_program_is_dropped_once_its_dispatch_has_gone_by() {
    assert!(still_ahead(10, 10, 2) && still_ahead(10, 12, 2));
    assert!(!still_ahead(10, 13, 2));
    assert!(still_ahead(10, 5000, 0), "the switch: kept for ever");
}

/// Does a job counted in `RUNNING`.
fn take(job: Job) {
    // A panic must not end the worker (its jobs would wait forever).
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::precompile::shared::guard::speculating(|| match job {
        Job::Regs(slot, found) => {
            if still_ahead(found, super::FRAMES.load(Ordering::Relaxed), kept_flips()) {
                run(&slot);
            } else {
                PASSED.fetch_add(1, Ordering::Relaxed);
            }
        }
        Job::Prepared(p, _) => {
            compile(&p);
            QUEUED.lock().retain(|&k| k != p.tr.key);
        }
        Job::Batched(slot) => run_batched(&slot),
        Job::Draw(d) => super::holes::scanned(|| run_draw(&d.0, d.1.as_deref(), &d.2)),
    })));
    FINISHED.fetch_add(1, Ordering::Relaxed);
    RUNNING.fetch_sub(1, Ordering::Relaxed);
}

/// Whether a draw that waits for its missing pipeline scans the draws after it
/// (`Cp::prefetch_gfx`; `DS_GFX_AHEAD=0` off; needs the workers, `enabled`).
pub fn gfx_ahead() -> bool {
    enabled() && gfx_ahead_steps() != 0
}

/// `DS_GFX_AHEAD` (diagnosis): 0 off, 2 the scan alone, 3 its draws prepared too but no pipeline
/// queued, else all of it.
fn gfx_ahead_steps() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_GFX_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// Scanned draws handed over once each per (vertex stage's registers, pixel stage's registers,
/// baked-state registers), by hash: the same programs with other descriptors are other
/// translations and pipelines (keyed by their programs' addresses, a first walk's worker waited
/// ~140 ms each for five pipelines of two program pairs one after another, 2026-11-19). At most
/// `DRAWS_SEEN_MAX` (then forgotten).
static DRAWS_SEEN: Mutex<Option<DrawsSeen>> = Mutex::new(None);
const DRAWS_SEEN_MAX: usize = 200_000;

/// What tells a scanned draw's pipeline from others, from the surest sign to the weakest.
#[derive(Clone, Copy)]
struct DrawKey {
    /// The programs' addresses, with what `holes` noted for them.
    programs: (u64, u64),
    /// The baked-state registers.
    state: u64,
    /// Both stages' registers, descriptors included.
    regs: (u64, u64),
}

#[derive(Default)]
struct DrawsSeen {
    draws: std::collections::HashSet<(u64, u64, u64)>,
    programs: std::collections::HashSet<(u64, u64)>,
    states: std::collections::HashSet<(u64, u64, u64)>,
}

impl DrawsSeen {
    /// Which of a scan's draws to hand over, and how many new ones are left for a later scan: first
    /// those with programs none had yet, then with other baked state, all of them, as each is likely
    /// a pipeline to make; then, up to `max` in all, those that differ in their registers alone,
    /// whose pipeline is mostly there. (In the scan's order,
    /// the limit went to the last kind: of 6,449 handed over 359 queued a pipeline, 9,567 were over
    /// it, and 26 of the 28 pipelines the command processor made itself in the longest frame were
    /// of programs never handed over; 2026-12-23.)
    fn pick(&mut self, keys: &[DrawKey], max: usize) -> (Vec<usize>, usize) {
        if self.draws.len() > DRAWS_SEEN_MAX {
            *self = Self::default();
        }
        let full = |k: &DrawKey| (k.regs.0, k.regs.1, k.state);
        let state = |k: &DrawKey| (k.programs.0, k.programs.1, k.state);
        let mut here = DrawsSeen::default();
        let mut ranked: [Vec<usize>; 3] = Default::default();
        for (i, k) in keys.iter().enumerate() {
            if k.programs.0 == 0 || self.draws.contains(&full(k)) || !here.draws.insert(full(k)) {
                continue;
            }
            let new_programs = here.programs.insert(k.programs) && !self.programs.contains(&k.programs);
            let new_state = here.states.insert(state(k)) && !self.states.contains(&state(k));
            ranked[if new_programs { 0 } else if new_state { 1 } else { 2 }].push(i);
        }
        let max = max.max(ranked[0].len() + ranked[1].len());
        let mut picked = ranked.concat();
        let over = picked.len().saturating_sub(max);
        picked.truncate(max);
        // (Those over the limit are not marked, so a later scan hands them over.)
        for k in picked.iter().map(|&i| &keys[i]) {
            self.draws.insert(full(k));
            self.programs.insert(k.programs);
            self.states.insert(state(k));
        }
        (picked, over)
    }
}

/// A stage snapshot's registers by hash (`DRAWS_SEEN`).
fn regs_hash(r: &shaders::StageRegs) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    r.sh.hash(&mut h);
    r.ctx.hash(&mut h);
    h.finish()
}
/// Scanned draws whose tables named formats that do not exist (`tune::odd_formats`): [left to
/// their draw, pipelines queued all the same], and with `odd_formats` 2 the keys draws used that
/// name one: [distinct, those of them made at the draw].
pub(crate) static ODD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A draw's pipeline key that names such a format (`odd_formats` 2; `created`: made at the draw).
pub(crate) fn note_odd_draw(hkey: u64, created: bool) {
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
    if SEEN.lock().get_or_insert_with(Default::default).insert(hkey) {
        ODD[2].fetch_add(1, Ordering::Relaxed);
        if created {
            ODD[3].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// At most this many new draws a scan, but for those of new programs or state (`DrawsSeen::pick`;
/// 64 left 89 of 305 out in a first boot's 240 s).
const MAX_DRAW_JOBS: usize = 128;
/// [scans, draws found, handed over, prepared, pipelines queued, made or queued already,
/// recording nothing, not prepared, over the per-scan limit, scan ns].
static GFX: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Hands the draws of a scan at a draw that waits (`Cp::prefetch_gfx`, after `ns` of
/// scanning) to the workers: each (programs, state) once.
pub fn submit_draws(draws: Vec<(Arc<Slot>, Option<Arc<Slot>>, super::exec::GfxRegs)>, ns: u64) {
    GFX[0].fetch_add(1, Ordering::Relaxed);
    GFX[1].fetch_add(draws.len() as u64, Ordering::Relaxed);
    GFX[9].fetch_add(ns, Ordering::Relaxed);
    if gfx_ahead_steps() == 2 {
        return;
    }
    let keys: Vec<DrawKey> = draws
        .iter()
        .map(|(vs, ps, regs)| {
            let (v, p) = (shaders::ngg_addr_of(vs.regs()), ps.as_ref().map_or(0, |p| shaders::ps_addr_of(p.regs())));
            // (With the holes noted for a program its pipelines are others: its draws are new again.)
            let noted = (super::holes::at(v), super::holes::at(p));
            DrawKey {
                programs: (v ^ noted.0, p ^ noted.1),
                state: regs.hash64(),
                regs: (regs_hash(vs.regs()) ^ noted.0, ps.as_ref().map_or(0, |p| regs_hash(p.regs())) ^ noted.1),
            }
        })
        .collect();
    let (picked, over) = DRAWS_SEEN.lock().get_or_insert_with(Default::default).pick(&keys, if all_cpus() { usize::MAX } else { MAX_DRAW_JOBS });
    GFX[8].fetch_add(over as u64, Ordering::Relaxed);
    let mut draws: Vec<_> = draws.into_iter().map(Some).collect();
    let jobs: Vec<Job> = picked.into_iter().filter_map(|i| draws[i].take()).map(|d| Job::Draw(Box::new(d))).collect();
    if jobs.is_empty() {
        return;
    }
    GFX[2].fetch_add(jobs.len() as u64, Ordering::Relaxed);
    ensure_workers();
    POOL.jobs.lock().extend(jobs);
    POOL.wake(true);
}

/// A scanned draw: its stages prepared from the registers the scan saw, then its pipeline
/// queued when missing (`exec::queue_gfx_ahead`).
fn run_draw(vs: &Slot, ps: Option<&Slot>, g: &super::exec::GfxRegs) {
    let prep = |s: &Slot| {
        let r = s.regs();
        let p = match r.kind {
            // (Its tables may not be written yet: the formats they hold are not noted.)
            StageKind::Vertex => shaders::with_scanned(|| shaders::prepare_ngg(r)),
            StageKind::Pixel => shaders::with_scanned(|| shaders::prepare_ps(r)),
            StageKind::Compute => return None,
        };
        // (`DS_COMPILE_TRACE=1`: the first stages not prepared and why.)
        if super::exec::compile_trace_on() && (p.is_err() || r.missed.load(Ordering::Relaxed)) {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 24 {
                let why = match &p {
                    Err(e) => e.clone(),
                    Ok(_) => format!("register {:#x} outside the snapshot", r.missed_reg.load(Ordering::Relaxed)),
                };
                crate::info!("compile ahead: a scanned draw's {:?} stage not prepared: {why}", r.kind);
            }
        }
        p.ok().filter(|_| !r.missed.load(Ordering::Relaxed))
    };
    let vertex = || match g.base_inst() {
        Some(slot) => shaders::with_base_instance(slot, || prep(vs)),
        None => prep(vs),
    };
    // (As `draw_inner`: only point and line lists take a mesh stage. A rect list's pipeline was asked for
    // with one, which is not supported, and its draw then made the pipeline itself.)
    // (Or triangles, of a program that culls them.)
    let v = if g.triangles() && shaders::culls_primitives(shaders::ngg_addr_of(vs.regs())) {
        shaders::with_triangles(vertex)
    } else if shaders::merged_lines(vs.regs(), g.prim()) {
        shaders::with_merged_lines(vertex)
    } else if g.points() {
        vertex()
    } else {
        shaders::without_mesh(vertex)
    };
    let Some(v) = v else {
        GFX[7].fetch_add(1, Ordering::Relaxed);
        return;
    };
    let p = match ps {
        Some(s) => match prep(s) {
            Some(p) => Some(p),
            None => {
                GFX[7].fetch_add(1, Ordering::Relaxed);
                return;
            }
        },
        None => None,
    };
    GFX[3].fetch_add(1, Ordering::Relaxed);
    // (Its tables are not written yet, as `scanned_fits` for dispatches: the draw will bind others.)
    let odd = shaders::odd_formats(&v.tr.spec.resources) || p.as_ref().is_some_and(|p| shaders::odd_formats(&p.tr.spec.resources));
    if odd && super::tune::odd_formats() == 1 {
        ODD[0].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if gfx_ahead_steps() == 3 {
        return;
    }
    let q = super::exec::queue_gfx_ahead(g, &v, p.as_ref());
    if odd && q == Some(true) {
        ODD[1].fetch_add(1, Ordering::Relaxed);
    }
    if q.is_none() && super::exec::compile_trace_on() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            crate::info!("compile ahead: a scanned draw of vs {:#x} ps {:#x} records nothing (as its registers read)", v.addr, p.as_ref().map_or(0, |p| p.addr));
        }
    }
    let k = match q {
        Some(true) => 4,
        Some(false) => 5,
        None => 6,
    };
    GFX[k].fetch_add(1, Ordering::Relaxed);
}

/// Prepares a program's batched form from `slot`'s registers and makes its
/// pipeline; the program is batched from then on (`shaders::batched_ready`).
fn run_batched(slot: &Arc<Slot>) {
    let regs = slot.regs();
    let addr = ((regs.sh(0x20C) as u64) | ((regs.sh(0x20D) as u64 & 0xFF) << 32)) << 8;
    let made = match shaders::with_batched(addr, || shaders::prepare_compute(regs, slot.wave64())) {
        Ok(p) if !regs.missed.load(Ordering::Relaxed) && p.tr.spec.batched => {
            STATS[PREPARED].fetch_add(1, Ordering::Relaxed);
            let t = std::time::Instant::now();
            let r = super::exec::precompile(&p);
            if r == Some(true) {
                STATS[COMPILED].fetch_add(1, Ordering::Relaxed);
                STATS[COMPILE_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            } else if r == Some(false) {
                STATS[PRESENT].fetch_add(1, Ordering::Relaxed);
            }
            // (`Some(None)`: made, and nothing of it is keyed by a format.)
            r.map(|_| shaders::run_time_spec(&p.tr.spec).map(|spec| (p.code_hash, spec)))
        }
        _ => None,
    };
    if made.is_some() {
        STATS[BATCHED_MADE].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[FAILED].fetch_add(1, Ordering::Relaxed);
    }
    shaders::batched_ready(addr, made.is_some());
    // Its run-time variant too when its formatted buffers were specialized (another key): a
    // later batched dispatch binding other formats takes it while its own key is made in the
    // background, instead of compiling that key where it stands (`shaders::with_fmt_rt`).
    // Made later, on a thread of its own below normal priority (`rt_later`): made at once, its
    // compile (twice the specialized one's for programs with several formatted buffers: about
    // 830k SPIR-V words against 440k, 12.5 s against 6.4 s) ran while the area's first
    // dispatches waited for it (`shaders::fmt_run_time` takes a variant in flight), as at the
    // Phalanx's death (a 21 s frame, 2026-11-30).
    if let Some(Some((code_hash, spec))) = made {
        if rt_delay().is_zero() {
            run_batched_rt(addr, code_hash, spec);
        } else {
            rt_later(addr, code_hash, spec);
        }
    }
}

/// Makes the run-time variant `spec` of the batched program at `addr`. Its spec was taken when the
/// program was prepared: by now its descriptor tables may hold something else, and what they said
/// then is all it depends on. (Until 2026-12-17 the stage was prepared again here, from its old
/// registers: a table reused meanwhile named any image type, programs were made for those, and the
/// driver's compiler crashed on one.)
fn run_batched_rt(addr: u64, code_hash: u64, spec: rdna::translate::Spec) {
    let t = std::time::Instant::now();
    let key=shaders::key_for_spec(code_hash,&spec);
    let made=super::precompile::shared::guard::build(key,|| {
        let tr=shaders::translate_code_at(addr,code_hash,spec)?;
        super::exec::precompile_translation(&tr,addr).ok_or_else(||"pipeline creation failed".to_string())
    });
    if made == Ok(true) {
        STATS[BATCHED_RT].fetch_add(1, Ordering::Relaxed);
        STATS[COMPILE_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// How long a batched program's run-time variant waits before it is made
/// (`DS_FMT_RT_DELAY_MS`, default 20 s; 0: made at once, after the
/// specialized one, as before).
fn rt_delay() -> std::time::Duration {
    static D: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::time::Duration::from_millis(std::env::var("DS_FMT_RT_DELAY_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000)))
}

/// Run-time variants waiting to be made: (due, program, its code's hash, spec).
static RT_LATER: Mutex<VecDeque<(std::time::Instant, u64, u64, rdna::translate::Spec)>> = Mutex::new(VecDeque::new());
static RT_CV: Condvar = Condvar::new();
static RT_WORKER: std::sync::Once = std::sync::Once::new();
static RT_NO_WORKER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Queues a run-time variant for the one `gpu-fmt-rt` thread, which makes
/// them one at a time below normal priority once due.
fn rt_later(addr: u64, code_hash: u64, spec: rdna::translate::Spec) {
    RT_LATER.lock().push_back((std::time::Instant::now() + rt_delay(), addr, code_hash, spec));
    RT_CV.notify_one();
    RT_WORKER.call_once(|| {
        let r = crate::thread::spawn_host(
            "gpu-fmt-rt",
            8 << 20,
            Box::new(|| {
                crate::log::set_thread_name("gpu-fmt-rt");
                crate::exception::arm_watch_current_thread(false);
                super::profile_this_thread("compile");
                unsafe {
                    crate::platform::os::Win32::System::Threading::SetThreadPriority(crate::platform::os::Win32::System::Threading::GetCurrentThread(), crate::platform::os::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL);
                }
                loop {
                    let (addr, code_hash, spec) = {
                        let mut q = RT_LATER.lock();
                        loop {
                            match q.front().map(|j| j.0) {
                                Some(due) if due <= std::time::Instant::now() => {
                                    let j = q.pop_front().unwrap();
                                    break (j.1, j.2, j.3);
                                }
                                Some(due) => {
                                    RT_CV.wait_until(&mut q, due);
                                }
                                None => RT_CV.wait(&mut q),
                            }
                        }
                    };
                    run_batched_rt(addr, code_hash, spec);
                }
            }),
        );
        if let Err(e) = r {
            crate::warn!("gpu: no thread for run-time variants ({e}); made where queued from now on");
            RT_NO_WORKER.store(true, Ordering::Release);
        }
    });
    if RT_NO_WORKER.load(Ordering::Acquire) {
        let jobs: Vec<_> = RT_LATER.lock().drain(..).collect();
        for (_, addr, code_hash, spec) in jobs {
            run_batched_rt(addr, code_hash, spec);
        }
    }
}

/// Hands the stage of a program marked batchable while it had a pipeline
/// (`shaders::mark_batchable`) to the workers: its batched pipeline is made
/// there, its dispatches stay unbatched meanwhile.
pub fn submit_batched(regs: shaders::StageRegs, wave64: bool) {
    ensure_workers();
    STATS[BATCHED].fetch_add(1, Ordering::Relaxed);
    POOL.jobs.lock().push_front(Job::Batched(Slot::new(regs, wave64)));
    POOL.wake(false);
}

fn run(slot: &Slot) {
    let regs = slot.regs();
    let p = match super::holes::scanned(|| shaders::with_scanned(|| shaders::prepare_compute(regs, slot.wave64()))) {
        Ok(p) if !regs.missed.load(Ordering::Relaxed) => p,
        r => {
            STATS[FAILED].fetch_add(1, Ordering::Relaxed);
            if super::exec::compile_trace_on() {
                // Each program's first failure and why (the scanned
                // registers' program address, COMPUTE_PGM_LO/HI).
                let why = match r {
                    Err(e) => e,
                    Ok(_) => format!("register {:#x} outside the snapshot", regs.missed_reg.load(Ordering::Relaxed)),
                };
                let addr = ((regs.sh(0x20C) as u64) | ((regs.sh(0x20D) as u64 & 0xFF) << 32)) << 8;
                static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
                if SEEN.lock().get_or_insert_with(Default::default).insert(addr) {
                    crate::info!("compile ahead: cs {addr:#x} not prepared: {why}");
                }
            }
            return;
        }
    };
    STATS[PREPARED].fetch_add(1, Ordering::Relaxed);
    if mode() & 8 != 0 {
        return;
    }
    // (Descriptors that name formats or image types its instructions cannot have: the tables are
    // not written yet, and the dispatch will bind others. GTA VI: 5 s of compiling each.)
    if !shaders::scanned_fits(&p, ((regs.sh(0x213) >> 1) & 0x1F).min(16) as u16) {
        STATS[UNWRITTEN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    compile(&p);
}

fn compile(p: &Prepared) {
    let t = std::time::Instant::now();
    let r = super::exec::precompile(p);
    if r.is_some() {
        note_program(p.addr);
    }
    match r {
        Some(true) => {
            STATS[COMPILED].fetch_add(1, Ordering::Relaxed);
            STATS[COMPILE_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Some(false) => {
            STATS[PRESENT].fetch_add(1, Ordering::Relaxed);
        }
        None => {
            STATS[FAILED].fetch_add(1, Ordering::Relaxed);
            if super::exec::compile_trace_on() {
                crate::info!("compile ahead: cs {:#x} pipeline not created", p.addr);
            }
        }
    }
}

/// `DS_AHEAD_AGAIN=0` (GTA VI): programs with a pipeline are not handed over again for other specs.
/// Its tables are written only just before their dispatch: the scans found ever new specs that no
/// dispatch used, and six cores compiled them without a pause.
fn again_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_AHEAD_AGAIN").ok().as_deref() != Some("0"))
}

/// Hands the compute stages of a scan (`Cp::prefetch_compiles`, after `ns`
/// of scanning) to the workers: the first of each program only.
pub fn submit(slots: Vec<Arc<Slot>>, ns: u64) {
    STATS[SCANS].fetch_add(1, Ordering::Relaxed);
    STATS[SCAN_NS].fetch_add(ns, Ordering::Relaxed);
    let max = if all_cpus() { usize::MAX } else { MAX_JOBS };
    let known = KNOWN.lock().clone().unwrap_or_default();
    let mut seen: Vec<(u64, bool)> = Vec::new();
    let mut jobs = Vec::new();
    // Programs with a pipeline already come after the others, within the
    // limit: a new spec of one (other descriptors: the title's engine
    // programs at a level change) is a first use too, which the workers
    // find only by preparing it (20 deferred-lighting programs of 1-2's
    // first frames compiled one by one on the graphics queue, 1-1.9 s each,
    // FINDINGS.md 2026-10-24).
    let mut again = Vec::new();
    for s in slots {
        if s.regs().kind != StageKind::Compute {
            continue;
        }
        let r = s.regs();
        let addr = ((r.sh(0x20C) as u64) | ((r.sh(0x20D) as u64 & 0xFF) << 32)) << 8;
        let k = (addr, s.wave64());
        if addr == 0 || seen.contains(&k) {
            continue;
        }
        seen.push(k);
        if known.contains(&addr) {
            if !again_wanted() {
                continue;
            }
            again.push(s);
            continue;
        }
        if jobs.len() >= max {
            STATS[DROPPED].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        jobs.push(s);
    }
    let room = max.saturating_sub(jobs.len());
    STATS[AGAIN].fetch_add(again.len().min(room) as u64, Ordering::Relaxed);
    jobs.extend(again.into_iter().take(room));
    if jobs.is_empty() || mode() & 4 != 0 {
        return;
    }
    ensure_workers();
    STATS[JOBS].fetch_add(jobs.len() as u64, Ordering::Relaxed);
    let found = super::FRAMES.load(Ordering::Relaxed);
    POOL.jobs.lock().extend(jobs.into_iter().map(|s| Job::Regs(s, found)));
    POOL.wake(true);
}

/// Hands a compute stage prepared while its command processor waited on a
/// label, whose pipeline is missing, to the workers (ahead of the queued
/// scans: it is the nearest to execution).
pub fn submit_prepared(p: Prepared) {
    // Once while queued (each label wait prepares the stages after it).
    {
        let mut q = QUEUED.lock();
        if q.contains(&p.tr.key) {
            return;
        }
        q.push(p.tr.key);
    }
    ensure_workers();
    STATS[AT_WAITS].fetch_add(1, Ordering::Relaxed);
    let build = builds(&p);
    POOL.jobs.lock().push_front(Job::Prepared(Box::new(p), build));
    POOL.wake(false);
}

/// Hands an optional compute stage whose pipeline is missing to the workers, after the work
/// queued: a dispatch's LOD-measuring variant (`exec`), which its dispatches run without until it
/// is made, so nothing waits on it. False when the workers are off (`enabled`) or it is queued
/// already. (From the `shader-prep` branch's 2ca6ed9d, 2026-11-23.)
pub fn submit_optional(p: Prepared) -> bool {
    if !enabled() {
        return false;
    }
    {
        let mut q = QUEUED.lock();
        if q.contains(&p.tr.key) {
            return false;
        }
        q.push(p.tr.key);
    }
    ensure_workers();
    STATS[OPTIONAL].fetch_add(1, Ordering::Relaxed);
    let build = builds(&p);
    POOL.jobs.lock().push_back(Job::Prepared(Box::new(p), build));
    POOL.wake(false);
    true
}

/// Optional stages handed over so far (`submit_optional`).
pub fn optional_count() -> u64 {
    STATS[OPTIONAL].load(Ordering::Relaxed)
}

/// `DS_SCAN_GOES_ON=0`: a scan at a first use ends with the buffer it starts in, as before
/// 2026-12-23 (for a comparison).
pub fn scan_goes_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SCAN_GOES_ON").ok().as_deref() != Some("0"))
}

/// Scans at first uses by why they ended.
struct Ends {
    /// The last buffer's end, the command limit, another packet; and the commands found.
    ends: [AtomicU64; 4],
    /// Those ended by another packet, by `why` (an opcode, 0x100 + a private operation, or
    /// another `ahead::END_*`).
    stops: [AtomicU64; 0x140],
}

/// Of dispatches, of draws.
static SCAN_ENDS: [Ends; 2] = [const { Ends { ends: [const { AtomicU64::new(0) }; 4], stops: [const { AtomicU64::new(0) }; 0x140] } }; 2];
/// Buffers those scans went on into.
static SCAN_BUFFERS: AtomicU64 = AtomicU64::new(0);
/// Those scans that went on past a CLEAR_STATE.
pub(super) static SCANS_PAST_CLEAR: AtomicU64 = AtomicU64::new(0);

/// A scan at a first use (`gfx`: a draw's) ended for `why` after finding `n` commands.
pub fn note_scan_end(gfx: bool, why: usize, n: usize) {
    let e = &SCAN_ENDS[gfx as usize];
    let k = match why {
        super::ahead::END_BUFFER => 0,
        super::ahead::END_MAX => 1,
        _ => 2,
    };
    if k == 2 {
        e.stops[why.min(0x13F)].fetch_add(1, Ordering::Relaxed);
    }
    e.ends[k].fetch_add(1, Ordering::Relaxed);
    e.ends[3].fetch_add(n as u64, Ordering::Relaxed);
}

pub fn note_scan_buffers(n: u32) {
    SCAN_BUFFERS.fetch_add(n as u64, Ordering::Relaxed);
}

fn scan_ends(gfx: bool) -> String {
    let e = &SCAN_ENDS[gfx as usize];
    let mut stops: Vec<(usize, u64)> = e.stops.iter().enumerate().map(|(k, c)| (k, c.load(Ordering::Relaxed))).filter(|x| x.1 > 0).collect();
    stops.sort_by(|a, b| b.1.cmp(&a.1));
    let stops: Vec<String> = stops.iter().take(6).map(|(k, n)| format!("{k:#x} {n}")).collect();
    let stops = if stops.is_empty() { String::new() } else { format!(" (by {})", stops.join(", ")) };
    let [end, max, other, found] = [0, 1, 2, 3].map(|k| e.ends[k].load(Ordering::Relaxed));
    format!("ended by their last buffer's end {end}, the command limit {max}, another packet {other}{stops}; {found} commands found")
}

/// One status line ("" before any scan).
pub fn status() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let g: Vec<u64> = GFX.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let gfx = big_status() + &if g[0] > 0 {
        format!(
            "    graphics pipelines queued ahead at draws that waited: {} scans ({} ms; {}; {} buffers gone on into and {} scans past a CLEAR_STATE, dispatches' scans included), {} draws found, {} handed over ({} over the per-scan limit), {} prepared, {} pipelines queued, {} made or queued already, {} recording nothing, {} not prepared; naming formats that do not exist: {} left to their draw, {} queued, {} keys draws used ({} made there)\n",
            g[0],
            g[9] / 1_000_000,
            scan_ends(true),
            SCAN_BUFFERS.load(Ordering::Relaxed),
            SCANS_PAST_CLEAR.load(Ordering::Relaxed),
            g[1],
            g[2],
            g[8],
            g[3],
            g[4],
            g[5],
            g[6],
            g[7],
            ODD[0].load(Ordering::Relaxed),
            ODD[1].load(Ordering::Relaxed),
            ODD[2].load(Ordering::Relaxed),
            ODD[3].load(Ordering::Relaxed)
        )
    } else {
        String::new()
    };
    if s[SCANS] == 0 && s[AT_WAITS] == 0 {
        return gfx;
    }
    let (waits, wait_ns, dups) = super::exec::inflight_stats();
    format!(
        "    pipelines compiled ahead: {} scans at first uses ({} ms; {}), {} programs handed to {} workers ({} of them with a pipeline already, for other specs; {} over the per-scan limit) and {} stages prepared at label waits, {} prepared, {} pipelines created ({} ms of compiles), {} present already, {} failed or not prepared, {} left out (tables not written yet), {} dropped (their dispatch gone by); command processors waited {} times for a pipeline in flight ({} ms), {} compiles of one pipeline avoided, {} programs batchable from a run's first dispatch, {} batched forms made in the background ({} handed over; {} run-time variants beside them)\n",
        s[SCANS],
        s[SCAN_NS] / 1_000_000,
        scan_ends(false),
        s[JOBS],
        WORKERS.load(Ordering::Relaxed),
        s[AGAIN],
        s[DROPPED],
        s[AT_WAITS],
        s[PREPARED],
        s[COMPILED],
        s[COMPILE_NS] / 1_000_000,
        s[PRESENT],
        s[FAILED],
        s[UNWRITTEN],
        PASSED.load(Ordering::Relaxed),
        waits,
        wait_ns / 1_000_000,
        dups,
        super::exec::BATCHABLE_AHEAD.load(Ordering::Relaxed),
        s[BATCHED_MADE],
        s[BATCHED],
        s[BATCHED_RT]
    ) + &helped() + &gfx
}

/// One status line ("" before any help).
fn helped() -> String {
    let [jobs, most, no_room] = [0, 1, 2].map(|k| HELPED[k].load(Ordering::Relaxed));
    if jobs + no_room == 0 {
        return String::new();
    }
    format!("    while the title's time stood still (`DS_PAUSE_ALL_CPUS`): {jobs} jobs taken by {} helpers, at most {most} at once; {no_room} looks found too little memory\n", HELPERS.load(Ordering::Relaxed))
}

/// Optional aggregate limit for driver shader compiles, shared by foreground, compute,
/// graphics and preparation callers. Relay pools are small too, but separate pools must
/// not each consume the whole CPU budget. Unset preserves normal Windows/player policy.
struct CompileGate {
    active: Mutex<usize>,
    wake: Condvar,
    limit: usize,
}
impl CompileGate {
    fn enter(&self) -> CompilePermit<'_> {
        let mut active = self.active.lock();
        while *active >= self.limit { self.wake.wait(&mut active); }
        *active += 1;
        CompilePermit(Some(self))
    }
}
pub struct CompilePermit<'a>(Option<&'a CompileGate>);
impl Drop for CompilePermit<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0 {
            *gate.active.lock() -= 1;
            gate.wake.notify_one();
        }
    }
}
pub fn driver_permit() -> CompilePermit<'static> {
    static GATE: std::sync::OnceLock<Option<CompileGate>> = std::sync::OnceLock::new();
    match GATE.get_or_init(|| std::env::var("DS_COMPILE_WORKERS").ok().and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0).map(|n| CompileGate { active: Mutex::new(0), wake: Condvar::new(), limit: n.min(16) })) {
        Some(gate) => gate.enter(),
        None => CompilePermit(None),
    }
}

/// Driver compiles of modules this large (SPIR-V words) take a permit of their own, for their
/// memory: several of GTA VI's 640k-780k-word compute programs were compiling at once when a
/// machine ran out of it (2026-12-18; most of that was the kept translations, `release_unused`).
pub const BIG_COMPILE_WORDS: usize = 300_000;

/// Memory a compile is taken to need, bytes per SPIR-V word. On RADV the process grew by up to
/// 1,056 MiB from before a burst to its height, ten or eleven programs of ~450k words under way:
/// ~226 a word, what the finished ones left included (2026-12-23, the kernel's high-water mark
/// read and reset every second; it stood no higher than the growth that stayed). Eight at once of
/// another title's, up to 862k words, behind a still picture: 7.0M words under way and 0.8 GiB
/// more in all, ~300 a word against the mean under way.
/// AMD's Windows driver: four at once of a third title's, 766k-770k words each, 3.07M in all, and
/// at most 1.0 GiB more of private memory from before the first to their height, whatever else
/// the process took meanwhile included: ~350 a word (2026-12-24, read about every 1.5 s).
/// Taken as about one and a half times the larger: a compile is let in once, and nothing looks again.
/// Metal (its compiler is a process of its own): eight of GTA VI's largest at once, 4.5-5.6 MB of
/// MSL each, about 900k words, took it to 5.0 GiB, ~750 a word, and 27 s against 75 s two at a
/// time (M4 Max, 2026-12-26).
const BIG_BYTES_PER_WORD: u64 = if cfg!(gpu_metal) { 1024 } else { 512 };
/// The largest programs that was measured on. A compiler's memory for one very large function need
/// not grow in step, so larger ones go two at a time, as on other drivers.
// RADV 26.3.1 custom ray driver, 2026-12-28: one 1,004,123-word module, a forced driver miss, peaked at
// 449,464 KiB for the entire process (458 bytes/word). Keep the other
// drivers' measured limits.
// Eight fresh-process forced misses on RADV26.2.4, 2026-12-29: up to1,037,362 translated words (1,037,391 after backend declarations),
// whole-process peaks439.61–470.69MiB (at most477.10bytes/word).512bytes/word covers all.
const BIG_MEASURED_WORDS: usize = if cfg!(all(gpu_vulkan, target_os = "linux")) { 1_037_391 } else if cfg!(gpu_metal) { 1_000_000 } else { 862_000 };

/// A standalone preparation has no game sharing its CPUs. Set before its workers start.
static PREPARING_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn preparing_only() {
    PREPARING_ONLY.store(true, Ordering::Relaxed);
}

pub(super) fn is_preparing_only() -> bool {
    PREPARING_ONLY.load(Ordering::Relaxed)
}

fn big_cpu_limit(cpus: usize, preparing: bool) -> usize {
    if cfg!(gpu_vulkan) && preparing { cpus.max(2) } else { (cpus / 2).max(2) }
}
/// Memory left alone by them. Less on macOS, where the free memory read leaves out what the system
/// would give up, and its own word on pressure is asked too (`big_room`): beside GTA VI's 20 GiB of
/// 36, 4 GiB let in one at a time, 15 s each, with half the CPU idle (2026-12-27).
const BIG_SPARE: u64 = if cfg!(target_os = "macos") { 2 << 30 } else { 4 << 30 };
/// Whether the driver in use is one of those that were measured on (RADV, AMD's on Windows, Metal). On
/// others two run at a time.
pub static BIG_MEASURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(cfg!(gpu_metal));

/// Whether one a recording thread waits for goes beside those under way, whatever the memory, while
/// no other such does. On Metal: with memory short one runs at a time, and GTA VI's frame stood
/// still for 37 s behind one made in the background (2026-12-27). One more is under 1 GiB.
const NOW_BESIDE: bool = cfg!(gpu_metal);

/// The large compiles under way: how many, the memory they are taken to need, and how many of
/// them a recording thread waits for.
struct BigGate {
    active: Mutex<(usize, u64, usize)>,
    /// Those waiting for their turn, by `Rank` (changed under `active`'s lock).
    waiting: [AtomicUsize; 3],
    wake: Condvar,
    /// [most at once, waits, ns waited].
    stats: [AtomicU64; 3],
}

/// Whether one more large compile may start beside `count` that need `held` bytes. One always
/// may. `room`: the memory free now, None when unknown or the driver's need is; `most`: at once.
fn big_admits(count: usize, held: u64, need: u64, room: Option<u64>, most: usize) -> bool {
    count == 0
        || match room {
            // (What those under way have taken already is counted twice: on the safe side.)
            Some(room) => count < most && room >= BIG_SPARE + held + need,
            None => count < most.min(2),
        }
}

/// Who waits for a large compile: made ahead for later, for this frame's scan, or by a thread that
/// records and cannot go on without it. A higher one goes first: with GTA VI's 60 programs of
/// 15 s each the frame stood behind those made ahead for later (2026-12-27).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Rank {
    Ahead,
    Scan,
    Now,
}

impl Rank {
    fn of(thread: &str) -> Rank {
        match thread {
            t if t.starts_with("gpu-prep") || t.starts_with("gpu-precompile") => Rank::Ahead,
            t if t.starts_with("gpu-compile") || t.starts_with("gpu-async") || t.starts_with("gpu-gfxasync") => Rank::Scan,
            _ => Rank::Now,
        }
    }
}

/// The calling thread's rank at the doors of the compiler.
pub(super) fn own_rank() -> usize {
    Rank::of(&crate::log::thread_name()) as usize
}

// Vulkan's extra urgent compile keeps the measured estimate and reserve, including the
// conservative second accounting of compiles already under way. Unknown room cannot bypass.
fn beside_room(held: u64, need: u64, free: Option<u64>) -> bool {
    let required = BIG_SPARE.checked_add(held).and_then(|n| n.checked_add(need));
    matches!((free, required), (Some(free), Some(required)) if free >= required)
}

/// A preparation hold has a live UI, so its first compile need not bypass the reserve for
/// foreground progress. Both active reservations and the next job must fit, even at count0.
fn pause_admits(count: usize, held: u64, need: u64, free: Option<u64>, most: usize) -> bool {
    count < most && beside_room(held, need, free)
}

impl BigGate {
    const fn new() -> Self {
        BigGate { active: Mutex::new((0, 0, 0)), waiting: [const { AtomicUsize::new(0) }; 3], wake: Condvar::new(), stats: [const { AtomicU64::new(0) }; 3] }
    }
    fn enter(&self, need: u64, most: usize, rank: Rank, room: impl Fn() -> Option<u64>) -> BigPermit<'_> {
        self.enter_with_vulkan_beside(need, most, rank, false, room)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn enter_with_vulkan_beside(&self, need: u64, most: usize, rank: Rank, beside: bool, room: impl Fn() -> Option<u64>) -> BigPermit<'_> {
        self.enter_when(need, || most, rank, beside, room)
    }

    /// Lets those waiting look again: more may run at once now.
    fn look_again(&self) {
        drop(self.active.lock());
        self.wake.notify_all();
    }

    fn enter_when(&self, need: u64, most: impl Fn() -> usize, rank: Rank, beside: bool, room: impl Fn() -> Option<u64>) -> BigPermit<'_> {
        let mut a = self.active.lock();
        let first = || self.waiting[rank as usize + 1..].iter().all(|w| w.load(Ordering::Relaxed) == 0);
        let now = rank == Rank::Now;
        let admits = |a: &(usize, u64, usize)| {
            if super::buildfirst::held() {
                let cap = if room().is_some() { most() } else { most().min(2) };
                return pause_admits(a.0, a.1, need, available_memory(), cap);
            }
            NOW_BESIDE && now && a.2 == 0 || {
                let free = room();
                big_admits(a.0, a.1, need, free, most())
                    || cfg!(gpu_vulkan) && beside && now && a.2 == 0 && beside_room(a.1, need, free)
            }
        };
        if !first() || !admits(&a) {
            let t = std::time::Instant::now();
            self.waiting[rank as usize].fetch_add(1, Ordering::Relaxed);
            // (One is under way, or a higher one waits for one that is: an end wakes this, and so
            // does a higher one that got its turn.)
            while !first() || !admits(&a) {
                if super::buildfirst::held() {
                    self.wake.wait_for(&mut a, std::time::Duration::from_millis(100));
                } else {
                    self.wake.wait(&mut a);
                }
            }
            self.waiting[rank as usize].fetch_sub(1, Ordering::Relaxed);
            self.wake.notify_all();
            self.stats[1].fetch_add(1, Ordering::Relaxed);
            self.stats[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        *a = (a.0 + 1, a.1 + need, a.2 + now as usize);
        self.stats[0].fetch_max(a.0 as u64, Ordering::Relaxed);
        BigPermit(Some((self, need, now)), None)
    }
}

pub struct BigPermit<'a>(Option<(&'a BigGate, u64, bool)>, Option<super::admission::Permit>);
impl Drop for BigPermit<'_> {
    fn drop(&mut self) {
        if let Some((gate, need, now)) = self.0 {
            let mut a = gate.active.lock();
            *a = (a.0 - 1, a.1 - need, a.2 - now as usize);
            // (All: another's need may fit where the first one's doesn't.)
            gate.wake.notify_all();
        }
    }
}

static BIG_GATE: BigGate = BigGate::new();

/// Whether a compile of `words` words goes by the free memory: its need is known, by its size and
/// the driver (`measured`). Others go two at a time.
pub(super) fn by_memory(words: usize, measured: bool) -> bool {
    measured && words <= BIG_MEASURED_WORDS
}

/// Whether macOS says memory is short (`kern.memorystatus_vm_pressure_level`: 1 is normal).
#[cfg(target_os = "macos")]
fn memory_pressure() -> bool {
    let (mut level, mut len) = (1i32, std::mem::size_of::<i32>());
    let r = unsafe { libc::sysctlbyname(c"kern.memorystatus_vm_pressure_level".as_ptr(), (&mut level as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
    r == 0 && level > 1
}

/// The memory free now, for the helpers.
pub(super) fn available_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    return Some(crate::sections::memory_room().1);
    #[cfg(target_os = "macos")]
    return ::platform::sys::physical_memory().map(|m| m.1);
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        return (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then(|| m.ullAvailPhys.min(m.ullAvailPageFile));
    }
}

fn free_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    return Some(crate::sections::memory_room().1);
    // (Those of its size whose need was measured go by the same.)
    #[cfg(not(target_os = "linux"))]
    return big_room(0);
}

/// The memory free now, for a compile that goes by it (`by_memory`).
fn big_room(words: usize) -> Option<u64> {
    #[cfg(target_os = "linux")]
    if by_memory(words, BIG_MEASURED.load(Ordering::Relaxed)) {
        return Some(crate::sections::memory_room().1);
    }
    #[cfg(target_os = "macos")]
    if by_memory(words, BIG_MEASURED.load(Ordering::Relaxed)) {
        // (Under pressure: one at a time.)
        return if memory_pressure() { Some(0) } else { ::platform::sys::physical_memory().map(|m| m.1) };
    }
    // (Private memory counts against the commit limit too, which can be the nearer end.)
    #[cfg(windows)]
    if by_memory(words, BIG_MEASURED.load(Ordering::Relaxed)) {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        return (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then(|| m.ullAvailPhys.min(m.ullAvailPageFile));
    }
    None
}

/// A permit for a driver compile of `words` SPIR-V words: none below [`BIG_COMPILE_WORDS`];
/// above it, as many at a time as the free memory allows, and at most half the CPUs
/// during play (all CPUs for Vulkan's standalone preparation, and while the title's time stands still).
/// `DS_BIG_COMPILES=<n>`: n at a time, whatever the memory.
/// Fallible Vulkan admission. Memory deferral is an unsupported preparation, not a
/// failed shader; binary restore/probes bypass this at the caller.
#[cfg(gpu_vulkan)]
pub fn native_permit(words: usize, program: u64) -> Result<BigPermit<'static>, String> {
    #[cfg(test)]
    if super::admission::calibration() { return Ok(big_permit(words)); }
    let known_driver = BIG_MEASURED.load(Ordering::Relaxed);
    let measured = by_memory(words, known_driver) || (cfg!(target_os="linux") && known_driver);
    let cap = if words > super::admission::SAFE_WORDS { 1 } else { big_fixed().unwrap_or_else(|| if all_cpus() { cpus() } else { (cpus()/2).max(1) }) };
    super::admission::enter_named(words, cap, Rank::of(&crate::log::thread_name()) as usize, measured, program)
        .map(|p| BigPermit(None, Some(p)))
}

pub fn big_permit(words: usize) -> BigPermit<'static> {
    if super::admission::held() && big_fixed().is_none() {
        let measured = by_memory(words, BIG_MEASURED.load(Ordering::Relaxed));
        let cap = if measured { cpus() } else { cpus().min(2) };
        return BigPermit(None, Some(super::admission::enter(words, cap, Rank::of(&crate::log::thread_name()) as usize, measured)));
    }
    if words < BIG_COMPILE_WORDS {
        return BigPermit(None, None);
    }
    // (Read at every look: a pause can begin while one waits.)
    let most = || big_cpu_limit(cpus(), PREPARING_ONLY.load(Ordering::Relaxed) || all_cpus());
    let need = words as u64 * BIG_BYTES_PER_WORD;
    let rank = Rank::of(&crate::log::thread_name());
    match big_fixed() {
        Some(n) => BIG_GATE.enter(need, n, rank, || Some(u64::MAX)),
        None => BIG_GATE.enter_when(need, most, rank, true, || big_room(words)),
    }
}

/// `DS_BIG_COMPILES`.
fn big_fixed() -> Option<usize> {
    static FIXED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *FIXED.get_or_init(|| std::env::var("DS_BIG_COMPILES").ok().and_then(|s| s.parse::<usize>().ok()).filter(|n| *n > 0).map(|n| n.min(16)))
}

/// One status line ("" before any large compile).
fn big_status() -> String {
    let [most, waits, ns] = [0, 1, 2].map(|k| BIG_GATE.stats[k].load(Ordering::Relaxed));
    if most == 0 {
        return String::new();
    }
    let rule = match big_fixed() {
        Some(n) => format!("{n} at a time by DS_BIG_COMPILES"),
        None if big_room(BIG_COMPILE_WORDS).is_some() => format!("by the free memory, two at a time over {BIG_MEASURED_WORDS} words"),
        None => "two at a time".into(),
    };
    format!("    large driver compiles (over {BIG_COMPILE_WORDS} words; {rule}): at most {most} at once, {waits} waited for their turn ({} ms)\n", ns / 1_000_000)
}

#[cfg(test)]
mod compile_limit_tests {
    use super::*;
    /// Separate fresh processes, forced driver misses; whole-process VmHWM includes translation
    /// and device setup. The measured-size model must include the largest calibrated modules.
    #[cfg(all(gpu_vulkan, target_os = "linux"))]
    #[test]
    fn calibrated_large_programs_use_the_measured_memory_model() {
        let samples = [(1_037_362usize, 474_128u64), (1_034_803, 477_232),
            (1_028_941, 476_772), (1_034_499, 481_988), (1_034_946, 475_748),
            (1_035_165, 479_512), (1_016_246, 450_508), (1_007_298, 450_160)];
        for (words, peak_kib) in samples {
            assert!((words as u64) * BIG_BYTES_PER_WORD >= peak_kib * 1024);
            assert!(by_memory(words, true), "{words} words were measured, not an unknown-size two-job fallback");
        }
    }

    #[test]
    fn the_full_set_pause_does_not_bypass_the_reserve_for_its_first_job() {
        let need = 512 << 20;
        assert!(!pause_admits(0, 0, need, None, 32));
        assert!(!pause_admits(0, 0, need, Some(BIG_SPARE + need - 1), 32));
        assert!(pause_admits(0, 0, need, Some(BIG_SPARE + need), 32));
        assert!(!pause_admits(1, need, need, Some(BIG_SPARE + need), 32));
        assert!(pause_admits(7, 7 * need, need, Some(BIG_SPARE + 16 * need), 32));
    }

    #[test]
    fn standalone_preparation_uses_the_cpus_that_play_leaves_free() {
        assert_eq!(big_cpu_limit(16, false), 8);
        assert_eq!(big_cpu_limit(1, false), 2);
        assert_eq!(big_cpu_limit(16, true), if cfg!(gpu_vulkan) { 16 } else { 8 });
        // More CPUs do not bypass the memory reserve or unknown driver limits.
        let need = 1_000_000 * BIG_BYTES_PER_WORD;
        let most = big_cpu_limit(16, true);
        assert!(!big_admits(2, 2 * need, need, Some(BIG_SPARE + 2 * need), most));
        assert!(!big_admits(2, 2 * need, need, None, most));
        assert!(big_admits(7, 7 * need, need, Some(BIG_SPARE + 16 * need), most));
        if cfg!(all(gpu_vulkan, target_os = "linux")) {
            assert!(by_memory(1_004_123, true));
            assert!(by_memory(1_037_362, true));
            assert!(by_memory(1_037_391, true));
            assert!(!by_memory(1_037_392, true));
        }
    }
    /// New programs first, then new state, whatever the limit; then other descriptors up to it.
    #[test]
    fn a_scan_hands_over_new_programs_first() {
        let d = |program: u64, state: u64, descriptors: u64| DrawKey { programs: (program, 9), state, regs: (program << 32 | descriptors, 0) };
        // Three draws of one pair, a repeat, another state of it, then two other pairs; no program.
        let keys = [d(1, 0, 0), d(1, 0, 1), d(1, 0, 2), d(1, 0, 1), d(1, 5, 0), d(2, 0, 0), d(3, 0, 0), d(0, 0, 0)];
        let mut seen = DrawsSeen::default();
        assert_eq!(seen.pick(&keys, 2), (vec![0, 5, 6, 4], 2));
        // The ones left over come with the next scan, and each draw once.
        assert_eq!(seen.pick(&keys, 4), (vec![1, 2], 0));
        assert_eq!(seen.pick(&keys, 4), (vec![], 0));
        // The limit holds back other descriptors alone, and those left over are still new later.
        let more = [d(4, 0, 0), d(5, 0, 0), d(5, 0, 1)];
        assert_eq!(seen.pick(&more, 1), (vec![0, 1], 1));
        assert_eq!(seen.pick(&[d(4, 0, 1), d(5, 0, 1), d(5, 0, 0)], 1), (vec![0], 1));
    }
    /// Large compiles run beside each other while the memory lasts, and one always runs.
    #[test]
    fn large_compiles_follow_the_free_memory() {
        let need = 450_000 * BIG_BYTES_PER_WORD;
        let fit = |room: Option<u64>, most: usize| {
            let mut n = 0;
            while n < 64 && big_admits(n, n as u64 * need, need, room, most) {
                n += 1;
            }
            n
        };
        assert_eq!(fit(Some(BIG_SPARE + 5 * need), 16), 5);
        assert_eq!(fit(Some(16 << 30), 8), 8);
        assert_eq!((fit(Some(BIG_SPARE), 16), fit(Some(0), 16)), (1, 1));
        // No reading, or a driver that wasn't measured.
        assert_eq!(fit(None, 16), 2);
        // Nor does a program larger than the measured ones go by the memory.
        assert_eq!([450_000, 861_835, BIG_MEASURED_WORDS, BIG_MEASURED_WORDS + 1, 1_500_000].map(|w| by_memory(w, true)), [true, true, true, false, false]);
        assert!(!by_memory(450_000, false));

        let gate = BigGate::new();
        let room = || Some(BIG_SPARE + 3 * need);
        std::thread::scope(|scope| {
            for _ in 0..12 {
                scope.spawn(|| {
                    let _permit = gate.enter(need, 16, Rank::Now, room);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                });
            }
        });
        assert!((1..=3).contains(&gate.stats[0].load(Ordering::Relaxed)));
        assert_eq!(*gate.active.lock(), (0, 0, 0));
    }
    /// One a recording thread waits for goes before those made ahead, whoever came first.
    #[test]
    fn the_frame_goes_before_what_is_made_ahead() {
        assert_eq!(["gpu-precompile0", "gpu-prep3", "gpu-compile2", "gpu-gfx-par3", "gpu-acb0x48"].map(Rank::of), [Rank::Ahead, Rank::Ahead, Rank::Scan, Rank::Now, Rank::Now]);
        let (gate, order) = (BigGate::new(), Mutex::new(Vec::new()));
        let one = || Some(0);
        std::thread::scope(|scope| {
            // (Held for the frame itself: the next one of its rank waits for it too, `NOW_BESIDE`.)
            let held = gate.enter(1, 16, Rank::Now, one);
            for (k, rank) in [Rank::Ahead, Rank::Ahead, Rank::Scan, Rank::Now].into_iter().enumerate() {
                let (gate, order) = (&gate, &order);
                scope.spawn(move || {
                    let _permit = gate.enter(1, 16, rank, one);
                    order.lock().push(rank);
                });
                while gate.waiting.iter().map(|w| w.load(Ordering::Relaxed)).sum::<usize>() != k + 1 {
                    std::thread::yield_now();
                }
            }
            drop(held);
        });
        assert_eq!(*order.lock(), [Rank::Now, Rank::Scan, Rank::Ahead, Rank::Ahead]);
        assert_eq!(*gate.active.lock(), (0, 0, 0));
    }
    /// With no memory for a second one, the frame's still goes beside one made in the background,
    /// and one such at a time.
    #[test]
    fn the_frame_does_not_wait_for_the_background() {
        if !NOW_BESIDE {
            return;
        }
        let gate = BigGate::new();
        let none = || Some(0);
        let _back = gate.enter(1, 16, Rank::Scan, none);
        let now = gate.enter(1, 16, Rank::Now, none);
        assert_eq!(*gate.active.lock(), (2, 2, 1));
        assert_eq!(gate.stats[1].load(Ordering::Relaxed), 0);
        std::thread::scope(|scope| {
            let second = scope.spawn(|| drop(gate.enter(1, 16, Rank::Now, none)));
            while gate.waiting[Rank::Now as usize].load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }
            assert!(!second.is_finished());
            drop(now);
        });
        assert_eq!(*gate.active.lock(), (1, 1, 0));
    }
    #[test]
    fn vulkan_urgent_room_keeps_the_budget() {
        assert!(!beside_room(100, 200, None));
        assert!(!beside_room(100, 200, Some(BIG_SPARE + 299)));
        assert!(beside_room(100, 200, Some(BIG_SPARE + 300)));
        assert!(!beside_room(u64::MAX, 1, Some(u64::MAX)));
        if !cfg!(gpu_vulkan) { return; }
        let gate = BigGate::new();
        let enough = || Some(BIG_SPARE + 2);
        let background = gate.enter(1, 1, Rank::Ahead, enough);
        let urgent = gate.enter_with_vulkan_beside(1, 1, Rank::Now, true, enough);
        assert_eq!(*gate.active.lock(), (2, 2, 1));
        drop(urgent); drop(background);
        assert_eq!(*gate.active.lock(), (0, 0, 0));
        for free in [None, Some(0)] {
            let background = gate.enter(1, 1, Rank::Ahead, || free);
            std::thread::scope(|scope| {
                let t = scope.spawn(|| drop(gate.enter_with_vulkan_beside(1, 1, Rank::Now, true, || free)));
                let start = std::time::Instant::now();
                while gate.waiting[Rank::Now as usize].load(Ordering::Relaxed) == 0 && !t.is_finished() && start.elapsed().as_secs() < 2 {
                    std::thread::yield_now();
                }
                let waiting = gate.waiting[Rank::Now as usize].load(Ordering::Relaxed);
                drop(background); t.join().unwrap();
                assert_eq!(waiting, 1, "no memory proof: urgent compile must wait");
            });
        }
    }

    #[test]
    fn aggregate_limit_and_release() {
        let gate = CompileGate { active: Mutex::new(0), wake: Condvar::new(), limit: 2 };
        let peak = AtomicUsize::new(0);
        let live = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let _permit = gate.enter();
                    let n = live.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(n, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    live.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert!((1..=2).contains(&peak.load(Ordering::SeqCst)));
        assert_eq!(*gate.active.lock(), 0);
    }
}

#[cfg(test)]
mod pause_tests {
    use super::*;

    #[test]
    fn helpers_fill_the_machine_but_for_the_recording_thread() {
        assert_eq!((helpers_wanted(16, 5), helpers_wanted(4, 2), helpers_wanted(2, 2)), (10, 1, 0));
    }

    /// 4 GiB stay free on Linux and Windows whatever the helpers do, and unknown room lets none in.
    #[test]
    fn helpers_leave_the_reserve_alone() {
        assert!(helper_room(0, Some(BIG_SPARE + HELPER_BYTES)) && !helper_room(1, Some(BIG_SPARE + HELPER_BYTES)));
        assert!(!helper_room(0, Some(BIG_SPARE)) && !helper_room(0, None));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a normal-priority process; native scheduler oracle, run alone"]
    fn a_helper_keeps_the_priority_of_the_recording_workers() {
        let inherited = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        assert_eq!(inherited, 0, "this oracle needs a normal-priority test process");
        let after = std::thread::spawn(|| {
            helper_priority();
            unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
        }).join().unwrap();
        assert_eq!(after, inherited, "a recording thread can wait for the helper's in-flight pipeline");
    }

    /// One that waits for its turn is let in when the limit rises, though none ended.
    #[test]
    fn a_higher_limit_lets_those_waiting_in() {
        let (gate, most, got) = (BigGate::new(), AtomicUsize::new(1), std::sync::atomic::AtomicBool::new(false));
        let first = gate.enter(1, 1, Rank::Scan, || Some(u64::MAX / 2));
        std::thread::scope(|s| {
            s.spawn(|| {
                let _p = gate.enter_when(1, || most.load(Ordering::Relaxed), Rank::Scan, false, || Some(u64::MAX / 2));
                got.store(true, Ordering::Release);
            });
            while gate.waiting[Rank::Scan as usize].load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }
            assert!(!got.load(Ordering::Acquire));
            most.store(2, Ordering::Relaxed);
            gate.look_again();
            while !got.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        });
        drop(first);
    }
}
