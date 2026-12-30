//! Build programs handed over by the title before its clock goes on.
//!
//! The inventory and guesses belong to `precompile`; this module only owns scheduling. A real
//! dispatch still chooses its actual spec. The setting does not disable `shaderpause`'s guard.
use parking_lot::{Condvar, Mutex};
use super::compbench::PreparationOutcome as Outcome;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const SPARE: u64 = 4 << 30;
const POLL: Duration = Duration::from_millis(50);
// Two seconds joins the two boot waves in the traced object handoffs and the stepped level
// handoff (OBJECT-SETS desk study, 2026-12-29); short isolated arrivals remain background work.
const QUIET: Duration = Duration::from_secs(2);
const SET_MIN: usize = 32;
static STARTED: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);
static SINCE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn setting(env: Option<&str>, chosen: Option<&str>) -> bool {
    match env.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => chosen.unwrap_or("on") == "on",
    }
}

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let chosen = crate::hdr::advanced_file().and_then(|f| dsconfig::advanced::BUILD_SHADERS_FIRST.chosen_in(&f).map(str::to_string));
        setting(std::env::var("DS_BUILD_SHADERS_FIRST").ok().as_deref(), chosen.as_deref())
    })
}

/// Called with the advanced settings loaded, before the title creates its first object.
pub fn configure() {
    super::precompile::guesses_in_pauses(enabled());
}

pub fn held() -> bool { HELD.load(Ordering::Acquire) }

/// A reservation includes translation and the driver's expansion; native SPIR-V permits still
/// apply. Code words are only a conservative scheduling estimate, never part of a shader key.
fn reservation(words: usize) -> u64 {
    if super::admission::enabled() { 0 } else { (512u64 << 20).saturating_add((words as u64).saturating_mul(32 << 10)) }
}

fn admits(active: usize, reserved: u64, need: u64, free: Option<u64>, threads: usize) -> bool {
    active < threads && free.is_some_and(|f| SPARE.checked_add(reserved).and_then(|n| n.checked_add(need)).is_some_and(|n| f >= n))
}

/// State under the admission lock. Skip and dequeue share it: once skipped, no new whole-machine
/// admission is possible. Already-admitted compiler calls finish safely.
struct Batch<T> {
    jobs: VecDeque<(T, u64)>,
    active: usize,
    reserved: u64,
    done: usize,
    total: usize,
    failed: usize,
    ready: usize,
    omitted: usize,
    skipped: bool,
    paused: bool,
}

impl<T> Batch<T> {
    fn new(jobs: impl IntoIterator<Item = (T, u64)>) -> Self {
        let jobs: VecDeque<_> = jobs.into_iter().collect();
        Self { total: jobs.len(), jobs, active: 0, reserved: 0, done: 0, failed: 0, ready: 0, omitted: 0, skipped: false, paused: false }
    }
    #[cfg(test)]
    fn take(&mut self, free: Option<u64>, threads: usize, demanded: bool) -> Option<(T, u64)> {
        self.take_eligible(free, threads, |_| !demanded)
    }
    fn take_eligible(&mut self, free: Option<u64>, threads: usize, eligible: impl Fn(&T) -> bool) -> Option<(T, u64)> {
        let cap = if self.paused && !self.skipped { threads } else { 1 };
        let fits = |(job, need): &(T, u64)| eligible(job) && admits(self.active, self.reserved, *need, free, cap);
        let at = if super::admission::enabled() { self.jobs.iter().position(fits)? }
            else { if !fits(self.jobs.front()?) { return None; } 0 };
        let need = self.jobs[at].1;
        let item = self.jobs.remove(at)?;
        self.active += 1;
        self.reserved += need;
        Some(item)
    }
    fn finish(&mut self, need: u64, outcome: Outcome) {
        self.active -= 1;
        self.reserved -= need;
        self.done += 1;
        self.failed += usize::from(outcome == Outcome::Failed);
        self.omitted += usize::from(outcome == Outcome::Skipped);
        self.ready += usize::from(outcome.ready());
    }
    fn drained(&self) -> bool { self.jobs.is_empty() && self.active == 0 }
}

type Work = (Mutex<Batch<super::before_play::Ahead>>, Condvar);
static CURRENT: Mutex<Option<std::sync::Arc<Work>>> = Mutex::new(None);

/// Ready pipelines, total jobs and unsuccessful attempts in the active held set.
pub fn progress() -> Option<(u64, u64, u64)> {
    if !held() { return None; }
    let current = CURRENT.lock();
    let batch = current.as_ref()?.0.lock();
    Some((batch.ready as u64, batch.total as u64, (batch.failed + batch.omitted) as u64))
}

fn release_clock() {
    if HELD.swap(false, Ordering::AcqRel) {
        super::precompile::build_pause(false);
        super::compile::build_pause_changed();
        super::buildtrace::guests();
        crate::hle::kernel::time::run_clock(crate::hle::kernel::time::Stop::BuildFirst);
        let seconds = SINCE.lock().take().map_or(0.0, |t| t.elapsed().as_secs_f64());
        crate::info!("build before play: pause ended after {seconds:.6} s");
    }
}

/// The player's immediate continuation: share admission's lock, then release the separate hold.
/// The in-flight jobs keep their normal priority; one worker finishes the rest in spare time.
pub fn continue_now() -> bool {
    let current = CURRENT.lock();
    let Some(work) = current.as_ref() else { return false };
    let mut batch = work.0.lock();
    if !held() { return false; }
    batch.skipped = true;
    batch.paused = false;
    release_clock();
    work.1.notify_all();
    crate::info!("build before play: player continued at {} / {}; in-flight builds finish safely", batch.done, batch.total);
    true
}

pub fn key_down(vk: u8, repeat: bool) -> bool {
    !crate::panel::active() && vk == 0x0d && !repeat && continue_now()
}

#[derive(Default)]
struct PadAction { previous: u32, swallowed: u32 }
impl PadAction {
    fn step(&mut self, held: bool, panel: bool, buttons: u32) -> (bool, bool) {
        let pressed = buttons & !self.previous;
        self.previous = buttons;
        self.swallowed &= buttons;
        if self.swallowed != 0 { return (false, true); }
        if held && !panel && pressed & 1 != 0 {
            self.swallowed = buttons;
            return (true, true);
        }
        (false, false)
    }
}

/// Confirm is consumed before the title's dialogs see it, until every held button is released.
pub fn pad_input(buttons: u32) -> bool {
    static ACTION: Mutex<PadAction> = Mutex::new(PadAction { previous: 0, swallowed: 0 });
    let (skip, taken) = ACTION.lock().step(held(), crate::panel::active(), buttons);
    if skip {
        crate::input::swallow_pad(buttons);
        continue_now();
    }
    taken
}

/// A title thread stops at a frame boundary. The vblank and input threads remain free to draw
/// progress and accept Go on now; other title threads can still hand over more objects.
pub fn boundary() {
    while held() && !super::shutting_down() {
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Vblank starts a single coordinator, never doing inventory analysis or building on vblank.
pub fn tick() {
    // Keep the reserve watch alive even while the coordinator is analysing a new inventory.
    if held() && super::compile::available_memory().is_some_and(|f| f < SPARE) {
        super::admission::memory_short();
        if continue_now() { crate::warn!("build before play: memory reserve reached; the game goes on"); }
    }
    if STARTED.load(Ordering::Acquire) || !enabled() || super::before_play::handed_over().0 == 0 { return; }
    if STARTED.swap(true, Ordering::AcqRel) { return; }
    if let Err(e) = crate::thread::spawn_host("shader-build-first", 8 << 20, Box::new(|| {
        crate::log::set_thread_name("shader-build-first");
        crate::exception::arm_watch_current_thread(false);
        if std::panic::catch_unwind(coordinate).is_err() {
            if let Some(work) = CURRENT.lock().as_ref() { work.0.lock().paused = false; }
            release_clock();
            crate::warn!("build before play: coordinator failed; the game goes on");
        }
    })) {
        STARTED.store(false, Ordering::Release);
        crate::warn!("build before play: no coordinator ({e}); the game goes on");
    }
}

/// Required recorded versions are held even in a tiny handover. The set threshold
/// is for guesses alone; a fully prepared start still has no pause or progress box.
pub(super) fn is_set(objects: usize, missing: usize, recorded: bool) -> bool {
    missing != 0 && (recorded || (objects >= SET_MIN && missing >= SET_MIN))
}

/// The inventory in hand and what it said so far.
struct Looking {
    inventory: std::sync::Arc<super::before_play::Inventory>,
    since: std::time::Instant,
    taken: Option<std::time::Instant>,
    set: SetSoFar,
}

/// Between two pieces of one inventory.
const PIECES: Duration = Duration::from_millis(250);

/// Whether a set pauses the title, decided piece by piece.
#[derive(Default)]
struct SetSoFar { objects: usize, missing: usize, recorded: bool, paused: bool }

impl SetSoFar {
    /// Whether the pause begins with this piece of `missing` builds. Once a set: a player who chose
    /// to go on is not stopped again by its next piece.
    fn pauses(&mut self, missing: usize, recorded: bool) -> bool {
        self.missing += missing;
        self.recorded |= recorded;
        let begins = !self.paused && is_set(self.objects, self.missing, self.recorded);
        self.paused |= begins;
        begins
    }
}

impl Looking {
    /// Half the machine looks: the title still runs, and a fully prepared set never stops it.
    fn begin(most: usize) -> Self {
        let (inventory, helpers) = super::before_play::Inventory::of_new(most);
        let inventory = std::sync::Arc::new(inventory);
        for n in 0..helpers {
            let i = inventory.clone();
            let help = move || {
                crate::log::set_thread_name(&format!("gpu-prep-look{n}"));
                crate::exception::arm_watch_current_thread(false);
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| i.help())).is_err() {
                    crate::warn!("build before play: a helper of the inventory failed; its program is left to its first use");
                }
            };
            if let Err(e) = crate::thread::spawn_host(&format!("gpu-prep-look{n}"), 8 << 20, Box::new(help)) {
                // (Its share is the others'; the last one that cannot start is this thread.)
                crate::warn!("build before play: no helper for the inventory ({e})");
                inventory.without_helper(n + 1 == helpers);
            }
        }
        let set = SetSoFar { objects: inventory.objects(), ..Default::default() };
        Self { inventory, since: std::time::Instant::now(), taken: None, set }
    }

    fn pauses(&mut self, missing: usize, recorded: bool) -> bool {
        self.set.pauses(missing, recorded)
    }

    /// The missing builds found since the last piece, the set's size, and whether that was the last.
    fn piece(&mut self) -> Option<(Vec<super::before_play::Ahead>, usize, bool)> {
        let last = self.inventory.finished();
        if !last && (self.taken.is_some_and(|t| t.elapsed() < PIECES) || !self.inventory.has_found()) {
            return None;
        }
        self.taken = Some(std::time::Instant::now());
        Some((self.inventory.take_missing(), self.inventory.objects(), last))
    }

    fn end(self) {
        let unlisted = self.inventory.take_unlisted();
        crate::info!("build before play: inventory of {} objects in {:.1} s: {} missing, {} programs outside the list left for later",
            self.inventory.objects(), self.since.elapsed().as_secs_f64(), self.set.missing, unlisted.len());
        if !super::precompile::shared::loading::has_list() && !unlisted.is_empty() {
            guess_later(unlisted);
        }
    }
}

/// Limit retained code/specs while amortizing the complete store comparison over objects.
const GUESS_CHUNK: usize = 512;
/// Inventory waves may overlap; only one guess analyser may walk programs and the store.
static GUESS_SCAN: Mutex<()> = Mutex::new(());

/// Unlisted programs are analysed in spare time, then compared as bounded groups.
/// Native compilation keeps the existing single-worker background admission.
fn guess_later(programs: Vec<(u64, u64)>) {
    let r = crate::thread::spawn_host("gpu-prep-guess", 8 << 20, Box::new(move || {
        crate::log::set_thread_name("gpu-prep-guess");
        crate::exception::arm_watch_current_thread(false);
        if !low_priority() {
            crate::warn!("unlisted shader guesses: low priority unavailable; left to first use");
            return;
        }
        let _one = GUESS_SCAN.lock();
        for batch in programs.chunks(GUESS_CHUNK) {
            let began = std::time::Instant::now();
            let cpu = super::buildtrace::cpu_ns();
            let mut wanted = Vec::new();
            for &(addr, hash) in batch {
                while (held() || super::shaderpause::recording_demand()) && !super::shutting_down() {
                    std::thread::sleep(POLL);
                }
                if super::shutting_down() {
                    return;
                }
                wanted.extend(std::panic::catch_unwind(|| super::before_play::guess_work(addr, hash)).unwrap_or_default());
            }
            let possible = wanted.len();
            let jobs = super::precompile::shared::reconcile::missing(wanted);
            let cpu = cpu.zip(super::buildtrace::cpu_ns()).map(|(a,b)| b.saturating_sub(a).to_string()).unwrap_or_else(|| "unknown".into());
            crate::info!("shader guess batch: {} objects, {possible} possible builds, {} missing variants; wall_ms={:.3} cpu_ns={cpu} includes_reconcile=true", batch.len(), jobs.len(), began.elapsed().as_secs_f64() * 1000.0);
            if !jobs.is_empty() {
                defer_unlisted(jobs);
            }
        }
    }));
    if let Err(e) = r {
        crate::warn!("unlisted shader guesses: no thread ({e}); left to first use");
    }
}

fn coordinate() {
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get()).clamp(1, 64);
    let work = std::sync::Arc::new((Mutex::new(Batch::new([])), Condvar::new()));
    *CURRENT.lock() = Some(work.clone());
    let mut workers = 0;
    let mut traced = std::time::Instant::now();
    let mut looking: Option<Looking> = None;
    while !super::shutting_down() {
        let (objects, quiet) = super::before_play::handed_over();
        if looking.is_none() && objects > 0 && quiet.is_some_and(|q| q >= QUIET) && super::hal::ready() && super::fixedva::settled() {
            // This takes just the newly handed-over objects, including graphics pairs whose
            // other stage arrived earlier. Inventory analysis never runs on the vblank thread.
            looking = Some(Looking::begin((threads / 2).max(1)));
        }
        // What the inventory found since the last look, at once the first time and then in larger
        // pieces (each is compared with the stores as a whole).
        let piece = looking.as_mut().and_then(|l| l.piece());
        if let Some((found, objects, last)) = piece {
            let (jobs,later)=split_inventory(found);
            if !jobs.is_empty() {
                let l = looking.as_mut().unwrap();
                let pause = l.pauses(jobs.len(), jobs.iter().any(|a| a.why==super::before_play::Why::Recorded));
                let mut b = work.0.lock();
                // (Not within a pause: its next piece adds to what the player sees.)
                if b.drained() && !b.paused { b.done = 0; b.total = 0; b.failed = 0; b.ready = 0; b.omitted = 0; }
                b.total += jobs.len();
                b.jobs.extend(jobs.into_iter().map(|a| { let n = reservation(a.words); (a, n) }));
                // Primary work already pending is sorted with the new set, largest first.
                b.jobs.make_contiguous().sort_by_key(|(a, _)| a.order());
                if pause {
                    b.skipped = false;
                    b.paused = true;
                    if !held() {
                        super::admission::new_set();
                        super::precompile::build_pause(true);
                        crate::hle::kernel::time::stop_clock(crate::hle::kernel::time::Stop::BuildFirst);
                        *SINCE.lock() = Some(std::time::Instant::now());
                        HELD.store(true, Ordering::Release);
                        super::buildtrace::guests();
                        crate::info!("build before play: pause, {} builds so far, {objects} new objects, up to {threads} normal-priority workers, 4 GiB reserve", b.total);
                    }
                }
                drop(b);
                // A fully kept start creates no builder workers. Small arrivals need only one;
                // a later full set expands that pool while the clock is held.
                let want = if pause { threads } else { 1 };
                for n in workers..want {
                    if spawn_worker(&work, threads, n) { workers += 1; } else { break; }
                }
                if workers == 0 {
                    work.0.lock().paused = false;
                    release_clock();
                    crate::warn!("build before play: no workers; the existing just-in-time path remains active");
                    return;
                }
                work.1.notify_all();
                if pause { super::compile::pause_began(); }
            }
            // Start the low-priority lane only after the held set is decided.
            if !later.is_empty(){defer_unlisted(later);}
            if last {
                looking.take().unwrap().end();
            }
        }
        {
            let mut b = work.0.lock();
            if super::compile::available_memory().is_some_and(|f| f < SPARE) { super::admission::memory_short(); }
            if super::admission::pressure() && b.paused {
                b.skipped = true;
                b.paused = false;
                release_clock();
                work.1.notify_all();
                crate::warn!("build before play: memory reserve reached; remaining work left to first use");
            }
            // Bounded translation look-ahead: a native-memory waiter must not prevent the next
            // smaller program from being translated. Actual native compiles remain CPU-limited.
            if super::admission::enabled() && b.paused && !b.jobs.is_empty()
                && b.active >= workers && super::admission::waiting() > 0 && workers < threads * 2
                && super::compile::available_memory().is_some_and(|f| f >= super::admission::START_FREE)
            {
                drop(b);
                if spawn_worker(&work, threads, workers) { workers += 1; }
                b = work.0.lock();
            }
            if held() && traced.elapsed() >= Duration::from_secs(1) {
                crate::info!("build admission: workers={} jobs_active={} queue={} queue_idle={}; {}", workers, b.active, b.jobs.len(), workers.saturating_sub(b.active), super::admission::trace());
                traced = std::time::Instant::now();
            }
            // Keep the same hold for objects still being handed over, until the whole set is
            // quiet and listed. An explicit Go on now bypasses this immediately.
            if b.paused && b.drained() && looking.is_none() && super::before_play::handed_over().0 == 0 {
                b.paused = false;
                release_clock();
                crate::info!("build before play: set finished, {} / {} ready, {} attempts, {} failed, {} unsupported", b.ready, b.total, b.done, b.failed, b.omitted);
            }
        }
        std::thread::sleep(POLL);
    }
    work.0.lock().paused = false;
    release_clock();
    work.1.notify_all();
}

/// The builds that hold the title, and those without a proof that they are needed: for the
/// background lane, however many (`before_play::Ahead::is_guess`).
pub(super) fn split_inventory(jobs:Vec<super::before_play::Ahead>)->(Vec<super::before_play::Ahead>,Vec<super::before_play::Ahead>) {
    split_inventory_for(jobs,super::precompile::shared::loading::has_list())
}

pub(super) fn split_inventory_for(jobs:Vec<super::before_play::Ahead>,listed:bool)->(Vec<super::before_play::Ahead>,Vec<super::before_play::Ahead>) {
    let (recorded, guesses): (Vec<_>,Vec<_>)=jobs.into_iter().partition(|a|!a.is_guess());
    (recorded,if listed {Vec::new()} else {guesses})
}

struct Later {
    jobs:Mutex<VecDeque<super::before_play::Ahead>>,
    wake:Condvar,
    disabled:AtomicBool,
}
static LATER:std::sync::OnceLock<std::sync::Arc<Later>>=std::sync::OnceLock::new();

pub(super) fn low_priority()->bool {
    #[cfg(target_os="linux")]
    { unsafe {libc::getpriority(libc::PRIO_PROCESS,0)>=10 || libc::setpriority(libc::PRIO_PROCESS,0,10)==0} }
    #[cfg(not(target_os="linux"))]
    {
        use crate::platform::os::Win32::System::Threading::{GetCurrentThread,SetThreadPriority,THREAD_PRIORITY_LOWEST};
        unsafe {SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_LOWEST)!=0}
    }
}

fn background_allowed(pressure:bool,held:bool,recording:bool)->bool {
    !pressure && !held && !recording
}

fn defer_unlisted(jobs:Vec<super::before_play::Ahead>) {
    if super::precompile::shared::loading::has_list(){return;}
    let queue=LATER.get_or_init(|| {
        let queue=std::sync::Arc::new(Later{jobs:Mutex::new(VecDeque::new()),wake:Condvar::new(),disabled:AtomicBool::new(false)});
        let worker=queue.clone();
        if let Err(e)=crate::thread::spawn_host("gpu-prep-later",8<<20,Box::new(move||{
            crate::log::set_thread_name("gpu-prep-later");
            crate::exception::arm_watch_current_thread(false);
            if !low_priority(){
                let mut jobs=worker.jobs.lock();worker.disabled.store(true,Ordering::Release);jobs.clear();
                crate::warn!("unlisted shader guesses: low priority unavailable; left to first use");
                return;
            }
            loop {
                let job={
                    let mut jobs=worker.jobs.lock();
                    loop {
                        if super::shutting_down(){return;}
                        let free=super::compile::available_memory();
                        let eligible=background_allowed(super::admission::pressure(),held(),super::shaderpause::recording_demand());
                        let at=eligible.then(||jobs.iter().position(|a|admits(0,0,reservation(a.words),free,1))).flatten();
                        if let Some(at)=at {break jobs.remove(at).unwrap();}
                        worker.wake.wait_for(&mut jobs,POLL);
                    }
                };
                let (kind,key)=job.fingerprint();
                let trace=super::buildtrace::begin("job-guess",kind,key,job.words);
                let _=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||super::before_play::build(&job,|_|{})));
                drop(trace);
            }
        })){
            queue.disabled.store(true,Ordering::Release);
            crate::warn!("unlisted shader guesses: no background worker ({e}); left to first use");
        }
        queue
    });
    let mut pending=queue.jobs.lock();
    if queue.disabled.load(Ordering::Acquire){return;}
    pending.extend(jobs);
    pending.make_contiguous().sort_by_key(|a|a.order());
    queue.wake.notify_one();
}

fn spawn_worker(work: &std::sync::Arc<Work>, threads: usize, n: usize) -> bool {
    let w = work.clone();
    let name = format!("gpu-prep-first{n}");
    match crate::thread::spawn_host(&name.clone(), 8 << 20, Box::new(move || {
        crate::log::set_thread_name(&name);
        crate::exception::arm_watch_current_thread(false);
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker(&w, threads, n))).is_err() {
            crate::warn!("build before play: a worker failed");
        }
    })) {
        Ok(()) => true,
        Err(e) => { crate::warn!("build before play: no worker ({e})"); false }
    }
}

/// Required recorded work can finish a foreground dependency in a full pause. Speculation
/// never starts beside a recording wait; in play only recorded background work is eligible.
fn runnable(guess: bool, paused: bool, demanded: bool) -> bool {
    if guess { paused && !demanded } else { paused || !demanded }
}

fn worker(work: &Work, threads: usize, number: usize) {
    let limit = if super::admission::enabled() { threads * 2 } else { threads };
    loop {
        let (job, need) = {
            let mut b = work.0.lock();
            loop {
                if super::shutting_down() { return; }
                if super::admission::pressure() { work.1.wait_for(&mut b, POLL); continue; }
                let paused = b.paused && !b.skipped;
                let demand = super::shaderpause::recording_demand();
                if super::admission::enabled() && !super::compile::available_memory().is_some_and(|f| f >= super::admission::START_FREE) {
                    super::admission::idle(number, Some("free-below-5GiB-or-unknown"));
                    work.1.wait_for(&mut b, POLL);
                    continue;
                }
                if let Some(j) = b.take_eligible(super::compile::available_memory(), limit, |a| runnable(a.is_guess(), paused, demand)) {
                    super::admission::idle(number, None);
                    break j;
                }
                super::admission::idle(number, Some(if b.jobs.is_empty() { "queue-empty" }
                    else if demand { "recording-demand-or-background-limit" }
                    else if !paused { "background-limit-or-speculation-deferred" } else { "admission-limit" }));
                work.1.wait_for(&mut b, POLL);
            }
        };
        let (kind, key) = job.fingerprint();
        let phase=match job.why {
            super::before_play::Why::Recorded=>"job-recorded",
            super::before_play::Why::BackgroundGuess=>"job-guess",
            super::before_play::Why::Second=>"job-secondary",
        };
        let trace = super::buildtrace::begin(phase, kind, key, job.words);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::before_play::build(&job, |more| {
            let mut b = work.0.lock();
            b.total += more.len();
            b.jobs.extend(more.into_iter().map(|a| { let n = reservation(a.words); (a, n) }));
            b.jobs.make_contiguous().sort_by_key(|(a, _)| a.order());
            drop(b);
            work.1.notify_all();
        })));
        drop(trace);
        let mut b = work.0.lock();
        match outcome {
            Ok(outcome) => b.finish(need, outcome),
            Err(_) => b.finish(need, Outcome::Failed),
        }
        let skipped = b.skipped;
        drop(b);
        work.1.notify_all();
        if skipped { std::thread::sleep(POLL); }
    }
}

/// The card oracle drives the actual queue with the same bounded availability input in both
/// modes. No guest is started. Each call to run owns its independent native pipeline.
#[cfg(test)]
pub(super) fn test_jobs(words: &[usize], free: u64, threads: usize, run: impl Fn(usize) + Sync) {
    let batch = Mutex::new(Batch::new(words.iter().enumerate().map(|(i, &n)| (i, reservation(n)))));
    batch.lock().paused = true;
    let wake = Condvar::new();
    std::thread::scope(|scope| {
        for worker in 0..threads {
            let (batch, wake, run) = (&batch, &wake, &run);
            scope.spawn(move || {
                crate::log::set_thread_name(&format!("gpu-prep-oracle{worker}"));
                loop {
                    let (job, need) = {
                        let mut b = batch.lock();
                        loop {
                            if b.drained() { return; }
                            let available = super::compile::available_memory().map(|f| f.min(free));
                            if let Some(j) = b.take(available, threads, false) { break j; }
                            wake.wait_for(&mut b, POLL);
                        }
                    };
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(job)));
                    batch.lock().finish(need, if result.is_ok() { Outcome::Built } else { Outcome::Failed });
                    wake.notify_all();
                    if let Err(e) = result { std::panic::resume_unwind(e); }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(gpu_vulkan)]
    #[test]
    fn the_single_background_lane_yields_to_a_recording_wait_and_pause() {
        assert!(background_allowed(false,false,false));
        for (pressure,held,recording) in [(true,false,false),(false,true,false),(false,false,true),(true,true,true)] {
            assert!(!background_allowed(pressure,held,recording));
        }
    }

    #[test]
    fn live_pause_can_admit_sixteen_translators_with_eleven_gib_free() {
        // Live report 29 Dec: 16 workers, 10.7–11 GiB available, only five running.
        // Source-word sizes from the measured largest corpus; native SPIR-V admission is
        // separate, after translation knows its actual size.
        let jobs = (0..16).map(|i| (i, reservation(if i < 8 { 26_258 } else { 10_000 })));
        let mut b = Batch::new(jobs);
        b.paused = true;
        let mut admitted = 0;
        while b.take(Some(11 << 30), 16, false).is_some() { admitted += 1; }
        assert_eq!(admitted, 16, "translation must not reserve a driver's expanded memory");
    }

    #[cfg(gpu_vulkan)]
    #[test]
    fn live_queue_takes_a_small_job_when_its_first_job_cannot_fit() {
        let mut b = Batch::new([(1, 8 << 30), (2, 64 << 20)]);
        b.paused = true;
        assert_eq!(b.take(Some(5 << 30), 16, false), Some((2, 64 << 20)));
        assert_eq!(b.jobs.front().map(|x| x.0), Some(1), "the large job keeps its order");
    }
    #[test]
    #[ignore = "global clock state; run alone in a native test process"]
    fn the_set_hold_and_the_recording_guard_release_independently() {
        use crate::hle::kernel::time::{Stop, stop_clock, run_clock, stands_still};
        assert!(!stands_still());
        stop_clock(Stop::BuildFirst);
        stop_clock(Stop::Shaders);
        run_clock(Stop::Shaders);
        assert!(stands_still(), "the recording guard's limit cannot release the full set");
        stop_clock(Stop::User);
        run_clock(Stop::BuildFirst);
        assert!(stands_still(), "Go on now cannot release another owner's hold");
        run_clock(Stop::User);
        assert!(!stands_still());
        stop_clock(Stop::Shaders);
        assert!(stands_still(), "the recording guard still works without a full-set hold");
        run_clock(Stop::Shaders);
        assert!(!stands_still());
    }

    #[test]
    fn default_on_and_environment_wins() {
        assert!(setting(None, None));
        assert!(setting(None, Some("on")));
        assert!(!setting(None, Some("off")));
        assert!(!setting(Some("0"), Some("on")));
        assert!(setting(Some("1"), Some("off")));
    }
    #[test]
    fn admission_keeps_four_gib_and_accounts_in_flight_reservations() {
        let need = 1000;
        let mut b = Batch::new([(1, need), (2, need)]);
        b.paused = true;
        assert!(b.take(None, 16, false).is_none());
        assert!(b.take(Some(SPARE + need - 1), 16, false).is_none());
        assert_eq!(b.take(Some(SPARE + need), 16, false), Some((1, need)));
        assert!(b.take(Some(SPARE + need), 16, false).is_none());
        assert!(b.take(Some(u64::MAX), 1, false).is_none());
        b.finish(need, Outcome::Built);
        assert_eq!(b.take(Some(SPARE + need), 16, false), Some((2, need)));
        b.finish(need, Outcome::Failed);
        assert!(b.drained());
        assert_eq!((b.done, b.total, b.failed), (2, 2, 1));
    }
    #[test]
    fn skip_stops_new_parallel_admission_and_foreground_demand_stops_background() {
        let mut b = Batch::new([(1, 100), (2, 100), (3, 100)]);
        b.paused = true;
        assert_eq!(b.take(Some(u64::MAX), 16, false).unwrap().0, 1);
        b.skipped = true;
        assert!(b.take(Some(u64::MAX), 16, false).is_none(), "in-flight finishes first");
        b.finish(100, Outcome::Built);
        assert!(b.take(Some(u64::MAX), 16, true).is_none());
        assert_eq!(b.take(Some(u64::MAX), 16, false).unwrap().0, 2);
        assert!(b.take(Some(u64::MAX), 16, false).is_none(), "only one background job");
    }
    #[test]
    fn a_set_found_in_pieces_pauses_once() {
        let mut set = SetSoFar { objects: 18881, ..Default::default() };
        assert!(!set.pauses(0, false), "all of this piece are in the stores");
        assert!(set.pauses(1, true), "the first missing recorded build");
        assert!(!set.pauses(400, true), "the player may have gone on meanwhile");
        let mut guesses = SetSoFar { objects: 100, ..Default::default() };
        assert!(!guesses.pauses(20, false));
        assert!(guesses.pauses(12, false), "32 guesses, in two pieces");
        let mut kept = SetSoFar { objects: 18881, ..Default::default() };
        assert!((0..100).all(|_| !kept.pauses(0, false)));
    }

    #[test]
    fn every_missing_recorded_version_is_held_even_in_a_small_set() {
        assert!(is_set(1,1,true),"one listed version must not run just in time while the game advances");
        assert!(is_set(1663,1,true),"object count does not make a listed version optional");
        assert!(is_set(3,80,true),"recorded graphics variants of a few new stages are required");
        assert!(!is_set(18881,0,true),"all present or quarantined means no hold or progress box");
        assert!(!is_set(1,1,false),"an isolated guess keeps the existing background policy");
        assert!(!is_set(3,80,false),"a few speculative stages do not pause the title");
        assert!(is_set(32,32,false),"games without a list still build whole sets");
    }
    #[test]
    fn isolated_and_kept_work_does_not_pause_but_later_sets_do() {
        assert!(!is_set(3800, 0, false), "a kept start");
        assert!(!is_set(1, 1, false), "a sneaky program");
        assert!(!is_set(3, 80, false), "many recipes for a few new stages");
        assert!(!is_set(3800, 1, false), "only one build missing");
        assert!(is_set(32, 32, false));
        assert!(is_set(1451, 1451, false), "a later level, no startup-only state");
        let mut b = Batch::new([(1, 100), (2, 100)]);
        assert!(b.take(Some(u64::MAX), 32, false).is_some());
        assert!(b.take(Some(u64::MAX), 32, false).is_none(), "single worker in background");
        b.finish(100, Outcome::Built);
        b.paused = true;
        assert!(b.take(Some(u64::MAX), 32, false).is_some(), "a later set can take the whole machine");
    }

    #[test]
    fn confirm_requires_a_fresh_press_and_is_kept_until_release() {
        let mut a = PadAction::default();
        assert_eq!(a.step(false, false, 1), (false, false));
        assert_eq!(a.step(true, false, 1), (false, false), "held before pause");
        assert_eq!(a.step(true, false, 0), (false, false));
        assert_eq!(a.step(true, true, 1), (false, false), "panel has priority");
        a.step(true, false, 0);
        assert_eq!(a.step(true, false, 1), (true, true));
        assert_eq!(a.step(false, false, 1), (false, true), "no confirm leaks into a dialog after resuming");
        assert_eq!(a.step(false, false, 0), (false, false));
        assert_eq!(a.step(false, false, 1), (false, false), "normal input after release");
    }

    #[test]
    fn speculative_jobs_wait_for_a_pause_while_recorded_singles_can_run() {
        let mut b = Batch::new([(false, 100)]);
        assert!(b.take_eligible(Some(u64::MAX), 32, |recorded| *recorded).is_none());
        b.paused = true;
        assert_eq!(b.take_eligible(Some(u64::MAX), 32, |_| true), Some((false, 100)));
        b.finish(100, Outcome::Built);
        b.paused = false;
        b.jobs.push_back((true, 100));
        assert_eq!(b.take_eligible(Some(u64::MAX), 32, |recorded| *recorded), Some((true, 100)));
    }

    #[test]
    fn ready_progress_excludes_failed_and_unsupported_attempts() {
        let mut b = Batch::new([(1, 100), (2, 100), (3, 100), (4, 100)]);
        for outcome in [Outcome::Built, Outcome::Hit, Outcome::Failed, Outcome::Skipped] {
            let (_, bytes) = b.take(Some(u64::MAX), 1, false).unwrap();
            b.finish(bytes, outcome);
        }
        assert!(b.drained());
        assert_eq!((b.done, b.ready, b.failed, b.omitted), (4, 2, 1, 1));
    }

    #[test]
    fn a_recorded_dependency_can_progress_while_speculation_yields() {
        assert!(runnable(false, true, true));
        assert!(!runnable(true, true, true));
        assert!(!runnable(true, false, false));
        assert!(!runnable(false, false, true));
        assert!(runnable(false, false, false));
        assert!(runnable(true, true, false));
    }

    #[test]
    fn needed_pipeline_takes_precedence_even_during_the_startup_pause() {
        let mut b = Batch::new([(1, 100)]);
        b.paused = true;
        assert!(b.take(Some(u64::MAX), 16, true).is_none());
        assert_eq!(b.take(Some(u64::MAX), 16, false), Some((1, 100)));
    }

    #[test]
    fn empty_or_kept_list_needs_no_hold_and_overflow_cannot_admit() {
        assert!(Batch::<u8>::new([]).drained());
        assert!(!admits(0, u64::MAX, 1, Some(u64::MAX), 16));
        assert!(!admits(0, 0, u64::MAX, Some(u64::MAX), 16));
    }
}
