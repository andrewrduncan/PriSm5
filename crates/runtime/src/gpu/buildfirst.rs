//! Build programs handed over by the title before its clock goes on.
//!
//! The inventory and guesses belong to `precompile`; this module only owns scheduling. A real
//! dispatch still chooses its actual spec. The setting does not disable `shaderpause`'s guard.
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const SPARE: u64 = 4 << 30;
const POLL: Duration = Duration::from_millis(50);
const QUIET: Duration = Duration::from_millis(250);
static STARTED: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);
static SKIPPED: AtomicBool = AtomicBool::new(false);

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

pub fn held() -> bool { HELD.load(Ordering::Acquire) }

/// A reservation includes translation and the driver's expansion; native SPIR-V permits still
/// apply. Code words are only a conservative scheduling estimate, never part of a shader key.
fn reservation(words: usize) -> u64 {
    (512u64 << 20).saturating_add((words as u64).saturating_mul(32 << 10))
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
    skipped: bool,
}

impl<T> Batch<T> {
    fn new(jobs: impl IntoIterator<Item = (T, u64)>) -> Self {
        let jobs: VecDeque<_> = jobs.into_iter().collect();
        Self { total: jobs.len(), jobs, active: 0, reserved: 0, done: 0, failed: 0, skipped: false }
    }
    fn take(&mut self, free: Option<u64>, threads: usize, demanded: bool) -> Option<(T, u64)> {
        if demanded { return None; }
        let need = self.jobs.front()?.1;
        if !admits(self.active, self.reserved, need, free, if self.skipped { 1 } else { threads }) { return None; }
        let item = self.jobs.pop_front()?;
        self.active += 1;
        self.reserved += need;
        Some(item)
    }
    fn finish(&mut self, need: u64, failed: bool) {
        self.active -= 1;
        self.reserved -= need;
        self.done += 1;
        self.failed += usize::from(failed);
    }
    fn drained(&self) -> bool { self.jobs.is_empty() && self.active == 0 }
}

type Work = (Mutex<Batch<super::before_play::Ahead>>, Condvar);
static CURRENT: Mutex<Option<std::sync::Arc<Work>>> = Mutex::new(None);

/// Nonempty work pauses even if the ordinary progress setting is Off.
pub fn progress() -> Option<(u64, u64)> {
    if !held() { return None; }
    let current = CURRENT.lock();
    let batch = current.as_ref()?.0.lock();
    Some((batch.done as u64, batch.total as u64))
}

fn release_clock() {
    if HELD.swap(false, Ordering::AcqRel) {
        crate::hle::kernel::time::run_clock(crate::hle::kernel::time::Stop::BuildFirst);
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
    SKIPPED.store(true, Ordering::Release);
    release_clock();
    work.1.notify_all();
    crate::info!("build before play: player continued at {} / {}; in-flight builds finish safely", batch.done, batch.total);
    true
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
    if STARTED.load(Ordering::Acquire) || !enabled() || super::before_play::handed_over().0 == 0 { return; }
    if STARTED.swap(true, Ordering::AcqRel) { return; }
    if let Err(e) = crate::thread::spawn_host("shader-build-first", 8 << 20, Box::new(|| {
        crate::log::set_thread_name("shader-build-first");
        crate::exception::arm_watch_current_thread(false);
        if std::panic::catch_unwind(coordinate).is_err() {
            release_clock();
            crate::warn!("build before play: coordinator failed; the game goes on");
        }
    })) {
        STARTED.store(false, Ordering::Release);
        crate::warn!("build before play: no coordinator ({e}); the game goes on");
    }
}

struct Hold;
impl Drop for Hold { fn drop(&mut self) { release_clock(); } }

fn coordinate() {
    let mut seen = 0;
    while !super::shutting_down() && !SKIPPED.load(Ordering::Acquire) {
        let (objects, quiet) = super::before_play::handed_over();
        if objects == seen || !quiet.is_some_and(|q| q >= QUIET) || !super::hal::ready() || !super::fixedva::settled() {
            std::thread::sleep(POLL);
            continue;
        }
        seen = objects;
        // Kept variants are omitted by the inventory: no clock hold on a fully prepared start.
        let jobs = super::before_play::build_list();
        if jobs.is_empty() { continue; }
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get()).saturating_sub(1).max(1).min(64);
        let work = std::sync::Arc::new((Mutex::new(Batch::new(jobs.into_iter().map(|a| { let n = reservation(a.words); (a, n) }))), Condvar::new()));
        {
            let mut current = CURRENT.lock();
            *current = Some(work.clone());
            crate::hle::kernel::time::stop_clock(crate::hle::kernel::time::Stop::BuildFirst);
            HELD.store(true, Ordering::Release);
        }
        let hold = Hold;
        let began = std::time::Instant::now();
        crate::info!("build before play: pause, {} programs, up to {threads} workers, 4 GiB reserve", work.0.lock().total);
        super::compile::pause_began();
        loop {
            run_workers(&work, threads);
            let (objects, _) = super::before_play::handed_over();
            if super::shutting_down() || SKIPPED.load(Ordering::Acquire) || objects == seen { break; }
            seen = objects;
            let jobs = super::before_play::build_list();
            if jobs.is_empty() { break; }
            let mut b = work.0.lock();
            b.total += jobs.len();
            b.jobs.extend(jobs.into_iter().map(|a| { let n = reservation(a.words); (a, n) }));
            // Keep the same clock hold while late arrivals are listed and built.
        }
        let b = work.0.lock();
        crate::info!("build before play: {} / {} attempts, {} failed; {:.3} s elapsed{}", b.done, b.total, b.failed, began.elapsed().as_secs_f64(), if b.skipped { ", player continued" } else { "" });
        drop(b);
        drop(hold);
        *CURRENT.lock() = None;
        // The next look includes objects handed over during this batch. Failed attempts are not
        // re-listed in a loop: only a genuinely new object inventory requests another batch.
    }
}

fn run_workers(work: &std::sync::Arc<Work>, threads: usize) {
    let workers = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for n in 0..threads {
        let w = work.clone();
        let live = workers.clone();
        let name = format!("gpu-prep-first{n}");
        live.fetch_add(1, Ordering::AcqRel);
        if let Err(e) = crate::thread::spawn_host(&name.clone(), 8 << 20, Box::new(move || {
            crate::log::set_thread_name(&name);
            crate::exception::arm_watch_current_thread(false);
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker(&w, threads))).is_err() {
                crate::warn!("build before play: a worker failed");
            }
            live.fetch_sub(1, Ordering::AcqRel);
            w.1.notify_all();
        })) {
            workers.fetch_sub(1, Ordering::AcqRel);
            crate::warn!("build before play: no worker ({e})");
        }
    }
    let mut b = work.0.lock();
    while workers.load(Ordering::Acquire) > 0 && !super::shutting_down() {
        work.1.wait_for(&mut b, POLL);
    }
    drop(b);
}

fn worker(work: &Work, threads: usize) {
    loop {
        let (job, need) = {
            let mut b = work.0.lock();
            loop {
                if b.drained() || super::shutting_down() { return; }
                if let Some(j) = b.take(super::compile::available_memory(), threads, super::shaderpause::recording_demand()) { break j; }
                work.1.wait_for(&mut b, POLL);
            }
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::before_play::build(&job)));
        let mut b = work.0.lock();
        match outcome {
            Ok((outcome, mut more)) => {
                more.sort_by_key(|a| (a.second, std::cmp::Reverse(a.words)));
                b.total += more.len();
                b.jobs.extend(more.into_iter().map(|a| { let n = reservation(a.words); (a, n) }));
                b.finish(need, outcome == super::compbench::PreparationOutcome::Failed);
            }
            Err(_) => b.finish(need, true),
        }
        let skipped = b.skipped;
        drop(b);
        work.1.notify_all();
        if skipped { std::thread::sleep(POLL); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let need = reservation(1000);
        let mut b = Batch::new([(1, need), (2, need)]);
        assert!(b.take(None, 16, false).is_none());
        assert!(b.take(Some(SPARE + need - 1), 16, false).is_none());
        assert_eq!(b.take(Some(SPARE + need), 16, false), Some((1, need)));
        assert!(b.take(Some(SPARE + need), 16, false).is_none());
        assert!(b.take(Some(u64::MAX), 1, false).is_none());
        b.finish(need, false);
        assert_eq!(b.take(Some(SPARE + need), 16, false), Some((2, need)));
        b.finish(need, true);
        assert!(b.drained());
        assert_eq!((b.done, b.total, b.failed), (2, 2, 1));
    }
    #[test]
    fn skip_stops_new_parallel_admission_and_foreground_demand_stops_background() {
        let mut b = Batch::new([(1, 100), (2, 100), (3, 100)]);
        assert_eq!(b.take(Some(u64::MAX), 16, false).unwrap().0, 1);
        b.skipped = true;
        assert!(b.take(Some(u64::MAX), 16, false).is_none(), "in-flight finishes first");
        b.finish(100, false);
        assert!(b.take(Some(u64::MAX), 16, true).is_none());
        assert_eq!(b.take(Some(u64::MAX), 16, false).unwrap().0, 2);
        assert!(b.take(Some(u64::MAX), 16, false).is_none(), "only one background job");
    }
    #[test]
    fn needed_pipeline_takes_precedence_even_during_the_startup_pause() {
        let mut b = Batch::new([(1, 100)]);
        assert!(b.take(Some(u64::MAX), 16, true).is_none());
        assert_eq!(b.take(Some(u64::MAX), 16, false), Some((1, 100)));
    }

    #[test]
    fn empty_or_kept_list_needs_no_hold_and_overflow_cannot_admit() {
        assert!(Batch::<u8>::new([]).drained());
        assert!(!admits(0, u64::MAX, 1, Some(u64::MAX), 16));
        assert!(!admits(0, 0, reservation(usize::MAX), Some(u64::MAX), 16));
    }
}
