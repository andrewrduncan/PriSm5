//! Memory for native compilation, once translation has supplied its actual SPIR-V size.
//! Live MemAvailable already includes resident compiler allocations. Credit that growth once;
//! stop new work below five GiB and retain four GiB beyond outstanding measured peaks.
use parking_lot::{Condvar, Mutex};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(super) const START_FREE: u64 = 5 << 30;
const HARD_FREE: u64 = 4 << 30;
const BASE: u64 = 32 << 20;
/// Kept free beside running builds when a small build of the picture's joins them.
const LIVE_FREE: u64 = 1 << 30;
/// The largest need of a version up to `SAFE_WORDS`, rounded up.
const SMALL: u64 = 640 << 20;
const LIVE_MEMORY_WAIT: Duration = Duration::from_millis(100);

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(gpu_vulkan)
        && (cfg!(test) || super::compile::BIG_MEASURED.load(std::sync::atomic::Ordering::Relaxed))
        && *ON.get_or_init(|| std::env::var("DS_BUILD_ADMISSION").as_deref() != Ok("0"))
}
pub(super) fn held() -> bool {
    enabled() && (super::buildfirst::held() || test_hold())
}
#[cfg(not(test))]
fn test_hold() -> bool {
    false
}
#[cfg(test)]
fn test_hold() -> bool {
    TEST_MODE.load(std::sync::atomic::Ordering::Relaxed) != 0
}
#[cfg(test)]
static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(super) fn calibration() -> bool { TEST_MODE.load(std::sync::atomic::Ordering::Relaxed) == 1 }
#[cfg(test)]
pub(super) fn test_mode(mode: u8) {
    TEST_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
}

/// Largest native module covered by the original eight measured compiler traces.
pub(super) const SAFE_WORDS: usize = 1_037_391;
pub(super) const DEFERRED: &str = "native build deferred for memory or unproven large variant";
static PRESSURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! { static DEFERRAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
thread_local! { static PREPARATION: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// A deliberate resource deferral is not a bad shader and must not poison the crash guard.
pub(super) fn track_deferral<T>(f: impl FnOnce() -> T) -> (T, bool) {
    struct Reset(bool);
    impl Drop for Reset { fn drop(&mut self) { DEFERRAL.with(|c| c.set(c.get() || self.0)); } }
    let _reset = Reset(DEFERRAL.with(|c| c.replace(false)));
    let value = f();
    (value, DEFERRAL.with(|c| c.get()))
}
pub(super) fn is_deferred(error: &str) -> bool { error.contains(DEFERRED) }
fn defer() -> String { DEFERRAL.with(|c| c.set(true)); DEFERRED.into() }

/// A live build refused for want of memory: how much it asks for, and how often it was passed by since.
struct Refused { floor: u64, passed: u64 }
static REFUSED: Mutex<std::collections::BTreeMap<u64, Refused>> = Mutex::new(std::collections::BTreeMap::new());
thread_local! { static REFUSED_FLOOR: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) }; }

/// `DS_REFUSED_ONCE=0`: a refused live build goes all the way to the door at every use, as before.
fn refused_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REFUSED_ONCE").as_deref() != Ok("0"))
}

/// Before the pipeline `key` is made for a command that stands on it: the refusal at once where its
/// build was refused for want of memory and that much is still not free. Each use otherwise prepares
/// the whole module for the driver and waits `LIVE_MEMORY_WAIT` at the door, only to be refused
/// again (Ghost of Yotei's opening, 2026-12-30: 1,662,958 words, 8870 MiB asked for with 3 GiB
/// free, 206 ms in every frame).
pub(super) fn still_refused(key: u64) -> Result<(), String> {
    // (Looked up first: the free memory is asked for only where a build was refused.)
    let Some(floor) = REFUSED.lock().get(&key).map(|r| r.floor) else { return Ok(()) };
    let free = available_memory();
    let mut g = REFUSED.lock();
    if !free.is_some_and(|m| m >= floor) {
        if let Some(r) = g.get_mut(&key) { r.passed += 1; }
        return Err(defer());
    }
    if let Some(r) = g.remove(&key) {
        crate::info!("live native build: pipeline {key:#x}, refused for memory and passed by {} times since, is tried again (available {} MiB, need {} MiB)", r.passed, free.unwrap_or(0) >> 20, floor >> 20);
    }
    Ok(())
}

/// The calling thread's build of the pipeline `key` failed with `error`: kept for `still_refused`
/// where the door refused it for want of memory.
pub(super) fn note_refused(key: u64, error: &str) {
    if let Some(floor) = REFUSED_FLOOR.with(|c| c.take())
        && is_deferred(error)
        && refused_once()
    {
        REFUSED.lock().entry(key).or_insert(Refused { floor, passed: 0 });
    }
}

/// Provenance belongs to a version, not to the presence of any recipe for its program.
pub(super) fn preparing<T>(guess: bool, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset { fn drop(&mut self) { PREPARATION.with(|c| c.set(self.0)); } }
    let _reset = Reset(PREPARATION.with(|c| c.replace(Some(guess))));
    f()
}
pub(super) fn preparing_guard<T>(f: impl FnOnce() -> T) -> T {
    preparing(preparation().unwrap_or(true), f)
}
pub(super) fn preparation() -> Option<bool> {
    PREPARATION.with(|c| c.get()).or_else(|| super::precompile::shared::guard::is_speculating().then_some(true))
}
pub(super) fn pressure() -> bool { PRESSURE.load(std::sync::atomic::Ordering::Acquire) }
pub(super) fn memory_short() { PRESSURE.store(true, std::sync::atomic::Ordering::Release); WAKE.notify_all(); }
pub(super) fn new_set() {
    let s = STATE.lock();
    // A new inventory cannot restart preparation beside a live large compiler or its waiter.
    if !s.exclusive && !s.waiting.iter().any(|w| w.live_floor.is_some()) {
        PRESSURE.store(false, std::sync::atomic::Ordering::Release);
    }
}
pub(super) fn deferred(words: usize) -> bool {
    let ahead = preparation();
    ahead.is_some_and(|guess| (guess && words > SAFE_WORDS) || pressure())
}

/// Native incremental bound: whole-process HWM minus the lowest pre-native RSS sample
/// in eight calibrated1,007,298–1,037,362-word modules. Setup is already in MemAvailable;
/// it must not be reserved for every compiler. Unknown drivers retain the older bound.
fn need(words: usize, measured: bool) -> u64 {
    if words > SAFE_WORDS {
        // Isolated supplied modules on RADV, 2026-12-30: 1,572,441 words ~2 GiB
        // whole-child peak; 2,069,532/2,069,912 words ~7.7 GiB. Round UP with
        // headroom; use the next larger measured class, never linear extrapolation.
        if cfg!(target_os = "linux") && measured {
            if words <= 1_572_441 { return 3 << 30; }
            if words <= 2_069_912 { return 10 << 30; }
        }
        (16u64 << 30).max((words as u64).saturating_mul(8192))
    } else {
        BASE.saturating_add((words as u64).saturating_mul(if measured { 320 } else { 512 }))
    }
}

/// Live work is required for a picture. Use the observed whole-child peak plus one GiB;
/// an unmeasured driver/size has no defensible peak and keeps the four-GiB start floor.
fn live_floor(words: usize, measured: bool) -> u64 {
    let peak = if cfg!(target_os="linux") && measured && words <= 2_069_912 {
        Some(if words <= 1_572_441 { 2_109_153_280u64 } else { 8_227_745_792 })
    } else { None };
    peak.map_or(HARD_FREE, |p| (p + (1 << 30)).max(HARD_FREE))
}

#[derive(Default)]
struct Budget {
    reserved: u64,
    resident: u64,
    last_rss: Option<u64>,
}
impl Budget {
    fn observe(&mut self, rss: Option<u64>) {
        if let (Some(before), Some(now)) = (self.last_rss, rss) {
            self.resident = if now >= before {
                self.resident
                    .saturating_add(now - before)
                    .min(self.reserved)
            } else {
                self.resident.saturating_sub(before - now)
            };
        }
        self.last_rss = rss;
        if self.reserved == 0 {
            self.resident = 0;
        }
    }
    fn pending(&self) -> u64 {
        self.reserved.saturating_sub(self.resident)
    }
    fn fits(&self, bytes: u64, free: Option<u64>) -> bool {
        let required = HARD_FREE
            .checked_add(self.pending())
            .and_then(|n| n.checked_add(bytes));
        matches!((free, required), (Some(f), Some(n)) if f >= START_FREE && f >= n)
    }
    fn add(&mut self, bytes: u64) {
        self.reserved += bytes;
    }
    fn finish(&mut self, bytes: u64) {
        self.reserved -= bytes;
        // Never let memory belonging to a finished compiler fund a new one. Debiting its
        // ENTIRE peak is conservative when concurrent allocations cannot be attributed.
        self.resident = self.resident.saturating_sub(bytes).min(self.reserved);
    }
}
fn resident() -> Option<u64> {
    use crate::platform::os::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    let mut m: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    m.cb = std::mem::size_of_val(&m) as u32;
    (unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut m,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        )
    } != 0)
        .then_some(m.WorkingSetSize as u64)
}
/// The highest rank of the threads that wait for the pipeline a thread is making (`exec::PipeFlight`).
/// Its build at the door counts as theirs: a preparer's small build otherwise stands behind every
/// larger one of the background while the picture waits for it (NBA 2K27, 2026-12-30: three waits of
/// 16 to 21 s, 59 s without a frame). `DS_BUILD_FOR_WAITER=0`: its own rank, as before.
pub(super) type Wanted = std::sync::Arc<std::sync::atomic::AtomicUsize>;
thread_local! { static WANTED: std::cell::RefCell<Option<Wanted>> = const { std::cell::RefCell::new(None) }; }

/// What the pipeline the calling thread is making is marked with (a new mark: none is).
pub(super) fn wanted_here() -> Wanted {
    WANTED.with(|w| w.borrow().clone()).unwrap_or_default()
}

/// Run `f`, whose builds are for the pipeline that `wanted` speaks of.
pub(super) fn for_waiters<T>(wanted: &Wanted, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<Wanted>);
    impl Drop for Reset { fn drop(&mut self) { WANTED.with(|w| *w.borrow_mut() = self.0.take()); } }
    let _reset = Reset(WANTED.with(|w| w.borrow_mut().replace(wanted.clone())));
    f()
}

/// A thread of this rank is about to wait for that pipeline.
pub(super) fn waited(wanted: &Wanted, rank: usize) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DS_BUILD_FOR_WAITER").as_deref() != Ok("0")) {
        wanted.fetch_max(rank, std::sync::atomic::Ordering::AcqRel);
        WAKE.notify_all();
    }
}

/// Whether a build may run beside others, up to its cap: all do while the title's time stands still.
/// In play only a preparer of the background keeps to one at a time (rank 0): what the title's
/// compile threads make ahead of a command that is already there is needed in a moment (rank 1 and
/// up; they stood in one line for up to 13 s, NBA 2K27, 2026-12-30). `DS_SCAN_BESIDE=0`: any build
/// made ahead of its use, as from 5438fcc12 on.
fn beside_others(held: bool, ahead: bool, rank: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let least = if *ON.get_or_init(|| std::env::var("DS_SCAN_BESIDE").as_deref() != Ok("0")) { 1 } else { 2 };
    held || !ahead || rank >= least
}

/// Whether a small build that a command stands on goes by the live rule: the start floor is there
/// to hold back work made ahead, but the picture cannot go on without this one, and it needs some
/// 40 to 400 MiB. Ghost of Yotei, 2026-12-30, 4.8 GiB free: builds of 38 MiB stood at the door for
/// 76 s, and a scene whose memory stayed below the floor never came. `DS_LIVE_SMALL=0`: as before.
fn live_small() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LIVE_SMALL").as_deref() != Ok("0"))
}

struct Waiting {
    /// (Read at every look: the wait can begin while the build stands here.)
    wanted: Option<Wanted>,
    id: u64,
    bytes: u64,
    words: usize,
    rank: usize,
    cap: usize,
    name: String,
    live_floor: Option<u64>,
    ahead: bool,
}
impl Waiting {
    fn wanted(&self) -> usize {
        self.wanted.as_ref().map_or(0, |w| w.load(std::sync::atomic::Ordering::Acquire))
    }
    fn rank(&self) -> usize {
        self.rank.max(self.wanted())
    }
    /// Alone it always runs; beside others it leaves them their measured peaks.
    fn fits_live(&self, active: usize, budget: &Budget, free: Option<u64>) -> bool {
        !self.ahead && self.live_floor.is_none() && self.bytes <= SMALL
            && (active == 0 || free.is_some_and(|f| f >= LIVE_FREE + budget.pending() + self.bytes))
    }
}
#[derive(Default)]
struct State {
    budget: Budget,
    active: usize,
    exclusive: bool,
    next: u64,
    waiting: Vec<Waiting>,
}
impl State {
    fn first_fit(&self, free: Option<u64>, full: bool) -> Option<u64> {
        let ready_live = |w: &Waiting| w.live_floor.is_some_and(|floor| free.is_some_and(|f| f >= floor));
        let live_ready = self.waiting.iter().any(ready_live);
        let candidates = self.waiting.iter()
            .filter(|w| !pressure() || !w.ahead)
            // A memory-starved live request cannot prevent smaller live work. Once its
            // floor is met, bar new compiles until it can run alone; oldest ready one first.
            .filter(|w| !live_ready || ready_live(w))
            .filter(|w| !self.exclusive && (w.words <= SAFE_WORDS || self.active == 0))
            .filter(|w| self.active < if full { w.cap } else { 1 })
            .filter(|w| match w.live_floor {
                Some(floor) => self.active == 0 && free.is_some_and(|f| f >= floor),
                None => self.budget.fits(w.bytes, free) || live_small() && w.fits_live(self.active, &self.budget, free),
            });
        if live_ready { candidates.min_by_key(|w| w.id) }
        else { candidates.min_by_key(|w| (std::cmp::Reverse(w.rank()), std::cmp::Reverse(w.words), w.id)) }
            .map(|w| w.id)
    }
}
static STATE: Mutex<State> = Mutex::new(State {
    budget: Budget {
        reserved: 0,
        resident: 0,
        last_rss: None,
    },
    active: 0,
    exclusive: false,
    next: 0,
    waiting: Vec::new(),
});
static WAKE: Condvar = Condvar::new();
static IDLE: Mutex<std::collections::BTreeMap<usize, &'static str>> =
    Mutex::new(std::collections::BTreeMap::new());
pub(super) fn idle(worker: usize, reason: Option<&'static str>) {
    let mut idle = IDLE.lock();
    if let Some(reason) = reason {
        idle.insert(worker, reason);
    } else {
        idle.remove(&worker);
    }
}

pub(super) struct Permit {
    bytes: u64,
    exclusive: bool,
}
impl Drop for Permit {
    fn drop(&mut self) {
        let mut s = STATE.lock();
        s.budget.observe(resident());
        s.budget.finish(self.bytes);
        s.active -= 1;
        if self.exclusive {
            s.exclusive = false;
            if s.active == 0 && !s.waiting.iter().any(|w| w.live_floor.is_some())
                && available_memory().is_some_and(|f| f > HARD_FREE) {
                PRESSURE.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        WAKE.notify_all();
    }
}
pub(super) fn enter(words: usize, cap: usize, rank: usize, measured: bool) -> Permit {
    enter_checked(words, cap, rank, measured).expect("legacy compiler admission")
}
pub(super) fn enter_checked(words: usize, cap: usize, rank: usize, measured: bool) -> Result<Permit, String> {
    enter_named(words, cap, rank, measured, 0)
}
pub(super) fn enter_named(words: usize, cap: usize, rank: usize, measured: bool, program: u64) -> Result<Permit, String> {
    let live_floor = (words > SAFE_WORDS && preparation().is_none()).then(|| live_floor(words, measured));
    REFUSED_FLOOR.with(|c| c.set(None));
    if deferred(words) { return Err(defer()); }
    let bytes = need(words, measured);
    let mut s = STATE.lock();
    let id = s.next;
    s.next += 1;
    let wanted = WANTED.with(|w| w.borrow().clone());
    s.waiting.push(Waiting {
        wanted: wanted.clone(),
        id,
        bytes,
        words,
        rank,
        cap,
        name: crate::log::thread_name(),
        live_floor,
        ahead: preparation().is_some(),
    });
    if live_floor.is_some() { memory_short(); }
    let mut warned = false;
    let began = Instant::now();
    loop {
        s.budget.observe(resident());
        let free = available_memory();
        if free.is_some_and(|f| f < HARD_FREE) { memory_short(); }
        if let Some(floor) = live_floor {
            if !warned && !free.is_some_and(|f| f >= floor) {
                crate::warn!("live native build: program {program:#018x}, {words} native words deferred for memory (available {} MiB, need {} MiB); tried again once that much is free", free.unwrap_or(0) >> 20, floor >> 20);
                warned = true;
            }
        }
        if super::shutting_down() || deferred(words) || (preparation().is_some() && s.active == 0 && !s.budget.fits(bytes, free)) {
            s.waiting.retain(|w| w.id != id);
            WAKE.notify_all();
            return Err(defer());
        }
        let place = rank.max(wanted.as_ref().map_or(0, |w| w.load(std::sync::atomic::Ordering::Acquire)));
        if s.first_fit(free, beside_others(held(), preparation().is_some(), place)) == Some(id) {
            break;
        }
        // This path is synchronous on a draw/dispatch command processor. Do not hold its
        // whole frame indefinitely for unavailable memory: the same version retries at use.
        if live_floor.is_some_and(|floor| !free.is_some_and(|f| f >= floor))
            && began.elapsed() >= LIVE_MEMORY_WAIT {
            REFUSED_FLOOR.with(|c| c.set(live_floor));
            s.waiting.retain(|w| w.id != id);
            WAKE.notify_all();
            return Err(defer());
        }
        // (The line at the end comes only once the wait is over: one that lasts must be seen too.)
        if !warned && began.elapsed() >= Duration::from_secs(2) {
            crate::warn!("build admission: a {} build, program {program:#018x}, {words} native words, has stood at the door for 2 s (available {} MiB, {} MiB budget, {} active, {} MiB of theirs still to come)", if preparation().is_some() { "prepared" } else { "live" }, free.unwrap_or(0) >> 20, bytes >> 20, s.active, s.budget.pending() >> 20);
            warned = true;
        }
        WAKE.wait_for(&mut s, Duration::from_millis(10));
    }
    s.waiting.retain(|w| w.id != id);
    s.active += 1;
    let exclusive = words > SAFE_WORDS;
    s.exclusive |= exclusive;
    s.budget.add(bytes);
    if began.elapsed() >= Duration::from_millis(100) {
        crate::info!(
            "build admission: {} native words, {} MiB budget, waited {} ms; {} active",
            words,
            bytes >> 20,
            began.elapsed().as_millis(),
            s.active
        );
    }
    WAKE.notify_all();
    Ok(Permit { bytes, exclusive })
}
fn available_memory() -> Option<u64> {
    #[cfg(test)]
    if let Some(free) = TEST_FREE.with(|f| f.borrow().clone()) {
        return Some(free.load(std::sync::atomic::Ordering::Acquire));
    }
    super::compile::available_memory()
}
#[cfg(test)]
thread_local! { static TEST_FREE: std::cell::RefCell<Option<std::sync::Arc<std::sync::atomic::AtomicU64>>> = const { std::cell::RefCell::new(None) }; }

pub(super) fn waiting() -> usize {
    STATE.lock().waiting.len()
}

/// Logical occupancy and EACH parked worker's actual admission reason. This is not a CPU
/// utilisation estimate; the external per-thread sampler supplies processor time.
pub(super) fn trace() -> String {
    let s = STATE.lock();
    let free = super::compile::available_memory();
    let waits: Vec<_> = s
        .waiting
        .iter()
        .map(|w| {
            format!(
                "{}:{}w/{}MiB:{}",
                w.name,
                w.words,
                w.bytes >> 20,
                if free.is_none() {
                    "memory-unknown"
                } else if w.live_floor.is_some_and(|floor| free.unwrap() < floor) {
                    "live-memory-floor-retry"
                } else if w.live_floor.is_some() {
                    "live-waiting-to-run-alone"
                } else if free.unwrap() < START_FREE {
                    "free-below-5GiB"
                } else if !s.budget.fits(w.bytes, free) {
                    "peak-not-fit"
                } else {
                    "native-thread-limit-or-priority"
                }
            )
        })
        .collect();
    format!(
        "native_active={} native_waiting={} pending_MiB={} resident_credit_MiB={} free_MiB={} [{}]",
        s.active,
        s.waiting.len(),
        s.budget.pending() >> 20,
        s.budget.resident >> 20,
        free.unwrap_or(0) >> 20,
        format!("{}; queue_waits={:?}", waits.join(","), *IDLE.lock())
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    static POLICY_TEST: Mutex<()> = Mutex::new(());
    #[test]
    fn a_refused_live_build_is_tried_again_only_once_its_memory_is_free() {
        let _lock = POLICY_TEST.lock();
        let free = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(3 << 30));
        TEST_FREE.with(|f| *f.borrow_mut() = Some(free.clone()));
        let tries = std::cell::Cell::new(0);
        let build = |key: u64| {
            still_refused(key)?;
            tries.set(tries.get() + 1);
            enter_named(1_662_958, 1, 4, true, 0x496c).map(drop).inspect_err(|e| note_refused(key, e))
        };
        let refused = |r: Result<(), String>| r.is_err_and(|e| is_deferred(&e));
        assert!(refused(build(0x71)));
        assert_eq!(tries.get(), 1);
        // Later uses: refused without a new try, thus without the wait at the door.
        assert!((0..50).all(|_| refused(build(0x71))));
        assert_eq!(tries.get(), 1);
        // More memory, but not enough for this one (each system's own floor): still no try.
        free.store(live_floor(1_662_958, true) - 1, std::sync::atomic::Ordering::Release);
        assert!(refused(build(0x71)));
        assert_eq!(tries.get(), 1);
        // Another pipeline is asked for itself.
        assert!(refused(build(0x72)));
        assert_eq!(tries.get(), 2);
        // Enough: built at the next use, and nothing is remembered of it.
        free.store(13 << 30, std::sync::atomic::Ordering::Release);
        assert!(build(0x71).is_ok() && build(0x72).is_ok());
        assert_eq!(tries.get(), 4);
        assert!(!REFUSED.lock().contains_key(&0x71) && !REFUSED.lock().contains_key(&0x72));
        // Neither an error of another kind nor a deferral that was not the door's is remembered.
        note_refused(0x73, "a bad module");
        note_refused(0x73, DEFERRED);
        assert!(!REFUSED.lock().contains_key(&0x73));
        TEST_FREE.with(|f| *f.borrow_mut() = None);
    }
    #[test]
    fn live_required_builds_admit_and_memory_deferral_retries_at_the_next_use() {
        let _lock = POLICY_TEST.lock();
        for (measured, initial, later) in [(true, 13u64 << 30, None), (false, 12 << 30, None), (true, 3 << 30, Some(13 << 30)), (false, 3 << 30, Some(12 << 30))] {
            let free = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(initial));
            TEST_FREE.with(|f| *f.borrow_mut() = Some(free.clone()));
            let began = Instant::now();
            let first = enter_named(2_069_912, 1, 4, measured, 0x1234);
            if let Some(later) = later {
                assert!(first.as_ref().is_err_and(|e| is_deferred(e)));
                assert!(began.elapsed() < Duration::from_secs(1), "drawing must return a retryable skip, not freeze on memory");
                assert!(STATE.lock().waiting.is_empty());
                free.store(later, std::sync::atomic::Ordering::Release);
                drop(enter_named(2_069_912, 1, 4, measured, 0x1234).expect("same version retries on memory recovery"));
            } else {
                drop(first.expect("required live build fits"));
            }
            assert!(!pressure(), "completed large work returns memory pressure to normal");
            assert_eq!(STATE.lock().active, 0);
            TEST_FREE.with(|f| *f.borrow_mut() = None);
        }
    }
    #[test]
    fn seven_gib_allows_twenty_small_live_calls_then_large_resumes_at_thirteen() {
        let _lock = POLICY_TEST.lock();
        let free = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(7 << 30));
        TEST_FREE.with(|f| *f.borrow_mut() = Some(free.clone()));
        let input = free.clone();
        let large = std::thread::spawn(move || {
            TEST_FREE.with(|f| *f.borrow_mut() = Some(input));
            enter_named(2_069_912, 1, 4, true, 0x1234).map(drop)
        });
        let until = Instant::now() + Duration::from_secs(1);
        while !STATE.lock().waiting.iter().any(|w| w.live_floor.is_some()) && !large.is_finished() {
            assert!(Instant::now() < until, "large live request queued");
            std::thread::yield_now();
        }
        for _ in 0..20 { drop(enter_named(100, 16, 4, true, 0x5678).expect("small live work must not wait for the large memory floor")); }
        free.store(13 << 30, std::sync::atomic::Ordering::Release);
        WAKE.notify_all();
        let first = large.join().unwrap();
        if let Err(e) = first {
            assert!(is_deferred(&e), "only a bounded memory skip may return");
            drop(enter_named(2_069_912, 1, 4, true, 0x1234).expect("large version retries at thirteen GiB"));
        }
        assert!(!pressure());
        assert!(STATE.lock().waiting.is_empty());
        TEST_FREE.with(|f| *f.borrow_mut() = None);
    }
    #[test]
    fn live_large_waiter_blocks_new_calls_only_when_its_memory_floor_is_met() {
        let _lock = POLICY_TEST.lock();
        memory_short();
        let mut s = State::default();
        // (A floor between the two amounts below, given here: `live_floor` has a measured one on
        // Linux only, and elsewhere its four GiB are met by the first amount already.)
        s.waiting.push(Waiting { wanted: None, id: 1, bytes: 10 << 30, words: 2_069_912, rank: 4, cap: 1, name: String::new(), live_floor: Some(9 << 30), ahead: false });
        s.waiting.push(Waiting { wanted: None, id: 2, bytes: 64 << 20, words: 100, rank: 4, cap: 16, name: String::new(), live_floor: None, ahead: false });
        s.waiting.push(Waiting { wanted: None, id: 3, bytes: 64 << 20, words: 200, rank: 5, cap: 16, name: String::new(), live_floor: None, ahead: true });
        for _ in 0..20 { assert_eq!(s.first_fit(Some(7 << 30), true), Some(2)); }
        s.active = 1;
        assert_eq!(s.first_fit(Some(13 << 30), true), None, "ready large work bars new calls until alone");
        s.active = 0;
        assert_eq!(s.first_fit(Some(13 << 30), true), Some(1), "ready large work goes next, no starvation");
        new_set();
    }
    #[test]
    fn a_live_floor_is_the_measured_peak_on_linux_and_four_gib_elsewhere() {
        let measured = live_floor(2_069_912, true);
        if cfg!(target_os = "linux") {
            assert!(measured > 7 << 30 && measured < 13 << 30);
        } else {
            assert_eq!(measured, HARD_FREE);
        }
        assert_eq!(live_floor(2_069_912, false), HARD_FREE);
    }
    #[test]
    fn newly_measured_large_classes_keep_four_gib_with_a_sixteen_gib_budget() {
        if !cfg!(target_os = "linux") { return; }
        for (words, observed) in [(1_572_441, 2_109_153_280u64), (2_069_912, 8_222_023_680), (2_069_532, 8_227_745_792)] {
            let bound = need(words, true);
            assert!(bound > observed + (512 << 20));
            let b = Budget::default();
            assert!(b.fits(bound, Some(16 << 30)));
            assert!((16u64 << 30) - observed >= HARD_FREE);
        }
        assert!(need(2_069_913, true) >= 16 << 30, "unmeasured upper sizes remain high");
        assert!(need(1_572_442, true) >= 10 << 30, "unmeasured gap uses the larger class");
        assert!(need(1_572_441, false) >= 16 << 30, "unmeasured drivers do not borrow RADV points");
    }
    #[test]
    fn unmeasured_large_native_calls_are_exclusive_and_conservative() {
        let n = need(2_069_912, false);
        assert!(n >= 16 << 30, "old 512 B/word bound is disproven");
        let mut s = State::default();
        s.waiting.push(Waiting { wanted: None, id: 7, bytes: n, words: 2_069_912, rank: 0, cap: 16, name: String::new(), live_floor: None, ahead: false });
        s.active = 1;
        assert_eq!(s.first_fit(Some(64 << 30), true), None, "large must wait for every native call");
        s.active = 0;
        assert_eq!(s.first_fit(Some(64 << 30), true), Some(7));
        s.exclusive = true;
        s.waiting.push(Waiting { wanted: None, id: 8, bytes: 64 << 20, words: 100, rank: 4, cap: 16, name: String::new(), live_floor: None, ahead: false });
        assert_eq!(s.first_fit(Some(64 << 30), true), None, "no small call goes beside a large call");
        assert!(!s.budget.fits(n, Some(16 << 30)), "a 16 GiB machine retains the 4 GiB reserve");
    }
    #[test]
    fn large_guesses_defer_but_proven_or_live_versions_are_distinct() {
        let _lock = POLICY_TEST.lock();
        new_set();
        preparing(true, || { assert!(deferred(SAFE_WORDS+1)); assert!(!deferred(SAFE_WORDS)); });
        preparing(false, || assert!(!deferred(SAFE_WORDS+1)));
        assert!(!deferred(SAFE_WORDS+1), "first use selects the actual version");
        let _ = std::panic::catch_unwind(|| preparing(true, || panic!("scope reset")));
        assert!(preparation().is_none());
    }
    #[test]
    fn generic_guard_defaults_to_guess_and_keeps_explicit_provenance() {
        let _lock = POLICY_TEST.lock();
        new_set();
        preparing_guard(|| assert!(deferred(SAFE_WORDS+1)));
        preparing(false, || preparing_guard(|| assert!(!deferred(SAFE_WORDS+1))));
        assert!(preparation().is_none());
    }
    #[test]
    fn memory_pressure_stops_preparation_without_poisoning_live_work() {
        let _lock = POLICY_TEST.lock();
        new_set(); memory_short();
        preparing(false, || assert!(deferred(100)));
        assert!(!deferred(100));
        new_set();
        preparing(false, || assert!(!deferred(100)));
    }
    #[test]
    fn calibrated_native_peaks_fit_the_size_model() {
        for (words, peak_kib) in [
            (1037362, 285200),
            (1034803, 287012),
            (1028941, 285844),
            (1034499, 291180),
            (1034946, 284180),
            (1035165, 287928),
            (1016246, 259960),
            (1007298, 260764)
        ] {
            assert!(need(words, true) >= peak_kib * 1024);
        }
    }
    #[test]
    fn observed_size_classes_fill_sixteen_slots_at_live_free_memory() {
        // W-GTA16:51:10.7GiBfree, old maximum884663words. Sixteen copies of the
        // still-larger calibrated1,037,391-word native module bound all known live-size mixes.
        // This does not invent an exact simultaneously live job list.
        let mut b = Budget::default();
        for words in [1_037_391; 16] {
            let n = need(words, true);
            assert!(b.fits(n, Some((10 << 30) + (716 << 20))));
            b.add(n);
        }
    }
    #[test]
    fn resident_growth_is_credited_once_and_its_fall_is_debited() {
        let mut b = Budget::default();
        b.observe(Some(1 << 30));
        b.add(512 << 20);
        b.add(512 << 20);
        b.observe(Some((1 << 30) + (256 << 20)));
        assert_eq!(b.pending(), 768 << 20);
        b.observe(Some((1 << 30) + (256 << 20)));
        assert_eq!(b.pending(), 768 << 20);
        b.observe(Some((1 << 30) + (128 << 20)));
        assert_eq!(b.pending(), 896 << 20);
        b.finish(512 << 20);
        assert_eq!(
            b.pending(),
            512 << 20,
            "finished-job credit is never recycled"
        );
        b.finish(512 << 20);
        assert_eq!(b.pending(), 0);
    }
    #[test]
    fn no_first_job_or_unknown_sample_bypasses_the_five_gib_guard() {
        let b = Budget::default();
        assert!(!b.fits(1, Some(START_FREE - 1)));
        assert!(!b.fits(1, None));
        assert!(b.fits(1, Some(START_FREE + 1)));
        assert!(!b.fits(u64::MAX, Some(u64::MAX)));
    }
    #[test]
    fn a_small_build_of_the_picture_does_not_wait_for_the_start_floor() {
        let w = |id, bytes, ahead| Waiting { wanted: None, id, bytes, words: 22_016, rank: 4, cap: 8, name: String::new(), live_floor: None, ahead };
        let mut s = State::default();
        s.waiting.push(w(0, 38 << 20, false));
        for free in [Some(START_FREE - 1), Some(64 << 20), None] { assert_eq!(s.first_fit(free, true), Some(0), "alone it always runs"); }
        s.active = 1;
        s.budget.add(400 << 20);
        let least = LIVE_FREE + (438 << 20);
        assert_eq!(s.first_fit(Some(least), true), Some(0));
        assert_eq!(s.first_fit(Some(least - 1), true), None, "a running build keeps its peak");
        assert_eq!(s.first_fit(None, true), None);
        s.active = 0;
        s.waiting = vec![w(1, 38 << 20, true)];
        assert_eq!(s.first_fit(Some(START_FREE - 1), true), None, "work made ahead keeps the start floor");
        s.waiting = vec![w(2, SMALL + 1, false)];
        assert_eq!(s.first_fit(Some(START_FREE - 1), true), None);
        assert!(need(SAFE_WORDS, false) <= SMALL && need(SAFE_WORDS, true) <= SMALL);
    }
    #[test]
    fn a_small_native_build_passes_a_large_one_that_cannot_fit() {
        let mut s = State::default();
        for (id, bytes) in [(0, 8 << 30), (1, 64 << 20), (2, 128 << 20)] {
            s.waiting.push(Waiting {
                wanted: None,
                id,
                bytes,
                words: 0,
                rank: 0,
                cap: 16,
                name: String::new(), live_floor: None, ahead: false,
            });
        }
        assert_eq!(s.first_fit(Some(START_FREE + (64 << 20)), true), Some(1));
        assert_eq!(
            s.first_fit(Some(20 << 30), true),
            Some(0),
            "the older large job keeps its turn"
        );
    }
    #[test]
    fn largest_fitting_native_work_goes_first_and_caps_do_not_block_other_work() {
        let mut s = State::default();
        s.waiting.push(Waiting { wanted: None, id: 0, bytes: 64 << 20, words: 100, rank: 0, cap: 16, name: String::new(), live_floor: None, ahead: false });
        s.waiting.push(Waiting { wanted: None, id: 1, bytes: 2 << 30, words: 1000, rank: 0, cap: 16, name: String::new(), live_floor: None, ahead: false });
        assert_eq!(s.first_fit(Some(20 << 30), true), Some(1));
        assert_eq!(s.first_fit(Some(START_FREE), true), Some(0));
        s.active = 2; s.waiting[1].cap = 2;
        assert_eq!(s.first_fit(Some(20 << 30), true), Some(0));
    }
    #[test]
    fn a_build_the_title_waits_for_takes_the_waiters_place() {
        let mut s = State::default();
        let wanted = Wanted::default();
        // (Not marked `ahead`: a test beside this one may set the shared mark of short memory.)
        let w = |id, words, wanted| Waiting { wanted, id, bytes: 64 << 20, words, rank: 0, cap: 8, name: String::new(), live_floor: None, ahead: false };
        s.waiting.push(w(0, 180_000, None));
        s.waiting.push(w(1, 3_547, Some(wanted.clone())));
        s.waiting.push(w(2, 190_000, None));
        assert_eq!(s.first_fit(Some(20 << 30), false), Some(2), "nobody waits: the largest");
        s.active = 1;
        waited(&wanted, 2);
        assert_eq!(s.first_fit(Some(20 << 30), false), None, "the background stays one at a time");
        assert_eq!(s.first_fit(Some(20 << 30), true), Some(1), "the picture's build goes beside it");
        assert_eq!(s.first_fit(Some(LIVE_FREE), true), None, "memory's limits stay");
        // The mark is the pipeline's: it ends with it.
        let seen = || WANTED.with(|w| w.borrow().as_ref().map(|w| w.load(std::sync::atomic::Ordering::Acquire)));
        assert_eq!((for_waiters(&wanted, seen), seen()), (Some(2), None));
    }
    #[test]
    fn only_the_background_keeps_to_one_build_at_a_time_in_play() {
        assert!(!beside_others(false, true, 0), "a preparer in play");
        assert!(beside_others(false, true, 1), "a compile thread of the title, for a command that is there");
        assert!(beside_others(false, true, 2) && beside_others(false, false, 0) && beside_others(true, true, 0));
        let mut s = State { active: 3, ..Default::default() };
        // (Not marked `ahead`: a test beside this one may set the shared mark of short memory.)
        let w = |id, rank, words| Waiting { wanted: None, id, bytes: 64 << 20, words, rank, cap: 4, name: String::new(), live_floor: None, ahead: false };
        s.waiting.push(w(0, 0, 180_000));
        s.waiting.push(w(1, 1, 90_000));
        assert_eq!(s.first_fit(Some(20 << 30), beside_others(false, true, 1)), Some(1));
        s.active = 4;
        assert_eq!(s.first_fit(Some(20 << 30), beside_others(false, true, 1)), None, "its cap stays");
    }
}
