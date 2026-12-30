//! Memory for native compilation, once translation has supplied its actual SPIR-V size.
//! Live MemAvailable already includes resident compiler allocations. Credit that growth once;
//! stop new work below five GiB and retain four GiB beyond outstanding measured peaks.
use parking_lot::{Condvar, Mutex};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(super) const START_FREE: u64 = 5 << 30;
const HARD_FREE: u64 = 4 << 30;
const BASE: u64 = 32 << 20;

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
fn defer() -> String { DEFERRAL.with(|c| c.set(true)); DEFERRED.into() }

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
fn preparation() -> Option<bool> {
    PREPARATION.with(|c| c.get()).or_else(|| super::precompile::shared::guard::is_speculating().then_some(true))
}
pub(super) fn pressure() -> bool { PRESSURE.load(std::sync::atomic::Ordering::Acquire) }
pub(super) fn memory_short() { PRESSURE.store(true, std::sync::atomic::Ordering::Release); WAKE.notify_all(); }
pub(super) fn new_set() { PRESSURE.store(false, std::sync::atomic::Ordering::Release); }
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
struct Waiting {
    id: u64,
    bytes: u64,
    words: usize,
    rank: usize,
    cap: usize,
    name: String,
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
        self.waiting
            .iter()
            .filter(|w| !self.exclusive && (w.words <= SAFE_WORDS || self.active == 0))
            .filter(|w| self.active < if full { w.cap } else { 1 })
            .filter(|w| self.budget.fits(w.bytes, free))
            .min_by_key(|w| (std::cmp::Reverse(w.rank), std::cmp::Reverse(w.words), w.id))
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
        if self.exclusive { s.exclusive = false; }
        WAKE.notify_all();
    }
}
pub(super) fn enter(words: usize, cap: usize, rank: usize, measured: bool) -> Permit {
    enter_checked(words, cap, rank, measured).expect("legacy compiler admission")
}
pub(super) fn enter_checked(words: usize, cap: usize, rank: usize, measured: bool) -> Result<Permit, String> {
    if deferred(words) { return Err(defer()); }
    let bytes = need(words, measured);
    let mut s = STATE.lock();
    let id = s.next;
    s.next += 1;
    s.waiting.push(Waiting {
        id,
        bytes,
        words,
        rank,
        cap,
        name: crate::log::thread_name(),
    });
    let began = Instant::now();
    loop {
        s.budget.observe(resident());
        let free = super::compile::available_memory();
        if free.is_some_and(|f| f < HARD_FREE) { memory_short(); }
        if super::shutting_down() || deferred(words) || ((preparation().is_some() || words > SAFE_WORDS) && s.active == 0 && !s.budget.fits(bytes, free)) {
            s.waiting.retain(|w| w.id != id);
            WAKE.notify_all();
            return Err(defer());
        }
        if s.first_fit(free, held() || preparation().is_none()) == Some(id) {
            break;
        }
        WAKE.wait_for(&mut s, Duration::from_millis(50));
    }
    s.waiting.retain(|w| w.id != id);
    s.active += 1;
    let exclusive = words > SAFE_WORDS;
    s.exclusive |= exclusive;
    s.budget.add(bytes);
    if began.elapsed() >= Duration::from_millis(100) {
        crate::info!(
            "build admission: {} native words, {} MiB peak, waited {} ms; {} active",
            words,
            bytes >> 20,
            began.elapsed().as_millis(),
            s.active
        );
    }
    WAKE.notify_all();
    Ok(Permit { bytes, exclusive })
}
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
        s.waiting.push(Waiting { id: 7, bytes: n, words: 2_069_912, rank: 0, cap: 16, name: String::new() });
        s.active = 1;
        assert_eq!(s.first_fit(Some(64 << 30), true), None, "large must wait for every native call");
        s.active = 0;
        assert_eq!(s.first_fit(Some(64 << 30), true), Some(7));
        s.exclusive = true;
        s.waiting.push(Waiting { id: 8, bytes: 64 << 20, words: 100, rank: 4, cap: 16, name: String::new() });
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
    fn a_small_native_build_passes_a_large_one_that_cannot_fit() {
        let mut s = State::default();
        for (id, bytes) in [(0, 8 << 30), (1, 64 << 20), (2, 128 << 20)] {
            s.waiting.push(Waiting {
                id,
                bytes,
                words: 0,
                rank: 0,
                cap: 16,
                name: String::new(),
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
        s.waiting.push(Waiting { id: 0, bytes: 64 << 20, words: 100, rank: 0, cap: 16, name: String::new() });
        s.waiting.push(Waiting { id: 1, bytes: 2 << 30, words: 1000, rank: 0, cap: 16, name: String::new() });
        assert_eq!(s.first_fit(Some(20 << 30), true), Some(1));
        assert_eq!(s.first_fit(Some(START_FREE), true), Some(0));
        s.active = 2; s.waiting[1].cap = 2;
        assert_eq!(s.first_fit(Some(20 << 30), true), Some(0));
    }

}
