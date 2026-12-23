//! The gate between the memory manager's mapping changes and everything that reads guest pages
//! or changes their protection meanwhile: threads that arm pages (`arm_guard`, `ranged_guard`)
//! and signal handlers (`signal_admit_page`). A mapping change holds it exclusively
//! (`remap_guard_for`). Whichever backend runs, the write watch and the fault handlers use it.

#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
const PAGE: u64 = 4096;

#[cfg(unix)]
static LINUX_REMAP: AtomicU32 = AtomicU32::new(0);
#[cfg(unix)]
const LINUX_WRITER: u32 = 1 << 31;

/// Admits a signal-context reader of guest mappings (async-signal-safe): false while a remap
/// holds or is taking `remap_guard` (the fault then goes to the service thread). Pair with
/// `signal_leave`.
#[cfg(unix)]
pub fn signal_admit() -> bool {
    let gate = LINUX_REMAP.load(Ordering::Acquire);
    gate & LINUX_WRITER == 0 && LINUX_REMAP.compare_exchange(gate, gate + 1, Ordering::AcqRel, Ordering::Acquire).is_ok()
}

/// `signal_admit` for a reader of page `page` alone: admitted during a remap too, when the
/// page lies outside the range the remap changes (`remap_guard_for`). The reader counts as
/// admitted before it reads the range, so a remap that publishes its range later waits for
/// it; a range read while a later remap replaces it belongs to one that has not begun its
/// change (it is still waiting for this reader). Pair with `signal_leave`.
#[cfg(unix)]
pub fn signal_admit_page(page: u64) -> bool {
    if !REMAP_RANGE_GATE.load(Ordering::Relaxed) {
        return signal_admit();
    }
    let mut gate = LINUX_REMAP.load(Ordering::Acquire);
    loop {
        match LINUX_REMAP.compare_exchange_weak(gate, gate + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(g) => gate = g,
        }
    }
    if gate & LINUX_WRITER == 0 {
        return true;
    }
    let (lo, hi) = (REMAP_LO.load(Ordering::Acquire), REMAP_HI.load(Ordering::Acquire));
    if page.saturating_add(PAGE) > lo && page < hi {
        LINUX_REMAP.fetch_sub(1, Ordering::Release);
        return false;
    }
    REMAP_OUTSIDE.fetch_add(1, Ordering::Relaxed);
    true
}

/// The range the remap holding (or taking) `remap_guard` changes; the whole space for one
/// that names none.
#[cfg(unix)]
static REMAP_LO: AtomicU64 = AtomicU64::new(0);
#[cfg(unix)]
static REMAP_HI: AtomicU64 = AtomicU64::new(u64::MAX);
/// Signal readers admitted during a remap, their page outside its range.
#[cfg(unix)]
pub static REMAP_OUTSIDE: AtomicU64 = AtomicU64::new(0);
/// `DS_REMAP_RANGE_GATE=0`: every signal reader waits out every remap (the old gate).
#[cfg(unix)]
pub static REMAP_RANGE_GATE: AtomicBool = AtomicBool::new(true);

#[cfg(unix)]
pub fn signal_leave() {
    LINUX_REMAP.fetch_sub(1, Ordering::Release);
}

/// Arming and the memory manager's mapping changes exclude each other: a
/// change holds it exclusively from just before the operating-system call
/// until its pages' states are reset after it (`remap_guard`, `settled`);
/// `arm_with` holds it shared. Without it a page armed between the change
/// and the reset kept its read-only protection with its state reset, and
/// the guest's next write to it was not ours to handle (fatal, gate window
/// 20261015-163016).
pub(crate) static ARM_LOCK: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

/// Held by the memory manager across a mapping or protection change of
/// guest memory and the `settled` after it (taken after `mem::GUEST_READERS`
/// where both are; arming threads may hold that one shared).
#[cfg(windows)]
pub fn remap_guard() -> parking_lot::RwLockWriteGuard<'static, ()> {
    ARM_LOCK.write()
}

#[cfg(unix)]
pub struct RemapGuard {
    _lock: parking_lot::RwLockWriteGuard<'static, ()>,
    /// Where it was taken, when, and how long taking it waited for the readers.
    at: &'static std::panic::Location<'static>,
    held: std::time::Instant,
    wait_us: u64,
}
#[cfg(unix)]
impl Drop for RemapGuard {
    fn drop(&mut self) {
        // (Readers of pages outside the range may still be in: only the writer bit goes.)
        LINUX_REMAP.fetch_and(!LINUX_WRITER, Ordering::AcqRel);
        REMAP_WORD.store(0, Ordering::SeqCst);
        // Every take and check waits while this is held (`arm_guard`): a long hold is a
        // hitch on all of them at once (2026-11-26: four gfx workers' one-page checks
        // at 107-108 ms together, after mapping changes).
        let us = self.held.elapsed().as_micros() as u64;
        REMAP_STATS[0].fetch_add(1, Ordering::Relaxed);
        REMAP_STATS[1].fetch_add(us, Ordering::Relaxed);
        REMAP_STATS[2].fetch_add(self.wait_us, Ordering::Relaxed);
        REMAP_STATS[3].fetch_max(us, Ordering::Relaxed);
        let (at, wait) = (self.at, self.wait_us);
        if us >= 5_000 && REMAP_LOGGED.fetch_add(1, Ordering::Relaxed) < 400 {
            crate::info!("mapping change at {}:{} held every take {us} us (waited {wait} us for readers)", at.file().rsplit('/').next().unwrap_or(""), at.line());
        }
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Mirror, self.held, || {
            format!("mapping change held every take ({}:{}; it waited {} us for the readers first)", at.file().rsplit('/').next().unwrap_or(""), at.line(), wait)
        });
    }
}
/// Mapping changes under `remap_guard`: [count, us held, us waited for readers, longest hold us].
#[cfg(unix)]
static REMAP_LOGGED: AtomicU64 = AtomicU64::new(0);
#[cfg(unix)]
pub static REMAP_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(unix)]
#[track_caller]
pub fn remap_guard() -> RemapGuard {
    remap_guard_at(0, u64::MAX, std::panic::Location::caller())
}

/// `remap_guard` for a change of [base, base+len) alone: signal readers of other pages go on.
#[cfg(unix)]
#[track_caller]
pub fn remap_guard_for(base: u64, len: u64) -> RemapGuard {
    let lo = base & !(PAGE - 1);
    remap_guard_at(lo, base.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1), std::panic::Location::caller())
}

#[cfg(windows)]
pub fn remap_guard_for(_base: u64, _len: u64) -> parking_lot::RwLockWriteGuard<'static, ()> {
    ARM_LOCK.write()
}

#[cfg(unix)]
fn remap_guard_at(lo: u64, hi: u64, at: &'static std::panic::Location<'static>) -> RemapGuard {
    let t = std::time::Instant::now();
    let lock = ARM_LOCK.write();
    // (Published before the writer bit: a reader that sees the bit reads this range or a
    // later remap's, `signal_admit_page`.)
    REMAP_LO.store(lo, Ordering::Release);
    REMAP_HI.store(hi, Ordering::Release);
    // Ranged readers (`ranged_guard`): the range is published, then their slots read
    // (SeqCst both sides: a reader registered before this store is seen here, one after
    // sees the range and waits).
    let word = REMAP_ACTIVE | pack_range(lo, hi);
    REMAP_WORD.store(word, Ordering::SeqCst);
    let slots = RANGED_NEXT.load(Ordering::SeqCst).min(RANGED_SLOTS as u32) as usize;
    for slot in &RANGED[..slots] {
        let mut spins = 0u32;
        while overlaps(slot.load(Ordering::SeqCst), word) {
            spins += 1;
            if spins > 64 { std::thread::yield_now(); } else { std::hint::spin_loop(); }
        }
    }
    // Only one writer holds ARM_LOCK. Stop admitting signal readers, then wait for the
    // at most one syscall each already admitted reader performs.
    LINUX_REMAP.fetch_or(LINUX_WRITER, Ordering::AcqRel);
    while LINUX_REMAP.load(Ordering::Acquire) != LINUX_WRITER { std::hint::spin_loop(); }
    let wait_us = t.elapsed().as_micros() as u64;
    RemapGuard { _lock: lock, at, held: std::time::Instant::now(), wait_us }
}

/// Shared while pages are armed: mapping changes exclude it (`remap_guard`).
#[track_caller]
pub fn arm_guard() -> parking_lot::RwLockReadGuard<'static, ()> {
    arm_read(true)
}

/// Readers' waits behind mapping changes: [count over 1 ms, total us, longest us].
pub static ARM_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Every reader's wait behind a mapping change, however short: [count, total us].
pub static ARM_WAITS_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static ARM_WAIT_LOGGED: AtomicU64 = AtomicU64::new(0);

/// `ARM_LOCK` shared (`recursive`: even while a writer waits), its wait counted and the
/// long ones logged with their caller.
#[track_caller]
pub(crate) fn arm_read(recursive: bool) -> parking_lot::RwLockReadGuard<'static, ()> {
    let fast = if recursive { ARM_LOCK.try_read_recursive() } else { ARM_LOCK.try_read() };
    if let Some(g) = fast {
        return g;
    }
    let at = std::panic::Location::caller();
    let t = std::time::Instant::now();
    let g = if recursive { ARM_LOCK.read_recursive() } else { ARM_LOCK.read() };
    let us = t.elapsed().as_micros() as u64;
    ARM_WAITS_ALL[0].fetch_add(1, Ordering::Relaxed);
    ARM_WAITS_ALL[1].fetch_add(us, Ordering::Relaxed);
    if us >= 20 {
        crate::gpu::timeline::span_ago(us, || format!("wait: mapping change ({}:{})", at.file().rsplit('/').next().unwrap_or(""), at.line()));
    }
    if us >= 1_000 {
        ARM_WAITS[0].fetch_add(1, Ordering::Relaxed);
        ARM_WAITS[1].fetch_add(us, Ordering::Relaxed);
        ARM_WAITS[2].fetch_max(us, Ordering::Relaxed);
        if us >= 3_000 && ARM_WAIT_LOGGED.fetch_add(1, Ordering::Relaxed) < 400 {
            crate::info!("waited {us} us behind a mapping change at {}:{} ({})", at.file().rsplit('/').next().unwrap_or(""), at.line(), std::thread::current().name().unwrap_or("?"));
        }
    }
    g
}

/// A reader of guest mappings over [lo, hi) alone (Linux): it waits only for a mapping
/// change of an overlapping range, and such a change waits only for readers like it
/// (`remap_guard_at`). Each thread registers its range in its own slot, then reads the
/// change in progress; a change publishes its range, then reads the slots. Not nested
/// within itself, nor taken by a thread holding `remap_guard`; a thread past the slots,
/// or `DS_RANGED_TAKES=0`, takes `arm_guard`.
#[cfg(unix)]
pub enum RangedGuard {
    Slot(&'static AtomicU64),
    Whole(parking_lot::RwLockReadGuard<'static, ()>),
}
#[cfg(unix)]
impl Drop for RangedGuard {
    fn drop(&mut self) {
        if let RangedGuard::Slot(s) = self {
            s.store(0, Ordering::SeqCst);
        }
    }
}
#[cfg(unix)]
const RANGED_SLOTS: usize = 1024;
#[cfg(unix)]
static RANGED: [AtomicU64; RANGED_SLOTS] = [const { AtomicU64::new(0) }; RANGED_SLOTS];
#[cfg(unix)]
static RANGED_NEXT: AtomicU32 = AtomicU32::new(0);
/// The mapping change in progress: `REMAP_ACTIVE` | its packed range (`pack_range`); 0: none.
#[cfg(unix)]
static REMAP_WORD: AtomicU64 = AtomicU64::new(0);
#[cfg(unix)]
const REMAP_ACTIVE: u64 = 1 << 63;
/// `DS_RANGED_TAKES=0`: takes wait for every mapping change (`arm_guard`), as before.
#[cfg(unix)]
pub static RANGED_TAKES: AtomicBool = AtomicBool::new(true);
/// Ranged readers that met a change of their own range and waited for it; that did not.
#[cfg(unix)]
pub static RANGED_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [lo, hi) as first page << 32 | end page (31 bits each; an end past them: unbounded).
#[cfg(unix)]
fn pack_range(lo: u64, hi: u64) -> u64 {
    const M: u64 = 0x7fff_ffff;
    let a = (lo / PAGE).min(M - 1);
    let e = hi.div_ceil(PAGE).clamp(a + 1, M);
    a << 32 | e
}

/// Whether packed slot `slot` (0: free) overlaps change word `word` (0: none).
#[cfg(unix)]
fn overlaps(slot: u64, word: u64) -> bool {
    if slot == 0 || word & REMAP_ACTIVE == 0 {
        return false;
    }
    let end = |x: u64| if x & 0x7fff_ffff == 0x7fff_ffff { u64::MAX } else { x & 0x7fff_ffff };
    let (sa, se) = ((slot >> 32) & 0x7fff_ffff, end(slot));
    let (wa, we) = ((word >> 32) & 0x7fff_ffff, end(word));
    sa < we && wa < se
}

#[cfg(unix)]
#[track_caller]
pub fn ranged_guard(lo: u64, hi: u64) -> RangedGuard {
    thread_local! {
        static SLOT: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
    }
    if !RANGED_TAKES.load(Ordering::Relaxed) {
        return RangedGuard::Whole(arm_guard());
    }
    let mut i = SLOT.with(|s| s.get());
    if i == u32::MAX {
        i = RANGED_NEXT.fetch_add(1, Ordering::SeqCst);
        SLOT.with(|s| s.set(i));
    }
    let Some(slot) = RANGED.get(i as usize) else {
        return RangedGuard::Whole(arm_guard());
    };
    let mine = pack_range(lo, hi);
    let mut waited = false;
    loop {
        slot.store(mine, Ordering::SeqCst);
        if !overlaps(mine, REMAP_WORD.load(Ordering::SeqCst)) {
            RANGED_STATS[waited as usize ^ 1].fetch_add(1, Ordering::Relaxed);
            return RangedGuard::Slot(slot);
        }
        // (A change of this range: out of its way, then wait for it to end.)
        slot.store(0, Ordering::SeqCst);
        waited = true;
        drop(arm_read(true));
    }
}

/// `arm_guard` within `d`, else None.
pub fn try_arm_guard_for(d: std::time::Duration) -> Option<parking_lot::RwLockReadGuard<'static, ()>> {
    ARM_LOCK.try_read_recursive_for(d)
}
