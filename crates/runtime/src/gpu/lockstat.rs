//! Contention of the GPU front end's global locks (status line): every
//! recording thread takes them per buffer binding. An acquisition that has
//! to wait is counted with the time it waited; one that does not costs a
//! `try_lock`.

use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct LockStat {
    name: &'static str,
    waits: AtomicU64,
    ns: AtomicU64,
}

impl LockStat {
    pub const fn new(name: &'static str) -> LockStat {
        LockStat { name, waits: AtomicU64::new(0), ns: AtomicU64::new(0) }
    }

    /// `m.lock()`, counting the wait when another thread holds it.
    #[inline]
    pub fn lock<'a, T>(&self, m: &'a Mutex<T>) -> MutexGuard<'a, T> {
        if let Some(g) = m.try_lock() {
            return g;
        }
        let t = std::time::Instant::now();
        #[cfg(gpu_metal)]
        let profile = super::cpu_profile::scope(super::cpu_profile::Part::Wait);
        let g = m.lock();
        let ns = t.elapsed().as_nanos() as u64;
        #[cfg(gpu_metal)]
        drop(profile);
        self.note_contention(ns);
        super::timeline::note_locked(ns);
        g
    }

    /// `m.read()`, counting the wait when a writer holds it.
    #[inline]
    pub fn read<'a, T>(&self, m: &'a RwLock<T>) -> RwLockReadGuard<'a, T> {
        if let Some(g) = m.try_read() {
            return g;
        }
        let t = std::time::Instant::now();
        #[cfg(gpu_metal)]
        let profile = super::cpu_profile::scope(super::cpu_profile::Part::Wait);
        let g = m.read();
        let ns = t.elapsed().as_nanos() as u64;
        #[cfg(gpu_metal)]
        drop(profile);
        self.note_contention(ns);
        super::timeline::note_locked(ns);
        g
    }

    /// `m.write()`, counting the wait when others hold it.
    #[inline]
    pub fn write<'a, T>(&self, m: &'a RwLock<T>) -> RwLockWriteGuard<'a, T> {
        if let Some(g) = m.try_write() {
            return g;
        }
        let t = std::time::Instant::now();
        #[cfg(gpu_metal)]
        let profile = super::cpu_profile::scope(super::cpu_profile::Part::Wait);
        let g = m.write();
        let ns = t.elapsed().as_nanos() as u64;
        #[cfg(gpu_metal)]
        drop(profile);
        self.note_contention(ns);
        super::timeline::note_locked(ns);
        g
    }

    fn note_contention(&self, ns: u64) {
        #[cfg(gpu_metal)]
        if super::cpu_profile::active() {
            super::cpu_profile::note_wait(self.name, ns);
        }
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.ns.fetch_add(ns, Ordering::Relaxed);
    }

    fn part(&self) -> String {
        format!("{} {} ({} ms)", self.name, self.waits.load(Ordering::Relaxed), self.ns.load(Ordering::Relaxed) / 1_000_000)
    }

    fn reset(&self) {
        self.waits.store(0, Ordering::Relaxed);
        self.ns.store(0, Ordering::Relaxed);
    }
}

/// The batch-start copy cache (`precache`).
pub static COPY_CACHE: LockStat = LockStat::new("copy cache");
/// Video-memory homes (`homes`).
pub static HOMES: LockStat = LockStat::new("homes");
/// The logs of unfinished batches' and deferred CP writes
/// (`exec::RangeLog`: reads by every read check, writes by every note).
pub static WRITE_LOGS: LockStat = LockStat::new("write logs");
/// The image cache (`images::with`: texture lookups, hazards, targets and
/// the uploads made under it).
pub static IMAGE_CACHE: LockStat = LockStat::new("image cache");
/// Ajm's instances (`hle::libs::ajm`: every decode and control job holds it,
/// on the title's job workers).
pub static AJM: LockStat = LockStat::new("ajm instances");

const ALL: [&LockStat; 5] = [&COPY_CACHE, &HOMES, &WRITE_LOGS, &IMAGE_CACHE, &AJM];

/// Clears the counts (`profile reset`).
pub fn reset_stats() {
    for s in ALL {
        s.reset();
    }
    super::images::reset_holds();
    crate::memlock::reset();
}

/// One status line.
pub fn status() -> String {
    let parts: Vec<String> = ALL.iter().map(|s| s.part()).collect();
    format!("    contended global locks (waits, time waited): {}{}\n", parts.join(", "), super::images::holds_part()) + &crate::memlock::status()
}
