//! One thread at a time makes a given pipeline; another that asks for the same one waits, then
//! finds it in the store.
//!
//! The callers' own sharing (`exec::PIPE_FLIGHTS`) does not cover every path: a background thread
//! that only stores a pipeline goes past it. Until 2026-12-23 two such threads met in the compile
//! journal, which took the first one's marker for an unfinished compile and refused the second:
//! 82 pipelines in a first launch of Marvel's Wolverine.
use crate::gpu::admission::{for_waiters, waited, wanted_here, Wanted};
use std::collections::HashMap;
use std::sync::{Condvar, Mutex, MutexGuard};

/// A pipeline as the store and the journal tell them apart: kind, key and fingerprint.
type Id = (char, u64, u64);

static MAKING: Mutex<Option<HashMap<Id, Wanted>>> = Mutex::new(None);
static ENDED: Condvar = Condvar::new();

fn making() -> MutexGuard<'static, Option<HashMap<Id, Wanted>>> {
    MAKING.lock().unwrap_or_else(|e| e.into_inner())
}

/// This thread's turn at a pipeline, until dropped (also by a panic in its compile).
struct Turn(Id);
impl Drop for Turn {
    fn drop(&mut self) {
        if let Some(m) = making().as_mut() {
            m.remove(&self.0);
        }
        ENDED.notify_all();
    }
}

/// Runs `make` (store lookup, compile, storing) once no other thread runs one for the same
/// pipeline. The caller must hold no compile permit: the thread waited for may need one.
/// Who waits lends the maker its rank at the compiler's door (`admission::Wanted`).
pub fn in_turn<T>(kind: char, key: u64, fingerprint: u64, make: impl FnOnce() -> T) -> T {
    let id = (kind, key, fingerprint);
    let wanted = wanted_here();
    let mut m = making();
    while let Some(maker) = m.get_or_insert_with(HashMap::new).get(&id) {
        waited(maker, crate::gpu::compile::own_rank().max(wanted.load(std::sync::atomic::Ordering::Acquire)));
        // (Looked at again in between: a thread of the title may come to wait for this one.)
        m = ENDED.wait_timeout(m, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
    m.get_or_insert_with(HashMap::new).insert(id, wanted.clone());
    drop(m);
    let _turn = Turn(id);
    for_waiters(&wanted, make)
}

#[cfg(test)]
mod tests {
    use super::in_turn;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use std::sync::Barrier;
    use std::time::Duration;

    /// Four threads ask for one pipeline at once, through the compile journal and a store as
    /// `pcache::create_pipeline` does: one compiles, all get it, none is refused.
    #[cfg(unix)]
    #[test]
    fn threads_asking_for_one_pipeline_get_the_first_ones_result() {
        use super::super::compile_journal::Pending;
        let root = std::env::temp_dir().join(format!("prism5-one-maker-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let (stored, compiles, start) = (AtomicBool::new(false), AtomicUsize::new(0), Barrier::new(4));
        let ask = || {
            start.wait();
            in_turn('c', 0x6f6e_6501, 1, || -> Result<(), String> {
                if stored.load(SeqCst) {
                    return Ok(());
                }
                let pending = Pending::begin(&root, "driver/source", 'c', 0x6f6e_6501, 1)?;
                compiles.fetch_add(1, SeqCst);
                std::thread::sleep(Duration::from_millis(50));
                pending.finish(true)?;
                stored.store(true, SeqCst);
                Ok(())
            })
        };
        std::thread::scope(|s| {
            let asked: Vec<_> = (0..4).map(|_| s.spawn(ask)).collect();
            for a in asked {
                assert_eq!(a.join().unwrap(), Ok(()));
            }
        });
        assert_eq!(compiles.load(SeqCst), 1);
        assert_eq!(std::fs::read_dir(root.join("compile-pending")).unwrap().count(), 0, "a marker was left");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn other_pipelines_do_not_wait_and_a_panic_ends_the_turn() {
        // (Inside the turn of one, another key, fingerprint and kind run at once.)
        in_turn('c', 0x6f6e_6502, 1, || {
            in_turn('c', 0x6f6e_6503, 1, || ());
            in_turn('c', 0x6f6e_6502, 2, || ());
            in_turn('g', 0x6f6e_6502, 1, || ());
        });
        let panicked = std::panic::catch_unwind(|| in_turn('c', 0x6f6e_6502, 1, || panic!("a compile that panics")));
        assert!(panicked.is_err());
        in_turn('c', 0x6f6e_6502, 1, || ());
    }

    /// NBA 2K27, 2026-12-30: the picture waited 21 s for a small build that stood behind the
    /// background's large ones. The waiter's rank reaches the maker, also through one in between.
    #[test]
    fn who_waits_lends_the_maker_its_rank() {
        use crate::gpu::admission::{for_waiters, waited, wanted_here, Wanted};
        let (begun, flight) = (Barrier::new(2), Wanted::default());
        let rank = || wanted_here().load(SeqCst);
        let until = |n| (0..200).any(|_| { std::thread::sleep(Duration::from_millis(10)); rank() == n });
        std::thread::scope(|s| {
            let maker = s.spawn(|| in_turn('c', 0x6f6e_6502, 1, || { let before = rank(); begun.wait(); (before, until(1), until(2)) }));
            begun.wait();
            waited(&flight, 1);
            // (A preparer by its name, of the lowest rank itself: what it lends is its own waiter's.)
            let preparer = std::thread::Builder::new().name("gpu-precompile9".into());
            let between = preparer.spawn_scoped(s, || for_waiters(&flight, || in_turn('c', 0x6f6e_6502, 1, rank))).unwrap();
            std::thread::sleep(Duration::from_millis(200));
            waited(&flight, 2);
            assert_eq!(maker.join().unwrap(), (0, true, true));
            assert_eq!(between.join().unwrap(), 2);
        });
        assert_eq!(rank(), 0, "the mark ends with the build");
    }
}
