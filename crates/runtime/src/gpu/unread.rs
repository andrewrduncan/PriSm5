//! Preparing a command reads the pointers to its descriptors from guest memory, and only then
//! looks for work that still writes what it read (`Exec::sync_for_programs`). A pointer that is
//! still old can lead nowhere: the preparation fails before that look, and the command was left
//! out for good. The console reads the pointer when the command runs, after the writer. So a
//! failed preparation leaves its reads here, the queue waits for their writers and the command
//! is prepared again; it is lost only when nothing writes them. (2026-12-23: two light probe
//! dispatches of a title lost in a loading screen.)

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    /// What this thread's last failed preparation had read.
    static READS: RefCell<Option<Vec<(u64, u64)>>> = const { RefCell::new(None) };
}

/// Preparations run again after such a wait, and commands lost after one or more of those.
static AGAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A preparation failed on an address it cannot read: the ranges read up to there, the
/// pointer to it among them. (Not that address: it can be anything.)
pub fn note(reads: &[(u64, u64)]) {
    READS.with(|r| *r.borrow_mut() = Some(reads.to_vec()));
}

/// `run`, and again, up to `rounds` times, while it fails on an unreadable address and `settle`
/// finds that its reads may have changed (it waited for a writer, or one completed meanwhile).
pub fn settled<S, T>(s: &mut S, rounds: usize, mut run: impl FnMut(&mut S) -> Result<T, String>, mut settle: impl FnMut(&mut S, &[(u64, u64)]) -> Result<bool, String>) -> Result<T, String> {
    let lost = |round: usize| AGAIN[1].fetch_add((round > 0) as u64, Ordering::Relaxed);
    for round in 0..rounds {
        READS.with(|r| *r.borrow_mut() = None);
        let e = match run(s) {
            Ok(v) => return Ok(v),
            Err(e) => e,
        };
        let Some(reads) = READS.with(|r| r.borrow_mut().take()) else {
            lost(round);
            return Err(e);
        };
        if !settle(s, &reads)? {
            lost(round);
            return Err(e);
        }
        AGAIN[0].fetch_add(1, Ordering::Relaxed);
    }
    run(s).inspect_err(|_| {
        lost(rounds);
    })
}

/// [preparations run again, commands lost all the same] so far (status).
pub fn again() -> [u64; 2] {
    [0, 1].map(|k| AGAIN[k].load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A queue whose dispatch reads a pointer that `writes` batches still to complete set.
    struct Queue {
        pointer: u64,
        writes: u32,
        runs: u32,
    }

    fn dispatch(q: &mut Queue) -> Result<u64, String> {
        q.runs += 1;
        if q.pointer == 0 {
            note(&[(0x1000, 8)]);
            return Err("unresolvable".into());
        }
        Ok(q.pointer)
    }

    fn wait(q: &mut Queue, reads: &[(u64, u64)]) -> Result<bool, String> {
        assert_eq!(reads, [(0x1000, 8)]);
        if q.writes == 0 {
            return Ok(false);
        }
        q.writes -= 1;
        if q.writes == 0 {
            q.pointer = 0x5000;
        }
        Ok(true)
    }

    #[test]
    fn a_command_with_an_unwritten_pointer_waits_for_it_and_runs() {
        let mut q = Queue { pointer: 0, writes: 2, runs: 0 };
        assert_eq!(settled(&mut q, 8, dispatch, wait), Ok(0x5000));
        assert_eq!(q.runs, 3);
    }

    /// A pointer that stays unreadable after its writers: lost, and counted as one that waited.
    #[test]
    fn a_command_lost_after_its_waits_is_counted_apart() {
        let before = again();
        let mut runs = 0;
        let bad = |runs: &mut u32| -> Result<(), String> {
            *runs += 1;
            note(&[(0x1000, 8)]);
            Err("unresolvable".into())
        };
        assert!(settled(&mut runs, 3, bad, |_, _| Ok(true)).is_err());
        assert_eq!(runs, 4);
        // (Other tests count too.)
        assert!(again()[0] >= before[0] + 3 && again()[1] >= before[1] + 1);
    }

    #[test]
    fn a_pointer_nobody_writes_fails_at_once() {
        let mut q = Queue { pointer: 0, writes: 0, runs: 0 };
        assert!(settled(&mut q, 8, dispatch, wait).is_err());
        assert_eq!(q.runs, 1);
        // Another error is not waited for.
        let mut n = 0;
        let r: Result<(), String> = settled(&mut n, 8, |n| { *n += 1; Err("no memory".into()) }, |_, _| panic!("waited"));
        assert!(r.is_err() && n == 1);
    }

    #[test]
    fn a_stopped_worker_ends_the_retry() {
        let mut q = Queue { pointer: 0, writes: 3, runs: 0 };
        assert_eq!(settled(&mut q, 8, dispatch, |_, _| Err("stopped".into())), Err("stopped".into()));
        assert_eq!(q.runs, 1);
    }
}
