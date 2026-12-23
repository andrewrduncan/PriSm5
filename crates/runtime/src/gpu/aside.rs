//! Small file appends made aside: what a drawing thread notes for later runs (the order of its
//! translation loads, learned specs, their code) goes to one thread that writes it, in order.
//!
//! A disk that stands still must not hold the picture's threads. Until 2026-12-23 each
//! translation load appended its name itself, under one lock: in a first load of Demon's Souls the
//! disk took nothing for 5.7 s, a vertex shader of 21 instructions "took" 5650 ms on gpu-gfx, and
//! all translating threads and seven compute queues stood with it.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, mpsc};
use std::time::{Duration, Instant};

type Job = Box<dyn FnOnce() + Send>;

/// Jobs handed over and not done.
static PENDING: AtomicU64 = AtomicU64::new(0);

/// Has `job` (a file append) done by the thread for them, after those handed over before it.
/// Never waits; without the thread it is done here.
pub fn later(job: impl FnOnce() + Send + 'static) {
    static TO: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new().name("store-notes".into()).spawn(move || {
            while let Ok(job) = rx.recv() {
                // (One that panics must not end the thread: the others would never be written.)
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                PENDING.fetch_sub(1, Ordering::Release);
            }
        }).ok().map(|_| tx)
    });
    let Some(to) = to else { return job() };
    PENDING.fetch_add(1, Ordering::Release);
    if let Err(mpsc::SendError(job)) = to.send(Box::new(job)) {
        PENDING.fetch_sub(1, Ordering::Release);
        job();
    }
}

/// Waits until all is written, at most `limit` (the process ends after it); whether it is.
pub fn flush(limit: Duration) -> bool {
    let start = Instant::now();
    while PENDING.load(Ordering::Acquire) != 0 {
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// `flush` as the session ends: 5 s at most (a disk that stands still does not hold the end).
pub fn flush_at_end() {
    if !flush(Duration::from_secs(5)) {
        crate::warn!("gpu: the last notes for later runs were not written in 5 s: the disk stands still");
    }
}

/// Holds the thread, as a disk that stands still does, until the sender returned is dropped (tests).
#[cfg(test)]
pub fn hold() -> mpsc::Sender<()> {
    let (tx, rx) = mpsc::channel::<()>();
    later(move || { let _ = rx.recv(); });
    tx
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn jobs_wait_for_a_standing_disk_and_their_threads_do_not() {
        let done = Arc::new(Mutex::new(Vec::new()));
        let held = hold();
        for n in 0..50 {
            let done = done.clone();
            later(move || done.lock().unwrap().push(n));
        }
        // (Handed over at once; nothing done yet.)
        assert!(done.lock().unwrap().is_empty());
        assert!(!flush(Duration::from_millis(5)));
        later(|| panic!("an append that panics (a test)"));
        drop(held);
        let last = done.clone();
        later(move || last.lock().unwrap().push(50));
        assert!(flush(Duration::from_secs(20)));
        assert_eq!(*done.lock().unwrap(), (0..=50).collect::<Vec<_>>(), "in the order handed over");
    }
}
