//! Optional two-stage creation for live compute pipelines.
use super::*;
use crate::gpu::pcache::CreateMode;
use std::cell::Cell;
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{Duration, Instant};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_COMPUTE_FASTPIPE").as_deref() == Ok("1"))
}

#[derive(Clone, Copy)]
pub(crate) struct FirstBuildTiming {
    probe: Duration,
    temporary: Duration,
}

pub(crate) fn first_build<T>(
    build: impl Fn(CreateMode) -> Result<T, String>,
    compile_required: &Cell<bool>,
    timing: &Cell<Option<FirstBuildTiming>>,
) -> Result<T, String> {
    let start = Instant::now();
    let probe = build(CreateMode::Probe);
    if probe.is_ok() || !compile_required.get() {
        return probe;
    }
    let probe = start.elapsed();
    let start = Instant::now();
    match build(CreateMode::Temporary) {
        Ok(pipe) => {
            timing.set(Some(FirstBuildTiming { probe, temporary: start.elapsed() }));
            Ok(pipe)
        }
        Err(e) => {
            crate::warn!("fastpipe: temporary creation failed ({e}), trying optimized");
            build(CreateMode::Stored)
        }
    }
}

static MADE: AtomicU64 = AtomicU64::new(0);
static SWAPPED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static DIRECT_PAIRS: AtomicU64 = AtomicU64::new(0);
static DIRECT_FORE_NS: AtomicU64 = AtomicU64::new(0);
static DIRECT_OPT_NS: AtomicU64 = AtomicU64::new(0);

pub(super) fn made() -> u64 {
    MADE.fetch_add(1, Ordering::Relaxed) + 1
}

// A dispatch may hold a copied handle while waiting for a batch slot, before
// its recording batch exists. Track just the dispatches open at removal,
// including flight waiters. Later dispatches cannot delay reclamation.
static RECORDERS: Mutex<Vec<std::sync::Weak<AtomicU64>>> = Mutex::new(Vec::new());
thread_local! {
    static RECORDER: Arc<AtomicU64> = {
        let counter = Arc::new(AtomicU64::new(0));
        RECORDERS.lock().push(Arc::downgrade(&counter));
        counter
    };
}

pub(super) struct Recording;
pub(super) fn recording() -> Recording {
    RECORDER.with(|c| c.fetch_add(1, Ordering::AcqRel));
    Recording
}
impl Drop for Recording {
    fn drop(&mut self) {
        RECORDER.with(|c| c.fetch_add(1, Ordering::Release));
    }
}

pub(super) type Readers = Vec<(Arc<AtomicU64>, u64)>;

pub(super) fn readers() -> Readers {
    let mut active = Vec::new();
    RECORDERS.lock().retain(|weak| {
        let Some(c) = weak.upgrade() else {
            return false;
        };
        // Release the map/TLS invalidation to any dispatch starting after this sample.
        let seq = c.fetch_add(0, Ordering::AcqRel);
        if seq % 2 == 1 {
            active.push((c, seq));
        }
        true
    });
    active
}

pub(super) fn finished(readers: &Readers) -> bool {
    readers
        .iter()
        .all(|(c, seq)| c.load(Ordering::Acquire) != *seq)
}

struct Job {
    tr: Arc<shaders::Translated>,
    key: u64,
    push_mode: bool,
    ticket: u64,
    foreground: Duration,
    first: FirstBuildTiming,
    dispatch: bool,
}

// Eviction may remove and then recreate the same key during an optimized build.
// A ticket identifies one insertion even if the driver later recycles its handle.
fn replace(entry: Option<&mut PipeEntry>, ticket: u64, optimized: Pipe) -> Option<Pipe> {
    let entry = entry.filter(|e| e.fast_ticket == ticket)?;
    entry.fast_ticket = 0;
    Some(std::mem::replace(&mut entry.pipe, optimized))
}

impl Job {
    fn run(self) -> Result<(), String> {
        let t = Instant::now();
        let optimized = compute_pipeline(
            &self.tr.out,
            &self.tr.spirv(),
            self.push_mode,
            Some(self.key),
            Some(self.tr.program_hash),
        )?;
        let elapsed = t.elapsed();
        if compile_trace() {
            crate::info!(
                "fastpipe: key {:#x}, dispatch owner {}, probe {:.2} ms, unoptimized {:.2} ms, foreground total {:.2} ms, optimized total {:.2} ms",
                self.key,
                self.dispatch,
                self.first.probe.as_secs_f64() * 1000.0,
                self.first.temporary.as_secs_f64() * 1000.0,
                self.foreground.as_secs_f64() * 1000.0,
                elapsed.as_secs_f64() * 1000.0
            );
        }
        let old = {
            let mut map = PIPES.lock();
            let old = replace(
                map.as_mut().and_then(|m| m.get_mut(&self.key)),
                self.ticket,
                optimized,
            );
            if old.is_some() {
                PIPES_GEN.fetch_add(1, Ordering::AcqRel);
            }
            old
        };
        if let Some(old) = old {
            let mut grave = PIPE_GRAVE.lock();
            grave.push(DeadPipe {
                pipe: old,
                at: Instant::now(),
                generation: None,
                seq: None,
                readers: Some(readers()),
            });
            PIPE_GRAVE_LEN.store(grave.len() as u64, Ordering::Release);
            SWAPPED.fetch_add(1, Ordering::Relaxed);
            if self.dispatch {
                DIRECT_FORE_NS.fetch_add(self.foreground.as_nanos() as u64, Ordering::Relaxed);
                DIRECT_OPT_NS.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
                DIRECT_PAIRS.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            // Never published or recorded.
            {
                hal::destroy_pipeline(optimized.pipeline);
                hal::destroy_pipeline_layout(optimized.layout);
                hal::destroy_bind_layout(optimized.set_layout);
            }
        }
        Ok(())
    }
}

pub(super) fn queue(
    tr: Arc<shaders::Translated>,
    key: u64,
    push_mode: bool,
    ticket: u64,
    foreground: Duration,
    first: FirstBuildTiming,
    dispatch: bool,
) {
    static WORKER: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();
    let sender = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        let r = crate::thread::spawn_host(
            "gpu-fastpipe",
            8 << 20,
            Box::new(move || {
                crate::log::set_thread_name("gpu-fastpipe");
                for job in rx {
                    let key = job.key;
                    let result =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run()))
                            .unwrap_or_else(|_| Err("optimized build panicked".into()));
                    if let Err(e) = result {
                        FAILED.fetch_add(1, Ordering::Relaxed);
                        crate::warn!("fastpipe: optimized build for {key:#x} failed: {e}");
                    }
                }
            }),
        );
        if let Err(e) = r {
            crate::warn!("fastpipe: could not start worker: {e}");
            return None;
        }
        Some(tx)
    });
    if !sender.as_ref().is_some_and(|tx| {
        tx.send(Job {
            tr,
            key,
            push_mode,
            ticket,
            foreground,
            first,
            dispatch,
        })
        .is_ok()
    }) {
        FAILED.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn status() -> String {
    if !enabled() {
        return String::new();
    }
    let ms = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e6;
    let fore = ms(&DIRECT_FORE_NS);
    let opt = ms(&DIRECT_OPT_NS);
    format!("    compute fastpipe: {} made, {} swapped, {} failed; {} dispatch pairs, foreground total {fore:.1} ms, background optimized {opt:.1} ms, estimated dispatch time saved {:+.1} ms\n",
        MADE.load(Ordering::Relaxed), SWAPPED.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed), DIRECT_PAIRS.load(Ordering::Relaxed), opt - fore)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fastpipe_first_usable_build() {
        use CreateMode::*;
        for (hit, required, fast_ok, stored_ok, modes, expect_temp) in [
            (true, false, false, true, vec![Probe], false),
            (false, false, true, true, vec![Probe], false),
            (false, true, true, true, vec![Probe, Temporary], true),
            (false, true, false, true, vec![Probe, Temporary, Stored], false),
            (false, true, false, false, vec![Probe, Temporary, Stored], false),
        ] {
            let required_flag = Cell::new(false);
            let temp = Cell::new(None);
            let calls = std::cell::RefCell::new(Vec::new());
            let r = first_build(
                |mode| {
                    calls.borrow_mut().push(mode);
                    let ok = match mode {
                        Probe => {
                            required_flag.set(required);
                            hit
                        }
                        Temporary => fast_ok,
                        Stored => stored_ok,
                    };
                    ok.then_some(()).ok_or_else(|| "driver error".into())
                },
                &required_flag,
                &temp,
            );
            assert!(calls.into_inner() == modes);
            assert_eq!(temp.get().is_some(), expect_temp);
            assert_eq!(r.is_ok(), hit || (required && (fast_ok || stored_ok)));
        }
    }

    #[test]
    fn fastpipe_retirement_waits_for_the_dispatch_that_saw_the_old_handle() {
        let guard = recording();
        let pending = readers();
        assert!(!finished(&pending));
        drop(guard);
        let _later = recording();
        assert!(finished(&pending));
    }

    fn pipe(id: u64) -> Pipe {
        // (Handles of whichever backend is built: `AsRaw`.)
        use crate::gpu::hal::AsRaw;
        Pipe { pipeline: AsRaw::from_raw(id), layout: AsRaw::from_raw(0), set_layout: AsRaw::from_raw(0), push: false }
    }

    #[test]
    fn fastpipe_retirement_waits_for_submission_and_gpu_completion() {
        let mut dead = DeadPipe {
            readers: None,
            pipe: pipe(1),
            at: Instant::now(),
            generation: None,
            seq: None,
        };
        assert!(!dead.submissions_complete(&GraveView { uploads: Default::default(), opened: Default::default(), oldest_open: u64::MAX, next: 3, done: 2 }));
        dead.generation = Some(5);
        assert!(!dead.submissions_complete(&GraveView { uploads: Default::default(), opened: Default::default(), oldest_open: 4, next: 3, done: 2 })); // old batch still open
        assert!(!dead.submissions_complete(&GraveView { uploads: Default::default(), opened: Default::default(), oldest_open: 5, next: 4, done: 2 })); // submitted as sequence 3
        assert!(dead.submissions_complete(&GraveView { uploads: Default::default(), opened: Default::default(), oldest_open: 6, next: 8, done: 3 })); // later work can remain in flight
    }

    #[test]
    fn fastpipe_swaps_only_the_original_live_entry_once() {
        let mut entry = PipeEntry {
            pipe: pipe(10),
            last: 7,
            fast_ticket: 2,
        };
        assert!(replace(None, 1, pipe(20)).is_none());
        assert!(replace(Some(&mut entry), 1, pipe(20)).is_none());
        assert_eq!(
            replace(Some(&mut entry), 2, pipe(30)).unwrap().pipeline,
            pipe(10).pipeline
        );
        assert!(replace(Some(&mut entry), 2, pipe(40)).is_none());
        assert_eq!(entry.pipe.pipeline, pipe(30).pipeline);
        assert_eq!(entry.last, 7);
    }
}
