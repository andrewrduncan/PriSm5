//! Coalesce small APR GDeflate requests while their callers wait in host
//! staging. Owned input and output keep guest pointers out of this thread.
use super::{dispatch, verify, valid_batch, BLOCK};
use std::io;
use std::sync::{Arc, OnceLock, mpsc};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub(super) const MAX_TILES: usize = 32;
const PENDING_TILES: usize = 128;
const WAIT: Duration = Duration::from_millis(1);
static PENDING: AtomicUsize = AtomicUsize::new(0);
static BATCHES: AtomicU64 = AtomicU64::new(0);
static TILES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static JOBS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);

pub(super) fn status() -> (u64, u64, u64, usize, f64) {
    let mean_wait_ms = WAIT_NS.load(Relaxed) as f64 / JOBS.load(Relaxed).max(1) as f64 / 1e6;
    (BATCHES.load(Relaxed), TILES.load(Relaxed), FALLBACKS.load(Relaxed), PENDING.load(Relaxed), mean_wait_ms)
}

struct Reservation(usize);
impl Reservation {
    fn take(tiles: usize) -> Option<Self> {
        PENDING.fetch_update(Relaxed, Relaxed, |n| n.checked_add(tiles).filter(|&v| v <= PENDING_TILES)).ok()?;
        Some(Self(tiles))
    }
}
impl Drop for Reservation {
    fn drop(&mut self) { PENDING.fetch_sub(self.0, Relaxed); }
}

struct BatchOutput {
    bytes: Vec<u8>,
    // The entire batch remains reserved until its last reader has copied
    // its share, including when earlier result receivers are dropped.
    _reservations: Vec<Reservation>,
}
struct Output {
    batch: Arc<BatchOutput>,
    offset: usize,
}
struct Job {
    tiles: Vec<Vec<u8>>,
    result: mpsc::Sender<Result<Output, String>>,
    reservation: Reservation,
    queued: Instant,
}

fn run_batch(jobs: Vec<Job>, count: usize) {
    let tiles: Vec<&[u8]> = jobs.iter().flat_map(|job| job.tiles.iter().map(Vec::as_slice)).collect();
    let mut bytes = Vec::new();
    let result = bytes.try_reserve_exact(count * BLOCK).map_err(|e| e.to_string()).and_then(|_| {
        bytes.resize(count * BLOCK, 0);
        BATCHES.fetch_add(1, Relaxed);
        TILES.fetch_add(count as u64, Relaxed);
        dispatch(&tiles, &mut bytes, verify())
    });
    drop(tiles);
    if let Err(error) = result {
        FALLBACKS.fetch_add(jobs.len() as u64, Relaxed);
        crate::warn!("GDeflate small batch failed, retrying on CPU: {error}");
        for job in jobs {
            let _ = job.result.send(Err(error.clone()));
        }
        return;
    }
    let mut reservations = Vec::with_capacity(jobs.len());
    let mut replies = Vec::with_capacity(jobs.len());
    let mut offset = 0;
    for job in jobs {
        replies.push((job.result, offset));
        reservations.push(job.reservation);
        offset += job.tiles.len() * BLOCK;
    }
    let batch = Arc::new(BatchOutput { bytes, _reservations: reservations });
    for (result, offset) in replies {
        let _ = result.send(Ok(Output { batch: batch.clone(), offset }));
    }
}

fn worker(rx: mpsc::Receiver<Job>) {
    dsconfig::zar::lower_io_priority();
    let mut next = None;
    loop {
        let first = match next.take().or_else(|| rx.recv().ok()) {
            Some(job) => job,
            None => break,
        };
        let mut count = first.tiles.len();
        let mut jobs = vec![first];
        let deadline = Instant::now() + WAIT;
        while count < MAX_TILES {
            // Drain ready companions immediately. Wait at most 1 ms only
            // if another reader has reserved work but has not sent it yet.
            let job = match rx.try_recv() {
                Ok(job) => job,
                Err(mpsc::TryRecvError::Empty) if PENDING.load(Relaxed) > count => {
                    let Ok(job) = rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) else { break };
                    job
                }
                Err(_) => break,
            };
            if count + job.tiles.len() > MAX_TILES {
                next = Some(job);
                break;
            }
            count += job.tiles.len();
            jobs.push(job);
        }
        JOBS.fetch_add(jobs.len() as u64, Relaxed);
        WAIT_NS.fetch_add(jobs.iter().map(|j| j.queued.elapsed().as_nanos() as u64).sum(), Relaxed);
        if count == 1 {
            // A lone tile cannot amortize a GPU submission. The caller
            // immediately retries with its CPU decoder.
            FALLBACKS.fetch_add(1, Relaxed);
            let job = jobs.pop().unwrap();
            let _ = job.result.send(Err("single GDeflate tile without a batch companion".into()));
        } else {
            run_batch(jobs, count);
        }
    }
}

fn sender() -> Option<&'static mpsc::SyncSender<Job>> {
    static SENDER: OnceLock<Option<mpsc::SyncSender<Job>>> = OnceLock::new();
    SENDER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(PENDING_TILES);
        std::thread::Builder::new().name("gdeflate-batch".into()).spawn(move || worker(rx)).ok()?;
        Some(tx)
    }).as_ref()
}

pub(super) fn submit(tiles: &[&[u8]], out: &mut [u8]) -> io::Result<()> {
    if !valid_batch(tiles, out) || tiles.len() > MAX_TILES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid small GDeflate batch"));
    }
    let Some(reservation) = Reservation::take(tiles.len()) else {
        FALLBACKS.fetch_add(1, Relaxed);
        return Err(io::Error::new(io::ErrorKind::WouldBlock, "GDeflate small-batch budget exhausted"));
    };
    let packed = tiles.iter().map(|tile| {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(tile.len()).map_err(io::Error::other)?;
        bytes.extend_from_slice(tile);
        Ok(bytes)
    }).collect::<io::Result<Vec<_>>>()?;
    let (result, rx) = mpsc::channel();
    let job = Job { tiles: packed, result, reservation, queued: Instant::now() };
    if sender().is_none_or(|tx| tx.try_send(job).is_err()) {
        FALLBACKS.fetch_add(1, Relaxed);
        return Err(io::Error::new(io::ErrorKind::WouldBlock, "GDeflate small batch unavailable"));
    }
    let output = rx.recv().map_err(io::Error::other)?.map_err(io::Error::other)?;
    out.copy_from_slice(&output.batch.bytes[output.offset..output.offset + out.len()]);
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Vulkan async compute queue; test under GPU lock"]
    fn coalesces_ready_single_tile_jobs() {
        super::super::super::init().unwrap();
        let (tx, rx) = mpsc::channel();
        let mut results = Vec::new();
        for i in 1..=4u8 {
            let raw = vec![i; BLOCK];
            let tile = dsconfig::gdeflate::encode(&raw).unwrap();
            let (result, reply) = mpsc::channel();
            tx.send(Job { tiles: vec![tile], result, reservation: Reservation::take(1).unwrap(), queued: Instant::now() }).ok().unwrap();
            results.push((reply, raw));
        }
        drop(tx);
        let before = status();
        worker(rx);
        let after = status();
        assert_eq!(after.0 - before.0, 1);
        assert_eq!(after.1 - before.1, 4);
        for (reply, expected) in results {
            let out = reply.recv().unwrap().unwrap();
            assert_eq!(&out.batch.bytes[out.offset..out.offset + BLOCK], expected);
        }
        assert_eq!(PENDING.load(Relaxed), 0);
    }
}
