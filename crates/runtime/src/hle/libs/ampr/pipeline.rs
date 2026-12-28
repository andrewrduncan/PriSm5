//! Read-ahead for APR. Only immutable source data is handled by background
//! workers. Guest writes, waits, maps, counters and completion notifications
//! still execute on the original in-order APR worker.

use super::{AprFile, GsState, ReadRequest, Submission, decode_read, file, open_handle, op, REC_FIXED, REC_KEVENT, REC_RESET_GS};
use crate::platform::files::FileExt;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, OnceLock, mpsc};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const LIMIT: usize = 64 << 20;
const JOBS: usize = 256;
const WORKERS: usize = 4;
// A small cache of initialized buffers avoids zeroing repeated mid-size
// reads. At most four 1 MiB allocations are retained outside the 64 MiB
// in-flight budget. Only exact-size buffers are reused.
const REUSE_MAX: usize = 1 << 20;
static REUSABLE: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

pub(super) fn enabled() -> bool {
    dsconfig::zar::apr_pipeline_enabled()
}

struct Reservation(usize);
impl Reservation {
    fn take(bytes: usize) -> Option<Self> {
        let previous = IN_FLIGHT.fetch_update(Relaxed, Relaxed, |used| used.checked_add(bytes).filter(|&n| n <= LIMIT)).ok()?;
        PEAK.fetch_max(previous + bytes, Relaxed);
        Some(Self(bytes))
    }
}
impl Drop for Reservation {
    fn drop(&mut self) { IN_FLIGHT.fetch_sub(self.0, Relaxed); }
}

struct Active;
impl Active {
    fn new() -> Self { ACTIVE.fetch_add(1, Relaxed); Self }
}
impl Drop for Active {
    fn drop(&mut self) { ACTIVE.fetch_sub(1, Relaxed); }
}

pub fn status() -> (usize, usize, usize) {
    let bytes = IN_FLIGHT.load(Relaxed);
    (bytes, PEAK.swap(bytes, Relaxed).max(bytes), ACTIVE.load(Relaxed))
}

pub(super) struct Staged {
    pub(super) request: ReadRequest,
    pub(super) file: Arc<AprFile>,
    pub(super) bytes: Vec<u8>,
    _reservation: Reservation,
}

impl Drop for Staged {
    fn drop(&mut self) {
        if self.bytes.is_empty() || self.bytes.capacity() > REUSE_MAX {
            return;
        }
        let mut buffers = REUSABLE.lock();
        if buffers.len() < WORKERS {
            buffers.push(std::mem::take(&mut self.bytes));
        }
    }
}

struct Job {
    request: ReadRequest,
    file: Arc<AprFile>,
    reservation: Reservation,
    requested: std::time::Instant,
    done: mpsc::Sender<Option<Staged>>,
}

fn read(job: Job) {
    let _active = Active::new();
    let Job { request, file, reservation, requested, done } = job;
    let _arrival_requested = crate::arrival::enabled().then(|| crate::arrival::Requested::new(requested));
    let trace = crate::arrival::Read::begin("apr-prefetch", || file.path.clone(), request.dest, request.size, request.offset);
    let result = (|| {
        let size = usize::try_from(request.size).ok()?;
        let mut bytes = {
            let mut buffers = REUSABLE.lock();
            buffers.iter().position(|buf| buf.len() == size)
                .map_or_else(Vec::new, |i| buffers.swap_remove(i))
        };
        if bytes.capacity() < size {
            bytes.try_reserve_exact(size).ok()?;
        }
        if let Some(data) = &file.mem {
            let offset = usize::try_from(request.offset).ok()?;
            bytes.clear();
            bytes.extend_from_slice(data.get(offset..offset.checked_add(size)?)?);
        } else {
            // Archive and file APIs take initialized slices. Reused buffers
            // already have the exact length and need no additional zero fill.
            bytes.resize(size, 0);
            use crate::hle::kernel::fs::Found;
            match &file.at {
                Found::Zar(archive, node) => {
                    if crate::hle::kernel::fs::read_archive_apr_host(archive, *node, &mut bytes, request.offset).ok()? != size { return None; }
                }
                Found::Host(_) => {
                    let handle = open_handle(&file).ok()?;
                    let mut read = 0;
                    while read < size {
                        match handle.seek_read(&mut bytes[read..], request.offset + read as u64) {
                            Ok(n) if n > 0 && n <= size - read => read += n,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            _ => return None,
                        }
                    }
                }
            }
        }
        Some(Staged { request, file, bytes, _reservation: reservation })
    })();
    // If a submission failed earlier, its receiver was dropped. The
    // reservation and staged allocation are then released here.
    trace.finish(result.as_ref().map(|s| s.bytes.len()).ok_or("prefetch unavailable"));
    let _ = done.send(result);
}

fn sender() -> Option<&'static mpsc::SyncSender<Job>> {
    static POOL: OnceLock<Option<mpsc::SyncSender<Job>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Job>(JOBS);
        let rx = Arc::new(Mutex::new(rx));
        let mut started = 0;
        for n in 0..WORKERS {
            let rx = rx.clone();
            if std::thread::Builder::new().name(format!("apr-ahead{n}")).spawn(move || {
                dsconfig::zar::lower_io_priority();
                loop {
                    let job = rx.lock().recv();
                    let Ok(job) = job else { break };
                    // A panicking job drops its result sender and reservation.
                    // Keep serving later jobs on builds that unwind.
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(job))).is_err() {
                        crate::warn!("apr: read-ahead worker recovered from a panic");
                    }
                }
            }).is_ok() { started += 1; }
        }
        (started != 0).then_some(tx)
    }).as_ref()
}

fn schedule(request: ReadRequest) -> Option<mpsc::Receiver<Option<Staged>>> {
    let size = usize::try_from(request.size).ok()?;
    if size == 0 || size > LIMIT { return None; }
    let file = file(request.file)?;
    if request.offset.checked_add(request.size)? > file.size { return None; }
    // The game's archive and generated immutable data are read-only. Only
    // prefetch host files in the read-only game tree: save data and any other
    // mutable path must be observed at its original command position.
    if file.mem.is_none() && matches!(&file.at, crate::hle::kernel::fs::Found::Host(_)) {
        if !cfg!(target_os = "linux") || !file.path.starts_with("/app0/") { return None; }
    }
    let reservation = Reservation::take(size)?;
    let (done, result) = mpsc::channel();
    let job = Job { request, file, reservation, requested: std::time::Instant::now(), done };
    sender()?.try_send(job).ok()?;
    Some(result)
}

/// Visit consecutive read commands and records that only change the
/// submission's private gather/scatter cursor. Stop at any guest effect,
/// invalid record or scheduler backpressure. Return the first unvisited byte.
fn read_prefix(records: &[u8], mut pos: usize, mut gs: GsState, mut visit: impl FnMut(usize, ReadRequest) -> bool) -> usize {
    while let Some(&opc) = records.get(pos) {
        let rest = &records[pos..];
        match opc {
            op::READ | op::GATHER | op::SCATTER | op::GATHER_SCATTER => {
                let Ok((request, len)) = decode_read(rest, &mut gs) else { break };
                if !visit(pos, request) { break; }
                pos += len as usize;
            }
            op::RESET_GS if rest.len() >= REC_RESET_GS as usize => {
                gs = GsState::default();
                pos += REC_RESET_GS as usize;
            }
            op::NOP | op::MARKER => {
                let Some(word) = rest.get(..4) else { break };
                let len = ((u32::from_le_bytes(word.try_into().unwrap()) >> 8).max(1) as usize) * 4;
                if len > rest.len() { break; }
                pos += len;
            }
            _ => break,
        }
    }
    pos
}

/// An entire read prefix may be pipelined with a following submission when
/// the rest is only terminal completion writes/events. All effects are
/// still executed in order by the queue's worker. Wait/map/counter records
/// or any nonterminal effects prevent looking into later submissions.
pub(super) fn crosses_submission(records: &[u8]) -> bool {
    let mut pos = read_prefix(records, 0, GsState::default(), |_, _| true);
    while let Some(&opc) = records.get(pos) {
        let rest = &records[pos..];
        let len = match opc {
            op::WRITE_ADDR | op::WRITE_ADDR_TIME => REC_FIXED as usize,
            op::KEVENT => REC_KEVENT as usize,
            op::NOP | op::MARKER => {
                let Some(word) = rest.get(..4) else { return false };
                ((u32::from_le_bytes(word.try_into().unwrap()) >> 8).max(1) as usize) * 4
            }
            _ => return false,
        };
        if len > rest.len() { return false; }
        pos += len;
    }
    true
}

#[derive(Default)]
pub(super) struct Prepared {
    reads: HashMap<usize, mpsc::Receiver<Option<Staged>>>,
    covered: usize,
    prefix_started: bool,
}

impl Prepared {
    pub(super) fn fill(&mut self, records: &[u8], pos: usize, gs: GsState) {
        if pos < self.covered { return; }
        self.covered = read_prefix(records, pos, gs, |at, request| {
            if self.reads.contains_key(&at) { return true; }
            let Some(result) = schedule(request) else { return false };
            self.reads.insert(at, result);
            true
        });
    }

    pub(super) fn take(&mut self, pos: usize, request: ReadRequest) -> Option<Staged> {
        let staged = self.reads.remove(&pos)?.recv().ok()??;
        // APR IDs are currently append-only, but ensure the staging is
        // still tied to the original registered file if that ever changes.
        (staged.request == request && Arc::ptr_eq(&staged.file, &file(request.file)?)).then_some(staged)
    }
}

/// Called under the original queue lock, with the active submission's
/// barrier eligibility. Only submission prefixes are staged here; a worker
/// stages later runs after it has actually executed their preceding barriers.
pub(super) fn prepare_pending(pending: &mut VecDeque<Submission>, active_barrier: bool, ahead: bool) {
    if !ahead || active_barrier { return; }
    for submission in pending.iter_mut().take(32) {
        if !submission.file { break; }
        if !submission.prepared.prefix_started {
            submission.prepared.prefix_started = true;
            submission.prepared.fill(&submission.records, 0, GsState::default());
        }
        if !submission.crosses { break; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{fixed_rec, read_rec};
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn barriers_end_read_ahead_and_prevent_crossing_submissions() {
        let first = read_rec(1, 0x10000, 4, 0);
        for barrier in [
            fixed_rec(op::WAIT_ADDR, 0, 0, 0x20000, 1).to_vec(),
            fixed_rec(op::WAIT_COUNTER, 0, 0, 0, 1).to_vec(),
            fixed_rec(op::WRITE_COUNTER, 0, 0, 0, 1).to_vec(),
            vec![op::MAP_BEGIN; super::super::REC_MAP_BEGIN as usize],
            vec![op::MAP_END; super::super::REC_MAP_END as usize],
            fixed_rec(op::WRITE_ADDR, 0, 0, 0x20000, 1).to_vec(),
        ] {
            let mut records = first.clone();
            records.extend(barrier);
            records.extend(read_rec(1, 0x10004, 4, 4));
            let mut visited = Vec::new();
            assert_eq!(read_prefix(&records, 0, GsState::default(), |at, _| {
                visited.push(at);
                true
            }), first.len());
            assert_eq!(visited, [0]);
            assert!(!crosses_submission(&records));
        }
        let mut terminal = first;
        terminal.extend(fixed_rec(op::WRITE_ADDR, 0, 0, 0x20000, 1));
        assert!(crosses_submission(&terminal));
    }

    #[test]
    fn queued_barrier_blocks_later_submission_prefixes() {
        let make = |id, records: Vec<u8>| Submission {
            id, cb: 0, result: 0, at: std::time::Instant::now(), file: true,
            crosses: crosses_submission(&records), records, prepared: Default::default(),
        };
        let terminal = fixed_rec(op::WRITE_ADDR, 0, 0, 0x20000, 1).to_vec();
        let wait = fixed_rec(op::WAIT_ADDR, 0, 0, 0x20000, 1).to_vec();
        let mut pending = VecDeque::from([
            make(1, terminal.clone()),
            make(2, wait),
            make(3, terminal),
        ]);
        prepare_pending(&mut pending, true, true);
        assert!(pending.iter().all(|s| !s.prepared.prefix_started));
        prepare_pending(&mut pending, false, true);
        assert!(pending[0].prepared.prefix_started);
        assert!(pending[1].prepared.prefix_started);
        assert!(!pending[2].prepared.prefix_started);
        assert_eq!(pending.pop_front().unwrap().id, 1);
        let barrier = pending.pop_front().unwrap();
        prepare_pending(&mut pending, !barrier.crosses, true);
        assert!(!pending[0].prepared.prefix_started);
        prepare_pending(&mut pending, false, true);
        assert!(pending[0].prepared.prefix_started);
    }

    #[test]
    fn read_ahead_budget_is_released() {
        let _serial = SERIAL.lock();
        let all = Reservation::take(LIMIT).unwrap();
        assert!(Reservation::take(1).is_none());
        drop(all);
        assert!(Reservation::take(LIMIT).is_some());
        assert_eq!(IN_FLIGHT.load(Relaxed), 0);
    }

    #[test]
    fn same_size_staging_reuses_initialized_buffer() {
        let _serial = SERIAL.lock();
        let size = 12345;
        REUSABLE.lock().clear();
        let file = Arc::new(AprFile {
            path: "/app0/reuse-test".into(),
            at: crate::hle::kernel::fs::Found::Host(Default::default()),
            size: size as u64, handle: Mutex::new(None), opened: Default::default(),
            mem: Some(Arc::new(vec![2; size])),
        });
        let request = ReadRequest { file: 1, dest: 0x10000, size: size as u64, offset: 0 };
        let first = Staged { request, file: file.clone(), bytes: vec![1; size], _reservation: Reservation::take(size).unwrap() };
        let ptr = first.bytes.as_ptr();
        drop(first);
        let (done, result) = mpsc::channel();
        read(Job { request, file, reservation: Reservation::take(size).unwrap(), requested: std::time::Instant::now(), done });
        let next = result.recv().unwrap().unwrap();
        assert_eq!(next.bytes.as_ptr(), ptr);
        assert!(next.bytes.iter().all(|&b| b == 2));
        drop(next);
        REUSABLE.lock().clear();
    }

    #[test]
    fn staged_data_requires_the_registered_file_identity() {
        let _serial = SERIAL.lock();
        let make = || Arc::new(AprFile {
            path: "/app0/identity-test".into(),
            at: crate::hle::kernel::fs::Found::Host(Default::default()),
            size: 4, handle: Mutex::new(None), opened: Default::default(),
            mem: Some(Arc::new(vec![1; 4])),
        });
        let current = make();
        let id = {
            let mut g = super::super::FILES.lock();
            let table = g.get_or_insert_with(Default::default);
            table.files.push(current.clone());
            table.files.len() as u32
        };
        let request = ReadRequest { file: id, dest: 0x10000, size: 4, offset: 0 };
        let mut prepared = Prepared::default();
        for (file, expected) in [(make(), false), (current, true)] {
            let (tx, rx) = mpsc::channel();
            prepared.reads.insert(0, rx);
            tx.send(Some(Staged { request, file, bytes: vec![1; 4], _reservation: Reservation::take(4).unwrap() })).ok().unwrap();
            assert_eq!(prepared.take(0, request).is_some(), expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn staged_reads_commit_in_record_and_submission_order() {
        use crate::platform::os::*;
        use super::super::execute;
        let _serial = SERIAL.lock();
        crate::hle::kernel::time::init();
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 16384, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
            assert!(!p.is_null());
            let destination = p as u64;
            let mut marker = 0u64;
            let file = Arc::new(AprFile {
                path: "/app0/order-test".into(),
                at: crate::hle::kernel::fs::Found::Host(Default::default()),
                size: 8,
                handle: Mutex::new(None),
                opened: Default::default(),
                mem: Some(Arc::new(vec![1; 8])),
            });
            let file_id = {
                let mut g = super::super::FILES.lock();
                let table = g.get_or_insert_with(Default::default);
                table.files.push(file.clone());
                table.files.len() as u32
            };
            let mut submissions = Vec::new();
            let mut senders = Vec::new();
            for i in 0..2u32 {
                let mut records = Vec::new();
                let mut prepared = Prepared::default();
                for j in 0..2u32 {
                    let request = ReadRequest { file: file_id, dest: destination, size: 4, offset: j as u64 * 4 };
                    let (tx, rx) = mpsc::channel();
                    prepared.reads.insert(records.len(), rx);
                    records.extend(read_rec(file_id, destination, 4, request.offset));
                    senders.push((tx, Staged { request, file: file.clone(), bytes: vec![(i * 2 + j + 1) as u8; 4], _reservation: Reservation::take(4).unwrap() }));
                }
                records.extend(fixed_rec(op::WRITE_ADDR, 0, 0, &mut marker as *mut u64 as u64, (i + 1) as u64));
                prepared.covered = records.len();
                submissions.push(Submission { id: i + 1, cb: 0, records, result: 0, at: std::time::Instant::now(), file: true, crosses: true, prepared });
            }
            // Every later read finishes before its predecessor. Only the
            // serial executor may publish destination data or completion.
            for (tx, staged) in senders.into_iter().rev() {
                tx.send(Some(staged)).ok().unwrap();
            }
            assert_eq!(marker, 0);
            for (i, submission) in submissions.iter_mut().enumerate() {
                assert_eq!(execute(submission, true), (0, 0));
                assert_eq!(marker, (i + 1) as u64);
                assert_eq!(std::slice::from_raw_parts(::platform::guestspace::host(p as u64) as *const u8, 4), [(i * 2 + 2) as u8; 4]);
            }
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }
}
