//! libSceAmpr command buffers + libkernel APR (asynchronous file reads).
//!
//! The title builds command buffers in its own memory (`sceAmpr*CommandBuffer*`)
//! and submits them to the APR engine (`sceKernelAprSubmitCommandBuffer*`),
//! which reads files into memory, maps memory, writes completion values,
//! waits on memory/counters and signals event queues, strictly in order.
//!
//! Guest-visible contract (interface facts, see docs/PROVENANCE.md): the 0x18-byte
//! header {u32 type, u32 offset, u32 num_commands, u32 size, u64 buffer}, the APR
//! state words passed by pointer, and the per-command record sizes reported by
//! `sceAmprMeasureCommandSize*`. The record *contents* are this implementation's
//! own packed encoding (the title never decodes them); records are
//! self-describing so copies/reuse of buffers by the title stay correct.
//!
//! Execution: one in-order worker per submission priority. Interpretations that
//! are not confirmed against the title yet are marked "unconfirmed" and their
//! arguments are logged on first use.

use crate::hle::kernel::{errno::*, sce};
use crate::hle::{Registry, cstr};
use crate::mem::{self, MEM, PAGE, VmaKind};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use crate::platform::files::FileExt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

#[path = "ampr/pipeline.rs"]
mod pipeline;

// ---------------------------------------------------------------------------
// Header layout and record sizes

const OFF_TYPE: u64 = 0x00;
const OFF_OFFSET: u64 = 0x04;
const OFF_NUM: u64 = 0x08;
const OFF_SIZE: u64 = 0x0C;
const OFF_DATA: u64 = 0x10;
const HEADER_SIZE: u64 = 0x18;
const APR_STATE0: u64 = 0x18;
const APR_STATE1: u64 = 0x20;
const SIZE_MAX: u32 = 64 << 20;
const TYPE_GS_VALID: u32 = 0x1_0000;
const TYPE_MAP_ACTIVE: u32 = 0x2_0000;

const REC_READ: u64 = 0x14;
const REC_READ_EXT: u64 = 0x18;
const REC_GATHER: u64 = 0x08;
const REC_GATHER_EXT: u64 = 0x0C;
const REC_SCATTER: u64 = 0x0C;
const REC_GS: u64 = 0x10;
const REC_GS_EXT: u64 = 0x14;
const REC_RESET_GS: u64 = 0x04;
/// Write-address, write-counter and wait records, packed into 16 bytes: titles size their
/// command buffers for the SDK's records without asking (GTA 6 filled a 0x18100-byte buffer
/// to 0x180f8 with 0x20-byte records, then asserted on the refused one). The first word:
/// opcode (byte 0), counter index or completion flag (byte 1), compare (3 bits from bit 16),
/// the 8-aligned address >> 3 (45 bits from bit 19); the second, the value.
const REC_FIXED: u64 = 0x10;
/// Event-queue records: opcode (byte 0), event id (bytes 4..8), queue (8..16), data (16..24).
const REC_KEVENT: u64 = 0x18;
const REC_MAP_BEGIN: u64 = 0x0C;
const REC_MAP_DIRECT_BEGIN: u64 = 0x10;
const REC_MAP_END: u64 = 0x04;

const MAX_READ: u64 = 1 << 32;
const MAX_FILE_OFFSET: u64 = 1 << 40;
const MAX_ADDRESS: u64 = 0xF000_0000_0000;

/// Error codes returned as negative values through u64 "measure" results.
fn err64(e: i32) -> u64 {
    sce(e) as i64 as u64
}

mod op {
    pub const NOP: u8 = 1;
    pub const MARKER: u8 = 2;
    pub const READ: u8 = 3;
    pub const GATHER: u8 = 4;
    pub const SCATTER: u8 = 5;
    pub const GATHER_SCATTER: u8 = 6;
    pub const RESET_GS: u8 = 7;
    pub const MAP_BEGIN: u8 = 8;
    pub const MAP_DIRECT_BEGIN: u8 = 9;
    pub const MAP_END: u8 = 10;
    pub const WRITE_ADDR: u8 = 11;
    pub const WRITE_ADDR_TIME: u8 = 12;
    pub const WRITE_ADDR_COUNTER: u8 = 13;
    pub const WRITE_ADDR_COUNTER_PAIR: u8 = 14;
    pub const WRITE_COUNTER: u8 = 15;
    pub const WAIT_ADDR: u8 = 16;
    pub const WAIT_COUNTER: u8 = 17;
    pub const KEVENT: u8 = 18;
}

/// Little-endian bit packer for one record.
struct Bits {
    buf: Vec<u8>,
    pos: usize,
}

impl Bits {
    fn new(len: u64, opcode: u8) -> Bits {
        let mut b = Bits { buf: vec![0; len as usize], pos: 0 };
        b.put(8, opcode as u64);
        b
    }
    fn put(&mut self, n: usize, v: u64) {
        debug_assert!(self.pos + n <= self.buf.len() * 8, "record overflow");
        for i in 0..n {
            if (v >> i) & 1 != 0 {
                self.buf[(self.pos + i) / 8] |= 1 << ((self.pos + i) % 8);
            }
        }
        self.pos += n;
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl BitReader<'_> {
    fn get(&mut self, n: usize) -> u64 {
        let mut v = 0u64;
        for i in 0..n {
            let p = self.pos + i;
            if p / 8 < self.buf.len() && (self.buf[p / 8] >> (p % 8)) & 1 != 0 {
                v |= 1 << i;
            }
        }
        self.pos += n;
        v
    }
}

// ---------------------------------------------------------------------------
// Guest memory helpers

unsafe fn rd32(a: u64) -> u32 {
    unsafe { std::ptr::read_volatile(a as *const u32) }
}
unsafe fn wr32(a: u64, v: u32) {
    unsafe { std::ptr::write_volatile(a as *mut u32, v) }
}
unsafe fn rd64(a: u64) -> u64 {
    unsafe { std::ptr::read_volatile(a as *const u64) }
}
unsafe fn wr64(a: u64, v: u64) {
    unsafe { std::ptr::write_volatile(a as *mut u64, v) }
}

/// Appends a record to the command buffer at `cb` (space-checked).
fn append(cb: u64, rec: &[u8]) -> i32 {
    if cb == 0 {
        return sce(EINVAL);
    }
    unsafe {
        let data = rd64(cb + OFF_DATA);
        let size = rd32(cb + OFF_SIZE) as u64;
        let off = rd32(cb + OFF_OFFSET) as u64;
        if data == 0 {
            return sce(EPERM);
        }
        if off + rec.len() as u64 > size {
            crate::warn!("ampr: command buffer {cb:#x} full ({off:#x}+{:#x} > {size:#x})", rec.len());
            return sce(EBUSY);
        }
        std::ptr::copy_nonoverlapping(rec.as_ptr(), (data + off) as *mut u8, rec.len());
        wr32(cb + OFF_OFFSET, (off + rec.len() as u64) as u32);
        wr32(cb + OFF_NUM, rd32(cb + OFF_NUM) + 1);
    }
    0
}

fn set_type_bits(cb: u64, set: u32, clear: u32) {
    unsafe { wr32(cb + OFF_TYPE, (rd32(cb + OFF_TYPE) | set) & !clear) }
}

fn once_log(key: &'static str, text: String) {
    static SEEN: Mutex<Option<std::collections::HashSet<&'static str>>> = Mutex::new(None);
    if SEEN.lock().get_or_insert_with(Default::default).insert(key) {
        crate::info!("ampr: {key}: {text}");
    }
}

fn valid_range(dest: u64, size: u64) -> bool {
    size != 0 && size <= MAX_READ && dest != 0 && dest.checked_add(size).is_some_and(|e| e <= MAX_ADDRESS)
}

// ---------------------------------------------------------------------------
// File ids (APR resolves paths up front; reads refer to ids)

struct AprFile {
    path: String,
    /// Its host file, or its node in the game's archive.
    at: crate::hle::kernel::fs::Found,
    size: u64,
    /// Its host file while open (`open_handle`; at most `OPEN_MAX` are, `OPEN`).
    handle: Mutex<Option<Arc<File>>>,
    /// Its host file was opened before (a later open is a reopen, `REOPENS`).
    opened: std::sync::atomic::AtomicBool,
    /// Content the port serves from memory (`crate::pcsettings`: title files it extends).
    mem: Option<Arc<Vec<u8>>>,
}

/// Registered files: ids index `files` (id - 1). One lock guards both maps.
#[derive(Default)]
struct FileTable {
    files: Vec<Arc<AprFile>>,
    by_path: HashMap<String, u32>,
}

static FILES: Mutex<Option<FileTable>> = Mutex::new(None);

/// File ids start at 1 (0 is never valid).
fn resolve_path(guest: &str) -> Result<(u32, u64), i32> {
    {
        let mut g = FILES.lock();
        let t = g.get_or_insert_with(Default::default);
        if let Some(&id) = t.by_path.get(guest) {
            return Ok((id, t.files[id as usize - 1].size));
        }
    }
    // Filesystem queries run without the lock (cached listings for the
    // read-only game tree).
    let Some((at, md)) = crate::hle::kernel::fs::guest_meta(guest) else {
        return Err(ENOENT);
    };
    if md.is_dir {
        return Err(EISDIR);
    }
    let mem = crate::platform::file_hooks::generated(guest);
    let mut g = FILES.lock();
    let t = g.get_or_insert_with(Default::default);
    // Another thread may have registered the path meanwhile.
    if let Some(&id) = t.by_path.get(guest) {
        return Ok((id, t.files[id as usize - 1].size));
    }
    if let Some(d) = &mem {
        crate::info!("apr: '{guest}' served from the port's extended copy ({} bytes)", d.len());
    }
    t.files.push(Arc::new(AprFile { path: guest.to_string(), at, size: md.size, handle: Mutex::new(None), opened: Default::default(), mem }));
    let id = t.files.len() as u32;
    t.by_path.insert(guest.to_string(), id);
    Ok((id, md.size))
}

fn file(id: u32) -> Option<Arc<AprFile>> {
    FILES.lock().as_ref()?.files.get((id as usize).wrapping_sub(1)).cloned()
}

/// The host files open for APR reads at most. APR ids live for the whole session (the title
/// resolves a path once and reads by its id; there is no close), and until 2026-12-10 each id
/// kept its host file open from its first read on: Demon's Souls reads from tens of thousands of
/// files, and by gameplay held 38,000 descriptors. Past 32,767 macOS's stdio cannot open a file
/// (`FILE` keeps its descriptor in a short), and MetalFX's first use mid-game aborted the process
/// loading a Metal library ("Too many open files"). Now the files used last stay open, the
/// others are opened again when read (game files are read-only: reads are positioned, no state
/// is lost).
pub const OPEN_MAX: usize = 256;

/// The files with a host file open, the one used last at the back.
static OPEN: Mutex<VecDeque<Arc<AprFile>>> = Mutex::new(VecDeque::new());
/// Host files opened again after they were closed for others (`status`).
static REOPENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `f` is used now: the last to be closed. Returns the files over `OPEN_MAX` to close (their
/// handles are dropped by the caller, without this lock held).
fn note_used(f: &Arc<AprFile>) -> Vec<Arc<AprFile>> {
    let mut o = OPEN.lock();
    if o.back().is_some_and(|b| Arc::ptr_eq(b, f)) {
        return Vec::new();
    }
    if let Some(i) = o.iter().position(|x| Arc::ptr_eq(x, f)) {
        o.remove(i);
    }
    o.push_back(f.clone());
    let over = o.len().saturating_sub(OPEN_MAX);
    o.drain(..over).collect()
}

/// The host file of `f`, opened when it is not (a read in flight keeps its own reference: a
/// file closed for others meanwhile closes when that read is done).
fn open_handle(f: &Arc<AprFile>) -> Result<Arc<File>, i32> {
    let held = f.handle.lock().clone();
    let file = match held {
        Some(x) => x,
        None => {
            let crate::hle::kernel::fs::Found::Host(host) = &f.at else { return Err(EIO) };
            let opened = Arc::new(File::open(host).map_err(|e| {
                crate::warn!("apr: open {} ({}) failed: {e}", f.path, host.display());
                EIO
            })?);
            let mut h = f.handle.lock();
            // (Another thread may have opened it meanwhile: one handle kept.)
            match h.as_ref() {
                Some(x) => x.clone(),
                None => {
                    if f.opened.swap(true, Ordering::Relaxed) {
                        REOPENS.fetch_add(1, Ordering::Relaxed);
                    }
                    *h = Some(opened.clone());
                    opened
                }
            }
        }
    };
    // (Outside the file's lock: closing others takes theirs.)
    for old in note_used(f) {
        if !Arc::ptr_eq(&old, f) {
            *old.handle.lock() = None;
        }
    }
    Ok(file)
}

/// APR's host files: open now, at most, and opened again since they were closed.
pub fn handle_status() -> String {
    format!("apr host files open {} of at most {OPEN_MAX}, {} opened again", OPEN.lock().len(), REOPENS.load(Ordering::Relaxed))
}

/// Common worker of the sceKernelAprResolveFilepaths* family.
/// Returns the number of resolved paths, or a negative SCE error with
/// `*error_index` set to the failing path.
unsafe fn resolve_list(prefix: Option<&str>, paths: *const u64, count: u32, ids: *mut u32, sizes: *mut u64, error_index: *mut u32, for_each: Option<*mut i32>) -> i32 {
    if paths.is_null() || ids.is_null() {
        return sce(EINVAL);
    }
    let mut first_err = 0;
    unsafe {
        for i in 0..count as usize {
            let p = cstr(*paths.add(i) as *const u8);
            let full = match prefix {
                Some(pre) => format!("{pre}{p}"),
                None => p.to_string(),
            };
            match resolve_path(&full) {
                Ok((id, size)) => {
                    if crate::hle::iostat::note("apr", &full, crate::hle::iostat::What::Open, 0) {
                        crate::info!("apr: resolved '{full}' -> id {id} ({size:#x} bytes)");
                    }
                    *ids.add(i) = id;
                    if !sizes.is_null() {
                        *sizes.add(i) = size;
                    }
                    if let Some(r) = for_each {
                        *r.add(i) = 0;
                    }
                }
                Err(e) => {
                    if crate::hle::iostat::note("apr", &full, crate::hle::iostat::What::Fail, 0) {
                        crate::info!("apr: resolve '{full}' failed ({e})");
                    } else {
                        crate::debug!("apr: resolve '{full}' failed ({e})");
                    }
                    *ids.add(i) = 0;
                    if !sizes.is_null() {
                        *sizes.add(i) = 0;
                    }
                    match for_each {
                        Some(r) => {
                            *r.add(i) = sce(e);
                            if first_err == 0 {
                                first_err = sce(e);
                            }
                        }
                        None => {
                            if !error_index.is_null() {
                                *error_index = i as u32;
                            }
                            return sce(e);
                        }
                    }
                }
            }
        }
    }
    // The *ForEach variants report per-path results and succeed overall.
    let _ = first_err;
    0
}

// ---------------------------------------------------------------------------
// Execution engine

static COUNTERS: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];

struct Submission {
    id: u32,
    cb: u64,
    records: Vec<u8>,
    result: u64,
    at: std::time::Instant,
    file: bool,
    crosses: bool,
    prepared: pipeline::Prepared,
}

#[derive(Default)]
struct QueueState {
    pending: VecDeque<Submission>,
    active_barrier: bool,
}

struct Queue {
    state: Mutex<QueueState>,
    cv: Condvar,
}

static QUEUES: Mutex<Vec<&'static Queue>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU32 = AtomicU32::new(1);
static DONE: Mutex<Option<HashMap<u32, (i32, u32)>>> = Mutex::new(None);
static DONE_CV: Condvar = Condvar::new();
pub static STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3]; // submissions, reads, bytes

fn queue(prio: u32) -> &'static Queue {
    let prio = prio.min(15) as usize;
    let mut qs = QUEUES.lock();
    while qs.len() <= prio {
        let q: &'static Queue = Box::leak(Box::new(Queue { state: Mutex::new(QueueState::default()), cv: Condvar::new() }));
        let n = qs.len();
        crate::thread::spawn_host(&format!("apr{n}"), 1 << 20, Box::new(move || worker(n, q))).expect("apr worker thread");
        qs.push(q);
    }
    qs[prio]
}

fn submit(cb: u64, prio: u32, result: u64) -> Result<u32, i32> {
    if cb == 0 {
        return Err(EINVAL);
    }
    let (data, len) = unsafe { (rd64(cb + OFF_DATA), rd32(cb + OFF_OFFSET) as usize) };
    if data == 0 {
        return Err(EINVAL);
    }
    // Snapshot: the title may reset and refill the buffer once submitted.
    let records = unsafe { std::slice::from_raw_parts(data as *const u8, len).to_vec() };
    let mut id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    let q = queue(prio);
    let crosses = pipeline::enabled() && pipeline::crosses_submission(&records);
    enqueue(q, Submission { id, cb, records, result, at: std::time::Instant::now(), file: true, crosses, prepared: Default::default() });
    Ok(id)
}

fn enqueue(q: &Queue, s: Submission) {
    let mut state = q.state.lock();
    state.pending.push_back(s);
    let barrier = state.active_barrier;
    pipeline::prepare_pending(&mut state.pending, barrier, pipeline::enabled());
    q.cv.notify_one();
}

fn worker(n: usize, q: &'static Queue) {
    crate::log::set_thread_name(&format!("apr{n}"));
    if pipeline::enabled() && n < AMM_QUEUE as usize {
        dsconfig::zar::lower_io_priority();
    }
    crate::platform::loader_hooks::arm_watch_current_thread(false);
    loop {
        let mut s = {
            let mut g = q.state.lock();
            // The preceding submission has published its result. A
            // previously blocked prefix may now begin read-ahead.
            g.active_barrier = false;
            loop {
                pipeline::prepare_pending(&mut g.pending, false, pipeline::enabled());
                if let Some(s) = g.pending.pop_front() {
                    g.active_barrier = !s.crosses;
                    break s;
                }
                q.cv.wait(&mut g);
            }
        };
        let begun = std::time::Instant::now();
        let (res, err_off) = history::run_as(s.id, || execute(&mut s, pipeline::enabled()));
        if s.file {
            crate::hle::iostat::apr_worker(n, begun.duration_since(s.at), begun.elapsed());
        }
        if s.result != 0 {
            unsafe {
                wr32(s.result, res as u32);
                wr32(s.result + 4, err_off);
            }
        }
        if res != 0 {
            crate::warn!("apr: submission {} (cb {:#x}) failed {res:#x} at record offset {err_off:#x}", s.id, s.cb);
        }
        DONE.lock().get_or_insert_with(HashMap::new).insert(s.id, (res, err_off));
        DONE_CV.notify_all();
    }
}

#[derive(Clone, Copy, Default)]
struct GsState {
    file: u32,
    dest: u64,
    offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadRequest {
    file: u32,
    dest: u64,
    size: u64,
    offset: u64,
}

/// Decode the exact same read record for the look-ahead planner and the
/// in-order executor. Only private gather/scatter state is changed here.
fn decode_read(records: &[u8], gs: &mut GsState) -> Result<(ReadRequest, u64), i32> {
    let opc = *records.first().ok_or(EINVAL)?;
    let ext = records.get(1).is_some_and(|v| v & 1 != 0);
    let len = match opc {
        op::READ => if ext { REC_READ_EXT } else { REC_READ },
        op::GATHER => if ext { REC_GATHER_EXT } else { REC_GATHER },
        op::SCATTER => REC_SCATTER,
        op::GATHER_SCATTER => if ext { REC_GS_EXT } else { REC_GS },
        _ => return Err(EINVAL),
    };
    let mut b = BitReader { buf: records.get(..len as usize).ok_or(EINVAL)?, pos: 9 };
    let req = match opc {
        op::READ => {
            let size = b.get(33);
            let dest = b.get(48);
            let file = b.get(32) as u32;
            let offset = b.get(if ext { 40 } else { 32 });
            ReadRequest { file, dest, size, offset }
        }
        op::GATHER => ReadRequest { file: gs.file, dest: gs.dest, size: b.get(33), offset: b.get(if ext { 40 } else { 18 }) },
        op::SCATTER => ReadRequest { file: gs.file, dest: b.get(48), size: b.get(33), offset: gs.offset },
        _ => ReadRequest { file: gs.file, dest: b.get(48), size: b.get(33), offset: b.get(if ext { 40 } else { 32 }) },
    };
    *gs = GsState { file: req.file, dest: req.dest.checked_add(req.size).ok_or(EINVAL)?, offset: req.offset.checked_add(req.size).ok_or(EINVAL)? };
    Ok((req, len))
}

/// Commit staged bytes at the original read's command position, through
/// the same guest-write tracking and memory-coherence hooks as direct reads.
fn commit_staged(staged: pipeline::Staged) -> Result<(), i32> {
    let pipeline::Staged { request, file, bytes, .. } = &staged;
    let ReadRequest { dest, size, offset, .. } = *request;
    let _w = crate::platform::file_hooks::host_write(dest, size);
    crate::platform::file_hooks::trace_writes(|| format!("apr staged read of {} [{offset:#x}]", file.path), dest, size);
    let what = || format!("apr: staged read {} [{offset:#x}] into {dest:#x}", file.path);
    let result = if file.mem.is_none() && matches!(&file.at, crate::hle::kernel::fs::Found::Host(_)) {
        // Preserve the kernel's memory-fault behavior for ordinary host
        // files. The archive and generated-file paths already use copies
        // within kernel_io, with the same memory protection protocol.
        #[cfg(target_os = "linux")]
        {
            let buf = unsafe { std::slice::from_raw_parts_mut(dest as *mut u8, bytes.len()) };
            let what_at = |done| format!("apr: staged read {} [{:#x}] into {:#x}", file.path, offset + done, dest + done);
            crate::mem::kernel_read_at(&what_at, buf, offset, |out, at| {
                let source = &bytes[(at - offset) as usize..][..out.len()];
                let local = libc::iovec { iov_base: source.as_ptr() as *mut _, iov_len: source.len() };
                let remote = libc::iovec { iov_base: out.as_mut_ptr().cast(), iov_len: out.len() };
                let n = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
                if n < 0 { Err(std::io::Error::last_os_error()) } else { Ok(n as usize) }
            })
        }
        #[cfg(not(target_os = "linux"))]
        return Err(EIO);
    } else {
        let result = crate::mem::kernel_io(&what, dest, size, true, || {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest as *mut u8, bytes.len()) };
            Ok(bytes.len())
        });
        crate::platform::file_hooks::note_kernel_read(dest, size, offset, &result, &what);
        result
    };
    match result {
        Ok(n) if n == bytes.len() => {
            if file.mem.is_none() && crate::hle::iostat::note("apr", &file.path, crate::hle::iostat::What::Read, size) { crate::info!("{}", what()); }
            STATS[1].fetch_add(1, Ordering::Relaxed);
            STATS[2].fetch_add(size, Ordering::Relaxed);
            Ok(())
        }
        _ => Err(EIO),
    }
}

fn read_into(file_id: u32, dest: u64, size: u64, offset: u64) -> Result<(), i32> {
    let f = file(file_id).ok_or(EBADF)?;
    if offset.checked_add(size).is_none_or(|e| e > f.size) {
        crate::warn!("apr: read of {} [{offset:#x}+{size:#x}] past end of file ({:#x})", f.path, f.size);
        return Err(EINVAL);
    }
    if let Some(d) = &f.mem {
        let _w = crate::platform::file_hooks::host_write(dest, size);
        let what = || format!("apr: read {} [{offset:#x}] into {dest:#x} (memory)", f.path);
        let src = &d[offset as usize..(offset + size) as usize];
        let result = crate::mem::kernel_io(&what, dest, size, true, || {
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dest as *mut u8, src.len()) };
            Ok(src.len())
        });
        crate::platform::file_hooks::note_kernel_read(dest, size, offset, &result, &what);
        result.map_err(|_| EIO)?;
        STATS[1].fetch_add(1, Ordering::Relaxed);
        STATS[2].fetch_add(size, Ordering::Relaxed);
        return Ok(());
    }
    if let crate::hle::kernel::fs::Found::Zar(a, node) = &f.at {
        if crate::hle::iostat::note("apr", &f.path, crate::hle::iostat::What::Read, size) {
            crate::info!("apr: read {} [{offset:#x}+{size:#x}] -> {dest:#x} (archive)", f.path);
        }
        let buf = unsafe { std::slice::from_raw_parts_mut(dest as *mut u8, size as usize) };
        match crate::hle::kernel::fs::read_archive_into_apr(&f.path, a, *node, buf, offset, true) {
            Ok(n) if n as u64 == size => {}
            _ => return Err(EIO),
        }
        STATS[1].fetch_add(1, Ordering::Relaxed);
        STATS[2].fetch_add(size, Ordering::Relaxed);
        return Ok(());
    }
    let h = open_handle(&f)?;
    if crate::hle::iostat::note("apr", &f.path, crate::hle::iostat::What::Read, size) {
        crate::info!("apr: read {} [{offset:#x}+{size:#x}] -> {dest:#x}", f.path);
    }
    // The kernel writes the buffer: write-tracked pages cannot fault.
    let _w = crate::platform::file_hooks::host_write(dest, size);
    crate::platform::file_hooks::trace_writes(|| format!("apr read of {} [{offset:#x}]", f.path), dest, size);
    let buf = unsafe { std::slice::from_raw_parts_mut(dest as *mut u8, size as usize) };
    let what = |done| format!("apr: read {} [{:#x}] into {:#x}", f.path, offset + done, dest + done);
    match crate::mem::kernel_read_at(&what, buf, offset, |buf, at| h.seek_read(buf, at)) {
        Ok(n) if n == buf.len() => {}
        Ok(n) => {
            crate::warn!("apr: read {} reached EOF after {n} of {} bytes", f.path, buf.len());
            return Err(EIO);
        }
        Err(e) => {
            crate::warn!("apr: read {} failed: {e}", f.path);
            return Err(EIO);
        }
    }
    STATS[1].fetch_add(1, Ordering::Relaxed);
    STATS[2].fetch_add(size, Ordering::Relaxed);
    Ok(())
}

fn compare(value: u64, reference: u64, cmp: u8, bits: u32) -> bool {
    // Unconfirmed encoding: 0 ==, 1 >, 2 <, 3 !=, 4 wrap-around >=, 5 signed >, 6 signed <.
    let sign = 1u64 << (bits - 1);
    match cmp {
        0 => value == reference,
        1 => value > reference,
        2 => value < reference,
        3 => value != reference,
        4 => value.wrapping_sub(reference) & sign == 0,
        5 => (value ^ sign) > (reference ^ sign),
        _ => (value ^ sign) < (reference ^ sign),
    }
}

/// Runs one submission. Returns (result, failing record offset).
fn execute(s: &mut Submission, ahead: bool) -> (i32, u32) {
    let r = &s.records;
    let mut pos = 0usize;
    let mut gs = GsState::default();
    while pos < r.len() {
        let opc = r[pos];
        let at = pos as u32;
        let take = |len: u64| r.get(pos..pos + len as usize).ok_or(EINVAL);
        let out: Result<u64, i32> = (|| {
            match opc {
                op::NOP | op::MARKER => {
                    let w = u32::from_le_bytes(take(4)?.try_into().unwrap());
                    Ok(((w >> 8) as u64).max(1) * 4)
                }
                op::READ | op::GATHER | op::SCATTER | op::GATHER_SCATTER => {
                    let previous = gs;
                    let (request, len) = decode_read(&r[pos..], &mut gs)?;
                    let committed = if s.file && ahead {
                        s.prepared.fill(r, pos, previous);
                        s.prepared.take(pos, request).is_some_and(|staged| commit_staged(staged).is_ok())
                    } else {
                        false
                    };
                    if !committed {
                        // Backpressure, ineligible files, failed prefetches
                        // and failed copies all use the original read path.
                        read_into(request.file, request.dest, request.size, request.offset)?;
                    }
                    Ok(len)
                }
                op::RESET_GS => {
                    gs = GsState::default();
                    Ok(REC_RESET_GS)
                }
                op::MAP_BEGIN | op::MAP_DIRECT_BEGIN => {
                    let direct = opc == op::MAP_DIRECT_BEGIN;
                    let len = if direct { REC_MAP_DIRECT_BEGIN } else { REC_MAP_BEGIN };
                    let mut b = BitReader { buf: take(len)?, pos: 8 };
                    let va = b.get(34) << 14;
                    let size = b.get(30) << 14;
                    let mtype = b.get(8) as i32;
                    let prot = b.get(10) as u32;
                    let dmem = if direct { b.get(30) << 14 } else { 0 };
                    let (kind, name) = if direct { (VmaKind::Direct, "apr-map-direct") } else { (VmaKind::Flexible, "apr-map") };
                    let (mut m, ()) = mem::lock_image_mapping_plan(|_| (), |m, _| amm_mapping_tickets(m, &[(va, size)], direct.then_some((dmem, size))));
                    m.map(va, size, kind, prot | mem::PROT_CPU_READ | mem::PROT_CPU_WRITE, dmem, mtype, name).map_err(|e| {
                        crate::warn!("apr: map {va:#x}+{size:#x} failed: {e:?}");
                        ENOMEM
                    })?;
                    Ok(len)
                }
                op::MAP_END => Ok(REC_MAP_END),
                op::WRITE_ADDR | op::WRITE_ADDR_TIME | op::WRITE_ADDR_COUNTER | op::WRITE_ADDR_COUNTER_PAIR => {
                    let (b1, _, a, v) = fixed_fields(take(REC_FIXED)?);
                    let value = match opc {
                        op::WRITE_ADDR => v,
                        op::WRITE_ADDR_TIME => crate::hostarch::cycles(),
                        op::WRITE_ADDR_COUNTER => COUNTERS[b1 as usize].load(Ordering::Acquire) as u64,
                        _ => {
                            let lo = COUNTERS[b1 as usize].load(Ordering::Acquire) as u64;
                            let hi = COUNTERS[b1.wrapping_add(1) as usize].load(Ordering::Acquire) as u64;
                            lo | (hi << 32)
                        }
                    };
                    unsafe { wr64(a, value) };
                    Ok(REC_FIXED)
                }
                op::WRITE_COUNTER => {
                    let (idx, _, _, v) = fixed_fields(take(REC_FIXED)?);
                    COUNTERS[idx as usize].store(v as u32, Ordering::Release);
                    Ok(REC_FIXED)
                }
                op::WAIT_ADDR | op::WAIT_COUNTER => {
                    let (idx, cmp, a, v) = fixed_fields(take(REC_FIXED)?);
                    let mut spins = 0u64;
                    let start = std::time::Instant::now();
                    let mut warned = false;
                    loop {
                        let cur = if opc == op::WAIT_ADDR { unsafe { rd64(a) } } else { COUNTERS[idx as usize].load(Ordering::Acquire) as u64 };
                        let bits = if opc == op::WAIT_ADDR { 64 } else { 32 };
                        if compare(cur, v, cmp, bits) {
                            break;
                        }
                        spins += 1;
                        if spins < 64 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::sleep(std::time::Duration::from_micros(200));
                        }
                        if !warned && start.elapsed() > std::time::Duration::from_secs(5) {
                            warned = true;
                            crate::warn!("apr: submission {} waiting > 5 s on {} {a:#x} (cmp {cmp}, want {v:#x}, have {cur:#x})", s.id, if opc == op::WAIT_ADDR { "address" } else { "counter" });
                        }
                    }
                    Ok(REC_FIXED)
                }
                op::KEVENT => {
                    let rec = take(REC_KEVENT)?;
                    let id = i32::from_le_bytes(rec[4..8].try_into().unwrap());
                    let eq = u64::from_le_bytes(rec[8..16].try_into().unwrap());
                    let data = u64::from_le_bytes(rec[16..24].try_into().unwrap());
                    match unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
                        Some(q) => {
                            use crate::hle::kernel::equeue::{EVFILT_AMPR, EVFILT_USER};
                            // An AMPR event (sceKernelAddAmprEvent); titles that wait on a user
                            // event of that id get that instead.
                            if !q.trigger(id as u64, EVFILT_AMPR, Some(data), None) && !q.trigger(id as u64, EVFILT_USER, Some(data), None) {
                                crate::warn!("apr: event queue {eq:#x} has no AMPR or user event {id}");
                            }
                        }
                        None => crate::warn!("apr: invalid event queue {eq:#x}"),
                    }
                    Ok(REC_KEVENT)
                }
                amm_op::MAP..=amm_op::UNMAP_TO_PRT => amm_execute(opc, &r[pos..]),
                other => {
                    crate::error!("apr: unknown record opcode {other} at offset {pos:#x} in submission {} (cb {:#x})", s.id, s.cb);
                    Err(EINVAL)
                }
            }
        })();
        match out {
            Ok(n) => pos += n as usize,
            Err(e) => return (sce(e), at),
        }
    }
    (0, 0)
}

fn wait_done(id: u32, file: bool) -> Result<(i32, u32), i32> {
    let mut g = DONE.lock();
    let mut waited: Option<std::time::Instant> = None;
    let _w = crate::thread::waiting("apr completion", id as u64, None);
    loop {
        if let Some(r) = g.get_or_insert_with(HashMap::new).remove(&id) {
            drop(g);
            if let Some(start) = waited {
                crate::hle::iostat::apr_waited(start.elapsed());
                crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::File, start, || format!("a title thread waited for file submission {id}"));
            }
            return Ok(r);
        }
        if id == 0 || id >= NEXT_ID.load(Ordering::Relaxed) {
            return Err(ESRCH);
        }
        if file { waited.get_or_insert_with(std::time::Instant::now); }
        DONE_CV.wait(&mut g);
    }
}

// ---------------------------------------------------------------------------
// Record builders

/// A `REC_FIXED` record: `b1` a counter index or completion flag, `cmp` a compare (0..=6),
/// `addr` 8-aligned below 2^48 (or 0).
fn fixed_rec(opc: u8, b1: u8, cmp: u8, addr: u64, value: u64) -> [u8; REC_FIXED as usize] {
    let w0 = opc as u64 | (b1 as u64) << 8 | ((cmp & 7) as u64) << 16 | (addr >> 3) << 19;
    let mut rec = [0u8; REC_FIXED as usize];
    rec[..8].copy_from_slice(&w0.to_le_bytes());
    rec[8..].copy_from_slice(&value.to_le_bytes());
    rec
}

/// A `REC_FIXED` record's (b1, compare, address, value).
fn fixed_fields(rec: &[u8]) -> (u8, u8, u64, u64) {
    let w0 = u64::from_le_bytes(rec[..8].try_into().unwrap());
    ((w0 >> 8) as u8, (w0 >> 16) as u8 & 7, (w0 >> 19) << 3, u64::from_le_bytes(rec[8..16].try_into().unwrap()))
}

/// Appends a `REC_FIXED` record (`_flags`: the caller's other argument, logged, not kept).
fn fixed(cb: u64, opc: u8, b1: u8, cmp: u8, _flags: u8, addr: u64, value: u64) -> i32 {
    if addr % 8 != 0 || addr >> 48 != 0 {
        return sce(EINVAL);
    }
    append(cb, &fixed_rec(opc, b1, cmp, addr, value))
}

// Read records reserve one flag bit after the opcode, not an entire byte. With
// eight flag bits even READ needs 161 bits in its 160-bit record (GATHER needs 67
// in 64); the last field overflowed. Keep all 33 size bits and the measured sizes.
fn read_rec(file: u32, dest: u64, size: u64, offset: u64) -> Vec<u8> {
    let ext = offset >> 32 != 0;
    let mut b = Bits::new(if ext { REC_READ_EXT } else { REC_READ }, op::READ);
    b.put(1, ext as u64);
    b.put(33, size);
    b.put(48, dest);
    b.put(32, file as u64);
    b.put(if ext { 40 } else { 32 }, offset);
    b.buf
}

fn noop_len(cb: u64, opc: u8, len: u64) -> i32 {
    if len > 1 << 20 {
        return sce(EINVAL);
    }
    let len = (len + 3) & !3;
    let mut rec = vec![0u8; len as usize];
    rec[..4].copy_from_slice(&((opc as u32) | (((len / 4) as u32) << 8)).to_le_bytes());
    append(cb, &rec)
}

fn marker_size(msg: *const u8, color: bool) -> u64 {
    let n = if msg.is_null() { 0 } else { unsafe { cstr(msg).len() as u64 + 1 } };
    ((if color { 8 } else { 4 }) + n + 3) & !3
}

fn gs_state_ok(cb: u64) -> bool {
    unsafe { rd32(cb + OFF_TYPE) & TYPE_GS_VALID != 0 }
}

fn map_rec(cb: u64, direct: bool, va: u64, dmem: u64, size: u64, mtype: i32, prot: i32) -> i32 {
    if va == 0 || size == 0 || va % PAGE != 0 || size % PAGE != 0 || dmem % PAGE != 0 {
        return sce(EINVAL);
    }
    let mut b = Bits::new(if direct { REC_MAP_DIRECT_BEGIN } else { REC_MAP_BEGIN }, if direct { op::MAP_DIRECT_BEGIN } else { op::MAP_BEGIN });
    b.put(34, va >> 14);
    b.put(30, size >> 14);
    b.put(8, mtype as u64 & 0xFF);
    b.put(10, prot as u64 & 0x3FF);
    if direct {
        b.put(30, dmem >> 14);
    }
    let r = append(cb, &b.buf);
    if r == 0 {
        set_type_bits(cb, TYPE_MAP_ACTIVE, 0);
    }
    r
}

// ---------------------------------------------------------------------------
// AMM: the title's own page table over a virtual range the system sets aside for it.
//
// The title asks for the range (`sceAmprAmmGetVirtualAddressRanges`: 256 GiB for its
// mappings, then 32 GiB for aliases), gives direct memory to a pool (`GiveDirectMemory`,
// usage 1) and records maps, unmaps, remaps and protection changes in command buffers it
// submits as raw data (`sceAmprAmmSubmitCommandBuffer*(data, bytes, priority)`). The
// records run in order on their own queues. Maps without a direct-memory offset take
// pages from the pool (falling back to free direct memory) and give them back when
// unmapped; every AMM mapping is direct memory, so remaps and aliases keep its pages.
// Record contents are this implementation's own; the sizes are those the measure
// functions report.

const AMM_RANGE: u64 = 256 << 30;
const AMM_MULTIMAP: u64 = 32 << 30;
const AMM_ALIGN: u64 = 64 << 30;
/// Where the search for the range starts: above the title's own (low) reservations.
const AMM_HINT: u64 = 0x400_0000_0000;
/// AMM records, packed (titles size their command buffers for the SDK's records without asking,
/// `sceAmprAmmMeasure*` unused: GTA 6 fills a 0x10100-byte buffer with over 2,000 PRT backings
/// a batch, which 0x28- and 0x20-byte records overflowed; its later commands failed, then an
/// allocator assert). The first word: opcode (byte 0), memory type (i8, byte 1), protection
/// (u16, bytes 2..4), size in pages (u32, bytes 4..8); then the address, and in a full record
/// a second address (direct memory, a remap's source, a protection mask).
const REC_AMM: u64 = 0x18;
/// An AMM record without a second address (`REC_AMM`).
const REC_AMM_SHORT: u64 = 0x10;
const AMM_QUEUE: u32 = 12;

mod amm_op {
    pub const MAP: u8 = 0x20;
    pub const MAP_DIRECT: u8 = 0x21;
    pub const UNMAP: u8 = 0x22;
    pub const REMAP: u8 = 0x23;
    pub const MULTIMAP: u8 = 0x24;
    pub const PROTECT: u8 = 0x25;
    pub const MTYPE_PROTECT: u8 = 0x26;
    pub const MAP_AS_PRT: u8 = 0x27;
    pub const ALLOC_PA_PRT: u8 = 0x28;
    pub const REMAP_INTO_PRT: u8 = 0x29;
    pub const UNMAP_TO_PRT: u8 = 0x2A;
}

struct Amm {
    /// The range given to a title that asks for one (`amm_base`).
    base: u64,
    /// The console's fixed area is reserved (`amm_fixed`).
    fixed: bool,
    /// Free pool pages: physical start -> length.
    pool: std::collections::BTreeMap<u64, u64>,
    /// Pages AMM mapped from the pool or from free direct memory: va -> (phys, len, pooled).
    owned: std::collections::BTreeMap<u64, (u64, u64, bool)>,
}

static AMM: Mutex<Amm> = Mutex::new(Amm { base: 0, fixed: false, pool: std::collections::BTreeMap::new(), owned: std::collections::BTreeMap::new() });

/// The range, reserved on first use.
fn amm_base(a: &mut Amm) -> Result<u64, i32> {
    if a.base == 0 {
        let total = AMM_RANGE + AMM_MULTIMAP;
        let (mut m, at) = mem::lock_image_mapping_plan(
            |m| m.find_free(AMM_HINT, total, AMM_ALIGN, mem::TITLE_END),
            |_, at| at.map_or_else(gpu_backend::TicketSet::default, |at| mem::image_mapping_tickets_for(&[(at, total)])),
        );
        let at = at.ok_or(ENOMEM)?;
        m.map(at, total, VmaKind::Reserved, 0, 0, 0, "amm").map_err(|e| {
            crate::error!("amm: reserving {at:#x}+{total:#x} failed: {e:?}");
            ENOMEM
        })?;
        crate::info!("amm: virtual range {at:#x}..{:#x}, aliases to {:#x}", at + AMM_RANGE, at + total);
        a.base = at;
    }
    Ok(a.base)
}

/// The console's fixed AMM area.
const AMM_FIXED: (u64, u64) = (::platform::guestmem::FIXED_AMM_BASE, mem::GUEST_END);

/// Whether [va, va+size), whole pages, lies in [lo, hi).
fn amm_within(va: u64, size: u64, (lo, hi): (u64, u64)) -> bool {
    size != 0 && va % PAGE == 0 && size % PAGE == 0 && va >= lo && va.checked_add(size).is_some_and(|e| e <= hi)
}

/// Reserves the console's fixed area, at the first record that names an address in it: titles
/// built for the console's layout map there without asking for a range (NBA 2K27's heaps, from
/// 0x801_0000_0000 up).
fn amm_fixed(a: &mut Amm) -> Result<(), i32> {
    if !a.fixed {
        let (lo, hi) = AMM_FIXED;
        let (mut m, ()) = mem::lock_image_mapping_plan(|_| (), |_, _| mem::image_mapping_tickets_for(&[(lo, hi - lo)]));
        if m.vmas_over(lo, hi).next().is_some() {
            crate::error!("amm: the console's fixed area {lo:#x}..{hi:#x} is in use");
            return Err(ENOMEM);
        }
        m.map(lo, hi - lo, VmaKind::Reserved, 0, 0, 0, "amm").map_err(|e| {
            crate::error!("amm: reserving the fixed area {lo:#x}..{hi:#x} failed: {e:?}");
            ENOMEM
        })?;
        crate::info!("amm: the console's fixed area {lo:#x}..{hi:#x} in use");
        a.fixed = true;
    }
    Ok(())
}

/// The ranges a title is told: [start, end, multimap start, multimap end]. One that already maps
/// in the console's fixed area gets all of that area, as it tests its own addresses against the
/// answer: NBA 2K27's loader refuses a file whose buffer lies outside it, and it loads into each of
/// its heaps, the one in the last 4 GiB too. The multimap part is then the runtime's own range's.
fn amm_ranges(a: &mut Amm) -> Result<[u64; 4], i32> {
    let base = amm_base(a)?;
    let (start, end) = if a.fixed { AMM_FIXED } else { (base, base + AMM_RANGE) };
    Ok([start, end, base + AMM_RANGE, base + AMM_RANGE + AMM_MULTIMAP])
}

fn amm_check(a: &mut Amm, va: u64, size: u64) -> Result<(), i32> {
    if amm_within(va, size, AMM_FIXED) {
        return amm_fixed(a);
    }
    let base = amm_base(a)?;
    let range = (base, base + AMM_RANGE + AMM_MULTIMAP);
    if !amm_within(va, size, range) {
        crate::warn!("amm: range {va:#x}+{size:#x} outside {:#x}..{:#x} and the fixed {:#x}..{:#x}", range.0, range.1, AMM_FIXED.0, AMM_FIXED.1);
        return Err(EINVAL);
    }
    Ok(())
}

/// The protection the host mapping needs for a guest AMM protection: GPU access is
/// served from host memory, so GPU-readable pages are host-readable and GPU-writable
/// pages host-writable (the 0x40/0x100 and 0x80/0x200 bits are further GPU read/write
/// classes).
fn amm_prot(p: i32) -> u32 {
    let p = p as u32;
    let mut h = p & (mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE);
    if p & 0x140 != 0 {
        h |= mem::PROT_GPU_READ;
    }
    if p & 0x280 != 0 {
        h |= mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    }
    if h & (mem::PROT_GPU_READ | mem::PROT_GPU_WRITE | mem::PROT_CPU_WRITE) != 0 {
        h |= mem::PROT_CPU_READ;
    }
    if h & mem::PROT_GPU_WRITE != 0 {
        h |= mem::PROT_CPU_WRITE;
    }
    h
}

fn pool_return(a: &mut Amm, phys: u64, len: u64) {
    let (mut s, mut e) = (phys, phys + len);
    if let Some((&ps, &pl)) = a.pool.range(..=s).next_back()
        && ps + pl >= s
    {
        s = ps;
        e = e.max(ps + pl);
        a.pool.remove(&ps);
    }
    while let Some((&ns, &nl)) = a.pool.range(s..=e).next() {
        e = e.max(ns + nl);
        a.pool.remove(&ns);
    }
    a.pool.insert(s, e - s);
}

/// Pool pages for `size` bytes: one run if one is large enough, else several.
fn pool_take(a: &mut Amm, size: u64) -> Option<Vec<(u64, u64)>> {
    if a.pool.values().sum::<u64>() < size {
        return None;
    }
    if let Some((&ps, &pl)) = a.pool.iter().find(|(_, l)| **l >= size) {
        a.pool.remove(&ps);
        if pl > size {
            a.pool.insert(ps + size, pl - size);
        }
        return Some(vec![(ps, size)]);
    }
    let mut runs = Vec::new();
    let mut left = size;
    while left > 0 {
        let (&ps, &pl) = a.pool.iter().next()?;
        a.pool.remove(&ps);
        let n = pl.min(left);
        if pl > n {
            a.pool.insert(ps + n, pl - n);
        }
        runs.push((ps, n));
        left -= n;
    }
    Some(runs)
}

/// Immutable clipped ownership plan. AMM stays locked by the caller while
/// a mapping writer releases MEM to wait for image completion.
fn owned_intersections(a: &Amm, va: u64, size: u64) -> impl Iterator<Item = (u64, u64, u64, bool)> + '_ {
    let end = va + size;
    a.owned.range(..end).rev().take_while(move |(k, (_, l, _))| **k + *l > va).map(move |(&k, &(phys, len, pooled))| {
        let (s, e) = (k.max(va), (k + len).min(end));
        (s, phys + (s - k), e - s, pooled)
    })
}

/// Removes the owned pages in [va, va+size) from the table (splitting entries at the
/// edges) and returns them as (va, phys, len, pooled).
fn owned_take(a: &mut Amm, va: u64, size: u64) -> Vec<(u64, u64, u64, bool)> {
    let end = va + size;
    let mut out: Vec<_> = owned_intersections(a, va, size).collect();
    for &(s, _, _, _) in &out {
        let (&k, _) = a.owned.range(..=s).next_back().unwrap();
        let (phys, len, pooled) = a.owned.remove(&k).unwrap();
        let e = (k + len).min(end);
        if k < s {
            a.owned.insert(k, (phys, s - k, pooled));
        }
        if k + len > e {
            a.owned.insert(e, (phys + (e - k), k + len - e, pooled));
        }
    }
    out.sort_by_key(|p| p.0);
    out
}

/// Include every virtual alias of a physical range that may be released or
/// reused. Query while MEM is held, after each mapping-writer replan.
fn amm_mapping_tickets(m: &mem::MemState, virtual_ranges: &[(u64, u64)], physical_ranges: impl IntoIterator<Item = (u64, u64)>) -> gpu_backend::TicketSet {
    #[cfg(target_os = "linux")]
    if !mem::mapping_tickets_active() { return gpu_backend::TicketSet::default(); }
    let mut tickets = mem::image_mapping_tickets_for(virtual_ranges);
    for (phys, len) in physical_ranges {
        for (base, end) in m.direct_release_ranges(phys, len) {
            for &ticket in mem::image_mapping_tickets_for(&[(base, end - base)]).tickets() { tickets.insert(ticket); }
        }
    }
    tickets
}

fn release_pages(a: &mut Amm, m: &mut mem::MemState, pages: Vec<(u64, u64, u64, bool)>) {
    for (_, phys, len, pooled) in pages {
        if pooled {
            pool_return(a, phys, len);
        } else {
            m.dmem_release(phys, len);
        }
    }
}

/// The last AMM operations (diagnosis): a shader's read of unmapped memory is told apart by what
/// took the memory away and whether the GPU had work of before then left (`history::of`).
pub mod history {
    use parking_lot::Mutex;
    use std::collections::VecDeque;
    use std::time::Instant;

    const KEPT: usize = 1 << 15;

    #[derive(Clone, Copy)]
    struct Op {
        what: &'static str,
        va: u64,
        size: u64,
        /// The other address of a remap (0: none).
        other: u64,
        at: Instant,
        /// The last batch submitted and the last completed then.
        batches: (u64, u64),
    }

    static OPS: Mutex<VecDeque<Op>> = Mutex::new(VecDeque::new());

    pub(super) fn note(what: &'static str, va: u64, size: u64, other: u64) {
        let batches = (crate::gpu::exec::submitted_seq(), crate::gpu::exec::completed_seq());
        if traced(va, size) || (other != 0 && traced(other, size)) {
            let (by, saved) = CURRENT.with(|c| c.get()).and_then(|id| CALLERS.lock().get(&id).cloned()).unwrap_or_else(|| (format!("thread {}: {}", std::thread::current().name().unwrap_or("?"), caller()), saved_words()));
            // (An unmap of 1 MiB or more also names the words saved below each return address: the
            // callers' registers their callees pushed, e.g. the object a release works on.)
            let by = if what.starts_with("unmap") && size >= 1 << 20 { format!("{by}; saved below each return address: {saved}") } else { by };
            crate::info!("amm trace: flip {} {what} {va:#x}+{size:#x}{} (batch {} submitted, {} completed); submitted by {by}", crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed), if other == 0 { String::new() } else { format!(" with {other:#x}") }, batches.0, batches.1);
        }
        let mut g = OPS.lock();
        if g.len() >= KEPT {
            g.pop_front();
        }
        g.push_back(Op { what, va, size, other, at: Instant::now(), batches });
    }

    std::thread_local! {
        /// The submission the AMPR worker runs (`run_as`).
        static CURRENT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }
    /// Who submitted each AMM submission, while the trace is on (`submitted`); the newest 4096.
    static CALLERS: Mutex<std::collections::BTreeMap<u32, (String, String)>> = Mutex::new(std::collections::BTreeMap::new());

    /// Notes the submitting thread and its guest return addresses for submission `id` (trace on).
    pub(super) fn submitted(id: u32) {
        if !on() {
            return;
        }
        let who = (format!("thread {}: {}", std::thread::current().name().unwrap_or("?"), caller()), saved_words());
        let mut g = CALLERS.lock();
        g.insert(id, who);
        while g.len() > 4096 {
            g.pop_first();
        }
    }

    /// Runs `f` as submission `id`'s work (the trace names its submitter).
    pub(super) fn run_as<R>(id: u32, f: impl FnOnce() -> R) -> R {
        CURRENT.with(|c| c.set(Some(id)));
        let r = f();
        CURRENT.with(|c| c.set(None));
        r
    }

    /// The guest return addresses on the calling thread's guest stack (words pointing into
    /// executable guest mappings, the first 24), as mapping name + offset.
    pub fn caller() -> String {
        let words = stack_words();
        if words.is_empty() {
            return "no stack read".into();
        }
        let m = crate::mem::mapping_read();
        let found: Vec<String> = words.iter().filter_map(|&w| {
            let v = m.find(w)?;
            (v.prot & crate::mem::PROT_CPU_EXEC != 0).then(|| format!("{}+{:#x}", v.name, w - v.start))
        }).take(24).collect();
        if found.is_empty() { "no return address found".into() } else { found.join(" <- ") }
    }

    /// For the first 12 return addresses on this thread's stack: the 6 words below each (what its
    /// callee pushed: the caller's saved registers), as "offset: words".
    pub fn saved_words() -> String {
        let words = stack_words();
        let m = crate::mem::mapping_read();
        let mut out = Vec::new();
        for (i, &w) in words.iter().enumerate() {
            let Some(v) = m.find(w) else { continue };
            if v.prot & crate::mem::PROT_CPU_EXEC == 0 {
                continue;
            }
            let below: Vec<String> = words[i.saturating_sub(6)..i].iter().rev().map(|x| format!("{x:x}")).collect();
            out.push(format!("+{:#x}: {}", w - v.start, below.join(" ")));
            if out.len() == 12 {
                break;
            }
        }
        out.join(" | ")
    }

    fn on() -> bool {
        traced(0, u64::MAX)
    }

    /// Up to 32 KiB of this thread's stack from its stack pointer up, read page by page with a
    /// read that fails instead of faulting (the stack's top is not known here; the title's code
    /// called us on its own stack, so its frames lie above ours).
    fn stack_words() -> Vec<u64> {
        use crate::platform::os::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
        let mut at = crate::hostarch::stack_pointer();
        let end = at + (32 << 10);
        let mut v: Vec<u64> = Vec::new();
        while at < end {
            let next = ((at >> 12) + 1) << 12;
            let mut buf = vec![0u64; ((next - at) / 8) as usize];
            let (len, mut n) = (buf.len() * 8, 0usize);
            let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const core::ffi::c_void, buf.as_mut_ptr() as *mut core::ffi::c_void, len, &mut n) } != 0;
            if !ok || n != len {
                break;
            }
            v.extend(buf);
            at = next;
        }
        v
    }

    /// `DS_AMM_TRACE=START-END` (hex, diagnosis, off by default): every operation over that range
    /// is logged as it is made (`note`), with who submitted it.
    fn traced(va: u64, size: u64) -> bool {
        static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        let r = RANGE.get_or_init(|| {
            let v = std::env::var("DS_AMM_TRACE").ok()?;
            let (a, b) = v.trim().split_once('-')?;
            let h = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
            Some((h(a)?, h(b)?))
        });
        r.is_some_and(|(a, b)| va < b && va.saturating_add(size) > a)
    }

    /// The last four operations over `addr`, the newest first, in words.
    pub fn of(addr: u64) -> String {
        let g = OPS.lock();
        let list: Vec<String> = g
            .iter()
            .rev()
            .filter(|o| (o.va..o.va + o.size).contains(&addr))
            .take(4)
            .map(|o| {
                let other = if o.other == 0 { String::new() } else { format!(" with {:#x}", o.other) };
                format!("{} {:#x}+{:#x}{other} {} ms ago (batch {} submitted, {} completed)", o.what, o.va, o.size, o.at.elapsed().as_millis(), o.batches.0, o.batches.1)
            })
            .collect();
        if list.is_empty() { format!("no AMM operation over it among the last {}", g.len()) } else { list.join("; ") }
    }

    #[cfg(test)]
    #[test]
    fn operations_over_an_address_newest_first() {
        // (An address range no other test uses: the list is the process's.)
        let va = 0x7_1230_0000;
        assert!(of(va).starts_with("no AMM operation"));
        note("map", va, 0x2_0000, 0);
        note("unmap", va + 0x1_0000, 0x1_0000, 0);
        assert_eq!(of(va).matches("ago").count(), 1);
        let both = of(va + 0x1_0000);
        assert!(both.starts_with("unmap") && both.contains("; map"), "{both}");
        assert!(of(va + 0x2_0000).starts_with("no AMM operation"), "the end is not inside");
    }
}

/// Unmaps [va, va+size): its own pages are released and the range is reserved again.
///
/// For PRT (`MapAsPrt`, `UnmapToPrt`) the range stays reserved too: a PRT page without memory
/// behind it holds nothing until `AllocatePaForPrt` (`amm_alloc_prt`) backs it, and titles map
/// PRT ranges far larger than memory (GTA 6: 24 GiB at 0x40000000000 for its streaming
/// textures), which committed host memory, even read-only zeros, could not hold. On the PS5
/// the GPU reads such pages as zeros; the CPU is not meant to touch them.
fn amm_unmap(a: &mut Amm, va: u64, size: u64, prt: bool) -> Result<(), i32> {
    // Deferred host backing release happens after MEM is dropped.
    let _after = crate::mem::releases_after_the_lock();
    let (mut m, ()) = mem::lock_image_mapping_plan(|_| (), |m, _| {
        let owned = owned_intersections(a, va, size);
        amm_mapping_tickets(m, &[(va, size)], owned.map(|(_, phys, len, _)| (phys, len)))
    });
    amm_unmap_locked(a, &mut m, va, size, prt)
}

/// The mapping plan has excluded the destination and all of its owned physical aliases.
fn amm_unmap_locked(a: &mut Amm, m: &mut mem::MemState, va: u64, size: u64, prt: bool) -> Result<(), i32> {
    history::note(if prt { "unmap to PRT" } else { "unmap" }, va, size, 0);
    let pages = owned_take(a, va, size);
    release_pages(a, m, pages);
    m.unmap_range(va, va + size);
    let r = m.map(va, size, VmaKind::Reserved, 0, 0, 0, if prt { "amm-prt" } else { "amm" });
    r.map(|_| ()).map_err(|e| {
        crate::warn!("amm: unmap {va:#x}+{size:#x}: re-reserving failed: {e:?}");
        ENOMEM
    })
}

fn amm_map(a: &mut Amm, va: u64, size: u64, mtype: i32, prot: i32, direct: Option<u64>) -> Result<(), i32> {
    amm_map_current(a, va, size, mtype, prot, direct, false).map(|_| ())
}

/// AllocatePaForPrt may have to retry a piece if another mapping writer
/// backed it, or removed it, while MEM was released for retirement.
fn prt_unbacked(m: &platform::guestmem::MappingTable, va: u64, size: u64) -> bool {
    let end = va + size;
    let mut at = va;
    for v in m.vmas_over(va, end) {
        if v.start > at || v.kind == VmaKind::Direct {
            return false;
        }
        at = v.end().min(end);
    }
    at == end
}

fn amm_map_current(a: &mut Amm, va: u64, size: u64, mtype: i32, prot: i32, direct: Option<u64>, prt: bool) -> Result<bool, i32> {
    let hp = amm_prot(prot);
    // A direct mapping can replace its destination and map the new physical
    // range under one guard, including both sets of aliases.
    let (runs, pooled) = {
        // A direct replacement commits under this guard. Drop the destination's
        // alias references during unmap so the commit can reuse its alias slot.
        // For an allocated replacement, the unmap scope ends before commit.
        let _after = direct.is_none().then(crate::mem::releases_after_the_lock);
        let (mut m, ()) = mem::lock_image_mapping_plan(|_| (), |m, _| {
            let owned = owned_intersections(a, va, size);
            amm_mapping_tickets(m, &[(va, size)], owned.map(|(_, phys, len, _)| (phys, len))
                .chain(direct.map(|phys| (phys, size))))
        });
        if prt && !prt_unbacked(&m, va, size) {
            return Ok(false);
        }
        amm_unmap_locked(a, &mut m, va, size, false)?;
        history::note("map", va, size, 0);
        if let Some(dmem) = direct {
            return m.map(va, size, VmaKind::Direct, hp, dmem, mtype, "amm-direct").map(|_| true).map_err(|e| {
                crate::warn!("amm: map {va:#x}+{size:#x} at direct {dmem:#x} failed: {e:?}");
                ENOMEM
            });
        }
        match pool_take(a, size) {
            Some(r) => (r, true),
            None => match m.dmem_allocate(0, mem::DMEM_SIZE, size, PAGE, mtype) {
                Some(p) => (vec![(p, size)], false),
                None => {
                    crate::warn!("amm: no pool or direct memory for {va:#x}+{size:#x}");
                    return Err(ENOMEM);
                }
            },
        }
    };

    // Physical pages are owned by this transaction. A wait for their aliases
    // can allow other mapping writers to change the destination. Recheck the
    // PRT classification under the guard that commits the new mappings.
    let _after = crate::mem::releases_after_the_lock();
    let (mut m, ()) = mem::lock_image_mapping_plan(|_| (), |m, _| {
        amm_mapping_tickets(m, &[(va, size)], runs.iter().copied())
    });
    if prt && !prt_unbacked(&m, va, size) {
        for (phys, len) in runs {
            if pooled { pool_return(a, phys, len) } else { m.dmem_release(phys, len) }
        }
        return Ok(false);
    }
    let mut at = va;
    let mut runs = runs.into_iter();
    while let Some((phys, len)) = runs.next() {
        if let Err(e) = m.map(at, len, VmaKind::Direct, hp, phys, mtype, "amm") {
            crate::warn!("amm: map {at:#x}+{len:#x} (phys {phys:#x}) failed: {e:?}");
            for (phys, len) in std::iter::once((phys, len)).chain(runs) {
                if pooled { pool_return(a, phys, len) } else { m.dmem_release(phys, len) }
            }
            return Err(ENOMEM);
        }
        a.owned.insert(at, (phys, len, pooled));
        at += len;
    }
    Ok(true)
}

/// The direct-memory pieces of [va, va+size) as (offset in the range, phys, len, mtype).
fn direct_pieces(m: &mem::MemState, va: u64, size: u64) -> Result<Vec<(u64, u64, u64, i32)>, i32> {
    let mut out = Vec::new();
    let mut at = va;
    for v in m.vmas_over(va, va + size) {
        let (s, e) = (v.start.max(va), v.end().min(va + size));
        if s != at || v.kind != VmaKind::Direct {
            crate::warn!("amm: {va:#x}+{size:#x} is not mapped direct memory at {at:#x} ({:?} '{}')", v.kind, v.name);
            return Err(EINVAL);
        }
        out.push((s - va, v.phys + (s - v.start), e - s, v.mtype));
        at = e;
    }
    if at != va + size {
        crate::warn!("amm: {va:#x}+{size:#x} is not fully mapped (ends at {at:#x})");
        return Err(EINVAL);
    }
    Ok(out)
}

/// Remap moves the pages of `src` to `dst`; an alias (MultiMap) maps them at `dst` too.
fn amm_remap(a: &mut Amm, dst: u64, src: u64, size: u64, prot: i32, alias: bool) -> Result<(), i32> {
    let (mut m, pieces) = mem::lock_image_mapping_plan(|m| direct_pieces(m, src, size), |m, pieces| {
        let Ok(pieces) = pieces else { return gpu_backend::TicketSet::default(); };
        let owned = owned_intersections(a, dst, size);
        amm_mapping_tickets(m, &[(dst, size), (src, size)], owned.map(|(_, phys, len, _)| (phys, len))
            .chain(pieces.iter().map(|&(_, phys, len, _)| (phys, len))))
    });
    let pieces = pieces?;
    // Release the old destination aliases before its new mapping is committed
    // under this same mapping guard.
    amm_unmap_locked(a, &mut m, dst, size, false)?;
    history::note(if alias { "alias made" } else { "moved to here" }, dst, size, src);
    if !alias {
        history::note("moved away", src, size, dst);
    }
    let hp = amm_prot(prot);
    for &(off, phys, len, mtype) in &pieces {
        m.map(dst + off, len, VmaKind::Direct, hp, phys, mtype, if alias { "amm-alias" } else { "amm" }).map_err(|e| {
            crate::warn!("amm: remap {:#x}+{len:#x} failed: {e:?}", dst + off);
            ENOMEM
        })?;
    }
    if !alias {
        for (va, phys, len, pooled) in owned_take(a, src, size) {
            a.owned.insert(dst + (va - src), (phys, len, pooled));
        }
        m.unmap_range(src, src + size);
        let _ = m.map(src, size, VmaKind::Reserved, 0, 0, 0, "amm");
    }
    Ok(())
}

fn amm_protect(va: u64, size: u64, prot: i32, mask: i32) -> Result<(), i32> {
    let mut m = mem::lock_image_mapping_write(&[(va, size)]);
    amm_protect_locked(&mut m, va, size, prot, mask)
}

fn amm_protect_locked(m: &mut mem::MemState, va: u64, size: u64, prot: i32, mask: i32) -> Result<(), i32> {
    let pieces: Vec<(u64, u64, u32)> = m.vmas_over(va, va + size).map(|v| (v.start.max(va), v.end().min(va + size), v.prot)).collect();
    for (s, e, old) in pieces {
        let new = (old & !(mask as u32)) | (amm_prot(prot & mask) & mask as u32);
        m.protect(s, e, amm_prot(new as i32)).map_err(|err| {
            crate::warn!("amm: protect {s:#x}..{e:#x} failed: {err:?}");
            EINVAL
        })?;
    }
    Ok(())
}

/// Backs PRT pages with memory (`amm_unmap` leaves a PRT range reserved, nothing behind it).
fn amm_alloc_prt(a: &mut Amm, va: u64, size: u64, mtype: i32, prot: i32) -> Result<(), i32> {
    let end = va + size;
    let mut at = va;
    while at < end {
        let (mut m, piece) = mem::lock_image_mapping_plan(
            |m| m.vmas_over(at, end).next().map(|v| (v.start.max(at), v.end().min(end), v.kind == VmaKind::Direct)),
            |_, piece| piece.map_or_else(gpu_backend::TicketSet::default, |(s, e, _)| mem::image_mapping_tickets_for(&[(s, e - s)])),
        );
        let Some((s, e, backed)) = piece else { break };
        if backed {
            amm_protect_locked(&mut m, s, e - s, prot, -1)?;
        } else {
            drop(m);
            if !amm_map_current(a, s, e - s, mtype, prot, None, true)? {
                at = s;
                continue;
            }
        }
        at = e;
    }
    Ok(())
}

fn amm_record(cb: u64, opc: u8, va: u64, second: u64, size: u64, mtype: i32, prot: i32) -> i32 {
    let rec = amm_encode(opc, va, second, size, mtype, prot);
    append(cb, &rec[..amm_len(opc) as usize])
}

fn amm_record_short(cb: u64, opc: u8, va: u64, size: u64) -> i32 {
    amm_record(cb, opc, va, 0, size, 0, 0)
}

/// The records without a second address (`REC_AMM_SHORT`).
fn amm_short(opc: u8) -> bool {
    matches!(opc, amm_op::UNMAP | amm_op::MAP_AS_PRT | amm_op::UNMAP_TO_PRT | amm_op::ALLOC_PA_PRT | amm_op::MAP)
}

fn amm_len(opc: u8) -> u64 {
    if amm_short(opc) { REC_AMM_SHORT } else { REC_AMM }
}

/// An AMM record (`REC_AMM`; its first `REC_AMM_SHORT` bytes when `amm_short`).
fn amm_encode(opc: u8, va: u64, second: u64, size: u64, mtype: i32, prot: i32) -> [u8; REC_AMM as usize] {
    let mut rec = [0u8; REC_AMM as usize];
    rec[0] = opc;
    rec[1] = mtype as i8 as u8;
    rec[2..4].copy_from_slice(&(prot as u16).to_le_bytes());
    rec[4..8].copy_from_slice(&((size / PAGE) as u32).to_le_bytes());
    rec[8..16].copy_from_slice(&va.to_le_bytes());
    rec[16..24].copy_from_slice(&second.to_le_bytes());
    rec
}

/// (opcode, memory type, protection, size, address, second address) of a record.
fn amm_decode(rec: &[u8]) -> (u8, i32, i32, u64, u64, u64) {
    let u = |o: usize| u64::from_le_bytes(rec[o..o + 8].try_into().unwrap());
    let second = if rec.len() >= REC_AMM as usize { u(16) } else { 0 };
    let pages = u32::from_le_bytes(rec[4..8].try_into().unwrap()) as u64;
    (rec[0], rec[1] as i8 as i32, u16::from_le_bytes([rec[2], rec[3]]) as i32, pages * PAGE, u(8), second)
}

#[cfg(test)]
mod amm_record_tests {
    /// The fixed area takes the addresses titles have built in (the lowest and the highest NBA 2K27
    /// names) and lies apart from what a title or the runtime maps elsewhere.
    #[test]
    fn the_fixed_area_holds_built_in_addresses() {
        for va in [0x800_0020_0000, 0x801_00c0_0000, 0x860_0000_0000, 0x87f_0000_0000] {
            assert!(amm_within(va, 0x20_0000, AMM_FIXED), "{va:#x}");
        }
        assert!(amm_within(AMM_FIXED.0, AMM_FIXED.1 - AMM_FIXED.0, AMM_FIXED));
        assert!(!amm_within(AMM_FIXED.1 - PAGE, 2 * PAGE, AMM_FIXED) && !amm_within(AMM_FIXED.0 - PAGE, PAGE, AMM_FIXED));
        assert!(!amm_within(AMM_FIXED.0, 0, AMM_FIXED) && !amm_within(AMM_FIXED.0 + 1, PAGE, AMM_FIXED) && !amm_within(u64::MAX & !(PAGE - 1), PAGE, AMM_FIXED));
        let amm = |base, fixed| Amm { base, fixed, pool: Default::default(), owned: Default::default() };
        // (A buffer in the highest heap is inside the answer too, up to the area's last byte.)
        let multimap = [AMM_HINT + AMM_RANGE, AMM_HINT + AMM_RANGE + AMM_MULTIMAP];
        let r = amm_ranges(&mut amm(AMM_HINT, true)).unwrap();
        assert!(r[0] <= 0x800_0020_0000 && 0x87f_0000_1280 + 0x4_c2d8 < r[1] && r[1] == AMM_FIXED.1);
        assert_eq!(r[2..], multimap);
        assert_eq!(amm_ranges(&mut amm(AMM_HINT, false)).unwrap(), [AMM_HINT, AMM_HINT + AMM_RANGE, multimap[0], multimap[1]]);
        assert!(mem::TITLE_END <= AMM_FIXED.0 && mem::INTERNAL_BASE < AMM_FIXED.0 && AMM_FIXED.1 <= mem::GUEST_END);
    }

    use super::*;

    #[test]
    fn owned_intersection_plan_matches_committed_removal() {
        let mut a = Amm { base: 0, fixed: false, pool: Default::default(), owned: Default::default() };
        a.owned.insert(0x1000, (0x5000, 0x3000, false));
        a.owned.insert(0x5000, (0x9000, 0x4000, true));
        let mut plan: Vec<_> = owned_intersections(&a, 0x2000, 0x5000).collect();
        plan.sort_by_key(|p| p.0);
        assert_eq!(plan, [(0x2000, 0x6000, 0x2000, false), (0x5000, 0x9000, 0x2000, true)]);
        assert_eq!(owned_take(&mut a, 0x2000, 0x5000), plan);
        assert_eq!(a.owned.into_iter().collect::<Vec<_>>(), [(0x1000, (0x5000, 0x1000, false)), (0x7000, (0xb000, 0x2000, true))]);
    }

    #[test]
    fn prt_mapping_rejects_backed_or_removed_pages_after_wait() {
        use platform::guestmem::{MappingTable, Vma};
        let mut table = MappingTable::new();
        let va = mem::GUEST_BASE;
        for start in [va, va + PAGE] {
            table.vmas.insert(start, Vma {
                start, size: PAGE, kind: VmaKind::Reserved, prot: 0, phys: 0,
                mtype: 0, name: "PRT".into(), slots: 0, off: 0, born: 0,
            });
        }
        assert!(prt_unbacked(&table, va, 2 * PAGE));
        // A different mapping writer may back the second page while the
        // physical allocation's mapping ticket is outstanding.
        table.vmas.get_mut(&(va + PAGE)).unwrap().kind = VmaKind::Direct;
        assert!(!prt_unbacked(&table, va, 2 * PAGE));
        assert!(prt_unbacked(&table, va, PAGE));
        table.vmas.remove(&(va + PAGE));
        assert!(!prt_unbacked(&table, va, 2 * PAGE));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "isolated CPU guest mapping fixture"]
    fn prt_allocate_keeps_reservation_until_backed() {
        mem::reserve_guest_range().unwrap();
        let mut a = Amm { base: 0, fixed: false, pool: Default::default(), owned: Default::default() };
        let va = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, PAGE, PAGE, mem::TITLE_END).unwrap();
            m.map(va, PAGE, VmaKind::Reserved, 0, 0, 0, "PRT allocation test").unwrap();
            va
        };
        assert!(amm_map_current(&mut a, va, PAGE, 0, mem::PROT_CPU_READ as i32, None, true).unwrap());
        {
            let m = MEM.lock();
            assert_eq!(m.find(va).unwrap().kind, VmaKind::Direct);
            assert_eq!(a.owned.get(&va).unwrap().1, PAGE);
        }
        amm_unmap(&mut a, va, PAGE, true).unwrap();
        let mut m = MEM.lock();
        assert!(prt_unbacked(&m, va, PAGE));
        m.unmap_range(va, va + PAGE);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "isolated CPU guest mapping fixture; run with DS_SECTIONS=1"]
    fn direct_replacements_keep_adjacent_amm_aliases_in_one_slot() {
        mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on());
        let mut a = Amm { base: 0, fixed: false, pool: Default::default(), owned: Default::default() };
        let prot = 0x33;
        let (va, phys) = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, 4 * PAGE, PAGE, mem::TITLE_END).unwrap();
            let phys = m.dmem_allocate(0, mem::DMEM_SIZE, 4 * PAGE, PAGE, 0).unwrap();
            for page in [0, 1, 3] {
                m.map(va + page * PAGE, PAGE, VmaKind::Direct, amm_prot(prot), phys + page * PAGE, 0, "AMM alias test").unwrap();
            }
            (va, phys)
        };
        let slot = crate::sections::alias_slot_for(va, 2 * PAGE).expect("initial adjacent alias slot");
        amm_map(&mut a, va, PAGE, 0, prot, Some(phys + 2 * PAGE)).unwrap();
        assert_eq!(crate::sections::alias_slot_for(va, 2 * PAGE), Some(slot));
        assert_eq!(MEM.lock().find(va).unwrap().phys, phys + 2 * PAGE);
        amm_remap(&mut a, va, va + 3 * PAGE, PAGE, prot, true).unwrap();
        assert_eq!(crate::sections::alias_slot_for(va, 2 * PAGE), Some(slot));
        assert_eq!(MEM.lock().find(va).unwrap().phys, phys + 3 * PAGE);
    }

    /// Fixed records keep their fields in 16 bytes (the highest address APR accepts included).
    #[test]
    fn fixed_records_round_trip() {
        let addr = MAX_ADDRESS - 8;
        let rec = fixed_rec(op::WAIT_COUNTER, 254, 6, addr, u64::MAX - 1);
        assert_eq!(rec.len() as u64, REC_FIXED);
        assert_eq!(rec[0], op::WAIT_COUNTER);
        assert_eq!(fixed_fields(&rec), (254, 6, addr, u64::MAX - 1));
    }

    /// A PRT backing takes 0x10 bytes (4,096 in a 64 KiB buffer) and keeps its fields; a record
    /// with a second address 0x18.
    #[test]
    fn records_are_packed_and_keep_their_fields() {
        let rec = amm_encode(amm_op::ALLOC_PA_PRT, 0x4004_af90_000, 0, 0x10000, 0xc, 0xf2);
        assert_eq!(amm_len(amm_op::ALLOC_PA_PRT), 0x10);
        assert_eq!(amm_decode(&rec[..0x10]), (amm_op::ALLOC_PA_PRT, 0xc, 0xf2, 0x10000, 0x4004_af90_000, 0));
        let rec = amm_encode(amm_op::MAP_DIRECT, 0x4060_0000_000, 0x1_9b60_0000, 0xe91_0000, -1, 0x33);
        assert_eq!(amm_len(amm_op::MAP_DIRECT), 0x18);
        assert_eq!(amm_decode(&rec), (amm_op::MAP_DIRECT, -1, 0x33, 0xe91_0000, 0x4060_0000_000, 0x1_9b60_0000));
    }
}

fn amm_range_ok(va: u64, size: u64) -> bool {
    va != 0 && size != 0 && va % PAGE == 0 && size % PAGE == 0 && va.checked_add(size).is_some_and(|e| e <= MAX_ADDRESS)
}

/// Runs one AMM record; returns its length.
fn amm_execute(opc: u8, rec: &[u8]) -> Result<u64, i32> {
    let len = amm_len(opc);
    if (rec.len() as u64) < len {
        return Err(EINVAL);
    }
    let (_, mtype, prot, size, va, second) = amm_decode(&rec[..len as usize]);
    let mut a = AMM.lock();
    amm_check(&mut a, va, size)?;
    match opc {
        amm_op::MAP => amm_map(&mut a, va, size, mtype, prot, None)?,
        amm_op::MAP_DIRECT => amm_map(&mut a, va, size, mtype, prot, Some(second))?,
        amm_op::UNMAP => amm_unmap(&mut a, va, size, false)?,
        amm_op::REMAP | amm_op::REMAP_INTO_PRT => amm_remap(&mut a, va, second, size, prot, false)?,
        amm_op::MULTIMAP => amm_remap(&mut a, va, second, size, prot, true)?,
        amm_op::PROTECT | amm_op::MTYPE_PROTECT => amm_protect(va, size, prot, second as i32)?,
        amm_op::MAP_AS_PRT | amm_op::UNMAP_TO_PRT => amm_unmap(&mut a, va, size, true)?,
        amm_op::ALLOC_PA_PRT => amm_alloc_prt(&mut a, va, size, mtype, prot)?,
        _ => return Err(EINVAL),
    }
    Ok(len)
}

fn amm_submit(data: u64, bytes: u32, prio: u32, result: u64) -> Result<u32, i32> {
    if data == 0 {
        return Err(EPERM);
    }
    if prio > 2 {
        return Err(EINVAL);
    }
    let records = unsafe { std::slice::from_raw_parts(data as *const u8, bytes as usize).to_vec() };
    let mut id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    let q = queue(AMM_QUEUE + prio);
    history::submitted(id);
    enqueue(q, Submission { id, cb: data, records, result, at: std::time::Instant::now(), file: false, crosses: false, prepared: Default::default() });
    Ok(id)
}

sysv! {
    // ---- object lifetime / buffer management
    fn sceAmprCommandBufferConstructor(cb: u64) -> i32 {
        if cb != 0 { std::ptr::write_bytes(cb as *mut u8, 0, HEADER_SIZE as usize); }
        0
    }
    fn sceAmprCommandBufferDestructor(cb: u64) -> i32 { 0 }
    fn sceAmprAprCommandBufferConstructor(cb: u64, s0: u64, s1: u64) -> i32 {
        if cb == 0 { return 0; }
        let s0 = if s0 == 0 { cb + APR_STATE0 } else { s0 };
        let s1 = if s1 == 0 { cb + APR_STATE1 } else { s1 };
        wr64(s0, 0);
        wr64(s1, 0);
        0
    }
    fn sceAmprAprCommandBufferDestructor(cb: u64) -> i32 { 0 }
    fn sceAmprCommandBufferSetBuffer(cb: u64, buffer: u64, size: u32) -> i32 {
        if cb == 0 || buffer == 0 || buffer % 4 != 0 || size == 0 || size % 4 != 0 || size > SIZE_MAX { return sce(EINVAL); }
        if rd64(cb + OFF_DATA) != 0 { return sce(EBUSY); }
        wr64(cb + OFF_DATA, buffer);
        wr32(cb + OFF_SIZE, size);
        wr32(cb + OFF_OFFSET, 0);
        wr32(cb + OFF_NUM, 0);
        0
    }
    fn sceAmprCommandBufferReset(cb: u64) -> i32 {
        if cb == 0 || rd64(cb + OFF_DATA) == 0 { return sce(EPERM); }
        wr32(cb + OFF_OFFSET, 0);
        wr32(cb + OFF_NUM, 0);
        set_type_bits(cb, 0, TYPE_GS_VALID | TYPE_MAP_ACTIVE);
        0
    }
    fn sceAmprCommandBufferClearBuffer(cb: u64) -> u64 {
        if cb == 0 { return 0; }
        let b = rd64(cb + OFF_DATA);
        wr64(cb + OFF_DATA, 0);
        wr32(cb + OFF_SIZE, 0);
        wr32(cb + OFF_OFFSET, 0);
        wr32(cb + OFF_NUM, 0);
        b
    }
    fn sceAmprCommandBufferGetType(cb: u64) -> i32 { if cb == 0 { 0 } else { rd32(cb + OFF_TYPE) as i32 } }
    fn sceAmprCommandBufferGetSize(cb: u64) -> u64 { if cb == 0 { 0 } else { rd32(cb + OFF_SIZE) as u64 } }
    fn sceAmprCommandBufferGetBufferBaseAddress(cb: u64) -> u64 { if cb == 0 { 0 } else { rd64(cb + OFF_DATA) } }
    fn sceAmprCommandBufferGetNumCommands(cb: u64) -> u32 { if cb == 0 { 0 } else { rd32(cb + OFF_NUM) } }
    fn sceAmprCommandBufferGetCurrentOffset(cb: u64) -> u64 { if cb == 0 { 0 } else { rd32(cb + OFF_OFFSET) as u64 } }

    // ---- AMM
    fn sceAmprAmmCommandBufferConstructor(cb: u64) -> i32 { 0 }
    fn sceAmprAmmCommandBufferDestructor(cb: u64) -> i32 { 0 }
    fn sceAmprAmmCommandBufferMap(cb: u64, va: u64, size: u64, mtype: i32, prot: i32) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::MAP, va, 0, size, mtype, prot)
    }
    fn sceAmprAmmCommandBufferMapWithGpuMaskId(cb: u64, va: u64, size: u64, mtype: i32, prot: i32, mask_id: u8) -> i32 {
        sceAmprAmmCommandBufferMap(cb, va, size, mtype, prot)
    }
    fn sceAmprAmmCommandBufferMapDirect(cb: u64, va: u64, dmem: u64, size: u64, mtype: i32, prot: i32) -> i32 {
        if !amm_range_ok(va, size) || dmem % PAGE != 0 { return sce(EINVAL); }
        amm_record(cb, amm_op::MAP_DIRECT, va, dmem, size, mtype, prot)
    }
    fn sceAmprAmmCommandBufferMapDirectWithGpuMaskId(cb: u64, va: u64, dmem: u64, size: u64, mtype: i32, prot: i32, mask_id: u8) -> i32 {
        sceAmprAmmCommandBufferMapDirect(cb, va, dmem, size, mtype, prot)
    }
    fn sceAmprAmmCommandBufferUnmap(cb: u64, va: u64, size: u64) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record_short(cb, amm_op::UNMAP, va, size)
    }
    fn sceAmprAmmCommandBufferRemap(cb: u64, va: u64, src: u64, size: u64, prot: i32) -> i32 {
        if !amm_range_ok(va, size) || !amm_range_ok(src, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::REMAP, va, src, size, 0, prot)
    }
    fn sceAmprAmmCommandBufferRemapWithGpuMaskId(cb: u64, va: u64, src: u64, size: u64, prot: i32, mask_id: u8) -> i32 {
        sceAmprAmmCommandBufferRemap(cb, va, src, size, prot)
    }
    fn sceAmprAmmCommandBufferMultiMap(cb: u64, va: u64, src: u64, size: u64, prot: i32) -> i32 {
        if !amm_range_ok(va, size) || !amm_range_ok(src, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::MULTIMAP, va, src, size, 0, prot)
    }
    fn sceAmprAmmCommandBufferMultiMapWithGpuMaskId(cb: u64, va: u64, src: u64, size: u64, prot: i32, mask_id: u8) -> i32 {
        sceAmprAmmCommandBufferMultiMap(cb, va, src, size, prot)
    }
    fn sceAmprAmmCommandBufferModifyProtect(cb: u64, va: u64, size: u64, prot: i32, mask: i32) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::PROTECT, va, mask as u32 as u64, size, 0, prot)
    }
    fn sceAmprAmmCommandBufferModifyProtectWithGpuMaskId(cb: u64, va: u64, size: u64, prot: i32, mask: i32, mask_id: u8) -> i32 {
        sceAmprAmmCommandBufferModifyProtect(cb, va, size, prot, mask)
    }
    fn sceAmprAmmCommandBufferModifyMtypeProtect(cb: u64, va: u64, size: u64, mtype: i32, prot: i32, mask: i32) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::MTYPE_PROTECT, va, mask as u32 as u64, size, mtype, prot)
    }
    fn sceAmprAmmCommandBufferModifyMtypeProtectWithGpuMaskId(cb: u64, va: u64, size: u64, mtype: i32, prot: i32, mask: i32, mask_id: u8) -> i32 {
        sceAmprAmmCommandBufferModifyMtypeProtect(cb, va, size, mtype, prot, mask)
    }
    fn sceAmprAmmCommandBufferMapAsPrt(cb: u64, va: u64, size: u64) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record_short(cb, amm_op::MAP_AS_PRT, va, size)
    }
    fn sceAmprAmmCommandBufferAllocatePaForPrt(cb: u64, va: u64, size: u64, mtype: i32, prot: i32) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::ALLOC_PA_PRT, va, 0, size, mtype, prot)
    }
    fn sceAmprAmmCommandBufferRemapIntoPrt(cb: u64, va: u64, src: u64, size: u64, prot: i32, opcode: u32) -> i32 {
        if !amm_range_ok(va, size) || !amm_range_ok(src, size) { return sce(EINVAL); }
        amm_record(cb, amm_op::REMAP_INTO_PRT, va, src, size, 0, prot)
    }
    fn sceAmprAmmCommandBufferUnmapToPrt(cb: u64, va: u64, size: u64) -> i32 {
        if !amm_range_ok(va, size) { return sce(EINVAL); }
        amm_record_short(cb, amm_op::UNMAP_TO_PRT, va, size)
    }
    fn sceAmprAmmMeasureAmmCommandSizeMap(va: u64, size: u64, mtype: i32, prot: i32) -> u64 {
        if amm_range_ok(va, size) { REC_AMM_SHORT } else { err64(EINVAL) }
    }
    fn sceAmprAmmMeasureAmmCommandSizeMapWithGpuMaskId(va: u64, size: u64, mtype: i32, prot: i32, mask_id: u8) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeMap(va, size, mtype, prot)
    }
    fn sceAmprAmmMeasureAmmCommandSizeMapDirect(va: u64, dmem: u64, size: u64, mtype: i32, prot: i32) -> u64 {
        if amm_range_ok(va, size) && dmem % PAGE == 0 { REC_AMM } else { err64(EINVAL) }
    }
    fn sceAmprAmmMeasureAmmCommandSizeMapDirectWithGpuMaskId(va: u64, dmem: u64, size: u64, mtype: i32, prot: i32, mask_id: u8) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeMapDirect(va, dmem, size, mtype, prot)
    }
    fn sceAmprAmmMeasureAmmCommandSizeUnmap(va: u64, size: u64) -> u64 {
        if amm_range_ok(va, size) { REC_AMM_SHORT } else { err64(EINVAL) }
    }
    fn sceAmprAmmMeasureAmmCommandSizeRemap(va: u64, src: u64, size: u64, prot: i32) -> u64 {
        if amm_range_ok(va, size) && amm_range_ok(src, size) { REC_AMM } else { err64(EINVAL) }
    }
    fn sceAmprAmmMeasureAmmCommandSizeRemapWithGpuMaskId(va: u64, src: u64, size: u64, prot: i32, mask_id: u8) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeRemap(va, src, size, prot)
    }
    fn sceAmprAmmMeasureAmmCommandSizeMultiMap(va: u64, src: u64, size: u64, prot: i32) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeRemap(va, src, size, prot)
    }
    fn sceAmprAmmMeasureAmmCommandSizeMultiMapWithGpuMaskId(va: u64, src: u64, size: u64, prot: i32, mask_id: u8) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeRemap(va, src, size, prot)
    }
    fn sceAmprAmmMeasureAmmCommandSizeModifyProtect(va: u64, size: u64, prot: i32, mask: i32) -> u64 {
        if amm_range_ok(va, size) { REC_AMM } else { err64(EINVAL) }
    }
    fn sceAmprAmmMeasureAmmCommandSizeModifyProtectWithGpuMaskId(va: u64, size: u64, prot: i32, mask: i32, mask_id: u8) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeModifyProtect(va, size, prot, mask)
    }
    fn sceAmprAmmMeasureAmmCommandSizeModifyMtypeProtect(va: u64, size: u64, mtype: i32, prot: i32, mask: i32) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeModifyProtect(va, size, prot, mask)
    }
    fn sceAmprAmmMeasureAmmCommandSizeModifyMtypeProtectWithGpuMaskId(va: u64, size: u64, mtype: i32, prot: i32, mask: i32, mask_id: u8) -> u64 {
        sceAmprAmmMeasureAmmCommandSizeModifyProtect(va, size, prot, mask)
    }
    fn sceAmprAmmMeasureAmmCommandSizeMapAsPrt(va: u64, size: u64) -> u64 {
        if amm_range_ok(va, size) { REC_AMM_SHORT } else { err64(EINVAL) }
    }
    fn sceAmprAmmMeasureAmmCommandSizeAllocatePaForPrt(va: u64, size: u64, mtype: i32, prot: i32) -> u64 {
        if amm_range_ok(va, size) { REC_AMM_SHORT } else { err64(EINVAL) }
    }
    /// Direct memory for the title (usage 0) or for AMM's pool (usage 1, "auto").
    fn sceAmprAmmGiveDirectMemory(start: i64, end: i64, size: u64, align: u64, usage: i32, out: *mut i64) -> i32 {
        if out.is_null() || size == 0 || size % PAGE != 0 || !(0..=1).contains(&usage) { return sce(EINVAL); }
        let Some(p) = MEM.lock().dmem_allocate(start.max(0) as u64, end.max(0) as u64, size, align, 0) else {
            crate::warn!("amm: no direct memory for {size:#x} bytes in [{start:#x}, {end:#x})");
            return sce(EAGAIN);
        };
        *out = p as i64;
        crate::info!("amm: direct memory {p:#x}+{size:#x} given ({})", if usage == 1 { "to the pool" } else { "to the title" });
        if usage == 1 { pool_return(&mut AMM.lock(), p, size); }
        0
    }
    fn sceAmprAmmGetVirtualAddressRanges(start: *mut u64, end: *mut u64, mstart: *mut u64, mend: *mut u64) -> i32 {
        let [s, e, ms, me] = match amm_ranges(&mut AMM.lock()) { Ok(r) => r, Err(e) => return sce(e) };
        if !start.is_null() { *start = s; }
        if !end.is_null() { *end = e; }
        if !mstart.is_null() { *mstart = ms; }
        if !mend.is_null() { *mend = me; }
        0
    }
    /// {u64 sizeInBytes, u16 page-table pool entries, u16 allocated, u16 high water, u16, u32 idle rings}
    fn sceAmprAmmGetUsageStatsData(out: *mut u8) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        std::ptr::write_bytes(out, 0, 0x18);
        let a = AMM.lock();
        *(out as *mut u64) = a.owned.values().map(|o| o.1).sum();
        *(out.add(0x10) as *mut u32) = 0x7;
        0
    }
    fn sceAmprAmmSetPageTablePoolOccupancyNotificationThreshold(a: u64, b: u64) -> i32 { 0 }
    fn sceAmprAmmSubmitCommandBuffer(data: u64, bytes: u32, prio: u32) -> i32 {
        match amm_submit(data, bytes, prio, 0) { Ok(_) => 0, Err(e) => sce(e) }
    }
    /// Submit with a result {i32 result, u32 error offset} written on completion.
    fn sceAmprAmmSubmitCommandBuffer2(data: u64, bytes: u32, prio: u32, result: u64, id_out: *mut u32) -> i32 {
        if result != 0 { wr32(result, 0); wr32(result + 4, 0); }
        match amm_submit(data, bytes, prio, result) { Ok(id) => { if !id_out.is_null() { *id_out = id; } 0 } Err(e) => sce(e) }
    }
    fn sceAmprAmmSubmitCommandBuffer3(data: u64, bytes: u32, prio: u32, id_out: *mut u32) -> i32 {
        match amm_submit(data, bytes, prio, 0) { Ok(id) => { if !id_out.is_null() { *id_out = id; } 0 } Err(e) => sce(e) }
    }
    fn sceAmprAmmWaitCommandBufferCompletion(id: u32) -> i32 {
        match wait_done(id, false) { Ok(_) => 0, Err(e) => sce(e) }
    }

    // ---- generic commands
    fn sceAmprCommandBufferNop(cb: u64, num_u32: u32) -> i32 { noop_len(cb, op::NOP, (num_u32 as u64 * 4).max(4)) }
    fn sceAmprCommandBufferNopWithData(cb: u64, num_u32: u32, data: *const u32) -> i32 { noop_len(cb, op::NOP, (num_u32 as u64 + 1) * 4) }
    fn sceAmprCommandBufferConstructNop(cb: u64, num_u32: u32, data: *const u8, bytes: u32) -> i32 {
        once_log("ConstructNop", format!("cb {cb:#x} num {num_u32} data {data:p} bytes {bytes}"));
        noop_len(cb, op::NOP, 4 + bytes as u64)
    }
    fn sceAmprCommandBufferConstructMarker(cb: u64, kind: u32, msg: *const u8, color: *const u32) -> i32 {
        noop_len(cb, op::MARKER, marker_size(msg, !color.is_null()))
    }
    fn sceAmprCommandBufferSetMarker(cb: u64, msg: *const u8) -> i32 { noop_len(cb, op::MARKER, marker_size(msg, false)) }
    fn sceAmprCommandBufferSetMarkerWithColor(cb: u64, msg: *const u8, color: u32) -> i32 { noop_len(cb, op::MARKER, marker_size(msg, true)) }
    fn sceAmprCommandBufferPushMarker(cb: u64, msg: *const u8) -> i32 { noop_len(cb, op::MARKER, marker_size(msg, false)) }
    fn sceAmprCommandBufferPushMarkerWithColor(cb: u64, msg: *const u8, color: u32) -> i32 { noop_len(cb, op::MARKER, marker_size(msg, true)) }
    fn sceAmprCommandBufferPopMarker(cb: u64) -> i32 { noop_len(cb, op::MARKER, 4) }

    fn sceAmprCommandBufferWriteAddress_04_00(cb: u64, addr: u64, value: u64, on_completion: u32) -> i32 {
        if addr == 0 || addr % 8 != 0 { return sce(EINVAL); }
        fixed(cb, op::WRITE_ADDR, on_completion as u8, 0, 0, addr, value)
    }
    fn sceAmprCommandBufferWriteAddressFromTimeCounter_04_00(cb: u64, addr: u64, on_completion: u32) -> i32 {
        if addr == 0 || addr % 8 != 0 { return sce(EINVAL); }
        once_log("WriteAddressFromTimeCounter", format!("addr {addr:#x} flag {on_completion} (writes the host TSC; unconfirmed time base)"));
        fixed(cb, op::WRITE_ADDR_TIME, 0, 0, 0, addr, 0)
    }
    fn sceAmprCommandBufferWriteAddressFromCounter_04_00(cb: u64, addr: u64, index: u32, on_completion: u32) -> i32 {
        if addr == 0 || addr % 8 != 0 || index > 255 { return sce(EINVAL); }
        once_log("WriteAddressFromCounter", format!("addr {addr:#x} counter {index} flag {on_completion} (unconfirmed)"));
        fixed(cb, op::WRITE_ADDR_COUNTER, index as u8, 0, 0, addr, 0)
    }
    fn sceAmprCommandBufferWriteAddressFromCounterPair_04_00(cb: u64, addr: u64, index: u32, on_completion: u32) -> i32 {
        if addr == 0 || addr % 8 != 0 || index > 254 { return sce(EINVAL); }
        once_log("WriteAddressFromCounterPair", format!("addr {addr:#x} counter {index} flag {on_completion} (unconfirmed)"));
        fixed(cb, op::WRITE_ADDR_COUNTER_PAIR, index as u8, 0, 0, addr, 0)
    }
    fn sceAmprCommandBufferWriteCounter_04_00(cb: u64, index: u32, access: u32, value: u64, op_: u32, on_completion: u32) -> i32 {
        if index > 255 { return sce(EINVAL); }
        once_log("WriteCounter", format!("counter {index} access {access} value {value:#x} op {op_} flag {on_completion} (unconfirmed: stores value)"));
        fixed(cb, op::WRITE_COUNTER, index as u8, access as u8, op_ as u8, 0, value)
    }
    fn sceAmprCommandBufferWaitOnAddress_04_00(cb: u64, addr: u64, value: u64, cmp: u32, flags: u32) -> i32 {
        if addr == 0 || addr % 8 != 0 || cmp > 6 { return sce(EINVAL); }
        once_log("WaitOnAddress", format!("addr {addr:#x} value {value:#x} cmp {cmp} flags {flags} (unconfirmed compare encoding)"));
        fixed(cb, op::WAIT_ADDR, 0, cmp as u8, flags as u8, addr, value)
    }
    fn sceAmprCommandBufferWaitOnCounter_04_00(cb: u64, index: u32, access: u32, value: u64, cmp: u32, a5: u32, a6: u32, a7: u32) -> i32 {
        if index > 255 || cmp > 6 { return sce(EINVAL); }
        once_log("WaitOnCounter", format!("counter {index} access {access} value {value:#x} cmp {cmp} args {a5} {a6} {a7} (unconfirmed)"));
        fixed(cb, op::WAIT_COUNTER, index as u8, cmp as u8, access as u8, 0, value)
    }
    fn sceAmprCommandBufferWriteKernelEventQueue_04_00(cb: u64, eq: u64, id: u64, data: u64, a4: u64, a5: u64) -> i32 {
        once_log("WriteKernelEventQueue", format!("eq {eq:#x} id {id:#x} data {data:#x} args {a4:#x} {a5:#x} (triggers EVFILT_USER id)"));
        let mut rec = [0u8; REC_KEVENT as usize];
        rec[0] = op::KEVENT;
        rec[4..8].copy_from_slice(&(id as i32).to_le_bytes());
        rec[8..16].copy_from_slice(&eq.to_le_bytes());
        rec[16..24].copy_from_slice(&data.to_le_bytes());
        append(cb, &rec)
    }

    // ---- APR reads and maps
    fn sceAmprAprCommandBufferReadFile(cb: u64, s0: u64, s1: u64, file: u32, dest: u64, size: u64, offset: u64) -> i32 {
        if !valid_range(dest, size) || offset >= MAX_FILE_OFFSET { return sce(EINVAL); }
        let r = append(cb, &read_rec(file, dest, size, offset));
        if r == 0 { set_type_bits(cb, TYPE_GS_VALID, 0); }
        r
    }
    fn sceAmprAprCommandBufferReadFileGather(cb: u64, s0: u64, s1: u64, size: u64, offset: u64) -> i32 {
        if size == 0 || size > MAX_READ || offset >= MAX_FILE_OFFSET { return sce(EINVAL); }
        if !gs_state_ok(cb) { return sce(EPERM); }
        let ext = offset > 0x3_FFFF;
        let mut b = Bits::new(if ext { REC_GATHER_EXT } else { REC_GATHER }, op::GATHER);
        b.put(1, ext as u64);
        b.put(33, size);
        b.put(if ext { 40 } else { 18 }, offset);
        append(cb, &b.buf)
    }
    fn sceAmprAprCommandBufferReadFileScatter(cb: u64, s0: u64, s1: u64, dest: u64, size: u64) -> i32 {
        if !valid_range(dest, size) { return sce(EINVAL); }
        if !gs_state_ok(cb) { return sce(EPERM); }
        let mut b = Bits::new(REC_SCATTER, op::SCATTER);
        b.put(1, 0);
        b.put(48, dest);
        b.put(33, size);
        append(cb, &b.buf)
    }
    fn sceAmprAprCommandBufferReadFileGatherScatter(cb: u64, s0: u64, s1: u64, dest: u64, size: u64, offset: u64) -> i32 {
        if !valid_range(dest, size) || offset >= MAX_FILE_OFFSET { return sce(EINVAL); }
        if !gs_state_ok(cb) { return sce(EPERM); }
        let ext = offset >> 32 != 0;
        let mut b = Bits::new(if ext { REC_GS_EXT } else { REC_GS }, op::GATHER_SCATTER);
        b.put(1, ext as u64);
        b.put(48, dest);
        b.put(33, size);
        b.put(if ext { 40 } else { 32 }, offset);
        append(cb, &b.buf)
    }
    fn sceAmprAprCommandBufferResetGatherScatterState(cb: u64, s0: u64, s1: u64) -> i32 {
        let r = noop_len(cb, op::RESET_GS, REC_RESET_GS);
        if r == 0 { set_type_bits(cb, 0, TYPE_GS_VALID); }
        r
    }
    fn sceAmprAprCommandBufferMapBegin(cb: u64, s0: u64, s1: u64, va: u64, size: u64, mtype: i32, prot: i32) -> i32 {
        once_log("MapBegin", format!("va {va:#x} size {size:#x} type {mtype} prot {prot:#x} (maps flexible memory, unconfirmed)"));
        map_rec(cb, false, va, 0, size, mtype, prot)
    }
    fn sceAmprAprCommandBufferMapDirectBegin(cb: u64, s0: u64, s1: u64, va: u64, dmem: u64, size: u64, mtype: i32, prot: i32) -> i32 {
        once_log("MapDirectBegin", format!("va {va:#x} dmem {dmem:#x} size {size:#x} type {mtype} prot {prot:#x} (unconfirmed)"));
        map_rec(cb, true, va, dmem, size, mtype, prot)
    }
    fn sceAmprAprCommandBufferMapEnd(cb: u64, s0: u64, s1: u64) -> i32 {
        if cb == 0 || rd32(cb + OFF_TYPE) & TYPE_MAP_ACTIVE == 0 { return sce(EPERM); }
        let r = noop_len(cb, op::MAP_END, REC_MAP_END);
        if r == 0 { set_type_bits(cb, 0, TYPE_MAP_ACTIVE); }
        r
    }

    // ---- sizes
    fn sceAmprMeasureCommandSizeNop(num_u32: u32) -> u64 { if num_u32 == 0 { 4 } else { num_u32 as u64 * 4 } }
    fn sceAmprMeasureCommandSizeNopWithData(num_u32: u32, data: *const u32) -> u64 { (num_u32 as u64 + 1) * 4 }
    fn sceAmprMeasureCommandSizeSetMarker(msg: *const u8) -> u64 { marker_size(msg, false) }
    fn sceAmprMeasureCommandSizeSetMarkerWithColor(msg: *const u8, color: u32) -> u64 { marker_size(msg, true) }
    fn sceAmprMeasureCommandSizePushMarker(msg: *const u8) -> u64 { marker_size(msg, false) }
    fn sceAmprMeasureCommandSizePushMarkerWithColor(msg: *const u8, color: u32) -> u64 { marker_size(msg, true) }
    fn sceAmprMeasureCommandSizePopMarker() -> u64 { 4 }
    fn sceAmprMeasureCommandSizeReadFile(file: u32, dest: u64, size: u64, offset: u64) -> u64 {
        if !valid_range(dest, size) || offset >= MAX_FILE_OFFSET { return err64(EINVAL); }
        if offset >> 32 != 0 { REC_READ_EXT } else { REC_READ }
    }
    fn sceAmprMeasureCommandSizeReadFileGather(size: u64, offset: u64) -> u64 {
        if size == 0 || size > MAX_READ || offset >= MAX_FILE_OFFSET { return err64(EINVAL); }
        if offset > 0x3_FFFF { REC_GATHER_EXT } else { REC_GATHER }
    }
    fn sceAmprMeasureCommandSizeReadFileScatter(dest: u64, size: u64) -> u64 {
        if !valid_range(dest, size) { return err64(EINVAL); }
        REC_SCATTER
    }
    fn sceAmprMeasureCommandSizeReadFileGatherScatter(dest: u64, size: u64, offset: u64) -> u64 {
        if !valid_range(dest, size) || offset >= MAX_FILE_OFFSET { return err64(EINVAL); }
        if offset >> 32 != 0 { REC_GS_EXT } else { REC_GS }
    }
    fn sceAmprMeasureCommandSizeResetGatherScatterState() -> u64 { REC_RESET_GS }
    fn sceAmprMeasureCommandSizeMapBegin(va: u64, size: u64, mtype: i32, prot: i32) -> u64 {
        if va == 0 || size == 0 || va % PAGE != 0 || size % PAGE != 0 { return err64(EINVAL); }
        REC_MAP_BEGIN
    }
    fn sceAmprMeasureCommandSizeMapDirectBegin(va: u64, dmem: u64, size: u64, mtype: i32, prot: i32) -> u64 {
        if va == 0 || size == 0 || va % PAGE != 0 || size % PAGE != 0 || dmem % PAGE != 0 { return err64(EINVAL); }
        REC_MAP_DIRECT_BEGIN
    }
    fn sceAmprMeasureCommandSizeMapEnd() -> u64 { REC_MAP_END }
    fn sceAmprMeasureCommandSizeWriteAddress_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWriteAddressFromTimeCounter_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWriteAddressFromCounter_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWriteAddressFromCounterPair_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWriteCounter_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWaitOnAddress_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWaitOnCounter_04_00() -> u64 { REC_FIXED }
    fn sceAmprMeasureCommandSizeWriteKernelEventQueue_04_00() -> u64 { REC_KEVENT }

    // ---- libkernel APR
    fn sceKernelAprResolveFilepathsToIds(paths: *const u64, count: u32, ids: *mut u32, err_index: *mut u32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(None, paths, count, ids, std::ptr::null_mut(), err_index, None))
    }
    fn sceKernelAprResolveFilepathsToIdsAndFileSizes(paths: *const u64, count: u32, ids: *mut u32, sizes: *mut u64, err_index: *mut u32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(None, paths, count, ids, sizes, err_index, None))
    }
    fn sceKernelAprResolveFilepathsWithPrefixToIds(prefix: *const u8, paths: *const u64, count: u32, ids: *mut u32, err_index: *mut u32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(Some(cstr(prefix)), paths, count, ids, std::ptr::null_mut(), err_index, None))
    }
    fn sceKernelAprResolveFilepathsWithPrefixToIdsAndFileSizes(prefix: *const u8, paths: *const u64, count: u32, ids: *mut u32, sizes: *mut u64, err_index: *mut u32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(Some(cstr(prefix)), paths, count, ids, sizes, err_index, None))
    }
    fn sceKernelAprResolveFilepathsToIdsForEach(paths: *const u64, count: u32, ids: *mut u32, results: *mut i32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(None, paths, count, ids, std::ptr::null_mut(), std::ptr::null_mut(), Some(results)))
    }
    fn sceKernelAprResolveFilepathsToIdsAndFileSizesForEach(paths: *const u64, count: u32, ids: *mut u32, sizes: *mut u64, results: *mut i32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(None, paths, count, ids, sizes, std::ptr::null_mut(), Some(results)))
    }
    fn sceKernelAprResolveFilepathsWithPrefixToIdsForEach(prefix: *const u8, paths: *const u64, count: u32, ids: *mut u32, results: *mut i32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(Some(cstr(prefix)), paths, count, ids, std::ptr::null_mut(), std::ptr::null_mut(), Some(results)))
    }
    fn sceKernelAprResolveFilepathsWithPrefixToIdsAndFileSizesForEach(prefix: *const u8, paths: *const u64, count: u32, ids: *mut u32, sizes: *mut u64, results: *mut i32) -> i32 {
        crate::hle::kernel::posix_ret(resolve_list(Some(cstr(prefix)), paths, count, ids, sizes, std::ptr::null_mut(), Some(results)))
    }
    fn sceKernelAprGetFileSize(id: u32, size: *mut u64) -> i32 {
        match file(id) {
            Some(f) if !size.is_null() => { *size = f.size; 0 }
            Some(_) => crate::hle::kernel::posix_ret(sce(EINVAL)),
            None => crate::hle::kernel::posix_ret(sce(EBADF)),
        }
    }
    fn sceKernelAprGetFileStat(id: u32, st: *mut crate::hle::kernel::fs::Stat) -> i32 {
        let Some(f) = file(id) else { return crate::hle::kernel::posix_ret(sce(EBADF)) };
        // (The file as the game tree has it: the host file's metadata, or the archive's entry as
        // the folder's would be.)
        let stat = match &f.at {
            crate::hle::kernel::fs::Found::Host(host) => std::fs::metadata(host).ok().map(|md| crate::hle::kernel::fs::fill_stat(&md)),
            crate::hle::kernel::fs::Found::Zar(a, n) => Some(crate::hle::kernel::fs::archive_stat(a, *n)),
        };
        match stat {
            Some(s) if !st.is_null() => { std::ptr::write_unaligned(st, s); 0 }
            _ => crate::hle::kernel::posix_ret(sce(EIO)),
        }
    }
    fn sceKernelAprSubmitCommandBuffer(cb: u64, prio: u32) -> i32 {
        match submit(cb, prio, 0) { Ok(_) => 0, Err(e) => crate::hle::kernel::posix_ret(sce(e)) }
    }
    fn sceKernelAprSubmitCommandBufferAndGetId(cb: u64, prio: u32, id_out: *mut u32) -> i32 {
        if id_out.is_null() { return crate::hle::kernel::posix_ret(sce(EINVAL)); }
        match submit(cb, prio, 0) { Ok(id) => { *id_out = id; 0 } Err(e) => crate::hle::kernel::posix_ret(sce(e)) }
    }
    fn sceKernelAprSubmitCommandBufferAndGetResult(cb: u64, prio: u32, result: u64, id_out: *mut u32) -> i32 {
        if result != 0 { wr32(result, 0); wr32(result + 4, 0); }
        match submit(cb, prio, result) {
            Ok(id) => { if !id_out.is_null() { *id_out = id; } 0 }
            Err(e) => crate::hle::kernel::posix_ret(sce(e)),
        }
    }
    fn sceKernelAprWaitCommandBuffer(id: u32) -> i32 {
        match wait_done(id, true) { Ok(_) => 0, Err(e) => crate::hle::kernel::posix_ret(sce(e)) }
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAmpr", [
        sceAmprCommandBufferConstructor, sceAmprCommandBufferDestructor, sceAmprAprCommandBufferConstructor,
        sceAmprAprCommandBufferDestructor, sceAmprCommandBufferSetBuffer, sceAmprCommandBufferReset,
        sceAmprCommandBufferClearBuffer, sceAmprCommandBufferGetType, sceAmprCommandBufferGetSize,
        sceAmprCommandBufferGetBufferBaseAddress, sceAmprCommandBufferGetNumCommands, sceAmprCommandBufferGetCurrentOffset,
        sceAmprCommandBufferNop, sceAmprCommandBufferNopWithData, sceAmprCommandBufferConstructNop,
        sceAmprCommandBufferConstructMarker, sceAmprCommandBufferSetMarker, sceAmprCommandBufferSetMarkerWithColor,
        sceAmprCommandBufferPushMarker, sceAmprCommandBufferPushMarkerWithColor, sceAmprCommandBufferPopMarker,
        sceAmprCommandBufferWriteAddress_04_00, sceAmprCommandBufferWriteAddressFromTimeCounter_04_00,
        sceAmprCommandBufferWriteAddressFromCounter_04_00, sceAmprCommandBufferWriteAddressFromCounterPair_04_00,
        sceAmprCommandBufferWriteCounter_04_00, sceAmprCommandBufferWaitOnAddress_04_00,
        sceAmprCommandBufferWaitOnCounter_04_00, sceAmprCommandBufferWriteKernelEventQueue_04_00,
        sceAmprAprCommandBufferReadFile, sceAmprAprCommandBufferReadFileGather, sceAmprAprCommandBufferReadFileScatter,
        sceAmprAprCommandBufferReadFileGatherScatter, sceAmprAprCommandBufferResetGatherScatterState,
        sceAmprAprCommandBufferMapBegin, sceAmprAprCommandBufferMapDirectBegin, sceAmprAprCommandBufferMapEnd,
        sceAmprMeasureCommandSizeNop, sceAmprMeasureCommandSizeNopWithData, sceAmprMeasureCommandSizeSetMarker,
        sceAmprMeasureCommandSizeSetMarkerWithColor, sceAmprMeasureCommandSizePushMarker,
        sceAmprMeasureCommandSizePushMarkerWithColor, sceAmprMeasureCommandSizePopMarker,
        sceAmprMeasureCommandSizeReadFile, sceAmprMeasureCommandSizeReadFileGather,
        sceAmprMeasureCommandSizeReadFileScatter, sceAmprMeasureCommandSizeReadFileGatherScatter,
        sceAmprMeasureCommandSizeResetGatherScatterState, sceAmprMeasureCommandSizeMapBegin,
        sceAmprMeasureCommandSizeMapDirectBegin, sceAmprMeasureCommandSizeMapEnd,
        sceAmprMeasureCommandSizeWriteAddress_04_00, sceAmprMeasureCommandSizeWriteAddressFromTimeCounter_04_00,
        sceAmprMeasureCommandSizeWriteAddressFromCounter_04_00, sceAmprMeasureCommandSizeWriteAddressFromCounterPair_04_00,
        sceAmprMeasureCommandSizeWriteCounter_04_00, sceAmprMeasureCommandSizeWaitOnAddress_04_00,
        sceAmprMeasureCommandSizeWaitOnCounter_04_00, sceAmprMeasureCommandSizeWriteKernelEventQueue_04_00,
        sceAmprAmmCommandBufferConstructor, sceAmprAmmCommandBufferDestructor, sceAmprAmmCommandBufferMap,
        sceAmprAmmCommandBufferMapWithGpuMaskId, sceAmprAmmCommandBufferMapDirect, sceAmprAmmCommandBufferMapDirectWithGpuMaskId,
        sceAmprAmmCommandBufferUnmap, sceAmprAmmCommandBufferRemap, sceAmprAmmCommandBufferRemapWithGpuMaskId,
        sceAmprAmmCommandBufferMultiMap, sceAmprAmmCommandBufferMultiMapWithGpuMaskId, sceAmprAmmCommandBufferModifyProtect,
        sceAmprAmmCommandBufferModifyProtectWithGpuMaskId, sceAmprAmmCommandBufferModifyMtypeProtect,
        sceAmprAmmCommandBufferModifyMtypeProtectWithGpuMaskId, sceAmprAmmCommandBufferMapAsPrt,
        sceAmprAmmCommandBufferAllocatePaForPrt, sceAmprAmmCommandBufferRemapIntoPrt, sceAmprAmmCommandBufferUnmapToPrt,
        sceAmprAmmMeasureAmmCommandSizeMap, sceAmprAmmMeasureAmmCommandSizeMapWithGpuMaskId,
        sceAmprAmmMeasureAmmCommandSizeMapDirect, sceAmprAmmMeasureAmmCommandSizeMapDirectWithGpuMaskId,
        sceAmprAmmMeasureAmmCommandSizeUnmap, sceAmprAmmMeasureAmmCommandSizeRemap, sceAmprAmmMeasureAmmCommandSizeRemapWithGpuMaskId,
        sceAmprAmmMeasureAmmCommandSizeMultiMap, sceAmprAmmMeasureAmmCommandSizeMultiMapWithGpuMaskId,
        sceAmprAmmMeasureAmmCommandSizeModifyProtect, sceAmprAmmMeasureAmmCommandSizeModifyProtectWithGpuMaskId,
        sceAmprAmmMeasureAmmCommandSizeModifyMtypeProtect, sceAmprAmmMeasureAmmCommandSizeModifyMtypeProtectWithGpuMaskId,
        sceAmprAmmMeasureAmmCommandSizeMapAsPrt, sceAmprAmmMeasureAmmCommandSizeAllocatePaForPrt,
        sceAmprAmmGiveDirectMemory, sceAmprAmmGetVirtualAddressRanges, sceAmprAmmGetUsageStatsData,
        sceAmprAmmSetPageTablePoolOccupancyNotificationThreshold, sceAmprAmmSubmitCommandBuffer,
        sceAmprAmmSubmitCommandBuffer2, sceAmprAmmSubmitCommandBuffer3, sceAmprAmmWaitCommandBufferCompletion,
    ]);
    reg!(r, "libkernel", [
        sceKernelAprResolveFilepathsToIds, sceKernelAprResolveFilepathsToIdsAndFileSizes,
        sceKernelAprResolveFilepathsWithPrefixToIds, sceKernelAprResolveFilepathsWithPrefixToIdsAndFileSizes,
        sceKernelAprResolveFilepathsToIdsForEach, sceKernelAprResolveFilepathsToIdsAndFileSizesForEach,
        sceKernelAprResolveFilepathsWithPrefixToIdsForEach, sceKernelAprResolveFilepathsWithPrefixToIdsAndFileSizesForEach,
        sceKernelAprGetFileSize, sceKernelAprGetFileStat, sceKernelAprSubmitCommandBuffer,
        sceKernelAprSubmitCommandBufferAndGetId, sceKernelAprSubmitCommandBufferAndGetResult, sceKernelAprWaitCommandBuffer,
    ]);
}

pub use pipeline::status as pipeline_status;

pub fn stats_line() -> String {
    format!(
        "apr: {} submissions, {} reads, {:.1} MiB",
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        STATS[2].load(Ordering::Relaxed) as f64 / (1 << 20) as f64
    )
}

#[allow(dead_code)]
fn _assert_send(_: OnceLock<()>) {}

#[cfg(all(test, unix))]
mod io_tests {
    use super::*;

    /// The tests that use APR's shared tables (the open host files), one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// APR keeps at most `OPEN_MAX` host files open: the least used are closed and opened again
    /// when read, and a read gets the file's own bytes either way.
    #[test]
    fn host_files_are_capped_and_reopened() {
        let _serial = SERIAL.lock();
        let dir = std::env::temp_dir().join(format!("prism5-apr-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = OPEN_MAX + 40;
        let files: Vec<Arc<AprFile>> = (0..n)
            .map(|i| {
                let p = dir.join(format!("f{i}"));
                std::fs::write(&p, format!("file {i}")).unwrap();
                Arc::new(AprFile { path: format!("f{i}"), at: crate::hle::kernel::fs::Found::Host(p), size: 0, handle: Mutex::new(None), opened: Default::default(), mem: None })
            })
            .collect();
        let read = |f: &Arc<AprFile>| {
            let h = open_handle(f).unwrap();
            let mut b = vec![0u8; 16];
            let k = std::os::unix::fs::FileExt::read_at(&*h, &mut b, 0).unwrap();
            String::from_utf8_lossy(&b[..k]).into_owned()
        };
        for (i, f) in files.iter().enumerate() {
            assert_eq!(read(f), format!("file {i}"));
        }
        let open = files.iter().filter(|f| f.handle.lock().is_some()).count();
        assert!(open <= OPEN_MAX, "{open} open");
        assert!(files[0].handle.lock().is_none(), "the least used is closed");
        assert!(files[n - 1].handle.lock().is_some(), "the last used stays open");
        let before = REOPENS.load(Ordering::Relaxed);
        assert_eq!(read(&files[0]), "file 0");
        assert!(REOPENS.load(Ordering::Relaxed) > before);
        // (A file in use stays open: read again, it is the last to close.)
        assert!(files[0].handle.lock().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
    use crate::platform::os::*;
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::FileExt;

    #[test]
    fn read_records_fit_measured_sizes_and_preserve_high_bits() {
        unsafe {
            let mut storage = [0u8; 64];
            let mut header = [0u64; 5];
            let cb = header.as_mut_ptr() as u64;
            wr32(cb + OFF_TYPE, TYPE_GS_VALID);
            wr32(cb + OFF_SIZE, storage.len() as u32);
            wr64(cb + OFF_DATA, storage.as_mut_ptr() as u64);
            let dest = MAX_ADDRESS - MAX_READ;
            let size = MAX_READ;
            for offset in [0, 0xffff, 0x3ffff, 0x40000, 0x80000000, 0xffffffff, MAX_FILE_OFFSET - 1] {
                let rec = read_rec(u32::MAX, dest, size, offset);
                assert_eq!(rec.len() as u64, sceAmprMeasureCommandSizeReadFile(u32::MAX, dest, size, offset));
                let mut b = BitReader { buf: &rec, pos: 9 };
                assert_eq!(b.get(33), size);
                assert_eq!(b.get(48), dest);
                assert_eq!(b.get(32), u32::MAX as u64);
                assert_eq!(b.get(if rec[1] & 1 != 0 { 40 } else { 32 }), offset);
                wr32(cb + OFF_OFFSET, 0);
                assert_eq!(sceAmprAprCommandBufferReadFileGather(cb, 0, 0, size, offset), 0);
                let n = rd32(cb + OFF_OFFSET) as usize;
                assert_eq!(n as u64, sceAmprMeasureCommandSizeReadFileGather(size, offset));
                let mut b = BitReader { buf: &storage[..n], pos: 9 };
                assert_eq!(b.get(33), size);
                assert_eq!(b.get(if storage[1] & 1 != 0 { 40 } else { 18 }), offset);
                // Use a destination with room for the full 4 GiB read within MAX_ADDRESS.
                let dest = MAX_ADDRESS - MAX_READ;
                wr32(cb + OFF_OFFSET, 0);
                assert_eq!(sceAmprAprCommandBufferReadFileGatherScatter(cb, 0, 0, dest, size, offset), 0);
                let n = rd32(cb + OFF_OFFSET) as usize;
                assert_eq!(n as u64, sceAmprMeasureCommandSizeReadFileGatherScatter(dest, size, offset));
                let mut b = BitReader { buf: &storage[..n], pos: 9 };
                assert_eq!(b.get(48), dest);
                assert_eq!(b.get(33), size);
                assert_eq!(b.get(if storage[1] & 1 != 0 { 40 } else { 32 }), offset);
            }
            wr32(cb + OFF_OFFSET, 0);
            let dest = MAX_ADDRESS - MAX_READ;
            assert_eq!(sceAmprAprCommandBufferReadFileScatter(cb, 0, 0, dest, size), 0);
            assert_eq!(rd32(cb + OFF_OFFSET) as u64, sceAmprMeasureCommandSizeReadFileScatter(dest, size));
            let mut b = BitReader { buf: &storage[..REC_SCATTER as usize], pos: 9 };
            assert_eq!(b.get(48), dest);
            assert_eq!(b.get(33), size);
        }
    }

    #[test]
    fn apr_completion_follows_full_read_and_is_not_emitted_after_eof() {
        let _serial = SERIAL.lock();
        crate::hle::kernel::time::init();
        unsafe {
            let fd = crate::platform::sys::scratch_file();
            assert!(fd >= 0);
            let file = Arc::new(File::from_raw_fd(fd));
            let bytes: Vec<u8> = (0..16384 + 19).map(|i| (i * 73 + (i >> 8)) as u8).collect();
            assert_eq!(file.write_at(&bytes, 0).unwrap(), bytes.len());
            let id = {
                let mut g = FILES.lock();
                let t = g.get_or_insert_with(Default::default);
                t.files.push(Arc::new(AprFile { path: "apr-completion-test".into(),
                    at: crate::hle::kernel::fs::Found::Host(std::path::PathBuf::new()),
                    size: bytes.len() as u64, handle: Mutex::new(Some(file.clone())), opened: Default::default(), mem: None }));
                t.files.len() as u32
            };
            let p = VirtualAlloc(std::ptr::null(), 24576, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
            assert!(!p.is_null());
            let destination = p as u64 + 31;
            let mut marker = 0u64;
            let mut records = read_rec(id, destination, bytes.len() as u64, 0);
            records.extend_from_slice(&fixed_rec(op::WRITE_ADDR, 0, 0, &mut marker as *mut u64 as u64, 1));
            let mut submission = Submission { id: 1, cb: 0, records, result: 0, at: std::time::Instant::now(), file: true, crosses: false, prepared: Default::default() };
            assert_eq!(execute(&mut submission, false), (0, 0));
            assert_eq!(marker, 1);
            assert_eq!(std::slice::from_raw_parts(destination as *const u8, bytes.len()), bytes);
            // Metadata still advertises the original length; the actual file ends early.
            // APR must fail the read and leave the following completion marker untouched.
            marker = 0;
            file.set_len(4097).unwrap();
            assert_eq!(execute(&mut submission, false), (sce(EIO), 0));
            assert_eq!(marker, 0);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }
}
