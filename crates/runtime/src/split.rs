//! Split mode (macOS, `DS_SPLIT=1`): the title runs in this process (x86-64, under Rosetta 2) and
//! the GPU front end in a second process built for the host (native ARM: `DS_SPLIT_GPU_BIN`,
//! default `prism5-gpu` beside this executable), which records commands about 1.5 times faster
//! (the frame replay measured it, `gpu::replay`).
//!
//! The two share the guest memory: the section files behind it (`sections`) are passed to the GPU
//! process, which maps every view the title's process maps at the same address (`View`,
//! `Unview`, from the Unix memory emulation) and keeps a copy of the mapping table (`Table`,
//! `Dmem`: the ranges `mem` changed, sent before the next submission or present). The GPU process
//! makes its own alias views (`mem::bridge_aliases`) and never protects guest pages: on macOS the
//! GPU reads guest memory where it is, and no write tracking runs.
//!
//! One stream carries the title's process's messages in order (views, table, submissions,
//! presents, switches, control lines); a writer thread sends them, so a sender never blocks and
//! may hold the memory manager's lock. The GPU process sends its events (end-of-pipe interrupts,
//! input, window close, counters) and calls the videoout state the command processor needs at a
//! flip (`call`) on a second stream; replies come back on a third, so a reply never queues behind
//! the title's traffic.
//!
//! In every other build and mode `is_game` and `is_gpu` are false (constant outside macOS): the
//! hooks cost nothing there.

use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::time::Duration;

const SINGLE: u8 = 0;
const GAME: u8 = 1;
const GPU: u8 = 2;
static ROLE: AtomicU8 = AtomicU8::new(SINGLE);

/// This process runs the title and forwards the GPU's work.
#[inline(always)]
pub fn is_game() -> bool {
    cfg!(target_os = "macos") && ROLE.load(Ordering::Relaxed) == GAME
}

/// This process is the GPU process.
#[inline(always)]
pub fn is_gpu() -> bool {
    cfg!(target_os = "macos") && ROLE.load(Ordering::Relaxed) == GPU
}

/// Either side of a split.
#[inline(always)]
pub fn on() -> bool {
    cfg!(target_os = "macos") && ROLE.load(Ordering::Relaxed) != SINGLE
}

/// The role from the environment, set before anything else runs: `DS_SPLIT_ROLE=gpu` (the GPU
/// process, started by the title's) or `DS_SPLIT=1` (the title's process, macOS only).
pub fn init_role(standalone_mode: bool) {
    if !cfg!(target_os = "macos") {
        return;
    }
    if std::env::var("DS_SPLIT_ROLE").ok().as_deref() == Some("gpu") {
        ROLE.store(GPU, Ordering::SeqCst);
    } else if !standalone_mode && std::env::var("DS_SPLIT").ok().as_deref() == Some("1") {
        ROLE.store(GAME, Ordering::SeqCst);
    }
}

// ---- messages -----------------------------------------------------------------------------

mod tag {
    // The title's process to the GPU process.
    pub const FD: u8 = 1;
    pub const VIEW: u8 = 2;
    pub const UNVIEW: u8 = 3;
    pub const TABLE: u8 = 4;
    pub const DMEM: u8 = 5;
    pub const SUBMIT: u8 = 6;
    pub const PRESENT: u8 = 7;
    pub const TUNE: u8 = 8;
    pub const CONTROL: u8 = 9;
    pub const SHOT: u8 = 10;
    pub const CUSTOM_INPUTS: u8 = 12;
    pub const PRIVATE: u8 = 13;
    pub const PROGRAM: u8 = 14;
    pub const CREATED: u8 = 15;
    pub const QUIT: u8 = 11;
    // The GPU process to the title's.
    pub const READY: u8 = 101;
    pub const EOP: u8 = 102;
    pub const CALL: u8 = 103;
    pub const CLOSED: u8 = 104;
    pub const INPUT: u8 = 105;
    pub const COUNTERS: u8 = 106;
    pub const GPU_TUNE: u8 = 107;
    pub const DONE: u8 = 108;
    // Replies (the title's process to the GPU process's calls).
    pub const REPLY: u8 = 201;
}

/// Calls the GPU process makes (`call`).
pub mod call {
    pub const RESERVE_FLIP: u32 = 1;
    pub const SUBMIT_FLIP: u32 = 2;
    pub const BUFFER_BUSY: u32 = 3;
    pub const COMMIT_FLIP: u32 = 4;
    pub const DISPLAY_ADDRS: u32 = 5;
}

#[derive(Default)]
pub struct W(pub Vec<u8>);

impl W {
    fn new(tag: u8) -> W {
        W(vec![0, 0, 0, 0, tag])
    }
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i64(&mut self, v: i64) -> &mut Self {
        self.u64(v as u64)
    }
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.bytes(s.as_bytes())
    }
    /// The frame: its length in front.
    fn done(mut self) -> Vec<u8> {
        let n = (self.0.len() - 4) as u32;
        self.0[..4].copy_from_slice(&n.to_le_bytes());
        self.0
    }
}

pub struct R<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = self.b.get(self.i..self.i + n).unwrap_or_else(|| fatal("a message ends early"));
        self.i += n;
        s
    }
    pub fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    pub fn i64(&mut self) -> i64 {
        self.u64() as i64
    }
    pub fn bytes(&mut self) -> &'a [u8] {
        let n = self.u32() as usize;
        self.take(n)
    }
    pub fn str(&mut self) -> String {
        String::from_utf8_lossy(self.bytes()).into_owned()
    }
}

fn fatal(what: &str) -> ! {
    crate::error!("split: {what}; ending");
    crate::log::flush();
    unsafe { libc::_exit(70) }
}

// ---- transport ----------------------------------------------------------------------------

/// A stream's sending side: frames queued by any thread, written by its own thread (with a file
/// descriptor when one goes along: SCM_RIGHTS).
struct Sender {
    queue: Mutex<VecDeque<(Vec<u8>, Option<RawFd>)>>,
    cv: Condvar,
}

impl Sender {
    const fn new() -> Sender {
        Sender { queue: Mutex::new(VecDeque::new()), cv: Condvar::new() }
    }
    fn push(&self, frame: Vec<u8>, fd: Option<RawFd>) {
        self.queue.lock().push_back((frame, fd));
        self.cv.notify_one();
    }
    fn start(&'static self, stream: UnixStream, name: &str) {
        let name = name.to_string();
        std::thread::Builder::new()
            .name(name.clone())
            .spawn(move || {
                crate::log::set_thread_name(&name);
                let mut stream = stream;
                loop {
                    let batch: Vec<(Vec<u8>, Option<RawFd>)> = {
                        let mut g = self.queue.lock();
                        while g.is_empty() {
                            self.cv.wait(&mut g);
                        }
                        g.drain(..).collect()
                    };
                    // (Frames without a descriptor coalesced into one write.)
                    let mut plain: Vec<u8> = Vec::new();
                    for (frame, fd) in batch {
                        match fd {
                            None => plain.extend_from_slice(&frame),
                            Some(fd) => {
                                if !plain.is_empty() {
                                    write_all(&mut stream, &plain);
                                    plain.clear();
                                }
                                send_with_fd(&stream, &frame, fd);
                            }
                        }
                    }
                    if !plain.is_empty() {
                        write_all(&mut stream, &plain);
                    }
                }
            })
            .expect("split sender thread");
    }
}

fn write_all(stream: &mut UnixStream, b: &[u8]) {
    if let Err(e) = stream.write_all(b) {
        fatal(&format!("the other process is gone ({e})"));
    }
}

fn send_with_fd(stream: &UnixStream, frame: &[u8], fd: RawFd) {
    unsafe {
        let mut iov = libc::iovec { iov_base: frame.as_ptr() as *mut _, iov_len: frame.len() };
        let space = libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) as usize;
        let mut control = vec![0u8; space];
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = space as _;
        let c = libc::CMSG_FIRSTHDR(&msg);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
        std::ptr::write_unaligned(libc::CMSG_DATA(c).cast::<RawFd>(), fd);
        let n = libc::sendmsg(stream.as_raw_fd(), &msg, 0);
        if n < 0 {
            fatal(&format!("sending a descriptor: {}", std::io::Error::last_os_error()));
        }
        // (A partial write: the rest without the descriptor.)
        if (n as usize) < frame.len() {
            let mut s = stream;
            if let Err(e) = s.write_all(&frame[n as usize..]) {
                fatal(&format!("the other process is gone ({e})"));
            }
        }
    }
}

/// A stream's receiving side: frames, and the descriptors that came with them in order.
pub struct Receiver {
    stream: UnixStream,
    buf: Vec<u8>,
    fds: VecDeque<RawFd>,
}

impl Receiver {
    fn new(stream: UnixStream) -> Receiver {
        Receiver { stream, buf: Vec::new(), fds: VecDeque::new() }
    }
    /// The next frame (tag and body); None at the end of the stream.
    fn next(&mut self) -> Option<Vec<u8>> {
        loop {
            if self.buf.len() >= 4 {
                let n = u32::from_le_bytes(self.buf[..4].try_into().unwrap()) as usize;
                if self.buf.len() >= 4 + n {
                    let frame = self.buf[4..4 + n].to_vec();
                    self.buf.drain(..4 + n);
                    return Some(frame);
                }
            }
            let mut chunk = vec![0u8; 1 << 16];
            let n = unsafe {
                let mut iov = libc::iovec { iov_base: chunk.as_mut_ptr().cast(), iov_len: chunk.len() };
                let space = libc::CMSG_SPACE((8 * std::mem::size_of::<RawFd>()) as u32) as usize;
                let mut control = vec![0u8; space];
                let mut msg: libc::msghdr = std::mem::zeroed();
                msg.msg_iov = &mut iov;
                msg.msg_iovlen = 1;
                msg.msg_control = control.as_mut_ptr().cast();
                msg.msg_controllen = space as _;
                let n = libc::recvmsg(self.stream.as_raw_fd(), &mut msg, 0);
                if n > 0 && msg.msg_controllen > 0 {
                    let mut c = libc::CMSG_FIRSTHDR(&msg);
                    while !c.is_null() {
                        if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                            let count = ((*c).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / std::mem::size_of::<RawFd>();
                            for k in 0..count {
                                self.fds.push_back(std::ptr::read_unaligned(libc::CMSG_DATA(c).cast::<RawFd>().add(k)));
                            }
                        }
                        c = libc::CMSG_NXTHDR(&msg, c);
                    }
                }
                n
            };
            if n <= 0 {
                if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return None;
            }
            self.buf.extend_from_slice(&chunk[..n as usize]);
        }
    }
}

/// The title's messages to the GPU process (title's side), or the GPU process's events and calls
/// (GPU side).
static OUT: Sender = Sender::new();
/// Replies to the GPU process's calls (title's side).
static REPLIES: Sender = Sender::new();

fn send(w: W) {
    OUT.push(w.done(), None);
}

// ---- the title's process --------------------------------------------------------------------

/// Section files sent, by descriptor: their ids in the GPU process.
static FDS: Mutex<Option<HashMap<RawFd, u32>>> = Mutex::new(None);
/// Ranges of the mapping table changed since the last flush (`table_changed`), and whether the
/// direct memory blocks changed.
static TABLE_DIRTY: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static TABLE_ANY: AtomicBool = AtomicBool::new(false);
static DMEM_DIRTY: AtomicBool = AtomicBool::new(false);
static READY: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
/// The GPU process's window was closed.
pub static CLOSED: AtomicBool = AtomicBool::new(false);

/// The id of section file `fd` in the GPU process, sending it first if it has not gone yet.
fn fd_id(fd: RawFd) -> u32 {
    let mut g = FDS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(&id) = m.get(&fd) {
        return id;
    }
    let id = m.len() as u32;
    m.insert(fd, id);
    let mut w = W::new(tag::FD);
    w.u32(id);
    // (A duplicate travels: the descriptor may be closed here before the writer sends it.)
    let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    OUT.push(w.done(), Some(dup));
    id
}

/// A view of section file `fd` at `va` (the Unix memory emulation, title's side).
pub fn view(va: u64, len: u64, fd: RawFd, off: u64) {
    // (Guest views only: the GPU process makes its own alias views, `mem::bridge_aliases`.)
    if va < crate::mem::GUEST_BASE || va >= crate::mem::GUEST_END {
        return;
    }
    let id = fd_id(fd);
    let mut w = W::new(tag::VIEW);
    w.u64(va).u64(len).u32(id).u64(off);
    send(w);
}

/// [va, va + len) unmapped, its placeholder kept (title's side).
pub fn unview(va: u64, len: u64) {
    if va < crate::mem::GUEST_BASE || va >= crate::mem::GUEST_END {
        return;
    }
    let mut w = W::new(tag::UNVIEW);
    w.u64(va).u64(len);
    send(w);
}

/// The mapping table changed over [start, end) (`mem::bump_gen`, inside the memory lock).
pub fn table_changed(start: u64, end: u64) {
    TABLE_DIRTY.lock().push((start, end));
    TABLE_ANY.store(true, Ordering::Release);
}

/// The direct memory blocks changed (inside the memory lock).
pub fn dmem_changed() {
    DMEM_DIRTY.store(true, Ordering::Release);
    TABLE_ANY.store(true, Ordering::Release);
}

/// Sends the table's changed ranges (not under the memory lock): before every submission and
/// present, so the GPU process reads a command buffer against the mappings it was made for.
pub fn flush_table() {
    if !TABLE_ANY.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut ranges = std::mem::take(&mut *TABLE_DIRTY.lock());
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (s, e) in ranges {
        match merged.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => merged.push((s, e)),
        }
    }
    let (pieces, dmem) = crate::mem::mirror_snapshot(&merged, DMEM_DIRTY.swap(false, Ordering::AcqRel));
    if let Some(blocks) = dmem {
        let mut w = W::new(tag::DMEM);
        w.u32(blocks.len() as u32);
        for (s, n, t) in blocks {
            w.u64(s).u64(n).u32(t as u32);
        }
        send(w);
    }
    for (lo, hi, vmas) in pieces {
        let mut w = W::new(tag::TABLE);
        w.u64(lo).u64(hi).u32(vmas.len() as u32);
        for v in &vmas {
            crate::mem::encode_vma(&mut w, v);
        }
        send(w);
    }
}

/// A title submission (`gpu::submit`, title's side).
pub fn submit(queue: u32, bufs: &[(u64, u32)]) {
    flush_table();
    let mut w = W::new(tag::SUBMIT);
    w.u32(queue).u32(bufs.len() as u32);
    for &(a, n) in bufs {
        w.u64(a).u32(n);
    }
    send(w);
}

/// A flipped display buffer to present (`videoout`, title's side).
pub fn present(r: &crate::hle::libs::videoout::PresentReq) {
    flush_table();
    let mut w = W::new(tag::PRESENT);
    r.encode(&mut w);
    send(w);
}

/// A screenshot of a flipped buffer (`videoout`, title's side).
pub fn shot(r: &crate::hle::libs::videoout::ShotReq) {
    let mut w = W::new(tag::SHOT);
    r.encode(&mut w);
    send(w);
}

/// A switch set here (`gpu::tune::set`): the GPU process gets it too.
pub fn tune(name: &str, value: u64) {
    let mut w = W::new(if is_gpu() { tag::GPU_TUNE } else { tag::TUNE });
    w.str(name).u64(value);
    send(w);
}

/// A copy of private guest memory [va, va + len) (title's side: a loaded module once relocated;
/// its process keeps modules in private memory, which the GPU process reads shader code from).
pub fn private_copy(va: u64, len: u64) {
    flush_table();
    let (pieces, _) = crate::mem::mirror_snapshot(&[(va, va + len)], false);
    for v in pieces.into_iter().flat_map(|p| p.2).filter(|v| v.prot & crate::mem::PROT_CPU_READ != 0) {
        let bytes = unsafe { std::slice::from_raw_parts(v.start as *const u8, v.size as usize) };
        let mut w = W::new(tag::PRIVATE);
        w.u64(v.start).bytes(bytes);
        send(w);
    }
}

/// A shader object's program (`hle::libs::agc::note_program`, title's side).
pub fn program(addr: u64, stage: u8, size: usize, slot: Option<u8>) {
    let mut w = W::new(tag::PROGRAM);
    w.u64(addr).u8(stage).u64(size as u64).u8(slot.map_or(0xFF, |s| s));
    send(w);
}

/// The title created a shader object (`gpu::precompile::created`, `created_graphics`; title's
/// side): compute objects with their dispatch registers.
pub fn created(addr: u64, compute: Option<(u32, [u32; 3], u32)>) {
    let mut w = W::new(tag::CREATED);
    w.u64(addr).u8(compute.is_some() as u8);
    if let Some((rsrc2, local, modifier)) = compute {
        w.u32(rsrc2).u32(local[0]).u32(local[1]).u32(local[2]).u32(modifier);
    }
    send(w);
}

/// Private guest memory copied here at another address (the GPU process: where the host's
/// allocator holds the title's address): (guest start, guest end, host start).
static RELOCATED: parking_lot::RwLock<Vec<(u64, u64, u64)>> = parking_lot::RwLock::new(Vec::new());
static ANY_RELOCATED: AtomicBool = AtomicBool::new(false);

/// Where guest address `addr` is read in this process: itself, but for private memory the GPU
/// process keeps elsewhere (shader code in a loaded module, `gpu::shaders::code_slice`).
#[inline]
pub fn host_addr(addr: u64) -> u64 {
    if !is_gpu() || !ANY_RELOCATED.load(Ordering::Acquire) {
        return addr;
    }
    RELOCATED.read().iter().find(|r| r.0 <= addr && addr < r.1).map_or(addr, |r| r.2 + (addr - r.0))
}

/// A pixel program's custom-interpolated inputs (`gpu::shaders`, title's side).
pub fn custom_inputs(code: u64, mask: u32) {
    let mut w = W::new(tag::CUSTOM_INPUTS);
    w.u64(code).u32(mask);
    send(w);
}

/// A control line for the GPU process (`control`, title's side).
pub fn control(line: &str) {
    let mut w = W::new(tag::CONTROL);
    w.str(line);
    send(w);
}

/// Starts the GPU process (title's side, after the guest range is reserved, before any guest
/// memory is mapped for the title): it gets the section files and the views mapped so far, and
/// this returns once its GPU and window are up.
pub fn start_game_side() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let bin = std::env::var_os("DS_SPLIT_GPU_BIN").map(std::path::PathBuf::from).unwrap_or_else(|| exe.with_file_name("prism5-gpu"));
    if !bin.is_file() {
        return Err(format!("split: no GPU process binary at {} (DS_SPLIT_GPU_BIN)", bin.display()));
    }
    let (out_here, out_there) = UnixStream::pair().map_err(|e| e.to_string())?;
    let (events_here, events_there) = UnixStream::pair().map_err(|e| e.to_string())?;
    let (replies_here, replies_there) = UnixStream::pair().map_err(|e| e.to_string())?;
    for s in [&out_there, &events_there, &replies_there] {
        unsafe { libc::fcntl(s.as_raw_fd(), libc::F_SETFD, 0) };
    }
    let mut cmd = std::process::Command::new(&bin);
    cmd.args(std::env::args_os().skip(1));
    cmd.env("DS_SPLIT_ROLE", "gpu");
    cmd.env_remove("DS_SPLIT");
    cmd.env("DS_SPLIT_FDS", format!("{},{},{}", out_there.as_raw_fd(), events_there.as_raw_fd(), replies_there.as_raw_fd()));
    if let Some(dir) = crate::run_dir() {
        cmd.env("DS_SPLIT_RUN_DIR", dir);
    }
    let child = cmd.spawn().map_err(|e| format!("split: starting {}: {e}", bin.display()))?;
    drop((out_there, events_there, replies_there));
    crate::info!("split: GPU process {} started (pid {})", bin.display(), child.id());
    ROLE.store(GAME, Ordering::SeqCst);
    OUT.start(out_here, "split-out");
    REPLIES.start(replies_here, "split-replies");
    // The section files first, then every view mapped so far and the whole table.
    if let Some((dmem, anon)) = crate::sections::fds() {
        fd_id(dmem);
        fd_id(anon);
    }
    for (va, len, fd, off) in crate::platform::os::views_snapshot() {
        view(va, len, fd, off);
    }
    table_changed(crate::mem::GUEST_BASE, crate::mem::GUEST_END);
    dmem_changed();
    flush_table();
    std::thread::Builder::new()
        .name("split-events".into())
        .spawn(move || game_events(Receiver::new(events_here)))
        .map_err(|e| e.to_string())?;
    let (m, cv) = &READY;
    let mut g = m.lock();
    let t0 = std::time::Instant::now();
    while !*g {
        if cv.wait_for(&mut g, Duration::from_secs(1)).timed_out() && t0.elapsed() > Duration::from_secs(120) {
            return Err("split: the GPU process did not start within 120 s".into());
        }
    }
    crate::info!("split: the GPU process is ready ({:.1} s)", t0.elapsed().as_secs_f64());
    Ok(())
}

/// The title's side of the GPU process's events and calls.
fn game_events(mut r: Receiver) {
    crate::log::set_thread_name("split-events");
    while let Some(frame) = r.next() {
        let mut m = R { b: &frame, i: 1 };
        match frame[0] {
            tag::READY => {
                let (mx, cv) = &READY;
                *mx.lock() = true;
                cv.notify_all();
            }
            tag::EOP => {
                let (ctx, source) = (m.u32(), m.u32());
                crate::hle::libs::agcdriver::raise_eop(ctx, source);
            }
            tag::CALL => {
                let (id, kind, a, b, c) = (m.u64(), m.u32(), m.i64(), m.i64(), m.i64());
                let mut w = W::new(tag::REPLY);
                w.u64(id);
                answer(kind, a, b, c, &mut w);
                REPLIES.push(w.done(), None);
            }
            tag::CLOSED => {
                crate::info!("split: the GPU process's window was closed");
                CLOSED.store(true, Ordering::Release);
            }
            tag::INPUT => crate::gpu::window::apply_remote_input(&mut m),
            tag::COUNTERS => {
                let (draws, dispatches) = (m.u64(), m.u64());
                crate::gpu::cp::DRAWS.store(draws, Ordering::Relaxed);
                crate::gpu::cp::DISPATCHES.store(dispatches, Ordering::Relaxed);
            }
            tag::DONE => {
                let (q, d) = (m.u32(), m.u64());
                crate::gpu::split_done(q, d);
            }
            tag::GPU_TUNE => {
                let (name, v) = (m.str(), m.u64());
                crate::gpu::tune::set_local(&name, v);
            }
            t => fatal(&format!("unknown event {t} from the GPU process")),
        }
    }
    crate::warn!("split: the GPU process ended");
    GONE.store(true, Ordering::Release);
    CLOSED.store(true, Ordering::Release);
}

/// A call's answer (the videoout state the command processor reads at a flip).
fn answer(kind: u32, a: i64, b: i64, c: i64, w: &mut W) {
    use crate::hle::libs::videoout as vo;
    match kind {
        call::RESERVE_FLIP => match vo::reserve_flip(a as i32, b as i32, c) {
            Ok(t) => w.i64(t as i64).i64(0),
            Err(e) => w.i64(0).i64(e as i64),
        },
        call::SUBMIT_FLIP => w.i64(vo::submit_flip(a as i32, b as i32, c) as i64).i64(0),
        call::BUFFER_BUSY => w.i64(vo::buffer_busy(a as i32, b as i32) as i64).i64(0),
        call::COMMIT_FLIP => {
            vo::commit_flip(a as u64);
            w.i64(0).i64(0)
        }
        call::DISPLAY_ADDRS => {
            let v = vo::display_buffer_addrs();
            w.i64(v.len() as i64).i64(0);
            for a in v {
                w.u64(a);
            }
            w
        }
        _ => w.i64(0).i64(0),
    };
}

// ---- the GPU process --------------------------------------------------------------------------

struct Pending {
    next: u64,
    replies: Vec<(u64, Vec<u8>)>,
}
static CALLS: Mutex<Pending> = Mutex::new(Pending { next: 1, replies: Vec::new() });
static CALLS_CV: Condvar = Condvar::new();

/// A call to the title's process, waiting for its reply (GPU side): the reply's body after the
/// id.
pub fn call(kind: u32, a: i64, b: i64, c: i64) -> Vec<u8> {
    let id = {
        let mut g = CALLS.lock();
        g.next += 1;
        g.next
    };
    let mut w = W::new(tag::CALL);
    w.u64(id).u32(kind).i64(a).i64(b).i64(c);
    OUT.push(w.done(), None);
    let mut g = CALLS.lock();
    loop {
        if let Some(k) = g.replies.iter().position(|r| r.0 == id) {
            let r = g.replies.swap_remove(k).1;
            return r;
        }
        if CALLS_CV.wait_for(&mut g, Duration::from_secs(10)).timed_out() {
            crate::warn!("split: call {kind} unanswered for 10 s (still waiting)");
        }
    }
}

/// `call`'s first two answer words.
pub fn call2(kind: u32, a: i64, b: i64, c: i64) -> (i64, i64) {
    let r = call(kind, a, b, c);
    let mut m = R { b: &r, i: 0 };
    (m.i64(), m.i64())
}

/// An end-of-pipe interrupt for the title (GPU side, `agcdriver::raise_eop`).
pub fn eop(ctx: u32, source: u32) {
    let mut w = W::new(tag::EOP);
    w.u32(ctx).u32(source);
    send(w);
}

/// Queue `queue` completed `done` submissions (GPU side).
pub fn done(queue: u32, done: u64) {
    let mut w = W::new(tag::DONE);
    w.u32(queue).u64(done);
    send(w);
}

/// The window was closed (GPU side).
pub fn closed() {
    send(W::new(tag::CLOSED));
}

/// Input state for the title (GPU side, `platform::window`): the encoder writes the body.
pub fn input(body: impl FnOnce(&mut W)) {
    let mut w = W::new(tag::INPUT);
    body(&mut w);
    send(w);
}

fn inherited(n: usize) -> UnixStream {
    let fds: Vec<RawFd> = std::env::var("DS_SPLIT_FDS").unwrap_or_default().split(',').filter_map(|s| s.parse().ok()).collect();
    let fd = *fds.get(n).unwrap_or_else(|| fatal("DS_SPLIT_FDS is missing"));
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    unsafe { UnixStream::from_raw_fd(fd) }
}

/// Section files received, by id.
static SECTION_FDS: Mutex<Vec<RawFd>> = Mutex::new(Vec::new());
static VIEW_FAILS: AtomicU64 = AtomicU64::new(0);

/// The GPU process with the title's module region inside its reservation (GPU side, after the
/// guest range is reserved): the title's process keeps its loaded modules in private memory,
/// which this one copies to the same addresses for the command processors to read. Where the
/// host's allocator took that region (native ARM: two ranges of ~12 GiB at a random place in
/// 16-62 GiB, made before `main`), the process runs itself again: the next start draws a new
/// place (up to 20 times).
pub fn ensure_module_region() {
    let (s, e) = (crate::mem::MODULE_BASE, crate::mem::MODULE_BASE + crate::mem::MODULE_SPAN);
    if crate::platform::os::reserved_here(s, e) {
        return;
    }
    let tries: u32 = std::env::var("DS_SPLIT_TRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if tries >= 20 {
        fatal(&format!("the host holds the module region {s:#x}..{e:#x} after {tries} starts"));
    }
    crate::info!("split: the host holds part of the module region {s:#x}..{e:#x} here; starting again (try {})", tries + 1);
    crate::log::flush();
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe().unwrap_or_else(|_| fatal("no executable path"));
    let err = std::process::Command::new(exe).args(std::env::args_os().skip(1)).env("DS_SPLIT_TRIES", (tries + 1).to_string()).exec();
    fatal(&format!("starting again: {err}"));
}

/// The GPU process's streams (GPU side, before the GPU starts): the title's messages are read
/// from here on by `serve`, which must run before the first guest memory access.
pub fn start_gpu_side() -> Receiver {
    let messages = Receiver::new(inherited(0));
    OUT.start(inherited(1), "split-events-out");
    let mut replies = Receiver::new(inherited(2));
    std::thread::Builder::new()
        .name("split-replies".into())
        .spawn(move || {
            crate::log::set_thread_name("split-replies");
            while let Some(frame) = replies.next() {
                let mut m = R { b: &frame, i: 1 };
                let id = m.u64();
                CALLS.lock().replies.push((id, frame[9..].to_vec()));
                CALLS_CV.notify_all();
            }
            fatal("the title's process ended");
        })
        .expect("split replies thread");
    messages
}

/// Applies the title's messages (GPU side; its own thread from `ready`). The first ones, the
/// section files, the views and the table, are applied before the GPU starts (`adopt`).
pub fn adopt(r: &mut Receiver) {
    // Up to the table of the whole range (the last of `start_game_side`'s first messages).
    while let Some(frame) = r.next() {
        let whole = frame[0] == tag::TABLE && {
            let mut m = R { b: &frame, i: 1 };
            (m.u64(), m.u64()) == (crate::mem::GUEST_BASE, crate::mem::GUEST_END)
        };
        apply(r, &frame);
        if whole {
            break;
        }
    }
    crate::info!("split: adopted the title's memory ({} view(s) not mapped here)", VIEW_FAILS.load(Ordering::Relaxed));
}

/// The GPU is up (GPU side): the title's process goes on, and the rest of its messages are
/// applied on a thread of their own.
pub fn ready(mut r: Receiver) {
    send(W::new(tag::READY));
    std::thread::Builder::new()
        .name("split-serve".into())
        .spawn(move || {
            crate::log::set_thread_name("split-serve");
            while let Some(frame) = r.next() {
                apply(&mut r, &frame);
            }
            crate::info!("split: the title's process ended");
            crate::log::flush();
            unsafe { libc::_exit(0) };
        })
        .expect("split serve thread");
    std::thread::Builder::new()
        .name("linux-gpu-diagnostics".into())
        .spawn(|| {
            crate::log::set_thread_name("linux-gpu-diagnostics");
            loop {
                std::thread::sleep(Duration::from_secs(15));
                crate::info!(
                    "Linux GPU snapshot:\n{}\n{}\n{}\n{}\n{}",
                    crate::gpu::status_ex(false),
                    crate::gpu::track::status(),
                    crate::gpu::resident::status(),
                    crate::gpu::fe2::status(),
                    crate::gpu::present::stats_line()
                );
            }
        })
        .expect("split diagnostics thread");
    std::thread::Builder::new()
        .name("split-counters".into())
        .spawn(|| loop {
            std::thread::sleep(Duration::from_millis(500));
            static TICKS: AtomicU64 = AtomicU64::new(0);
            if TICKS.fetch_add(1, Ordering::Relaxed) % 30 == 29 {
                let m = &crate::mem::MIRROR_STATS;
                crate::info!(
                    "split: table updates: {} unchanged, {} protection only, {} remapped",
                    m[0].load(Ordering::Relaxed),
                    m[1].load(Ordering::Relaxed),
                    m[2].load(Ordering::Relaxed)
                );
            }
            let mut w = W::new(tag::COUNTERS);
            w.u64(crate::gpu::cp::DRAWS.load(Ordering::Relaxed)).u64(crate::gpu::cp::DISPATCHES.load(Ordering::Relaxed));
            send(w);
        })
        .expect("split counters thread");
}

fn apply(r: &mut Receiver, frame: &[u8]) {
    let mut m = R { b: frame, i: 1 };
    match frame[0] {
        tag::FD => {
            let id = m.u32() as usize;
            let fd = r.fds.pop_front().unwrap_or_else(|| fatal("a section file did not arrive"));
            let mut g = SECTION_FDS.lock();
            if g.len() <= id {
                g.resize(id + 1, -1);
            }
            g[id] = fd;
            // (The first two are the direct and the anonymous sections: this process's own are
            // replaced before any view of them.)
            if id == 1 {
                crate::sections::adopt(g[0], g[1]);
            }
        }
        tag::VIEW => {
            let (va, len, id, off) = (m.u64(), m.u64(), m.u32() as usize, m.u64());
            let fd = SECTION_FDS.lock().get(id).copied().unwrap_or(-1);
            if fd < 0 || !crate::platform::os::mirror_view(va, len, fd, off) {
                let n = VIEW_FAILS.fetch_add(1, Ordering::Relaxed);
                if n < 16 {
                    crate::warn!("split: view {va:#x}+{len:#x} (file {id}, offset {off:#x}) not mapped here");
                }
            }
        }
        tag::UNVIEW => {
            let (va, len) = (m.u64(), m.u64());
            crate::platform::os::mirror_unview(va, len);
        }
        tag::TABLE => {
            let (lo, hi, n) = (m.u64(), m.u64(), m.u32());
            let vmas: Vec<crate::mem::Vma> = (0..n).map(|_| crate::mem::decode_vma(&mut m)).collect();
            crate::mem::mirror_apply(lo, hi, vmas);
        }
        tag::DMEM => {
            let n = m.u32();
            let blocks: Vec<(u64, u64, i32)> = (0..n).map(|_| (m.u64(), m.u64(), m.u32() as i32)).collect();
            crate::mem::mirror_dmem(blocks);
        }
        tag::SUBMIT => {
            let (q, n) = (m.u32(), m.u32());
            let bufs: Vec<(u64, u32)> = (0..n).map(|_| (m.u64(), m.u32())).collect();
            crate::gpu::submit(q, bufs);
        }
        // (On a thread of their own, in order: a present may wait for the display, the
        // submissions behind it must not.)
        tag::PRESENT => display(Shown::Present(crate::hle::libs::videoout::PresentReq::decode(&mut m))),
        tag::SHOT => display(Shown::Shot(crate::hle::libs::videoout::ShotReq::decode(&mut m))),
        tag::TUNE => {
            let (name, v) = (m.str(), m.u64());
            crate::gpu::tune::set_local(&name, v);
        }
        tag::PRIVATE => {
            let va = m.u64();
            let bytes = m.bytes();
            if !crate::platform::os::mirror_private(va, bytes) {
                // (Where the host's allocator holds the range: elsewhere, `host_addr`.)
                let n = bytes.len();
                let p = unsafe { libc::mmap(std::ptr::null_mut(), n, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
                if p == libc::MAP_FAILED {
                    fatal("no memory for a module's copy");
                }
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, n) };
                RELOCATED.write().push((va, va + n as u64, p as u64));
                ANY_RELOCATED.store(true, Ordering::Release);
                crate::info!("split: private memory {va:#x}+{n:#x} kept at {:#x} (the host holds its address here)", p as u64);
            }
        }
        tag::PROGRAM => {
            let (addr, stage, size, slot) = (m.u64(), m.u8(), m.u64() as usize, m.u8());
            crate::hle::libs::agc::note_program(addr, stage, size, (slot != 0xFF).then_some(slot));
        }
        tag::CREATED => {
            let (addr, compute) = (m.u64(), m.u8() != 0);
            if compute {
                let (rsrc2, l0, l1, l2, modifier) = (m.u32(), m.u32(), m.u32(), m.u32(), m.u32());
                crate::gpu::precompile::created(addr, rsrc2, [l0, l1, l2], modifier);
            } else {
                crate::gpu::precompile::created_graphics(addr);
            }
        }
        tag::CUSTOM_INPUTS => {
            let (code, mask) = (m.u64(), m.u32());
            crate::gpu::shaders::note_custom_inputs(code, mask);
        }
        tag::CONTROL => {
            let line = m.str();
            let _ = crate::control::run_line(&line);
        }
        tag::QUIT => {
            crate::info!("split: the title's process ends");
            display(Shown::Quit);
        }
        t => fatal(&format!("unknown message {t} from the title's process")),
    }
}

enum Shown {
    Present(crate::hle::libs::videoout::PresentReq),
    Shot(crate::hle::libs::videoout::ShotReq),
    Quit,
}

static DISPLAY: Mutex<Option<std::sync::mpsc::Sender<Shown>>> = Mutex::new(None);
static SHUTDOWN: Mutex<Option<fn(i32) -> !>> = Mutex::new(None);

/// The GPU process's shutdown (its caches written: `linux_main::shutdown`).
pub fn set_shutdown(f: fn(i32) -> !) {
    *SHUTDOWN.lock() = Some(f);
}

fn display(s: Shown) {
    let tx = DISPLAY
        .lock()
        .get_or_insert_with(|| {
            let (tx, rx) = std::sync::mpsc::channel::<Shown>();
            std::thread::Builder::new()
                .name("split-display".into())
                .spawn(move || {
                    crate::log::set_thread_name("split-display");
                    for s in rx {
                        match s {
                            Shown::Present(r) => r.show(),
                            Shown::Shot(r) => r.take(),
                            Shown::Quit => {
                                crate::hle::libs::videoout::wait_shots();
                                match *SHUTDOWN.lock() {
                                    Some(f) => f(0),
                                    None => unsafe { libc::_exit(0) },
                                }
                            }
                        }
                    }
                })
                .expect("split display thread");
            tx
        })
        .clone();
    let _ = tx.send(s);
}

/// Ends the GPU process (title's side, at its shutdown): its screenshots and caches are written
/// first (up to 20 s).
pub fn quit() {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if ONCE.swap(true, Ordering::SeqCst) || CLOSED.load(Ordering::Acquire) && GONE.load(Ordering::Acquire) {
        return;
    }
    send(W::new(tag::QUIT));
    let t0 = std::time::Instant::now();
    while !GONE.load(Ordering::Acquire) && t0.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The GPU process ended (its event stream closed).
static GONE: AtomicBool = AtomicBool::new(false);

/// The GPU process's main thread after `ready`: the window's events (input goes to the title's
/// process), until the window is closed.
pub fn gpu_main_loop() -> ! {
    loop {
        if !crate::gpu::window::poll() {
            crate::info!("split: window closed");
            closed();
            std::thread::sleep(Duration::from_millis(200));
            crate::log::flush();
            unsafe { libc::_exit(0) };
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

