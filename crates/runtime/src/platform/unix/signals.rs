//! Synchronous guest crash reporting. No allocator, logger lock, Rust TLS or symbolizer is
//! called from the handler. The raw registers and pre-registered module offsets survive even
//! when the fault happened in a host allocator. Recoverable page faults rendezvous with a
//! service thread through a pipe and futex; shared renderer recovery runs outside the handler.
use super::vm;
#[path = "signal_report.rs"]
mod report;
#[path = "fault_report.rs"]
mod fault_report;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "watch_macos.rs"]
pub mod watch_macos;
pub use report::{CompileMarker, CompileNote, compiler_crash_file, end_compiles, end_compiles_asked, inflight_slot, inflight_table};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, Ordering};

pub static DIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPORT_FD: AtomicI32 = AtomicI32::new(-1);
static MODULES: OnceLock<Vec<(u64, u64, String)>> = OnceLock::new();
pub fn modules(list: Vec<(u64, u64, String)>) {
    let _ = MODULES.set(list);
}

/// Must stay alive for every thread executing guest code (including guest-created threads).
pub struct SignalStack {
    previous: libc::stack_t,
    _memory: vm::Reservation,
}
impl SignalStack {
    pub fn new() -> std::io::Result<Self> {
        let size = 256 * 1024;
        let memory = vm::Reservation::new_at(0, size + 2 * vm::PAGE)?;
        memory.protect(vm::PAGE, size, vm::READ | vm::WRITE)?;
        let mut previous: libc::stack_t = unsafe { std::mem::zeroed() };
        let stack = libc::stack_t {
            ss_sp: (memory.base() + vm::PAGE) as *mut _,
            ss_flags: 0,
            ss_size: size,
        };
        if unsafe { libc::sigaltstack(&stack, &mut previous) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            previous,
            _memory: memory,
        })
    }
}
impl Drop for SignalStack {
    fn drop(&mut self) {
        if unsafe { libc::sigaltstack(&self.previous, std::ptr::null_mut()) } != 0 {
            unsafe { libc::_exit(127) };
        }
    }
}

struct Line {
    bytes: [u8; 2048],
    used: usize,
}
impl Line {
    fn text(&mut self, text: &[u8]) {
        for &b in text {
            if self.used == self.bytes.len() {
                break;
            }
            self.bytes[self.used] = b;
            self.used += 1;
        }
    }
    fn hex(&mut self, value: u64) {
        self.text(b"0x");
        for shift in (0..16).rev() {
            self.text(&[b"0123456789abcdef"[((value >> (shift * 4)) & 15) as usize]]);
        }
    }
    unsafe fn write(&self, fd: i32) {
        let mut at = 0;
        while at < self.used {
            let n =
                unsafe { libc::write(fd, self.bytes.as_ptr().add(at) as *const _, self.used - at) };
            if n <= 0 {
                break;
            }
            at += n as usize;
        }
    }
}

// ---- One-shot code traps (`DS_TRAP`, bring-up diagnosis)

const MAX_TRAPS: usize = 64;
static TRAP_AT: [std::sync::atomic::AtomicU64; MAX_TRAPS] = [const { std::sync::atomic::AtomicU64::new(0) }; MAX_TRAPS];
static TRAP_BYTE: [std::sync::atomic::AtomicU8; MAX_TRAPS] = [const { std::sync::atomic::AtomicU8::new(0) }; MAX_TRAPS];

/// Stores `byte` at code address `at` (its page made writable for the store, then read and
/// executable again: mprotect is async-signal-safe).
unsafe fn poke_code(at: u64, byte: u8) -> bool {
    let page = (at & !0xFFF) as *mut libc::c_void;
    unsafe {
        if libc::mprotect(page, 0x2000, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) != 0 {
            return false;
        }
        std::ptr::write_volatile(at as *mut u8, byte);
        libc::mprotect(page, 0x2000, libc::PROT_READ | libc::PROT_EXEC) == 0
    }
}

/// Arms one-shot traps at guest code addresses: an int3 at each; when one is hit, the handler
/// writes its registers and frames to the report (and stderr), puts the byte back and resumes
/// at the address. Returns how many were armed.
pub fn arm_traps(at: &[u64]) -> usize {
    let mut n = 0;
    for (i, &a) in at.iter().take(MAX_TRAPS).enumerate() {
        let orig = unsafe { std::ptr::read_volatile(a as *const u8) };
        TRAP_BYTE[i].store(orig, Ordering::SeqCst);
        TRAP_AT[i].store(a, Ordering::SeqCst);
        if unsafe { poke_code(a, 0xCC) } {
            n += 1;
        } else {
            TRAP_AT[i].store(0, Ordering::SeqCst);
        }
    }
    n
}

/// Appends a context's registers and frame-pointer chain to a report line.
unsafe fn report_context(line: &mut Line, g: &[i64]) {
    use crate::platform::sys as r;
    for (name, reg) in [
        (b" rax=" as &[u8], r::REG_RAX), (b" rbx=", r::REG_RBX), (b" rcx=", r::REG_RCX), (b" rdx=", r::REG_RDX),
        (b"\n rsi=", r::REG_RSI), (b" rdi=", r::REG_RDI), (b" rbp=", r::REG_RBP), (b" rsp=", r::REG_RSP),
        (b"\n r8=", r::REG_R8), (b" r9=", r::REG_R9), (b" r12=", r::REG_R12), (b" r13=", r::REG_R13),
        (b" r14=", r::REG_R14), (b" r15=", r::REG_R15), (b" eflags=", r::REG_EFL),
    ] {
        line.text(name);
        line.hex(g[reg as usize] as u64);
    }
    line.text(b"\n frames:");
    unsafe { each_frame(g, 12, |ret| {
        line.text(b" ");
        line.hex(ret);
    }) };
}

/// The return addresses of a context's frame-pointer chain, innermost first.
unsafe fn each_frame(g: &[i64], most: usize, mut each: impl FnMut(u64)) {
    use crate::platform::sys as r;
    let rsp = g[r::REG_RSP] as u64;
    let mut fp = g[r::REG_RBP] as u64;
    for _ in 0..most {
        if fp < rsp || fp >= rsp + (8 << 20) || fp % 8 != 0 {
            break;
        }
        let (next, ret) = unsafe { (*(fp as *const u64), *((fp + 8) as *const u64)) };
        each(ret);
        if next <= fp {
            break;
        }
        fp = next;
    }
}

/// A hit trap: reported, its byte restored and rip moved back to it. False: not one of ours.
/// (Not inlined into [`handler`]: every recovered fault would pay for this [`Line`], and a host
/// thread's signal stack may have only 8 KiB; see [`fatal`].)
#[inline(never)]
unsafe fn trap_hit(context: *mut libc::c_void) -> bool {
    let uc = context as *const libc::ucontext_t;
    let g = unsafe { crate::platform::sys::gregs(uc) };
    let at = (g[crate::platform::sys::REG_RIP] as u64).wrapping_sub(1);
    let Some(i) = (0..MAX_TRAPS).find(|&i| TRAP_AT[i].load(Ordering::SeqCst) == at) else { return false };
    TRAP_AT[i].store(0, Ordering::SeqCst);
    let mut line = Line { bytes: [0; 2048], used: 0 };
    line.text(b"TRAP at ");
    line.hex(at);
    if let Some(mods) = MODULES.get() {
        if let Some((base, _, name)) = mods.iter().find(|(b, e, _)| at >= *b && at < *e) {
            line.text(b" ");
            line.text(name.as_bytes());
            line.text(b"+");
            line.hex(at - base);
        }
    }
    unsafe { report_context(&mut line, g) };
    line.text(b"\n");
    unsafe {
        line.write(libc::STDERR_FILENO);
        let fd = REPORT_FD.load(Ordering::Relaxed);
        if fd >= 0 {
            line.write(fd);
        }
        poke_code(at, TRAP_BYTE[i].load(Ordering::SeqCst));
    }
    g[crate::platform::sys::REG_RIP] = at as i64;
    true
}


/// Hardware write watchpoints (`DS_WATCH=<hex address>[,...]`, 8 bytes each; reads too with
/// `DS_WATCH_RW=1`): perf breakpoints that every thread created afterwards inherits, raising
/// SIGTRAP (TRAP_PERF) after the access. Each hit is reported with the value then at the
/// address, the thread and its frames (the first `DS_WATCH_MAX` hits, default 16). A watch with
/// more than `DS_WATCH_RATE` hits in a second (default 2000, 0: no limit) goes off by itself:
/// each hit is a signal, and a flood of them stops the title.
const TRAP_PERF: i32 = 6;

/// What a watch stops on (the kernel's HW_BREAKPOINT_*). `Run`: the instruction at the address,
/// reported before it executes, with the registers and stack it is about to work on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WatchOn {
    Write = 2,
    ReadWrite = 3,
    Run = 4,
}
static WATCH_MAX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(16);
static WATCH_HITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The watched address of each slot (0: free). Whoever swaps an address out owns the slot's descriptors.
static WATCH_ADDR: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static WATCH_RATE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2000);
/// Each slot's hits in its current second, and when that began (ms).
static WATCH_SECOND: [(AtomicU64, std::sync::atomic::AtomicU32); 4] = [const { (AtomicU64::new(0), std::sync::atomic::AtomicU32::new(0)) }; 4];
/// Each slot's event descriptors, one a thread, and how many.
const WATCH_FDS_N: usize = 1024;
static WATCH_FDS: [[std::sync::atomic::AtomicI32; WATCH_FDS_N]; 4] = [const { [const { std::sync::atomic::AtomicI32::new(-1) }; WATCH_FDS_N] }; 4];
static WATCH_FDS_USED: [std::sync::atomic::AtomicU32; 4] = [const { std::sync::atomic::AtomicU32::new(0) }; 4];

/// Stack words from rsp a hit is reported with (`DS_WATCH_STACK`, `watch <address> stack=<n>`;
/// 0: none), for the first `STACKS_A_CALLER` hits of each caller: read by the thread itself in
/// the handler, so no other thread can have moved them on.
static WATCH_STACK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
const WATCH_STACK_MOST: u32 = 4096;
const STACKS_A_CALLER: u32 = 4;
/// (The caller, as `caller_key` has it, and its stacks so far. Full: no stacks for new callers.)
type Callers = [(AtomicU64, std::sync::atomic::AtomicU32); 64];
static WATCH_CALLERS: Callers = [const { (AtomicU64::new(0), std::sync::atomic::AtomicU32::new(0)) }; 64];

/// A hit's caller: the instruction and the four return addresses above it (one instruction may
/// be reached on several ways). Never 0.
fn caller_key(rip: u64, g: &[i64]) -> u64 {
    let mut key = rip;
    unsafe { each_frame(g, 4, |ret| key = key.wrapping_mul(0x100_0000_01b3) ^ ret) };
    key.max(1)
}

/// Whether this caller is still owed a stack; counts it.
fn first_of_caller(callers: &Callers, key: u64) -> bool {
    for (k, n) in callers {
        if matches!(k.compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed), Ok(_)) || k.load(Ordering::Relaxed) == key {
            return n.fetch_add(1, Ordering::Relaxed) < STACKS_A_CALLER;
        }
    }
    false
}

/// Reads words from `at` on into `out`, as far as the memory goes; how many. (By the kernel:
/// past the stack's end it stops where a plain read would fault. A handler may call it.)
#[cfg(target_os = "linux")]
fn own_words(at: u64, out: &mut [u64]) -> usize {
    let mut n = 0;
    // (Page by page: one piece that isn't there loses the whole call.)
    while n < out.len() {
        let from = at + 8 * n as u64;
        let take = (out.len() - n).min(((0x1000 - (from & 0xFFF)) as usize / 8).max(1));
        let to = libc::iovec { iov_base: out[n..].as_mut_ptr().cast(), iov_len: take * 8 };
        let src = libc::iovec { iov_base: from as *mut _, iov_len: take * 8 };
        if unsafe { libc::process_vm_readv(libc::getpid(), &to, 1, &src, 1, 0) } != (take * 8) as isize {
            break;
        }
        n += take;
    }
    n
}

/// `words` words from `rsp` on, eight a line (` <what> 0x<address>: ...`), to stderr.
/// (Not inlined into [`handler`]: every recovered fault would pay for this [`Line`], and a host
/// thread's signal stack may have only 8 KiB; see [`fatal`].)
#[cfg(target_os = "linux")]
#[inline(never)]
fn write_words(what: &[u8], rsp: u64, words: usize) {
    let mut done = 0;
    while done < words {
        let mut row = [0u64; 64];
        let want = (words - done).min(row.len());
        let got = own_words(rsp + 8 * done as u64, &mut row[..want]);
        let mut line = Line { bytes: [0; 2048], used: 0 };
        for (i, eight) in row[..got].chunks(8).enumerate() {
            line.text(b" ");
            line.text(what);
            line.text(b" ");
            line.hex(rsp + 8 * (done + 8 * i) as u64);
            line.text(b":");
            for &w in eight {
                line.text(b" ");
                line.hex(w);
            }
            line.text(b"\n");
        }
        unsafe { line.write(libc::STDERR_FILENO) };
        done += got;
        if got < want {
            break;
        }
    }
}

/// Memory every reported hit is written out with: what a register points at, or what the pointer
/// there points at, copied by the hit thread itself before the program can use it again
/// (`watch <address> keep=<reg>:<bytes>` / `keep=*<reg>:<bytes>`; up to 4). 0: none; else
/// words << 32 | from the pointer << 8 | the register's place in `KEEP_REGS`.
static WATCH_KEEP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const KEEP_REGS: [(&str, usize); 15] = {
    use crate::platform::sys::*;
    [
        ("rax", REG_RAX as usize),
        ("rbx", REG_RBX as usize),
        ("rcx", REG_RCX as usize),
        ("rdx", REG_RDX as usize),
        ("rsi", REG_RSI as usize),
        ("rdi", REG_RDI as usize),
        ("rbp", REG_RBP as usize),
        ("r8", REG_R8 as usize),
        ("r9", REG_R9 as usize),
        ("r10", REG_R10 as usize),
        ("r11", REG_R11 as usize),
        ("r12", REG_R12 as usize),
        ("r13", REG_R13 as usize),
        ("r14", REG_R14 as usize),
        ("r15", REG_R15 as usize),
    ]
};

fn keep_of(ask: &str) -> Option<u64> {
    let (reg, bytes) = ask.split_once(':')?;
    let (reg, through) = reg.strip_prefix('*').map_or((reg, 0), |r| (r, 1));
    let words = bytes.parse::<u64>().ok()?.div_ceil(8).min(WATCH_STACK_MOST as u64);
    let reg = KEEP_REGS.iter().position(|r| r.0 == reg)? as u64;
    (words != 0).then_some(words << 32 | through << 8 | reg)
}

/// The one hit in many that is wanted: only hits with this value in this register count and are
/// reported (`watch <address> if=<reg>:<hex value>`). The register: its place in `KEEP_REGS` + 1.
static WATCH_IF: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

fn if_of(ask: &str) -> Option<(u64, u64)> {
    let (reg, value) = ask.split_once(':')?;
    let reg = KEEP_REGS.iter().position(|r| r.0 == reg)? as u64 + 1;
    Some((reg, u64::from_str_radix(value.trim_start_matches("0x"), 16).ok()?))
}

fn wanted(g: &[i64]) -> bool {
    let reg = WATCH_IF.0.load(Ordering::SeqCst) as usize;
    reg == 0 || g[KEEP_REGS[reg - 1].1] as u64 == WATCH_IF.1.load(Ordering::SeqCst)
}

/// Which hits count from now on: `<reg>:<hex value>`, or all.
pub fn watch_if(ask: Option<&str>) -> Result<(), String> {
    let (reg, value) = match ask {
        Some(a) => if_of(a).ok_or_else(|| format!("bad if={a}: <register>:<hex value>"))?,
        None => (0, 0),
    };
    WATCH_IF.0.store(0, Ordering::SeqCst);
    WATCH_IF.1.store(value, Ordering::SeqCst);
    WATCH_IF.0.store(reg, Ordering::SeqCst);
    Ok(())
}

/// The memory each reported hit is written out with from now on.
pub fn watch_keep(asks: &[&str]) -> Result<(), String> {
    let mut kept = [0; 4];
    if asks.len() > kept.len() {
        return Err("at most 4 keep=".into());
    }
    for (k, ask) in kept.iter_mut().zip(asks) {
        *k = keep_of(ask).ok_or_else(|| format!("bad keep={ask}: [*]<register>:<bytes>"))?;
    }
    for (to, k) in WATCH_KEEP.iter().zip(kept) {
        to.store(k, Ordering::Relaxed);
    }
    Ok(())
}

/// The words of stack each caller's first hits are reported with from now on.
pub fn watch_stack(words: u32) {
    WATCH_STACK.store(words.min(WATCH_STACK_MOST), Ordering::Relaxed);
    for (k, n) in &WATCH_CALLERS {
        k.store(0, Ordering::Relaxed);
        n.store(0, Ordering::Relaxed);
    }
}

/// Counts a hit at `now` ms; whether its second now holds more than `limit` (0: never).
fn over_rate(second: &(AtomicU64, std::sync::atomic::AtomicU32), now: u64, limit: u32) -> bool {
    if now.saturating_sub(second.0.load(Ordering::Relaxed)) >= 1000 {
        second.0.store(now, Ordering::Relaxed);
        second.1.store(0, Ordering::Relaxed);
    }
    second.1.fetch_add(1, Ordering::Relaxed) + 1 > limit && limit != 0
}

/// Takes a slot's watch off every thread (a closed event takes those inherited from it along).
/// Only calls a signal handler may make. False: it was off already.
fn watch_slot_off(slot: usize) -> bool {
    if WATCH_ADDR[slot].swap(0, Ordering::SeqCst) == 0 {
        return false;
    }
    let n = WATCH_FDS_USED[slot].load(Ordering::SeqCst) as usize;
    for fd in &WATCH_FDS[slot][..n.min(WATCH_FDS_N)] {
        let fd = fd.swap(-1, Ordering::SeqCst);
        if fd >= 0 {
            unsafe { libc::close(fd) };
        }
    }
    WATCH_FDS_USED[slot].store(0, Ordering::SeqCst);
    true
}

/// The control command `watch off [<address>]`: how many watches went off.
pub fn watch_off(addr: Option<u64>) -> usize {
    (0..WATCH_ADDR.len()).filter(|&i| addr.is_none_or(|a| WATCH_ADDR[i].load(Ordering::SeqCst) == a) && watch_slot_off(i)).count()
}

/// (Read when a watch is armed, not in the signal handler.)
#[cfg(target_os = "linux")]
fn watch_limits() {
    let number = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok());
    if let Some(n) = number("DS_WATCH_MAX") {
        WATCH_MAX.store(n, Ordering::Relaxed);
    }
    if let Some(n) = number("DS_WATCH_RATE") {
        WATCH_RATE.store(n, Ordering::Relaxed);
    }
    if let Some(n) = number("DS_WATCH_STACK") {
        watch_stack(n);
    }
}

/// Arms the watchpoints on the calling thread and the threads it (and they) create. Call it
/// before any thread that may touch the addresses is started.
#[cfg(target_os = "linux")]
pub fn arm_watch(addrs: &[u64], on: WatchOn) -> Result<usize, String> {
    watch_limits();
    arm_watch_on(addrs, on, &[0])
}

/// `arm_watch` on a running process (the control command `watch`): every thread it has now
/// (`/proc/self/task`), and those they start later.
#[cfg(target_os = "linux")]
pub fn arm_watch_all(addrs: &[u64], on: WatchOn) -> Result<usize, String> {
    watch_limits();
    let tids: Vec<i32> = std::fs::read_dir("/proc/self/task").map_err(|e| e.to_string())?.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).collect();
    arm_watch_on(addrs, on, &tids)
}

#[cfg(target_os = "linux")]
fn arm_watch_on(addrs: &[u64], on: WatchOn, tids: &[i32]) -> Result<usize, String> {
    #[repr(C)]
    struct PerfEventAttr {
        kind: u32,
        size: u32,
        config: u64,
        sample_period: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events: u32,
        bp_type: u32,
        bp_addr: u64,
        bp_len: u64,
        branch_sample_type: u64,
        sample_regs_user: u64,
        sample_stack_user: u32,
        clockid: i32,
        sample_regs_intr: u64,
        aux_watermark: u32,
        sample_max_stack: u16,
        reserved2: u16,
        aux_sample_size: u32,
        reserved3: u32,
        sig_data: u64,
    }
    const PERF_TYPE_BREAKPOINT: u32 = 5;
    // inherit, exclude_kernel, exclude_hv, inherit_thread, remove_on_exec, sigtrap
    const FLAGS: u64 = (1 << 1) | (1 << 5) | (1 << 6) | (1 << 35) | (1 << 36) | (1 << 37);
    let mut n = 0;
    for &a in addrs.iter().take(4) {
        let free = |i: &usize| WATCH_ADDR[*i].load(Ordering::SeqCst) == 0 && WATCH_FDS_USED[*i].load(Ordering::SeqCst) == 0;
        let slot = (0..WATCH_ADDR.len()).find(free).ok_or("all 4 watches are in use (`watch off [<address>]`)")?;
        let (mut used, mut refused) = (0, None);
        let attr = PerfEventAttr {
            kind: PERF_TYPE_BREAKPOINT,
            size: std::mem::size_of::<PerfEventAttr>() as u32,
            config: 0,
            sample_period: 1,
            sample_type: 0,
            read_format: 0,
            flags: FLAGS,
            wakeup_events: 1,
            bp_type: on as u32,
            bp_addr: a,
            bp_len: 8,
            branch_sample_type: 0,
            sample_regs_user: 0,
            sample_stack_user: 0,
            clockid: 0,
            sample_regs_intr: 0,
            aux_watermark: 0,
            sample_max_stack: 0,
            reserved2: 0,
            aux_sample_size: 0,
            reserved3: 0,
            sig_data: a,
        };
        for &tid in tids.iter().take(WATCH_FDS_N) {
            let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, &attr as *const PerfEventAttr, tid, -1, -1, 8 /* FD_CLOEXEC */) };
            // (A thread that ended meanwhile: the others still armed.)
            if fd < 0 {
                refused = Some(std::io::Error::last_os_error());
            } else {
                WATCH_FDS[slot][used].store(fd as i32, Ordering::SeqCst);
                used += 1;
            }
        }
        if used == 0 {
            return Err(format!("perf_event_open for {a:#x}: {}", refused.map_or("no thread".into(), |e| e.to_string())));
        }
        WATCH_FDS_USED[slot].store(used as u32, Ordering::SeqCst);
        WATCH_SECOND[slot].1.store(0, Ordering::Relaxed);
        WATCH_ADDR[slot].store(a, Ordering::SeqCst);
        n += 1;
    }
    Ok(n)
}

#[cfg(not(target_os = "linux"))]
pub fn arm_watch(_addrs: &[u64], _on: WatchOn) -> Result<usize, String> {
    Err("watchpoints need Linux perf breakpoints".into())
}

/// A watchpoint hit (SIGTRAP from a perf breakpoint): reported; execution goes on.
/// (Not inlined into [`handler`]: every recovered fault would pay for this [`Line`], and a host
/// thread's signal stack may have only 8 KiB; see [`fatal`].)
#[inline(never)]
unsafe fn watch_hit(info: *mut libc::siginfo_t, context: *mut libc::c_void) -> bool {
    if unsafe { (*info).si_code } != TRAP_PERF {
        return false;
    }
    // (`siginfo_t`'s si_perf_data, behind si_addr: the event's sig_data, the watched address.)
    let watched = unsafe { *info.cast::<u64>().add(3) };
    let Some(slot) = WATCH_ADDR.iter().position(|a| a.load(Ordering::SeqCst) == watched) else {
        // Taken off with this hit on its way, or not armed on all threads yet.
        return true;
    };
    let g = unsafe { crate::platform::sys::gregs(context as *const libc::ucontext_t) };
    if !wanted(g) {
        return true;
    }
    let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
    let now = now.tv_sec as u64 * 1000 + now.tv_nsec as u64 / 1_000_000;
    if over_rate(&WATCH_SECOND[slot], now, WATCH_RATE.load(Ordering::Relaxed)) {
        if watch_slot_off(slot) {
            let mut line = Line { bytes: [0; 2048], used: 0 };
            line.text(b"WATCH off by itself: more than DS_WATCH_RATE hits in a second on ");
            line.hex(watched);
            line.text(b"\n");
            unsafe { line.write(libc::STDERR_FILENO) };
        }
        return true;
    }
    let hit = WATCH_HITS.fetch_add(1, Ordering::Relaxed);
    let rip = g[crate::platform::sys::REG_RIP] as u64;
    let mut line = Line { bytes: [0; 2048], used: 0 };
    line.text(b"WATCH hit by ");
    line.hex(rip);
    if let Some(mods) = MODULES.get() {
        if let Some((base, _, name)) = mods.iter().find(|(b, e, _)| rip >= *b && rip < *e) {
            line.text(b" ");
            line.text(name.as_bytes());
            line.text(b"+");
            line.hex(rip - base);
        }
    }
    line.text(b" on ");
    line.hex(watched);
    for a in WATCH_ADDR.iter().map(|a| a.load(Ordering::SeqCst)).filter(|&a| a != 0) {
        line.text(b"\n [");
        line.hex(a);
        line.text(b"]=");
        line.hex(unsafe { std::ptr::read_unaligned(a as *const u64) });
    }
    #[cfg(target_os = "linux")]
    {
        line.text(b"\n tid ");
        line.hex(unsafe { libc::gettid() } as u64);
    }
    line.text(b"\n");
    unsafe { report_context(&mut line, g) };
    line.text(b"\n");
    // The first hits are written as they come; all are kept in a ring the crash report ends
    // with (the last writes before a crash are the ones that matter).
    let slot = hit as usize % WATCH_RING_N;
    let n = line.used.min(WATCH_RING_BYTES);
    unsafe {
        let dst = (&raw mut WATCH_RING).cast::<u8>().add(slot * WATCH_RING_BYTES);
        std::ptr::copy_nonoverlapping(line.bytes.as_ptr(), dst, n);
    }
    WATCH_RING_LEN[slot].store(n as u32, Ordering::Release);
    if hit < WATCH_MAX.load(Ordering::Relaxed) {
        unsafe {
            line.write(libc::STDERR_FILENO);
            let fd = REPORT_FD.load(Ordering::Relaxed);
            if fd >= 0 {
                line.write(fd);
            }
        }
        #[cfg(target_os = "linux")]
        {
            for k in WATCH_KEEP.iter().map(|k| k.load(Ordering::Relaxed)).filter(|&k| k != 0) {
                let mut at = [g[KEEP_REGS[(k & 0xFF) as usize].1] as u64];
                if k >> 8 & 1 == 0 || own_words(at[0], &mut at) == 1 {
                    write_words(b"keep", at[0], (k >> 32) as usize);
                }
            }
            let words = WATCH_STACK.load(Ordering::Relaxed);
            if words != 0 && first_of_caller(&WATCH_CALLERS, caller_key(rip, g)) {
                write_words(b"stack", g[crate::platform::sys::REG_RSP] as u64, words as usize);
            }
        }
    }
    true
}

const WATCH_RING_N: usize = 24;
const WATCH_RING_BYTES: usize = 1024;
static mut WATCH_RING: [[u8; WATCH_RING_BYTES]; WATCH_RING_N] = [[0; WATCH_RING_BYTES]; WATCH_RING_N];
static WATCH_RING_LEN: [std::sync::atomic::AtomicU32; WATCH_RING_N] = [const { std::sync::atomic::AtomicU32::new(0) }; WATCH_RING_N];

/// The ring of the last watchpoint hits, oldest first, to `fd`.
unsafe fn dump_watch_ring(fd: i32) {
    let hits = WATCH_HITS.load(Ordering::Relaxed) as usize;
    if hits == 0 {
        return;
    }
    let mut head = Line { bytes: [0; 2048], used: 0 };
    head.text(b"last watchpoint hits (of ");
    head.hex(hits as u64);
    head.text(b"):\n");
    unsafe { head.write(fd) };
    let first = hits.saturating_sub(WATCH_RING_N);
    for h in first..hits {
        let slot = h % WATCH_RING_N;
        let n = WATCH_RING_LEN[slot].load(Ordering::Acquire) as usize;
        unsafe {
            let src = (&raw const WATCH_RING).cast::<u8>().add(slot * WATCH_RING_BYTES);
            libc::write(fd, src as *const libc::c_void, n);
        }
    }
}

unsafe extern "C" fn handler(signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
    // POSIX permits saving/restoring errno in a handler. Host FS remains installed, so this
    // libc TLS slot is valid even when the interrupted code is a guest instruction.
    let errno = unsafe { crate::platform::sys::errno() };
    let saved_errno = unsafe { *errno };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
    if crate::platform::sys::is_access_fault(signal) && !info.is_null() && !context.is_null() {
        let uc = context.cast::<libc::ucontext_t>();
        let esr = unsafe { (*(*uc).uc_mcontext).__es.__esr };
        // Darwin can report a translation fault for a page it protected.
        // Alignment faults still belong to the translator's recovery path.
        if unsafe { crate::platform::sys::page_error(uc) } & 2 != 0 && esr & 0x3f != 0x21
            && crate::platform::write_watch::fault({ let a = unsafe { (*info).si_addr() } as u64; ::platform::guestspace::guest_of(a).unwrap_or(a) })
        {
            RECOVERED.fetch_add(1, Ordering::Relaxed);
            unsafe { *errno = saved_errno };
            return;
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if signal == libc::SIGTRAP && !context.is_null() && unsafe { watch_macos::hit(context) } {
        unsafe { *errno = saved_errno };
        return;
    }
    // Translated code (native arm64): an unaligned ordered access, done and fixed.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if !context.is_null() && unsafe { crate::native::fix_fault(signal, context) } {
        unsafe { *errno = saved_errno };
        return;
    }
    if signal == libc::SIGTRAP && !context.is_null() && !info.is_null() && unsafe { watch_hit(info, context) } {
        unsafe { *errno = saved_errno };
        return;
    }
    if signal == libc::SIGTRAP && !context.is_null() && unsafe { trap_hit(context) } {
        unsafe { *errno = saved_errno };
        return;
    }
    if crate::platform::sys::is_access_fault(signal) && !info.is_null() && !context.is_null() {
        let uc = unsafe { &*(context as *const libc::ucontext_t) };
        let error = unsafe { crate::platform::sys::page_error(uc) };
        // (The page states are by guest address: a relocated window's fault is at its host one.)
        let at = unsafe { (*info).si_addr() } as u64;
        let at = ::platform::guestspace::guest_of(at).unwrap_or(at);
        // An armed page (`hosted`, Linux page arming): a data access (an armed page never
        // touched yet faults as not present, so the present bit is not asked for).
        if error & (16 | 32 | 64) == 0
            && crate::hosted::linux_fault(at, error & 2 != 0, unsafe { crate::platform::sys::gregs(uc)[crate::platform::sys::REG_RIP] } as u64)
        {
            unsafe {
                *errno = saved_errno;
            }
            return;
        }
        if error & (2 | 16 | 32 | 64) == 2
            && crate::gpu::resident::linux_write_fault(at)
        {
            DIRECT.fetch_add(1, Ordering::Relaxed);
            RECOVERED.fetch_add(1, Ordering::Relaxed);
            unsafe {
                *errno = saved_errno;
            }
            return;
        }
    }
    if crate::platform::sys::is_access_fault(signal) && !info.is_null() && !context.is_null() {
        let uc = unsafe { &*(context as *const libc::ucontext_t) };
        let error = unsafe { crate::platform::sys::page_error(uc) };
        if error & (16 | 32 | 64) == 0
            && unsafe {
                recover(
                    (*info).si_addr() as u64,
                    error & 2 != 0,
                    uc,
                )
            }
        {
            crate::hosted::refused_done();
            unsafe {
                *errno = saved_errno;
            }
            return;
        }
    }
    // (An assertion of the title's, `int 41h` in GTA VI: who wrote what it found wrong.)
    if signal == libc::SIGTRAP && !context.is_null() && crate::gpu::writehist::on() {
        let uc = unsafe { &*(context as *const libc::ucontext_t) };
        let g = unsafe { crate::platform::sys::gregs(uc) };
        let rip = g[crate::platform::sys::REG_RIP as usize] as u64;
        if MODULES.get().is_some_and(|m| m.iter().any(|(base, end, _)| (*base..*end).contains(&rip))) {
            unsafe { ask(g[crate::platform::sys::REG_RDI as usize] as u64, false, true, uc) };
        }
    }
    unsafe { fatal(signal, info, context) }
}

/// The report of a signal nothing recovers from; ends the process. (Apart from `handler`, whose
/// frame every recovered fault pays for: a host thread's signal stack may have 8 KiB, of which the
/// kernel's own frame takes up to 3.5, and one [`Line`] is 2.)
#[inline(never)]
unsafe fn fatal(signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) -> ! {
    let mut line = Line {
        bytes: [0; 2048],
        used: 0,
    };
    unsafe {
        dump_watch_ring(libc::STDERR_FILENO);
        let fd = REPORT_FD.load(Ordering::Relaxed);
        if fd >= 0 {
            dump_watch_ring(fd);
        }
    }
    line.text(b"FATAL Linux signal ");
    line.hex(signal as u64);
    let uc = unsafe { &*(context as *const libc::ucontext_t) };
    let g = unsafe { crate::platform::sys::gregs(uc) };
    let rip = g[crate::platform::sys::REG_RIP as usize] as u64;
    line.text(b" rip=");
    line.hex(rip);
    if let Some(mods) = MODULES.get() {
        for (base, end, name) in mods {
            if rip >= *base && rip < *end {
                line.text(b" ");
                line.text(name.as_bytes());
                line.text(b"+");
                line.hex(rip - base);
                break;
            }
        }
    }
    // (macOS: the host library and symbol at rip, as no system crash report is written once
    // this handler ends the process. dladdr is not async-signal-safe; the process ends here.)
    #[cfg(target_os = "macos")]
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(rip as *const libc::c_void, &mut info) != 0 {
            line.text(b" host ");
            if !info.dli_fname.is_null() {
                line.text(std::ffi::CStr::from_ptr(info.dli_fname).to_bytes());
            }
            line.text(b"+");
            line.hex(rip.wrapping_sub(info.dli_fbase as u64));
            if !info.dli_sname.is_null() {
                line.text(b" ");
                line.text(std::ffi::CStr::from_ptr(info.dli_sname).to_bytes());
                line.text(b"+");
                line.hex(rip.wrapping_sub(info.dli_saddr as u64));
            }
        }
    }
    line.text(b" address=");
    line.hex(unsafe { (*info).si_addr() } as u64);
    line.text(b" code=");
    line.hex(unsafe { (*info).si_code } as u64);
    for (name, reg) in [
        (b"\nrsp=".as_slice(), crate::platform::sys::REG_RSP),
        (b" rbp=", crate::platform::sys::REG_RBP),
        (b" rax=", crate::platform::sys::REG_RAX),
        (b" rbx=", crate::platform::sys::REG_RBX),
        (b" rcx=", crate::platform::sys::REG_RCX),
        (b" rdx=", crate::platform::sys::REG_RDX),
        (b"\nrdi=", crate::platform::sys::REG_RDI),
        (b" rsi=", crate::platform::sys::REG_RSI),
        (b" r8=", crate::platform::sys::REG_R8),
        (b" r9=", crate::platform::sys::REG_R9),
        (b"\nr10=", crate::platform::sys::REG_R10),
        (b" r11=", crate::platform::sys::REG_R11),
        (b" r12=", crate::platform::sys::REG_R12),
        (b" r13=", crate::platform::sys::REG_R13),
        (b" r14=", crate::platform::sys::REG_R14),
        (b" r15=", crate::platform::sys::REG_R15),
        (b"\neflags=", crate::platform::sys::REG_EFL),
    ] {
        line.text(name);
        line.hex(g[reg as usize] as u64);
    }
    line.text(b" page_error=");
    line.hex(unsafe { crate::platform::sys::page_error(uc) });
    line.text(b"\nstack words (rsp):");
    let mut words = [0u64; 24];
    let rsp = g[crate::platform::sys::REG_RSP] as u64;
    let mut n = unsafe { crate::platform::sys::read_memory(rsp, words.as_mut_ptr().cast(), std::mem::size_of_val(&words)) };
    // (The checked read can be refused (Linux: process_vm_readv on the process itself under a
    // strict ptrace policy). The faulting thread's stack is mapped: read its words directly,
    // up to the end of rsp's page and the next one if the stack runs on past it.)
    // (Linux only: the kernel's read is never refused elsewhere, so a failure means rsp is no
    // address, as on a host thread that runs no guest code; reading it faults in this handler.)
    if cfg!(target_os = "linux") && n <= 0 && rsp != 0 && rsp % 8 == 0 {
        let page_end = (rsp | 0xFFF) + 1;
        let avail = ((page_end - rsp) as usize).min(std::mem::size_of_val(&words));
        unsafe { std::ptr::copy_nonoverlapping(rsp as *const u8, words.as_mut_ptr().cast::<u8>(), avail) };
        n = avail as isize;
    }
    for word in words.iter().take(n.max(0) as usize / 8) {
        line.text(b" ");
        line.hex(*word);
    }
    // The return addresses up the frame-pointer chain (guest code keeps frame pointers): each
    // frame above the last and within 8 MiB of rsp, so a broken chain ends the walk.
    line.text(b"\nframes (rbp chain):");
    let mut fp = g[crate::platform::sys::REG_RBP] as u64;
    for _ in 0..16 {
        if fp < rsp || fp >= rsp + (8 << 20) || fp % 8 != 0 {
            break;
        }
        let (next, ret) = unsafe { (*(fp as *const u64), *((fp + 8) as *const u64)) };
        line.text(b" ");
        line.hex(ret);
        if next <= fp {
            break;
        }
        fp = next;
    }
    line.text(b"\n");
    // (macOS: the stack words that are host code addresses, by library and symbol: a
    // backtrace of sorts for crashes inside MoltenVK and the system libraries.)
    #[cfg(target_os = "macos")]
    unsafe {
        for word in words.iter().take(n.max(0) as usize / 8) {
            let mut info: libc::Dl_info = std::mem::zeroed();
            if *word < 0x1_0000_0000 || libc::dladdr(*word as *const libc::c_void, &mut info) == 0 || info.dli_sname.is_null() {
                continue;
            }
            line.text(b"  ");
            line.hex(*word);
            line.text(b" ");
            if !info.dli_fname.is_null() {
                let name = std::ffi::CStr::from_ptr(info.dli_fname).to_bytes();
                line.text(name.rsplit(|b| *b == b'/').next().unwrap_or(name));
            }
            line.text(b" ");
            line.text(std::ffi::CStr::from_ptr(info.dli_sname).to_bytes());
            line.text(b"+");
            line.hex(*word - info.dli_saddr as u64);
            line.text(b"\n");
        }
    }
    unsafe {
        line.write(libc::STDERR_FILENO);
        let fd = REPORT_FD.load(Ordering::Relaxed);
        if fd >= 0 {
            line.write(fd);
        }
        report::fatal(rip, g[crate::platform::sys::REG_RSI as usize] as u64, &words[..n.max(0) as usize / 8], fd);
        crate::log::flush_at_crash();
        libc::_exit(128 + signal);
    }
}

/// Install once, before spawning guest threads. fd must remain open for the process lifetime.
pub fn install(fd: i32) -> std::io::Result<()> {
    REPORT_FD.store(fd, Ordering::Relaxed);
    ensure_installed()?;
    // (`asked_to_end`'s deadline; an ignored one is inherited.)
    unsafe { libc::signal(libc::SIGALRM, libc::SIG_DFL) };
    for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        if unsafe { libc::sigaction(signal, std::ptr::null(), &mut action) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // (Ignored, as under nohup, or another's already: left so.)
        if action.sa_sigaction != libc::SIG_DFL {
            continue;
        }
        action.sa_sigaction = asked_to_end as *const () as usize;
        action.sa_flags = libc::SA_ONSTACK | libc::SA_RESTART | libc::SA_RESETHAND;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };
        if unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// How long a quit asked for from outside may take before SIGALRM's default action ends the
/// process: more than the 10 s `quit::wait_for_saves` waits at most.
const QUIT_SECONDS: u32 = if cfg!(test) { 1 } else { 30 };

/// The main loop runs and looks at `quit::REQUESTED`.
static LOOP_RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn main_loop_runs() {
    LOOP_RUNS.store(true, Ordering::SeqCst);
}

/// A polite end from outside (SIGTERM: a desktop logout, the launcher or a task manager; SIGINT;
/// SIGHUP). It is no compile's doing. With the main loop running it is the player's quit, saves
/// waited for; before that, and at a second one, the process ends at once as by default.
///
/// SDL turns SIGTERM and SIGINT into a window close, but only while nobody else handles them,
/// from its start on and with a window: this one is there first, so it must quit as cleanly.
extern "C" fn asked_to_end(signal: i32) {
    let errno = unsafe { crate::platform::sys::errno() };
    let saved = unsafe { *errno };
    end_compiles_asked();
    if LOOP_RUNS.load(Ordering::SeqCst) {
        crate::quit::REQUESTED.store(true, Ordering::SeqCst);
        // (A main thread that is stuck takes no quit up: a hung run ended by `timeout` would stay,
        // and keep the GPU's lock.)
        unsafe { libc::alarm(QUIT_SECONDS) };
    } else {
        // (SA_RESETHAND: the default action is back; it comes as this handler returns.)
        unsafe { libc::raise(signal) };
    }
    unsafe { *errno = saved };
}

pub fn ensure_installed() -> std::io::Result<()> {
    static INSTALLED: OnceLock<Result<(), i32>> = OnceLock::new();
    match INSTALLED
        .get_or_init(|| install_inner().map_err(|e| e.raw_os_error().unwrap_or(libc::EIO)))
    {
        Ok(()) => Ok(()),
        Err(e) => Err(std::io::Error::from_raw_os_error(*e)),
    }
}
fn install_inner() -> std::io::Result<()> {
    start_service()?;
    for signal in [
        libc::SIGSEGV,
        libc::SIGILL,
        libc::SIGBUS,
        libc::SIGFPE,
        libc::SIGTRAP,
    ] {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = handler as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };
        if unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_watch_over_its_rate_is_told_apart() {
        let second = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU32::new(0));
        assert!((0..2000).all(|i| !super::over_rate(&second, 5000 + i / 3, 2000)));
        assert!(super::over_rate(&second, 5999, 2000));
        // (A new second counts from the start; no limit at 0.)
        assert!(!super::over_rate(&second, 6000, 2000));
        assert!((0..10_000).all(|_| !super::over_rate(&second, 6001, 0)));
    }

    /// A hit's stack ends where the memory ends, and each caller gets its first few only.
    #[cfg(target_os = "linux")]
    #[test]
    #[cfg(target_os = "linux")]
    fn what_a_hit_keeps_is_read_as_asked() {
        use super::*;
        let place = |r: &str| KEEP_REGS.iter().position(|k| k.0 == r).unwrap() as u64;
        assert_eq!(keep_of("r12:16"), Some(2 << 32 | place("r12")));
        assert_eq!(keep_of("*rdi:1020"), Some(128 << 32 | 1 << 8 | place("rdi")));
        for bad in ["r12", "r16:8", "r12:0", "*:8", "r12:x"] {
            assert_eq!(keep_of(bad), None, "{bad}");
        }
        assert_eq!(if_of("rax:0x10"), Some((place("rax") + 1, 16)));
        assert_eq!((if_of("rax"), if_of("eax:1"), if_of("rax:zz")), (None, None, None));
        assert!(watch_keep(&["r12:8", "nonsense"]).is_err());
        assert!(WATCH_KEEP.iter().all(|k| k.load(Ordering::Relaxed) == 0), "a refused list changes nothing");
    }

    #[test]
    #[cfg(target_os = "linux")] // (`own_words` is Linux's.)
    fn a_hits_stack_stops_at_the_stacks_end_and_comes_a_few_times_a_caller() {
        use super::*;
        unsafe {
            let at = libc::mmap(std::ptr::null_mut(), 0x3000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) as u64;
            assert_eq!(libc::munmap((at + 0x2000) as *mut _, 0x1000), 0);
            (0..0x400u64).for_each(|i| *((at + 8 * i) as *mut u64) = i);
            let mut out = [u64::MAX; 0x300];
            assert_eq!(own_words(at + 0xFC0, &mut out), 0x208, "over a page's end, up to the last word there is");
            assert!(out[..0x208].iter().enumerate().all(|(i, &w)| w == 0x1F8 + i as u64));
            assert_eq!(own_words(at + 0x2000, &mut out), 0);
            libc::munmap(at as *mut _, 0x2000);
        }
        let callers: Callers = [const { (AtomicU64::new(0), std::sync::atomic::AtomicU32::new(0)) }; 64];
        for key in 1..=64 {
            assert_eq!((0..9).filter(|_| first_of_caller(&callers, key)).count(), STACKS_A_CALLER as usize);
        }
        assert!(!first_of_caller(&callers, 65), "the table is full");
    }

    /// The real thing where the kernel lets us (a container may refuse perf events).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_flooded_watch_goes_off_and_its_slot_is_free_again() {
        use super::*;
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        extern "C" fn on_trap(_: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
            if !wanted(unsafe { crate::platform::sys::gregs(context as *const libc::ucontext_t) }) {
                return;
            }
            SEEN.fetch_add(1, Ordering::Relaxed);
            let watched = unsafe { *info.cast::<u64>().add(3) };
            let Some(slot) = WATCH_ADDR.iter().position(|a| a.load(Ordering::SeqCst) == watched) else { return };
            if over_rate(&WATCH_SECOND[slot], 1, 100) {
                watch_slot_off(slot);
            }
        }
        let word = AtomicU64::new(0);
        let at = &word as *const AtomicU64 as u64;
        let handler: extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void) = on_trap;
        let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
        unsafe {
            let mut act: libc::sigaction = std::mem::zeroed();
            act.sa_sigaction = handler as usize;
            act.sa_flags = libc::SA_SIGINFO;
            libc::sigaction(libc::SIGTRAP, &act, &mut old);
        }
        let tid = unsafe { libc::gettid() };
        match arm_watch_on(&[at], WatchOn::Write, &[tid]) {
            Err(e) => eprintln!("not tested, no perf events here: {e}"),
            Ok(n) => {
                assert_eq!(n, 1);
                (0..5000).for_each(|i| word.store(i, Ordering::SeqCst));
                assert_eq!(SEEN.load(Ordering::Relaxed), 101, "off at the first hit over the limit");
                assert_eq!(watch_off(Some(at)), 0);
                assert_eq!(arm_watch_on(&[at], WatchOn::Write, &[tid]), Ok(1), "the slot is free again");
                assert_eq!(watch_off(Some(at)), 1);
                // An instruction: once for each time it is reached, and the program goes on.
                #[inline(never)]
                extern "C" fn reached(x: u64) -> u64 {
                    std::hint::black_box(x) + 1
                }
                let code = reached as extern "C" fn(u64) -> u64 as usize as u64;
                SEEN.store(0, Ordering::Relaxed);
                assert_eq!(arm_watch_on(&[code], WatchOn::Run, &[tid]), Ok(1));
                assert_eq!((0..5).map(|i| std::hint::black_box(reached)(i)).sum::<u64>(), 15);
                assert_eq!(watch_off(Some(code)), 1);
                assert_eq!(reached(1), 2);
                assert_eq!(SEEN.load(Ordering::Relaxed), 5);
                // Only the calls handed this one value count.
                SEEN.store(0, Ordering::Relaxed);
                watch_if(Some("rdi:3")).unwrap();
                assert_eq!(arm_watch_on(&[code], WatchOn::Run, &[tid]), Ok(1));
                assert_eq!((0..5).map(|i| std::hint::black_box(reached)(i)).sum::<u64>(), 15);
                assert_eq!(watch_off(Some(code)), 1);
                watch_if(None).unwrap();
                assert_eq!(SEEN.load(Ordering::Relaxed), 1);
            }
        }
        unsafe { libc::sigaction(libc::SIGTRAP, &old, std::ptr::null_mut()) };
    }

    // (Linux: fault-based tracking; Rosetta 2 cannot resume an emulated faulting store.)
    #[cfg(target_os = "linux")]
    #[test]
    fn direct_resident_write_recovery() {
        if std::env::var_os("PRISM5_DIRECT_TEST").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "platform::signals::tests::direct_resident_write_recovery",
                    "--nocapture",
                ])
                .env("PRISM5_DIRECT_TEST", "1")
                .env("DS_SECTIONS", "1")
                .env("DS_RESIDENT", "0").env("DS_LINUX_WRITE_WATCH", "mprotect").env("DS_LINUX_VOLATILE_BACKOFF", "0")
                .env_remove("DS_LINUX_DIRECT_FAULT")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "platform::signals::tests::direct_resident_write_recovery", "--nocapture"])
                .env("PRISM5_DIRECT_TEST", "readonly").env("DS_SECTIONS", "1").env("DS_RESIDENT", "0").env("DS_LINUX_WRITE_WATCH", "mprotect").env("DS_LINUX_VOLATILE_BACKOFF", "0")
                .env_remove("DS_LINUX_DIRECT_FAULT").output().unwrap();
            assert_eq!(out.status.code(), Some(139), "guest read-only protection must remain fatal: {}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        use crate::gpu::resident as r;
        use crate::platform::os::*;
        crate::mem::reserve_guest_range().unwrap();
        crate::gpu::resident::init_linux_faults();
        let _stack = super::SignalStack::new().unwrap();
        super::ensure_installed().unwrap();
        let a =
            unsafe { VirtualAlloc(0x1700000000usize as _, 4096 * 8, MEM_COMMIT, PAGE_READWRITE) }
                as u64;
        assert_ne!(a, 0);
        let mut written = Vec::new();
        r::take_written(a, 4096 * 8, &mut written).unwrap();
        assert_eq!(written.len(), 8);
        // Concurrent faults can legitimately collide on LINUX_REMAP's reader CAS
        // and recover through the service. Require exact direct coverage in a serial
        // pass, then exact total recovery in the concurrent pass (including FPU/SIMD).
        for concurrent in [false, true] {
            let before = super::DIRECT.load(super::Ordering::Relaxed);
            let recovered = super::RECOVERED.load(super::Ordering::Relaxed);
            std::thread::scope(|scope| {
                for i in 0..8u64 {
                    let task = scope.spawn(move || unsafe {
                        let original = crate::platform::fpu::controls();
                        let guest = crate::platform::fpu::Controls { x87: 0x077f, mxcsr: 0xbfc0 };
                        crate::platform::fpu::set(guest);
                        let input = [0x12345678abcdef01u64, 0x7ff80000feedface];
                        let mut output = [0u64; 2];
                        // The fault interrupts a live SIMD value. Neither the direct handler nor
                        // the kernel's sigreturn may replace guest controls or registers.
                        std::arch::asm!("movdqu xmm0, [{src}]", "mov [{dst}], {value}", "movdqu [{out}], xmm0",
                            src = in(reg) input.as_ptr(), dst = in(reg) a + i * 4096,
                            value = in(reg) 100 + i, out = in(reg) output.as_mut_ptr(),
                            out("xmm0") _, options(nostack));
                        let restored = crate::platform::fpu::controls();
                        crate::platform::fpu::set(original);
                        assert_eq!(restored, guest);
                        assert_eq!(input, output);
                    });
                    if !concurrent { task.join().unwrap(); }
                }
            });
            let direct = super::DIRECT.load(super::Ordering::Relaxed) - before;
            if !concurrent { assert_eq!(direct, 8); }
            assert!(direct <= 8);
            assert_eq!(super::RECOVERED.load(super::Ordering::Relaxed) - recovered, 8);
            written.clear();
            r::take_written(a, 4096 * 8, &mut written).unwrap();
            assert_eq!(written.len(), 8);
        }
        // A kernel read into protected memory must be announced; it does not deliver SIGSEGV.
        r::host_write_begin(a, 4096);
        let fd = unsafe { libc::memfd_create(c"fault-test".as_ptr(), 0) };
        assert!(fd >= 0);
        let word = 777u64;
        assert_eq!(
            unsafe { libc::write(fd, (&word as *const u64).cast(), 8) },
            8
        );
        assert_eq!(unsafe { libc::pread(fd, a as _, 8, 0) }, 8);
        unsafe {
            libc::close(fd);
        }
        r::host_write_end(a, 4096);
        assert_eq!(unsafe { *(a as *const u64) }, 777);
        let guard = r::remap_guard();
        let mut old = 0;
        let readonly = std::env::var("PRISM5_DIRECT_TEST").ok().as_deref() == Some("readonly");
        let protection = if readonly { PAGE_READONLY } else { PAGE_READWRITE };
        assert_ne!(
            unsafe { VirtualProtect(a as _, 4096 * 8, protection, &mut old) },
            0
        );
        r::remapped(a, 4096 * 8);
        drop(guard);
        if readonly {
            unsafe { std::ptr::write_volatile(a as *mut u64, 123); }
            panic!("write to a guest read-only page returned");
        }
        unsafe {
            VirtualFree(a as _, 0, MEM_RELEASE);
        }
    }

    /// A real four-byte access crossing into a reservation must not manufacture a mapping.
    /// Temporary section holes are covered separately by readers_survive_section_split_races.
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn reserved_boundary_access_is_not_a_lazy_commit() {
        if let Ok(kind) = std::env::var("PRISM5_RESERVED_FAULT_TEST") {
            use crate::platform::os::*;
            crate::hle::kernel::time::init();
            let _stack = super::SignalStack::new().unwrap();
            super::install(-1).unwrap();
            unsafe {
                let memory = VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE, PAGE_NOACCESS);
                assert!(!memory.is_null());
                assert_eq!(VirtualAlloc(memory, 4096, MEM_COMMIT, PAGE_READWRITE), memory);
                let second = (memory as *mut u8).add(4096);
                if kind.starts_with("decommitted") {
                    assert_eq!(VirtualAlloc(second.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), second.cast());
                    std::ptr::write_bytes(second, 0xab, 4096);
                    assert_ne!(VirtualFree(second.cast(), 4096, MEM_DECOMMIT), 0);
                }
                assert!(!mapping_allows(second as usize, false));
                assert!(!mapping_allows(second as usize, true));
                // Use assembly: Rust's aligned volatile load/store cannot express the
                // unaligned, cross-page mov that triggered the tour failure.
                let source = second.sub(2);
                if kind.ends_with("write") {
                    std::arch::asm!("mov dword ptr [{p}], 0x12345678", p = in(reg) source, options(nostack));
                } else {
                    std::arch::asm!("mov eax, dword ptr [{p}]", p = in(reg) source, out("eax") _, options(nostack));
                }
            }
            panic!("reserved boundary access unexpectedly returned");
        }
        for kind in ["reserved-read", "reserved-write", "decommitted-read", "decommitted-write"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "platform::signals::tests::reserved_boundary_access_is_not_a_lazy_commit", "--nocapture"])
                .env("PRISM5_RESERVED_FAULT_TEST", kind)
                .output().unwrap();
            let report = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(128 + libc::SIGSEGV), "{kind}: {report}");
            assert!(report.contains("state 0x2000"), "{kind}: {report}");
            assert!(report.contains("guest VMA None"), "{kind}: {report}");
            assert!(report.contains("FATAL Linux signal"), "{kind}: {report}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn synchronous_fault_report() {
        if let Ok(kind) = std::env::var("PRISM5_SIGNAL_TEST") {
            let _stack = super::SignalStack::new().unwrap();
            super::install(-1).unwrap();
            super::super::tls::set(0, 123);
            unsafe {
                match kind.as_str() {
                    "ill" => std::arch::asm!("ud2", options(noreturn)),
                    "trap" => std::arch::asm!("int3"),
                    "fpe" => {
                        std::arch::asm!("xor edx, edx", "mov eax, 1", "xor ecx, ecx", "div ecx", out("rax") _, out("rdx") _, out("rcx") _)
                    }
                    "bus" => {
                        use std::os::fd::{AsRawFd, FromRawFd};
                        let fd = libc::memfd_create(
                            c"prism5-sigbus-test".as_ptr(),
                            libc::MFD_CLOEXEC,
                        );
                        assert!(fd >= 0);
                        let fd = std::os::fd::OwnedFd::from_raw_fd(fd);
                        let memory = super::vm::Reservation::new_at(0, super::vm::PAGE).unwrap();
                        memory
                            .replace(
                                0,
                                super::vm::PAGE,
                                super::vm::READ,
                                Some((fd.as_raw_fd(), 0)),
                            )
                            .unwrap();
                        // Mapping beyond EOF raises SIGBUS even though the VMA is readable.
                        std::ptr::read_volatile(memory.base() as *const u64);
                    }
                    "segv" => {
                        let memory = super::vm::Reservation::new_at(0, super::vm::PAGE).unwrap();
                        std::ptr::write_volatile(memory.base() as *mut u64, 1);
                    }
                    _ => unreachable!(),
                }
            }
            panic!("fault did not terminate child");
        }
        for (kind, signal) in [
            ("ill", libc::SIGILL),
            ("trap", libc::SIGTRAP),
            ("fpe", libc::SIGFPE),
            ("segv", libc::SIGSEGV),
            ("bus", libc::SIGBUS),
        ] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "platform::signals::tests::synchronous_fault_report",
                    "--nocapture",
                ])
                .env("PRISM5_SIGNAL_TEST", kind)
                .output()
                .unwrap();
            assert_eq!(
                out.status.code(),
                Some(128 + signal),
                "{kind}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(String::from_utf8_lossy(&out.stderr).contains("FATAL Linux signal"));
        }
    }
}

use std::sync::atomic::AtomicU64;
static REQUEST_FD: AtomicI32 = AtomicI32::new(-1);
static SERVICE_TID: AtomicI32 = AtomicI32::new(0);
pub static RECOVERED: AtomicU64 = AtomicU64::new(0);
struct Request {
    address: u64,
    write: bool,
    /// Stopped by a trap of its own (an assertion of the title's): nothing to recover, `address`
    /// is what its first argument points to.
    trap: bool,
    rip: u64,
    pointers: [u64; 4], // rbx (stream object), rsi, rdi, rsp
    others: [u64; 12],  // `fault_report::OTHERS`
    done: AtomicI32,
}

// Only raw syscalls, fixed stack storage and lock-free atomics run in signal context.
unsafe fn recover(address: u64, write: bool, context: &libc::ucontext_t) -> bool {
    // (Relocated guest memory is never at its own address (`platform::guestspace`): an access
    // there the translator could not patch is fatal, not a page to commit and retry forever.)
    if ::platform::guestspace::relocated(address) {
        return false;
    }
    // (A fault in the base view is one at the guest address it serves: the services' records
    // are by guest address.)
    let address = ::platform::guestspace::guest_of(address).unwrap_or(address);
    unsafe { ask(address, write, false, context) }
}

/// The fault service gave no answer: says so and ends the process. (Apart for its [`Line`], as `fatal`.)
#[inline(never)]
unsafe fn timed_out(address: u64, rip: u64, write: bool) -> ! {
    let mut line = Line {
        bytes: [0; 2048],
        used: 0,
    };
    line.text(b"FATAL Linux fault recovery timed out (30s) address=");
    line.hex(address);
    line.text(b" rip=");
    line.hex(rip);
    line.text(b" write=");
    line.hex(write as u64);
    line.text(b" tid=");
    line.hex(unsafe { (crate::platform::sys::gettid() as i64) } as u64);
    line.text(b"\n");
    unsafe {
        line.write(libc::STDERR_FILENO);
        let fd = REPORT_FD.load(Ordering::Relaxed);
        if fd >= 0 {
            line.write(fd);
        }
        libc::_exit(126)
    }
}

/// Has the fault service answer for a thread stopped at `address`, and waits for it.
unsafe fn ask(address: u64, write: bool, trap: bool, context: &libc::ucontext_t) -> bool {
    let registers = unsafe { crate::platform::sys::gregs(context) };
    let rip = registers[crate::platform::sys::REG_RIP as usize] as u64;
    let fd = REQUEST_FD.load(Ordering::Acquire);
    if fd < 0
        || unsafe { (crate::platform::sys::gettid() as i64) } as i32 == SERVICE_TID.load(Ordering::Relaxed)
    {
        return false;
    }
    let request = Request {
        address,
        write,
        trap,
        rip,
        pointers: [crate::platform::sys::REG_RBX, crate::platform::sys::REG_RSI, crate::platform::sys::REG_RDI, crate::platform::sys::REG_RSP]
            .map(|r| registers[r as usize] as u64),
        others: {
            use crate::platform::sys as r;
            [r::REG_RAX, r::REG_RCX, r::REG_RDX, r::REG_RBP, r::REG_R8, r::REG_R9, r::REG_R10, r::REG_R11, r::REG_R12, r::REG_R13, r::REG_R14, r::REG_R15].map(|x| registers[x as usize] as u64)
        },
        done: AtomicI32::new(0),
    };
    let pointer = &request as *const Request as usize;
    if unsafe {
        libc::write(
            fd,
            (&pointer as *const usize).cast(),
            std::mem::size_of::<usize>(),
        )
    } != std::mem::size_of::<usize>() as isize
    {
        return false;
    }
    while request.done.load(Ordering::Acquire) == 0 {
        let timeout = libc::timespec {
            tv_sec: 30,
            tv_nsec: 0,
        };
        let result = unsafe { crate::platform::sys::futex_wait(request.done.as_ptr().cast(), 0, Some(&timeout)) };
        if result == -1
            && unsafe { *crate::platform::sys::errno() } == libc::ETIMEDOUT
            && request.done.load(Ordering::Acquire) == 0
        {
            // Never abandon a live request: its address is on this signal stack. Terminate
            // while it remains valid if recovery deadlocks or the GPU stops responding.
            unsafe { timed_out(address, rip, write) }
        }
    }
    request.done.load(Ordering::Acquire) == 1
}
fn answer(pointer: usize) {
    let r = unsafe { &*(pointer as *const Request) };
    if r.trap {
        crate::error!("the title stopped itself at {}: its first argument is {:#x}", crate::loader::describe_addr(r.rip), r.address);
        fault_report::unrecovered(r.address, r.rip, r.pointers);
        fault_report::written(r.address, r.pointers, r.others);
        crate::log::flush();
        let done = r.done.as_ptr();
        r.done.store(2, Ordering::Release);
        unsafe { crate::platform::sys::futex_wake(done.cast(), false) }
        return;
    }
    crate::gpu::resident::FAULT_RIP.with(|v| v.set(r.rip));
    // (A held page: the access runs again once its words are back, whatever else it meets then.)
    if crate::hosted::wait_released(r.address, r.write, r.rip) {
        RECOVERED.fetch_add(1, Ordering::Relaxed);
        let done = r.done.as_ptr();
        r.done.store(1, Ordering::Release);
        unsafe { crate::platform::sys::futex_wake(done.cast(), false) }
        return;
    }
    let generation = crate::sections::split_generation();
    let split = crate::sections::wait_split(r.address);
    let resident = crate::gpu::resident::on_fault(r.address, r.write);
    let tracked = r.write && crate::gpu::track::on_write_fault(r.address);
    // (An armed page whose fault the handler could not answer during a remap.)
    let armed = !(split || resident || tracked) && crate::hosted::service_fault(r.address, r.write, r.rip);
    let tracked = tracked || armed;
    // Run after the renderer has disarmed its page, preserving both dirty records.
    let watched = r.write && super::os::write_watch_fault(r.address as usize);
    let remapped = !(split || resident || tracked || watched)
        && super::os::mapping_allows(r.address as usize, r.write);
    // Another split can start after wait_split returned false and make the subsequent
    // mapping query see a placeholder. A completed split's generation also covers the case
    // where both its beginning and end fell between the checks. Retry against the new mapping.
    let split_race = generation != crate::sections::split_generation();
    let handled = split || resident || tracked || watched || remapped || split_race;
    if handled {
        let n = RECOVERED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n % 10000 == 0 {
            crate::info!(
                "Linux recovered fault #{n}: {:#x} write={} rip={:#x} split={split} resident={resident} tracked={tracked} write_watch={watched} remapped={remapped} split_race={split_race}",
                r.address,
                r.write,
                r.rip
            );
        }
    }
    if !handled {
        crate::error!(
            "Linux unrecovered page fault: address={:#x} rip={} write={} host={}",
            r.address,
            crate::loader::describe_addr(r.rip),
            r.write,
            crate::mem::describe_host(r.address, 1)
        );
        fault_report::unrecovered(r.address, r.rip, r.pointers);
        fault_report::written(r.address, r.pointers, r.others);
        if let Some(dir) = crate::run_dir() {
            if let Ok(maps) = std::fs::read("/proc/self/maps") {
                let _ = std::fs::write(dir.join("fault-maps.txt"), maps);
            }
        }
        crate::log::flush();
    }
    let done = r.done.as_ptr();
    r.done.store(if handled { 1 } else { 2 }, Ordering::Release);
    // The handler may return immediately; do not dereference the request after this store.
    unsafe { crate::platform::sys::futex_wake(done.cast(), false) }
}
fn start_service() -> std::io::Result<()> {
    let mut pipe = [-1; 2];
    if unsafe { crate::platform::sys::pipe_cloexec(&mut pipe) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    REQUEST_FD.store(pipe[1], Ordering::Release);
    std::thread::Builder::new()
        .name("linux-fault-service".into())
        .stack_size(2 << 20)
        .spawn(move || {
            SERVICE_TID.store(
                unsafe { (crate::platform::sys::gettid() as i64) } as i32,
                Ordering::Release,
            );
            let _stack = SignalStack::new().expect("fault service signal stack");
            loop {
                let mut pointer = 0usize;
                let n = unsafe {
                    libc::read(
                        pipe[0],
                        (&mut pointer as *mut usize).cast(),
                        std::mem::size_of::<usize>(),
                    )
                };
                if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                if n != std::mem::size_of::<usize>() as isize {
                    unsafe {
                        libc::_exit(126);
                    }
                }
                let address = unsafe { (*(pointer as *const Request)).address };
                if crate::gpu::resident::fault_may_wait(address) || crate::hosted::held(address & !4095) {
                    if std::thread::Builder::new()
                        .name("linux-fault-readback".into())
                        .spawn(move || {
                            let _stack = SignalStack::new().expect("readback signal stack");
                            answer(pointer);
                        })
                        .is_err()
                    {
                        unsafe {
                            libc::_exit(126);
                        }
                    }
                } else {
                    answer(pointer);
                }
            }
        })?;
    Ok(())
}
