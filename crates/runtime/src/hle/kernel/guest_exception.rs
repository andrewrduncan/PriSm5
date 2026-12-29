//! Guest exception handlers: `sceKernelInstallExceptionHandler`, `sceKernelRaiseException`.
//!
//! On the console a raised exception is a signal. The kernel interrupts the target thread
//! wherever it is, in user code or blocked in a system call, and runs the handler on that
//! thread's own stack with `handler(signal, ucontext)`, the ucontext holding the interrupted
//! registers. Unity's IL2CPP garbage collector (Boehm) stops the world this way: it raises
//! signal 30 on every other managed thread; the handler (PS5Util) records the context's
//! registers and stack pointer for the collector's root scan, posts a semaphore and blocks on
//! an event flag until the collector resumes the world. Every thread must answer, or the
//! collector waits for ever.
//!
//! The context is FreeBSD's amd64 `ucontext_t` as the PS5 lays it out: the signal mask (16
//! bytes), 48 reserved bytes, then `mcontext_t` at 0x40 (`rdi` at 0x48 ... `rip` 0xe0,
//! `rflags` 0xf0, `rsp` 0xf8). Unity's handler reads the stack pointer at 0xf8 and copies the
//! first 0xd8 bytes as the register roots, so that layout is what it is written in.
//!
//! Here a guest thread running guest code is interrupted with a host real-time signal and the
//! handler runs right there, as on the console (Linux). A thread inside the runtime (an HLE
//! call) is not: it may hold the runtime's locks, which the handler's own HLE calls would then
//! deadlock on. Its exception stays pending until the next safe point: the HLE call returning to
//! guest code, or the call waiting in one of the kernel's sync objects or sleeping (with the
//! object's lock released), the places the console's kernel would interrupt it. A service
//! thread repeats the kick every few milliseconds while an exception is pending, so a signal
//! that came at a bad moment, or a wake-up that raced a wait, is not lost.

use crate::thread::{GuestThread, current};
use parking_lot::{Condvar, MutexGuard};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Signals with handler slots (FreeBSD numbers; Unity uses 30, SIGUSR1).
const MAX_SIG: usize = 64;
static HANDLERS: [AtomicU64; MAX_SIG] = [const { AtomicU64::new(0) }; MAX_SIG];
/// Any handler was ever installed: until then no safe point looks further.
static ANY: AtomicBool = AtomicBool::new(false);
/// How often a pending exception is kicked again, and the longest sleep slice.
const KICK: Duration = Duration::from_millis(5);

/// Counts for the status report (`stats`): raised, host signals taken, handlers run from a
/// signal, handlers run at a safe point, signals left for a safe point.
pub static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The last deferred signal's interrupted instruction and HLE depth (diagnostics).
static LAST_DEFERRED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// "guest exceptions: raised N, ..." (status and stall reports).
pub fn stats() -> String {
    let g = |i: usize| STATS[i].load(Ordering::Relaxed);
    let rip = LAST_DEFERRED[0].load(Ordering::Relaxed);
    format!(
        "guest exceptions: {} raised, {} host signals taken, {} handled from them, {} at safe points, {} signals deferred (the last at {} depth {}, [rsp] {:#x})",
        g(0), g(1), g(2), g(3), g(4),
        if rip == 0 { "-".into() } else { crate::loader::describe_addr(rip) },
        LAST_DEFERRED[1].load(Ordering::Relaxed),
        LAST_DEFERRED[2].load(Ordering::Relaxed)
    )
}

const EINVAL: i32 = 0x8002_0016u32 as i32;
const ESRCH: i32 = 0x8002_0003u32 as i32;

thread_local! {
    /// Nesting of HLE calls on this thread (`sysv!`): 0 while it runs guest code.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// A guest exception handler runs on this thread (the console masks the signal meanwhile).
    static IN_HANDLER: Cell<bool> = const { Cell::new(false) };
}

/// An HLE call begins (`sysv!`).
#[inline(always)]
pub fn hle_enter() {
    DEPTH.with(|d| d.set(d.get().wrapping_add(1)));
}

/// An HLE call returns: back in guest code, a pending exception is delivered now.
#[inline(always)]
pub fn hle_exit() {
    let d = DEPTH.with(|d| {
        let v = d.get().saturating_sub(1);
        d.set(v);
        v
    });
    if d == 0 && ANY.load(Ordering::Relaxed) {
        deliver_here();
    }
}

/// The runtime calls guest code (a callback, a module's start): while it runs, this thread runs
/// guest code as at depth 0, where an exception interrupts it as anywhere in guest code (its
/// HLE calls are made from there as from any guest code). Returns the depth to restore.
#[inline(always)]
pub fn guest_call_begin() -> u32 {
    DEPTH.with(|d| d.replace(0))
}

/// The guest code `guest_call_begin` began returned to the runtime.
#[inline(always)]
pub fn guest_call_end(depth: u32) {
    DEPTH.with(|d| d.set(depth));
}

/// `sceKernelInstallExceptionHandler(signal, handler)`.
pub fn install(sig: i32, handler: u64) -> i32 {
    if !(1..MAX_SIG as i32).contains(&sig) || handler == 0 {
        return EINVAL;
    }
    HANDLERS[sig as usize].store(handler, Ordering::SeqCst);
    if !ANY.swap(true, Ordering::SeqCst) {
        host::arm();
        std::thread::Builder::new().name("guest-exc-kick".into()).spawn(kicker).ok();
    }
    crate::info!("guest exception handler for signal {sig} at {}", crate::loader::describe_addr(handler));
    0
}

/// `sceKernelRemoveExceptionHandler(signal)`.
pub fn remove(sig: i32) -> i32 {
    if !(1..MAX_SIG as i32).contains(&sig) {
        return EINVAL;
    }
    HANDLERS[sig as usize].store(0, Ordering::SeqCst);
    0
}

/// `sceKernelRaiseException(thread, signal)`: the exception is pending on `t` and `t` is
/// interrupted; the handler runs on `t` (on the caller itself when its HLE call returns).
pub fn raise(t: &'static GuestThread, sig: i32) -> i32 {
    if !(1..MAX_SIG as i32).contains(&sig) || HANDLERS[sig as usize].load(Ordering::SeqCst) == 0 {
        return EINVAL;
    }
    if t.exited.lock().is_some() {
        return ESRCH;
    }
    t.exc_pending.fetch_or(1 << sig, Ordering::SeqCst);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    kick(t);
    0
}

/// Interrupts `t` for its pending exceptions: a host signal (guest code takes it at once) and a
/// wake-up of the sync object it waits on, if any.
fn kick(t: &'static GuestThread) {
    if current().is_some_and(|c| std::ptr::eq(c, t)) {
        return; // the caller: its HLE call's return delivers it
    }
    host::signal(t);
    let cv = t.wait_cv.lock();
    if *cv != 0 {
        unsafe { (*(*cv as *const Condvar)).notify_all() };
    }
}

/// Kicks every thread with an exception still pending, every `KICK`.
fn kicker() {
    loop {
        std::thread::sleep(KICK);
        let threads: Vec<&'static GuestThread> = crate::thread::THREADS.lock().clone();
        for t in threads {
            if t.exc_pending.load(Ordering::SeqCst) == 0 {
                continue;
            }
            if t.exited.try_lock().is_some_and(|e| e.is_some()) {
                t.exc_pending.store(0, Ordering::SeqCst);
                continue;
            }
            kick(t);
        }
    }
}

/// The interrupted registers, as the context gives them to the handler and takes them back.
#[derive(Default, Clone, Copy)]
struct Regs {
    rdi: u64, rsi: u64, rdx: u64, rcx: u64, r8: u64, r9: u64, rax: u64, rbx: u64, rbp: u64,
    r10: u64, r11: u64, r12: u64, r13: u64, r14: u64, r15: u64, rip: u64, rflags: u64, rsp: u64,
}

/// FreeBSD amd64 `ucontext_t` as the PS5 lays it out (module doc): sizes and offsets.
const UC_SIZE: usize = 0x500;
const MC: usize = 0x40;

impl Regs {
    /// The `mcontext_t` registers after `mc_onstack`, in order, at `MC + 8 + 8 * i`.
    fn gprs(&mut self) -> [&mut u64; 15] {
        [
            &mut self.rdi, &mut self.rsi, &mut self.rdx, &mut self.rcx, &mut self.r8, &mut self.r9, &mut self.rax,
            &mut self.rbx, &mut self.rbp, &mut self.r10, &mut self.r11, &mut self.r12, &mut self.r13, &mut self.r14,
            &mut self.r15,
        ]
    }
    fn to_context(mut self, uc: &mut [u8; UC_SIZE]) {
        let put = |uc: &mut [u8; UC_SIZE], at: usize, v: u64| uc[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (i, r) in self.gprs().into_iter().enumerate() {
            put(uc, MC + 8 + 8 * i, *r);
        }
        put(uc, MC + 0xa0, self.rip);
        put(uc, MC + 0xa8, 0x43); // cs (user)
        put(uc, MC + 0xb0, self.rflags);
        put(uc, MC + 0xb8, self.rsp);
        put(uc, MC + 0xc0, 0x3b); // ss (user)
        put(uc, MC + 0xc8, 800); // mc_len: sizeof(mcontext_t)
    }
    fn from_context(&mut self, uc: &[u8; UC_SIZE]) {
        let get = |at: usize| u64::from_le_bytes(uc[at..at + 8].try_into().unwrap());
        for (i, r) in self.gprs().into_iter().enumerate() {
            *r = get(MC + 8 + 8 * i);
        }
        self.rip = get(MC + 0xa0);
        self.rflags = get(MC + 0xb0);
        self.rsp = get(MC + 0xb8);
    }
}

/// Runs the handlers of `t`'s pending exceptions on this thread (which is `t`) with `regs` as
/// the interrupted state; their changes to the context come back in `regs`.
fn deliver(t: &'static GuestThread, regs: &mut Regs) {
    if IN_HANDLER.with(|h| h.get()) {
        return;
    }
    loop {
        let p = t.exc_pending.load(Ordering::SeqCst);
        if p == 0 {
            break;
        }
        let sig = p.trailing_zeros() as usize;
        t.exc_pending.fetch_and(!(1u64 << sig), Ordering::SeqCst);
        let h = HANDLERS[sig].load(Ordering::SeqCst);
        if h == 0 {
            continue;
        }
        let mut uc = [0u8; UC_SIZE];
        regs.to_context(&mut uc);
        let depth = DEPTH.with(|d| d.replace(0));
        IN_HANDLER.with(|x| x.set(true));
        let wait = t.wait.lock().take();
        unsafe { crate::hle::call_guest(h, &[sig as u64, uc.as_mut_ptr() as u64]) };
        *t.wait.lock() = wait;
        IN_HANDLER.with(|x| x.set(false));
        DEPTH.with(|d| d.set(depth));
        regs.from_context(&uc);
    }
}

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    // ds_exc_capture(f, arg) [sysv64]: the callee-saved registers pushed, then
    // f(arg, frame) with frame -> [pad, r15, r14, r13, r12, rbx, rbp, return address].
    ".globl ds_exc_capture",
    "ds_exc_capture:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov rax, rdi",
    "mov rdi, rsi",
    "mov rsi, rsp",
    "call rax",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    #[cfg_attr(target_os = "macos", link_name = "\x01ds_exc_capture")]
    fn ds_exc_capture(f: extern "sysv64" fn(u64, *const u64), arg: u64);
}

#[cfg(target_arch = "x86_64")]
extern "sysv64" fn deliver_captured(t: u64, frame: *const u64) {
    let t = unsafe { &*(::platform::guestspace::host(t as u64) as *const GuestThread) };
    let f = |i: usize| unsafe { *frame.add(i) };
    // (The guest's callee-saved registers are these or saved in the frames above: the collector
    // scans from this stack pointer up, so it sees them either way.)
    let mut regs = Regs { r15: f(1), r14: f(2), r13: f(3), r12: f(4), rbx: f(5), rbp: f(6), rip: f(7), rsp: frame as u64, ..Default::default() };
    deliver(t, &mut regs);
}

/// Delivers this thread's pending exceptions at a safe point in the runtime (no lock held).
fn deliver_here() {
    if IN_HANDLER.with(|h| h.get()) {
        return;
    }
    let Some(t) = current() else { return };
    if t.exc_pending.load(Ordering::SeqCst) == 0 {
        return;
    }
    STATS[3].fetch_add(1, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    unsafe {
        ds_exc_capture(deliver_captured, t as *const GuestThread as u64)
    };
    // Translated: the registers a call keeps are in the thread's `Cpu` as they were at the HLE
    // call under way (`recomp::native`), the call's return address at its stack pointer. (The
    // others are the callee's to lose: 0. The context's changes are not taken back, as above.)
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let cpu = recomp::native::current();
        if cpu.is_null() {
            return;
        }
        let g = unsafe { (*cpu).gpr };
        let rip = unsafe { *(::platform::guestspace::host(g[4]) as *const u64) };
        let mut regs = Regs { rbx: g[3], rsp: g[4], rbp: g[5], r12: g[12], r13: g[13], r14: g[14], r15: g[15], rip, rflags: 0x202, ..Default::default() };
        deliver(t, &mut regs);
    }
    #[cfg(not(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))))]
    crate::hostarch::no_title_code("guest exception delivery");
}

/// Whether this thread is in an HLE call made straight from guest code (not from a guest
/// callback the runtime called), the depth at which a wait is a safe point.
fn at_guest_call() -> bool {
    DEPTH.with(|d| d.get()) == 1 && !IN_HANDLER.with(|h| h.get())
}

fn pending_here() -> bool {
    ANY.load(Ordering::Relaxed) && at_guest_call() && current().is_some_and(|t| t.exc_pending.load(Ordering::SeqCst) != 0)
}

/// `cv.wait(g)` of a kernel sync object that a guest exception can interrupt: it may return
/// without a notification (callers re-check their condition, as for any spurious wake-up),
/// having run the handler with the object's lock released.
pub fn wait<T>(cv: &Condvar, g: &mut MutexGuard<'_, T>) {
    wait_until(cv, g, None);
}

/// `cv.wait_until(g, deadline)` the same way: true once the deadline has passed.
pub fn wait_until<T>(cv: &Condvar, g: &mut MutexGuard<'_, T>, deadline: Option<Instant>) -> bool {
    let t = match current() {
        Some(t) if ANY.load(Ordering::Relaxed) => t,
        _ => {
            return match deadline {
                Some(d) => cv.wait_until(g, d).timed_out(),
                None => {
                    cv.wait(g);
                    false
                }
            };
        }
    };
    if pending_here() {
        MutexGuard::unlocked(g, deliver_here);
        return deadline.is_some_and(|d| Instant::now() >= d);
    }
    *t.wait_cv.lock() = cv as *const Condvar as usize;
    let timed_out = match deadline {
        Some(d) => cv.wait_until(g, d).timed_out(),
        None => {
            cv.wait(g);
            false
        }
    };
    *t.wait_cv.lock() = 0;
    if pending_here() {
        MutexGuard::unlocked(g, deliver_here);
    }
    timed_out
}

/// A sleep a guest exception interrupts to run its handler (the sleep then goes on).
pub fn sleep(d: Duration, sleep_fn: impl Fn(Duration)) {
    if !ANY.load(Ordering::Relaxed) || d <= KICK || !at_guest_call() || current().is_none() {
        return sleep_fn(d);
    }
    let end = Instant::now() + d;
    loop {
        let now = Instant::now();
        if now >= end {
            return;
        }
        sleep_fn((end - now).min(KICK));
        if pending_here() {
            deliver_here();
        }
    }
}

#[cfg(target_os = "linux")]
mod host {
    use super::*;

    fn sig() -> i32 {
        crate::platform::sys::rt_signal(8)
    }

    /// The host signal's handler: on the thread's own stack (no SA_ONSTACK), restarting
    /// interrupted system calls.
    pub fn arm() {
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            if libc::sigaction(sig(), &action, std::ptr::null_mut()) != 0 {
                crate::error!("guest exceptions: sigaction: {}", std::io::Error::last_os_error());
            }
        }
    }

    pub fn signal(t: &GuestThread) {
        let tid = t.host_tid.load(Ordering::Relaxed) as i32;
        if tid != 0 {
            unsafe { libc::syscall(libc::SYS_tgkill, libc::getpid(), tid, sig()) };
        }
    }

    /// Guest code was interrupted (no HLE call under way, the instruction in a guest module):
    /// the handlers run now, on this stack, and their context changes are taken back. Anything
    /// else waits for its safe point.
    extern "C" fn on_signal(_sig: i32, _info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
        let saved_errno = unsafe { *libc::__errno_location() };
        STATS[1].fetch_add(1, Ordering::Relaxed);
        let mut handled = false;
        if DEPTH.with(|d| d.get()) == 0 && !IN_HANDLER.with(|h| h.get())
            && let Some(t) = current()
            && t.exc_pending.load(Ordering::SeqCst) != 0
        {
            let uc = unsafe { &mut *(::platform::guestspace::host(ctx as u64) as *mut libc::ucontext_t) };
            let g = &mut uc.uc_mcontext.gregs;
            let rip = g[libc::REG_RIP as usize] as u64;
            let in_guest = crate::loader::MODULES.try_read().is_some_and(|m| m.iter().any(|x| x.contains(rip)));
            if in_guest {
                use libc::*;
                let r = |i: c_int| g[i as usize] as u64;
                let mut regs = Regs {
                    rdi: r(REG_RDI), rsi: r(REG_RSI), rdx: r(REG_RDX), rcx: r(REG_RCX), r8: r(REG_R8), r9: r(REG_R9),
                    rax: r(REG_RAX), rbx: r(REG_RBX), rbp: r(REG_RBP), r10: r(REG_R10), r11: r(REG_R11), r12: r(REG_R12),
                    r13: r(REG_R13), r14: r(REG_R14), r15: r(REG_R15), rip, rflags: r(REG_EFL), rsp: r(REG_RSP),
                };
                STATS[2].fetch_add(1, Ordering::Relaxed);
                handled = true;
                deliver(t, &mut regs);
                let mut w = |i: c_int, v: u64| g[i as usize] = v as i64;
                w(REG_RDI, regs.rdi); w(REG_RSI, regs.rsi); w(REG_RDX, regs.rdx); w(REG_RCX, regs.rcx);
                w(REG_R8, regs.r8); w(REG_R9, regs.r9); w(REG_RAX, regs.rax); w(REG_RBX, regs.rbx);
                w(REG_RBP, regs.rbp); w(REG_R10, regs.r10); w(REG_R11, regs.r11); w(REG_R12, regs.r12);
                w(REG_R13, regs.r13); w(REG_R14, regs.r14); w(REG_R15, regs.r15); w(REG_RIP, regs.rip);
                w(REG_EFL, regs.rflags); w(REG_RSP, regs.rsp);
            }
        }
        if !handled {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            let uc = unsafe { &*(::platform::guestspace::host(ctx as u64) as *const libc::ucontext_t) };
            LAST_DEFERRED[0].store(uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64, Ordering::Relaxed);
            LAST_DEFERRED[1].store(DEPTH.with(|d| d.get()) as u64, Ordering::Relaxed);
            // (The word at the stack pointer: a leaf's return address, e.g. libc's syscall().)
            let rsp = uc.uc_mcontext.gregs[libc::REG_RSP as usize] as u64;
            LAST_DEFERRED[2].store(if rsp != 0 { unsafe { *(::platform::guestspace::host(rsp as u64) as *const u64) } } else { 0 }, Ordering::Relaxed);
        }
        unsafe { *libc::__errno_location() = saved_errno };
    }
}

#[cfg(not(target_os = "linux"))]
mod host {
    use super::*;
    /// No host signal: exceptions reach a thread at its safe points only.
    pub fn arm() {}
    pub fn signal(_t: &GuestThread) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The context puts the stack pointer where Unity's handler reads it (0xf8) and the
    /// registers inside the first 0xd8 bytes it copies, and reads them back unchanged.
    #[test]
    fn context_layout() {
        let regs = Regs { rdi: 1, rsi: 2, rdx: 3, rcx: 4, r8: 5, r9: 6, rax: 7, rbx: 8, rbp: 9, r10: 10, r11: 11, r12: 12, r13: 13, r14: 14, r15: 15, rip: 0x1234, rflags: 0x202, rsp: 0xfeed0 };
        let mut uc = [0u8; UC_SIZE];
        regs.to_context(&mut uc);
        let at = |o: usize| u64::from_le_bytes(uc[o..o + 8].try_into().unwrap());
        assert_eq!(at(0xf8), 0xfeed0);
        assert_eq!(at(0xe0), 0x1234);
        assert_eq!(at(0x48), 1); // rdi
        assert_eq!(at(0x80), 8); // rbx
        assert_eq!(at(0xb8), 15); // r15, inside the 0xd8 bytes copied
        let mut back = Regs::default();
        back.from_context(&uc);
        assert_eq!((back.rsp, back.rip, back.r15, back.rflags), (0xfeed0, 0x1234, 15, 0x202));
    }
}
