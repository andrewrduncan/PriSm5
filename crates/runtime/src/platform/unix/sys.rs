//! The host OS calls that differ between Linux and macOS, behind one interface for the shared
//! Unix platform code (`platform/unix`). Everything here is safe to call from a signal handler
//! unless its comment says otherwise: no allocation, no locks.
//!
//! macOS runs the port as an x86-64 process under Rosetta 2; its machine contexts are x86 ones.
#![allow(dead_code)]

use std::ffi::c_void;

// ---- threads -----------------------------------------------------------------------------

/// The calling thread's kernel id (Linux `gettid`; macOS `pthread_threadid_np`, truncated: ids
/// are small sequential numbers there).
#[inline]
pub fn gettid() -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_gettid) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        let mut id = 0u64;
        unsafe { libc::pthread_threadid_np(0 as libc::pthread_t, &mut id) };
        id as i32
    }
}

/// The calling thread's errno slot.
#[inline]
pub unsafe fn errno() -> *mut i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::__errno_location() }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { libc::__error() }
    }
}

/// Signals one thread of this process by its `gettid` id. macOS has no id-addressed signal
/// (`pthread_kill` needs the `pthread_t`): -1 with ENOTSUP there, so the samplers that use it
/// (hang reports, slow-chunk profiles) report nothing.
pub unsafe fn signal_thread(tid: i32, signal: i32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_tgkill, libc::getpid(), tid, signal) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (tid, signal);
        unsafe { *errno() = libc::ENOTSUP };
        -1
    }
}

/// The signal number of the `n`th real-time signal (Linux `SIGRTMIN() + n`). macOS has none:
/// SIGUSR2 for all, only ever sent by `signal_thread`, which does nothing there.
pub fn rt_signal(n: i32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        libc::SIGRTMIN() + n
    }
    #[cfg(target_os = "macos")]
    {
        let _ = n;
        libc::SIGUSR2
    }
}

/// The CPU the calling thread runs on (0 where unknown: macOS).
pub fn current_cpu() -> u32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::sched_getcpu().max(0) as u32 }
    }
    #[cfg(target_os = "macos")]
    {
        0
    }
}

/// The calling thread's name (Linux `PR_GET_NAME`; macOS `pthread_getname_np`), NUL-padded.
pub fn thread_name(out: &mut [u8; 16]) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::syscall(libc::SYS_prctl, libc::PR_GET_NAME, out.as_mut_ptr());
    }
    #[cfg(target_os = "macos")]
    unsafe {
        libc::pthread_getname_np(libc::pthread_self(), out.as_mut_ptr().cast(), out.len());
    }
}

// ---- futex ---------------------------------------------------------------------------------

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn __ulock_wait2(operation: u32, addr: *mut c_void, value: u64, timeout_ns: u64, value2: u64) -> i32;
    fn __ulock_wake(operation: u32, addr: *mut c_void, wake_value: u64) -> i32;
}
#[cfg(target_os = "macos")]
const UL_COMPARE_AND_WAIT: u32 = 1;
#[cfg(target_os = "macos")]
const ULF_WAKE_ALL: u32 = 0x100;

/// Sleeps while the 32-bit word at `addr` holds `expected`, at most `timeout` (none: no limit).
/// 0 when woken or when the word differed (Linux reports the latter as EAGAIN: callers treat
/// both alike); -1 with errno (ETIMEDOUT, EINTR) otherwise.
pub unsafe fn futex_wait(addr: *const c_void, expected: u32, timeout: Option<&libc::timespec>) -> i32 {
    #[cfg(target_os = "linux")]
    {
        let ts = timeout.map_or(std::ptr::null(), |t| t as *const libc::timespec);
        unsafe { libc::syscall(libc::SYS_futex, addr, libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG, expected, ts) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        let ns = timeout.map_or(0, |t| (t.tv_sec as u64).saturating_mul(1_000_000_000).saturating_add(t.tv_nsec as u64).max(1));
        let r = unsafe { __ulock_wait2(UL_COMPARE_AND_WAIT, addr as *mut c_void, expected as u64, ns, 0) };
        if r >= 0 { 0 } else { -1 }
    }
}

/// Wakes one (`all` false) or every waiter on the word at `addr`.
pub unsafe fn futex_wake(addr: *const c_void, all: bool) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::syscall(libc::SYS_futex, addr, libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG, if all { i32::MAX } else { 1 });
    }
    #[cfg(target_os = "macos")]
    unsafe {
        __ulock_wake(UL_COMPARE_AND_WAIT | if all { ULF_WAKE_ALL } else { 0 }, addr as *mut c_void, 0);
    }
}

// ---- memory ----------------------------------------------------------------------------------

/// `mmap`'s "here or nowhere" flag. macOS has none: 0, the address is then a hint, and every
/// caller already checks that the mapping landed where it asked (and unmaps it otherwise).
#[cfg(target_os = "linux")]
pub const MAP_FIXED_NOREPLACE: i32 = libc::MAP_FIXED_NOREPLACE;
#[cfg(target_os = "macos")]
pub const MAP_FIXED_NOREPLACE: i32 = 0;

/// Copies `len` bytes from this process's address `from` to `to` without faulting on
/// unmapped memory (Linux `process_vm_readv`; macOS `mach_vm_read_overwrite`). The bytes
/// copied (all or nothing on macOS), or -1.
pub unsafe fn read_memory(from: u64, to: *mut c_void, len: usize) -> isize {
    #[cfg(target_os = "linux")]
    {
        let local = libc::iovec { iov_base: to, iov_len: len };
        let remote = libc::iovec { iov_base: from as *mut c_void, iov_len: len };
        unsafe { libc::syscall(libc::SYS_process_vm_readv, libc::getpid(), &local, 1, &remote, 1, 0) as isize }
    }
    #[cfg(target_os = "macos")]
    {
        let mut out: u64 = 0;
        #[allow(deprecated)]
        let task = unsafe { libc::mach_task_self() };
        let r = unsafe { mach_vm_read_overwrite(task, from, len as u64, to as u64, &mut out) };
        if r == 0 { out as isize } else { -1 }
    }
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_vm_read_overwrite(task: libc::mach_port_t, address: u64, size: u64, data: u64, out: *mut u64) -> i32;
}

/// `mprotect` without libc's wrapper on Linux (a raw syscall, as the shared code did).
#[inline]
pub unsafe fn mprotect(a: u64, len: u64, prot: i32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_mprotect, a, len, prot) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { libc::mprotect(a as *mut c_void, len as usize, prot) }
    }
}

/// `clock_gettime` (a raw syscall on Linux, as the shared code did).
#[inline]
pub unsafe fn clock_gettime(clock: libc::clockid_t, ts: *mut libc::timespec) -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_clock_gettime, clock, ts) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { libc::clock_gettime(clock, ts) }
    }
}

/// Physical memory: (total, available now, swap total, swap free), in bytes.
pub fn physical_memory() -> Option<(u64, u64, u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
        if unsafe { libc::sysinfo(&mut info) } != 0 {
            return None;
        }
        let u = info.mem_unit as u64;
        Some((info.totalram as u64 * u, info.freeram as u64 * u, info.totalswap as u64 * u, info.freeswap as u64 * u))
    }
    #[cfg(target_os = "macos")]
    {
        let mut total = 0u64;
        let mut len = std::mem::size_of::<u64>();
        if unsafe { libc::sysctlbyname(c"hw.memsize".as_ptr(), (&mut total as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) } != 0 {
            return None;
        }
        // Free and reclaimable pages (free, inactive, purgeable, speculative).
        let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = (std::mem::size_of::<libc::vm_statistics64>() / std::mem::size_of::<i32>()) as u32;
        #[allow(deprecated)]
        let host = unsafe { libc::mach_host_self() };
        let free = if unsafe { libc::host_statistics64(host, libc::HOST_VM_INFO64, (&mut stats as *mut libc::vm_statistics64).cast(), &mut count) } == 0 {
            // (The kernel's page, not the process's: under Rosetta the x86_64 process sees
            // 4 KiB pages while the counts are of the hardware's 16 KiB ones, and this read a
            // quarter of the free memory until 2026-12-10.)
            let mut page = 0u64;
            let mut plen = std::mem::size_of::<u64>();
            if unsafe { libc::sysctlbyname(c"vm.pagesize".as_ptr(), (&mut page as *mut u64).cast(), &mut plen, std::ptr::null_mut(), 0) } != 0 || page == 0 {
                page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
            }
            // (Whatever the sysctl says, the counts must add up to about the memory.)
            let pages = stats.free_count as u64 + stats.active_count as u64 + stats.inactive_count as u64 + stats.wire_count as u64 + stats.compressor_page_count as u64 + stats.speculative_count as u64;
            if pages * page < total / 2 {
                page = 16384;
            }
            (stats.free_count as u64 + stats.inactive_count as u64 + stats.purgeable_count as u64 + stats.speculative_count as u64) * page
        } else {
            total / 2
        };
        // (Swap grows on demand: reported as one more physical memory, all free.)
        Some((total, free.min(total), total, total))
    }
}

/// An empty unlinked scratch file for tests (no seals: tests grow and shrink it). -1 on failure.
#[cfg(test)]
pub fn scratch_file() -> i32 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!("prism5-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let Ok(f) = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path) else { return -1 };
    let _ = std::fs::remove_file(&path);
    std::os::fd::IntoRawFd::into_raw_fd(f)
}

/// A new anonymous shared-memory file of `len` bytes (Linux: a sealable memfd that cannot
/// shrink, which udmabuf requires; macOS: an unlinked POSIX shared-memory object). -1 on
/// failure.
pub fn shared_memory_file(len: u64) -> i32 {
    #[cfg(target_os = "linux")]
    {
        let fd = unsafe { libc::memfd_create(c"prism5-section".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        if fd < 0 {
            return -1;
        }
        if unsafe { libc::ftruncate(fd, len as i64) } != 0 {
            unsafe { libc::close(fd) };
            return -1;
        }
        // (Best effort: without the seal udmabuf refuses this section and only the
        // host-pointer import is tried.)
        unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) };
        fd
    }
    #[cfg(target_os = "macos")]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..16 {
            // Names are at most 31 bytes on macOS.
            let name = format!("/rgx.{}.{}\0", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            let fd = unsafe { libc::shm_open(name.as_ptr().cast(), libc::O_RDWR | libc::O_CREAT | libc::O_EXCL, 0o600 as libc::c_uint) };
            if fd < 0 {
                if unsafe { *errno() } == libc::EEXIST {
                    continue;
                }
                return -1;
            }
            unsafe { libc::shm_unlink(name.as_ptr().cast()) };
            unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
            if unsafe { libc::ftruncate(fd, len as i64) } != 0 {
                unsafe { libc::close(fd) };
                return -1;
            }
            return fd;
        }
        -1
    }
}

// ---- processes and pipes ---------------------------------------------------------------------

/// A close-on-exec pipe.
pub fn pipe_cloexec(fds: &mut [i32; 2]) -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }
    }
    #[cfg(target_os = "macos")]
    {
        let r = unsafe { libc::pipe(fds.as_mut_ptr()) };
        if r == 0 {
            for &fd in fds.iter() {
                unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
            }
        }
        r
    }
}

/// Ends this process when its parent ends (Linux `PR_SET_PDEATHSIG`; nothing on macOS, whose
/// children of an ended launcher keep running until they notice).
pub fn die_with_parent(signal: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, signal);
    }
    #[cfg(target_os = "macos")]
    let _ = signal;
}

/// Turns transparent huge pages off for this process (Linux only).
pub fn disable_transparent_huge_pages() -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0) }
    }
    #[cfg(target_os = "macos")]
    {
        0
    }
}

/// Opens, reads and closes a file with no allocation (signal handlers).
pub unsafe fn raw_open(path: *const libc::c_char, flags: i32) -> i32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_openat, libc::AT_FDCWD, path, flags) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { libc::open(path, flags) }
    }
}
pub unsafe fn raw_read(fd: i32, buf: *mut c_void, len: usize) -> isize {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_read, fd, buf, len) as isize }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { libc::read(fd, buf, len) }
    }
}
pub unsafe fn raw_close(fd: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::syscall(libc::SYS_close, fd);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        libc::close(fd);
    }
}

// ---- CPU affinity ----------------------------------------------------------------------------

/// The CPUs this process may run on, as a mask of the first 64 (0 when unreadable). macOS has
/// no affinity: every CPU.
pub fn process_cpu_mask() -> usize {
    #[cfg(target_os = "linux")]
    {
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe { libc::sched_getaffinity(libc::getpid(), std::mem::size_of_val(&set), &mut set) } != 0 {
            return 0;
        }
        (0..64).filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) }).fold(0usize, |mask, cpu| mask | (1usize << cpu))
    }
    #[cfg(target_os = "macos")]
    {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).min(64);
        if n == 64 { usize::MAX } else { (1usize << n) - 1 }
    }
}

/// Pins thread `tid` (a `gettid` id, 0 for the caller) to the CPUs in `mask`. 0 on success,
/// -1 with errno. macOS: nothing to do, success (the scheduler places threads itself).
pub fn set_thread_cpus(tid: i32, mask: usize) -> i32 {
    #[cfg(target_os = "linux")]
    {
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for cpu in 0..64 {
            if mask & (1 << cpu) != 0 {
                unsafe { libc::CPU_SET(cpu, &mut set) };
            }
        }
        unsafe { libc::sched_setaffinity(tid, std::mem::size_of_val(&set), &set) }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (tid, mask);
        0
    }
}

// ---- machine contexts ----------------------------------------------------------------------

/// Indexes into `gregs` (Linux's `REG_*` order; macOS's thread state order).
#[cfg(target_os = "linux")]
mod regs {
    pub const REG_R8: usize = libc::REG_R8 as usize;
    pub const REG_R9: usize = libc::REG_R9 as usize;
    pub const REG_R10: usize = libc::REG_R10 as usize;
    pub const REG_R11: usize = libc::REG_R11 as usize;
    pub const REG_R12: usize = libc::REG_R12 as usize;
    pub const REG_R13: usize = libc::REG_R13 as usize;
    pub const REG_R14: usize = libc::REG_R14 as usize;
    pub const REG_R15: usize = libc::REG_R15 as usize;
    pub const REG_RDI: usize = libc::REG_RDI as usize;
    pub const REG_RSI: usize = libc::REG_RSI as usize;
    pub const REG_RBP: usize = libc::REG_RBP as usize;
    pub const REG_RBX: usize = libc::REG_RBX as usize;
    pub const REG_RDX: usize = libc::REG_RDX as usize;
    pub const REG_RAX: usize = libc::REG_RAX as usize;
    pub const REG_RCX: usize = libc::REG_RCX as usize;
    pub const REG_RSP: usize = libc::REG_RSP as usize;
    pub const REG_RIP: usize = libc::REG_RIP as usize;
    pub const REG_EFL: usize = libc::REG_EFL as usize;
}
/// `__darwin_x86_thread_state64`: rax rbx rcx rdx rdi rsi rbp rsp r8-r15 rip rflags cs fs gs.
#[cfg(target_os = "macos")]
mod regs {
    pub const REG_RAX: usize = 0;
    pub const REG_RBX: usize = 1;
    pub const REG_RCX: usize = 2;
    pub const REG_RDX: usize = 3;
    pub const REG_RDI: usize = 4;
    pub const REG_RSI: usize = 5;
    pub const REG_RBP: usize = 6;
    pub const REG_RSP: usize = 7;
    pub const REG_R8: usize = 8;
    pub const REG_R9: usize = 9;
    pub const REG_R10: usize = 10;
    pub const REG_R11: usize = 11;
    pub const REG_R12: usize = 12;
    pub const REG_R13: usize = 13;
    pub const REG_R14: usize = 14;
    pub const REG_R15: usize = 15;
    pub const REG_RIP: usize = 16;
    pub const REG_EFL: usize = 17;
}
pub use regs::*;

/// The general registers of a signal's machine context, indexed by `REG_*`.
#[inline]
pub unsafe fn gregs<'a>(uc: *const libc::ucontext_t) -> &'a mut [i64] {
    #[cfg(target_os = "linux")]
    {
        let gregs = unsafe { &mut (*(uc as *mut libc::ucontext_t)).uc_mcontext.gregs };
        &mut gregs[..]
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        let ss = unsafe { &mut (*(*uc).uc_mcontext).__ss } as *mut libc::__darwin_x86_thread_state64;
        unsafe { std::slice::from_raw_parts_mut(ss.cast::<i64>(), 21) }
    }
    // (The `REG_*` indices are x86-64's: only title code faults read them.)
    #[cfg(all(target_os = "macos", not(target_arch = "x86_64")))]
    {
        let _ = uc;
        crate::hostarch::no_title_code("the x86-64 registers of a signal context")
    }
}

/// A signal context's instruction pointer, stack pointer, frame pointer and four registers kept
/// in fault reports (x86-64: rbx, rsi, rdi, rsp; ARM: x0-x2, sp): what the fault path and the
/// hang sampler read in either build (`gregs`, x86-64 indexed, is the title code's).
#[derive(Clone, Copy)]
pub struct ContextRegs {
    pub pc: u64,
    pub sp: u64,
    pub fp: u64,
    pub pointers: [u64; 4],
}

#[inline]
pub unsafe fn context_regs(uc: *const libc::ucontext_t) -> ContextRegs {
    #[cfg(any(target_os = "linux", target_arch = "x86_64"))]
    {
        let g = unsafe { gregs(uc) };
        ContextRegs {
            pc: g[REG_RIP] as u64,
            sp: g[REG_RSP] as u64,
            fp: g[REG_RBP] as u64,
            pointers: [REG_RBX, REG_RSI, REG_RDI, REG_RSP].map(|r| g[r] as u64),
        }
    }
    #[cfg(all(target_os = "macos", not(target_arch = "x86_64")))]
    {
        let ss = unsafe { &(*(*uc).uc_mcontext).__ss };
        ContextRegs { pc: ss.__pc, sp: ss.__sp, fp: ss.__fp, pointers: [ss.__x[0], ss.__x[1], ss.__x[2], ss.__sp] }
    }
}

/// The page-fault error code of a SIGSEGV/SIGBUS context (bit 1: a write; 16/32/64: an
/// instruction fetch, protection keys, shadow stack).
#[inline]
pub unsafe fn page_error(uc: *const libc::ucontext_t) -> u64 {
    #[cfg(target_os = "linux")]
    {
        unsafe { (*uc).uc_mcontext.gregs[libc::REG_ERR as usize] as u64 }
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        unsafe { (*(*uc).uc_mcontext).__es.__err as u64 }
    }
    // (ARM: the exception syndrome's WnR bit, 6, as the x86-64 error code's write bit.)
    #[cfg(all(target_os = "macos", not(target_arch = "x86_64")))]
    {
        let esr = unsafe { (*(*uc).uc_mcontext).__es.__esr } as u64;
        (esr >> 6 & 1) << 1
    }
}

/// Whether `signal` is a memory-access fault. macOS reports access to a mapped page the
/// protection refuses as SIGBUS, Linux as SIGSEGV.
#[inline]
pub fn is_access_fault(signal: i32) -> bool {
    signal == libc::SIGSEGV || (cfg!(target_os = "macos") && signal == libc::SIGBUS)
}

/// CPU time (user and system) in nanoseconds of this process's thread `tid` (`gettid`'s id), for
/// per-thread accounting (`gpu::threadcpu`). Linux: the thread's CPU clock; macOS: the Mach
/// thread's times (microsecond resolution), its port found by thread id (kept). Not for signal
/// handlers: takes a lock on macOS.
pub fn thread_cpu_ns(tid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        // MAKE_THREAD_CPUCLOCK(tid, CPUCLOCK_SCHED): a per-thread clock id.
        let clock = ((!(tid as i32)) << 3) | 6;
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        (unsafe { libc::clock_gettime(clock as libc::clockid_t, &mut ts) } == 0).then(|| ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
    }
    #[cfg(target_os = "macos")]
    {
        mach_threads::cpu_ns(tid)
    }
}

#[cfg(target_os = "macos")]
mod mach_threads {
    use parking_lot::Mutex;
    use std::collections::HashMap;

    type Port = u32;
    const THREAD_BASIC_INFO: i32 = 3;
    const THREAD_IDENTIFIER_INFO: i32 = 4;
    #[repr(C)]
    #[derive(Default)]
    struct TimeValue {
        seconds: i32,
        microseconds: i32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct BasicInfo {
        user_time: TimeValue,
        system_time: TimeValue,
        cpu_usage: i32,
        policy: i32,
        run_state: i32,
        flags: i32,
        suspend_count: i32,
        sleep_time: i32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct IdentifierInfo {
        thread_id: u64,
        thread_handle: u64,
        dispatch_qaddr: u64,
    }
    unsafe extern "C" {
        static mach_task_self_: Port;
        fn task_threads(task: Port, list: *mut *mut Port, count: *mut u32) -> i32;
        fn thread_info(thread: Port, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
        fn mach_port_deallocate(task: Port, name: Port) -> i32;
        fn vm_deallocate(task: Port, address: usize, size: usize) -> i32;
    }

    /// Ports by (truncated) thread id, and when the threads were last enumerated (an id not
    /// found, a thread gone, enumerates again at most once a second).
    static PORTS: Mutex<Option<(HashMap<u32, Port>, Option<std::time::Instant>)>> = Mutex::new(None);

    fn info<T: Default>(port: Port, flavor: i32) -> Option<T> {
        let mut v = T::default();
        let mut n = (std::mem::size_of::<T>() / 4) as u32;
        (unsafe { thread_info(port, flavor, &mut v as *mut T as *mut i32, &mut n) } == 0).then_some(v)
    }

    /// Enumerates the task's threads, keeping the port of each new one.
    fn refresh(map: &mut HashMap<u32, Port>) {
        let (mut list, mut count) = (std::ptr::null_mut(), 0u32);
        let task = unsafe { mach_task_self_ };
        if unsafe { task_threads(task, &mut list, &mut count) } != 0 {
            return;
        }
        let ports = unsafe { std::slice::from_raw_parts(list, count as usize) };
        for &p in ports {
            let id = info::<IdentifierInfo>(p, THREAD_IDENTIFIER_INFO).map(|i| i.thread_id as u32);
            match id {
                Some(id) if !map.contains_key(&id) => {
                    map.insert(id, p);
                }
                // (A port already kept or a thread gone: this send right is not needed.)
                _ => unsafe {
                    mach_port_deallocate(task, p);
                },
            }
        }
        unsafe { vm_deallocate(task, list as usize, count as usize * std::mem::size_of::<Port>()) };
    }

    pub fn cpu_ns(tid: u32) -> Option<u64> {
        let mut g = PORTS.lock();
        let (map, last) = g.get_or_insert_with(|| (HashMap::new(), None));
        if !map.contains_key(&tid) && last.is_none_or(|t| t.elapsed().as_secs() >= 1) {
            refresh(map);
            *last = Some(std::time::Instant::now());
        }
        let b = info::<BasicInfo>(*map.get(&tid)?, THREAD_BASIC_INFO)?;
        let us = |t: &TimeValue| t.seconds as u64 * 1_000_000 + t.microseconds as u64;
        Some((us(&b.user_time) + us(&b.system_time)) * 1000)
    }
}
