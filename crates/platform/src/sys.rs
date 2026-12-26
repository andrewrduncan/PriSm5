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
        let r = unsafe { __ulock_wait2(UL_COMPARE_AND_WAIT, crate::guestspace::host((addr) as u64) as *mut c_void, expected as u64, ns, 0) };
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
        __ulock_wake(UL_COMPARE_AND_WAIT | if all { ULF_WAKE_ALL } else { 0 }, crate::guestspace::host((addr) as u64) as *mut c_void, 0);
    }
}

// ---- memory ----------------------------------------------------------------------------------

/// `mmap`'s "here or nowhere" flag. macOS has none: 0, the address is then a hint, and every
/// caller already checks that the mapping landed where it asked (and unmaps it otherwise).
#[cfg(target_os = "linux")]
pub const MAP_FIXED_NOREPLACE: i32 = libc::MAP_FIXED_NOREPLACE;
#[cfg(target_os = "macos")]
pub const MAP_FIXED_NOREPLACE: i32 = 0;

/// `mmap`'s flag for "exactly [a, e), over no mapping": `MAP_FIXED_NOREPLACE` on Linux. macOS
/// has none and ignores hints below 63 GiB (a native process's shared region spans ~11.8-63
/// GiB, the dyld cache in its first ~1.6 GiB, the rest an empty placeholder kept for the cache's
/// growth). With `DS_SHARED_TAIL=1` (experiment, off): `MAP_FIXED` where [a, e) lies wholly in
/// that empty placeholder, which mapping over leaves the cache untouched (this process's view of
/// the range only); elsewhere 0, a hint the caller checks. Makes no allocation.
#[cfg(target_os = "linux")]
pub fn fixed_noreplace(_a: usize, _e: usize) -> i32 {
    libc::MAP_FIXED_NOREPLACE
}
#[cfg(target_os = "macos")]
pub fn fixed_noreplace(a: usize, e: usize) -> i32 {
    if a != 0 && shared_tail_enabled() && shared_region_spare(a as u64, e as u64) { libc::MAP_FIXED } else { 0 }
}

/// `DS_SHARED_TAIL=1`, read once without allocating.
#[cfg(target_os = "macos")]
fn shared_tail_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = unsafe { libc::getenv(c"DS_SHARED_TAIL".as_ptr()) };
            let on = !v.is_null() && unsafe { *v } == b'1' as libc::c_char;
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// Whether nothing is mapped in [a, e) but, at most, the empty part of the shared region: no
/// top-level entry there (a range given back after the placeholder was mapped over), or the
/// entry is the region's submap and inside it [a, e) is one entry with no access and no object.
#[cfg(target_os = "macos")]
pub fn shared_region_spare(a: u64, e: u64) -> bool {
    // (`vm_region_submap_info_64`: 21 words; protection at 0, max_protection 4, is_submap 48,
    // object_id 56. The first entry at or after `a` at that depth.)
    let entry = |depth: u32| -> Option<(u64, u64, u32, [u32; 21])> {
        let (mut at, mut size, mut d, mut info, mut count) = (a, 0u64, depth, [0u32; 21], 21u32);
        #[allow(deprecated)]
        let task = unsafe { libc::mach_task_self() };
        let r = unsafe { mach_vm_region_recurse(task, &mut at, &mut size, &mut d, info.as_mut_ptr(), &mut count) };
        (r == 0).then_some((at, at + size, d, info))
    };
    // (A hole only below 63 GiB, where the kernel places nothing itself: no other thread's
    // mapping can land there between this check and the caller's `MAP_FIXED`.)
    const KERNEL_PLACES_FROM: u64 = 0xfc0000000;
    let Some((s0, e0, _, top)) = entry(0) else { return e <= KERNEL_PLACES_FROM };
    if s0 >= e {
        return e <= KERNEL_PLACES_FROM;
    }
    if !(s0 <= a && e <= e0 && top[12] != 0) {
        return false;
    }
    let Some((s1, e1, 1, sub)) = entry(1) else { return false };
    s1 <= a && e <= e1 && sub[0] == 0 && sub[1] == 0 && sub[12] == 0 && sub[14] == 0
}
/// The first mapping at or after `at`, inside the system's shared regions too: its start, size
/// and protection (`PROT_*`). None past the last.
#[cfg(target_os = "macos")]
pub fn region_at_or_after(at: u64) -> Option<(u64, u64, i32)> {
    #[allow(deprecated)]
    let task = unsafe { libc::mach_task_self() };
    let mut depth = 0u32;
    loop {
        // (`vm_region_submap_info_64`, as in `shared_region_spare`.)
        let (mut base, mut size, mut d, mut info, mut count) = (at, 0u64, depth, [0u32; 21], 21u32);
        let r = unsafe { mach_vm_region_recurse(task, &mut base, &mut size, &mut d, info.as_mut_ptr(), &mut count) };
        if r != 0 {
            return None;
        }
        if info[12] == 0 || d < depth {
            return Some((base, size, info[0] as i32));
        }
        depth = d + 1;
    }
}
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_vm_region_recurse(task: libc::mach_port_t, address: *mut u64, size: *mut u64, depth: *mut u32, info: *mut u32, count: *mut u32) -> i32;
}

/// Copies `len` bytes from this process's address `from` to `to` without faulting on
/// unmapped memory (Linux `process_vm_readv`; macOS `mach_vm_read_overwrite`). The bytes
/// copied (all or nothing on macOS), or -1.
pub unsafe fn read_memory(from: u64, to: *mut c_void, len: usize) -> isize {
    #[cfg(target_os = "linux")]
    {
        let local = libc::iovec { iov_base: to, iov_len: len };
        let remote = libc::iovec { iov_base: crate::guestspace::host((from) as u64) as *mut c_void, iov_len: len };
        // (The typed call: through `syscall` the flags, its sixth argument, go on the stack, where an
        // `i32` zero leaves the upper half undefined and the kernel refuses the call at random.)
        unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) }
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
    let a = crate::guestspace::host(a);
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_mprotect, a, len, prot) as i32 }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe { libc::mprotect(crate::guestspace::host((a) as u64) as *mut c_void, len as usize, prot) }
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

#[cfg(test)]
mod memory_tests {
    /// The machine's memory is read, not left at 0 (the budgets of video memory follow from it:
    /// at 0 they fell to their least, and titles ran short of memory for a day unnoticed).
    #[test]
    fn physical_memory_is_read() {
        let (total, free, _, _) = super::physical_memory().expect("the system tells");
        assert!(total >= 1 << 30, "{total}");
        assert!(free > 0 && free <= total, "{free} of {total}");
    }
}
