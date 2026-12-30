//! What differs between host architectures. The title's code is x86-64 and runs only in x86-64
//! builds; the crate also builds for ARM (macOS: the native GPU process, where no title code
//! runs). On x86-64 everything here is what the code used directly before:
//! - `guest!` / `guest_ty!`: the title's calling convention (System V) for functions it calls
//!   and title functions we call; plain C elsewhere, where they are never called.
//! - `cycles`: the CPU's cycle counter (rdtsc; ARM's virtual counter). Rates are calibrated
//!   against the monotonic clock wherever cycles become time.
//! - `no_title_code`: what the title's machinery does in a build without title code.

/// A function definition with the title's calling convention:
/// `guest! { pub unsafe extern "sysv64" fn f(..) -> T { .. } }`.
#[cfg(target_arch = "x86_64")]
macro_rules! guest {
    ($(#[$m:meta])* $v:vis unsafe extern "sysv64" fn $($rest:tt)*) => { $(#[$m])* $v unsafe extern "sysv64" fn $($rest)* };
    ($(#[$m:meta])* $v:vis extern "sysv64" fn $($rest:tt)*) => { $(#[$m])* $v extern "sysv64" fn $($rest)* };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! guest {
    ($(#[$m:meta])* $v:vis unsafe extern "sysv64" fn $($rest:tt)*) => { $(#[$m])* $v unsafe extern "C" fn $($rest)* };
    ($(#[$m:meta])* $v:vis extern "sysv64" fn $($rest:tt)*) => { $(#[$m])* $v extern "C" fn $($rest)* };
}

/// A function pointer type with the title's calling convention: `guest_ty!(unsafe fn(u64) -> u64)`.
#[cfg(target_arch = "x86_64")]
macro_rules! guest_ty {
    (unsafe fn $($rest:tt)*) => { unsafe extern "sysv64" fn $($rest)* };
    (fn $($rest:tt)*) => { extern "sysv64" fn $($rest)* };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! guest_ty {
    (unsafe fn $($rest:tt)*) => { unsafe extern "C" fn $($rest)* };
    (fn $($rest:tt)*) => { extern "C" fn $($rest)* };
}

/// Where a build without title code (not x86-64: the native ARM GPU process) reaches machinery
/// only the title's own threads use.
#[cfg(not(target_arch = "x86_64"))]
#[cold]
#[track_caller]
pub fn no_title_code(what: &str) -> ! {
    panic!("{what}: the title's code runs only in an x86-64 build")
}

/// The CPU's cycle counter: the time-stamp counter on x86-64; on ARM the virtual counter in
/// nanoseconds, the clock translated code's `rdtsc` reads (`recomp::interp::tsc`, the same
/// formula), which is what `sceKernelGetTscFrequency` reports.
#[inline(always)]
pub fn cycles() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let t: u64;
        unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) t, options(nomem, nostack, preserves_flags)) };
        counter_ns(t)
    }
}

/// The virtual counter's `t` in nanoseconds: `t * 2^32 * 10^9 / frequency >> 32`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn counter_ns(t: u64) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SCALE: AtomicU64 = AtomicU64::new(0);
    let mut k = SCALE.load(Ordering::Relaxed);
    if k == 0 {
        let f: u64;
        unsafe { core::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack, preserves_flags)) };
        k = ((1_000_000_000u128 << 32) / f as u128) as u64;
        SCALE.store(k, Ordering::Relaxed);
    }
    ((t as u128 * k as u128) >> 32) as u64
}

/// Asks for the cache line at host address `a` ahead of its read. A hint: an address nothing is
/// mapped at is no fault, and nothing depends on it.
#[inline(always)]
pub fn ask_line(a: u64) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(a as *const i8);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{}]", in(reg) a, options(nostack, preserves_flags, readonly));
    }
}

/// `cycles`, not reordered with the work around it (lfence on x86-64, isb on ARM).
#[inline(always)]
pub fn cycles_ordered() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_lfence();
        let t = core::arch::x86_64::_rdtsc();
        core::arch::x86_64::_mm_lfence();
        t
    }
    #[cfg(target_arch = "aarch64")]
    {
        let t: u64;
        unsafe { core::arch::asm!("isb", "mrs {}, cntvct_el0", "isb", out(reg) t, options(nomem, nostack, preserves_flags)) };
        counter_ns(t)
    }
}

/// Whether `cycles` runs at a constant rate across power states (x86-64: the invariant TSC
/// flag; ARM's generic timer always does).
pub fn constant_rate_cycles() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::__cpuid(0x80000000).eax >= 0x80000007 && core::arch::x86_64::__cpuid(0x80000007).edx & (1 << 8) != 0
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

/// The current stack pointer.
#[inline(always)]
pub fn stack_pointer() -> u64 {
    let sp: u64;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("mov {}, rsp", out(reg) sp, options(nomem, nostack, preserves_flags))
    };
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags))
    };
    sp
}

/// The current frame pointer (rbp; x29 on ARM).
#[inline(always)]
pub fn frame_pointer() -> u64 {
    let fp: u64;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("mov {}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags))
    };
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("mov {}, x29", out(reg) fp, options(nomem, nostack, preserves_flags))
    };
    fp
}
