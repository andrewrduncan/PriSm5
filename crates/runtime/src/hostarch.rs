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

pub use prism_util::cycles::{constant_rate_cycles, cycles, cycles_ordered};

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
