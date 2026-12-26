//! Runtime signal-context decoding, with host primitives provided by the platform crate.

pub use ::platform::sys::*;

/// The general registers of a signal's machine context, indexed by `REG_*`.
#[inline]
pub unsafe fn gregs<'a>(uc: *const libc::ucontext_t) -> &'a mut [i64] {
    #[cfg(target_os = "linux")]
    {
        let gregs = unsafe { &mut (*(::platform::guestspace::host(uc as u64) as *mut libc::ucontext_t)).uc_mcontext.gregs };
        &mut gregs[..]
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        let ss = unsafe { &mut (*(*uc).uc_mcontext).__ss } as *mut libc::__darwin_x86_thread_state64;
        unsafe { std::slice::from_raw_parts_mut(ss.cast::<i64>(), 21) }
    }
    // Native arm64: the title's registers as its translation keeps them (guest register i in
    // x<i>), in x86-64's order, rip the guest instruction the faulting host one belongs to (the
    // host address if none: host code). A copy: writes to it change nothing. (One per thread:
    // faults on two threads at once don't share it.)
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        thread_local! {
            static VIEW: std::cell::UnsafeCell<[i64; 21]> = const { std::cell::UnsafeCell::new([0; 21]) };
        }
        unsafe {
            let ss = &(*(*uc).uc_mcontext).__ss;
            let x = |i: usize| ss.__x[i] as i64;
            let pc = ss.__pc;
            let rip = recomp::rt::guest_pc(pc).unwrap_or(pc);
            let v = &mut *VIEW.with(|v| v.get());
            *v = [x(0), x(3), x(1), x(2), x(7), x(6), x(5), x(4), x(8), x(9), x(10), x(11), x(12), x(13), x(14), x(15), rip as i64, 0, 0, 0, 0];
            &mut v[..]
        }
    }
    #[cfg(all(target_os = "macos", not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = uc;
        crate::hostarch::no_title_code("the x86-64 registers of a signal context")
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
