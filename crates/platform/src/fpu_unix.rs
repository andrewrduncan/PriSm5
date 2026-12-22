//! New guest threads match the Windows CreateThread entry environment: masked exceptions,
//! round-to-nearest, x87 53-bit precision. Shared fresh guest fibers independently use 0x037f.
//! Round 5 used 0x037f for threads too; matching fibers was not evidence for thread defaults.
//! Linux pthreads inherit their creator's controls (which may be running guest code).
//! sigreturn restores the interrupted FP state; a recovery handler must not reset it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Controls {
    pub x87: u16,
    pub mxcsr: u32,
}

// TODO(census 15): AnyPS5 runs guests with FTZ/DAZ (MXCSR 0x9fc0); confirm the console's
// value on hardware before changing it (physics stability).
pub const GUEST: Controls = Controls { x87: 0x027f, mxcsr: 0x1f80 };

#[cfg(not(target_arch = "x86_64"))]
pub fn controls() -> Controls {
    GUEST
}

/// (No x87 or MXCSR without title code: ARM's FPCR keeps its default.)
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn set(_c: Controls) {}

#[cfg(not(target_arch = "x86_64"))]
pub fn enter(_before: impl FnOnce(Controls)) {}

#[cfg(target_arch = "x86_64")]
pub fn controls() -> Controls {
    let mut c = GUEST;
    unsafe { std::arch::asm!("fnstcw [{cw}]", "stmxcsr [{mx}]", cw = in(reg) &mut c.x87, mx = in(reg) &mut c.mxcsr, options(nostack, preserves_flags)); }
    c
}

/// The supplied controls must mask exceptions and contain only supported MXCSR bits.
#[cfg(target_arch = "x86_64")]
pub unsafe fn set(c: Controls) {
    unsafe { std::arch::asm!("fldcw [{cw}]", "ldmxcsr [{mx}]", cw = in(reg) &c.x87, mx = in(reg) &c.mxcsr, options(nostack, preserves_flags)); }
}

/// `DS_FP_INHERIT=1`: a new guest thread keeps its creator's MXCSR modes (flush-to-zero,
/// denormals-are-zero, rounding; exceptions masked, flags cleared), as POSIX's pthread_create
/// gives it ("the floating-point environment shall be inherited from the calling thread"), and
/// a new fiber those of the thread that makes it. Ratchet's HavokWorkerThreads are created from
/// code running with FTZ and DAZ (MXCSR 0x9ff3) and started here with 0x1f80 (ARCH-IR
/// 2026-12-22, its stairs; a test switch until the console's value is known).
pub fn inherit() -> bool {
    static I: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *I.get_or_init(|| std::env::var("DS_FP_INHERIT").ok().as_deref() == Some("1"))
}

/// MXCSR `m`'s modes as a guest thread or fiber starts with them: every exception masked, the
/// sticky flags cleared.
pub fn modes(m: u32) -> u32 {
    (m & 0xffc0) | 0x1f80
}

#[cfg(target_arch = "x86_64")]
pub fn enter(before_reset: impl FnOnce(Controls)) {
    let before = controls();
    before_reset(before);
    let guest = if inherit() { Controls { x87: GUEST.x87, mxcsr: modes(before.mxcsr) } } else { GUEST };
    // Logging formats a floating-point timestamp and can set MXCSR exception flags.
    unsafe {
        std::arch::asm!("fninit", options(nostack));
        set(guest);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    #[test]
    fn guest_controls_do_not_inherit_host_rounding_or_flush_modes() {
        std::thread::spawn(|| {
            let original = controls();
            let changed = Controls { x87: 0x077f, mxcsr: 0xbfc0 };
            unsafe { set(changed); }
            let child = std::thread::spawn(move || {
                let inherited = controls();
                enter(|before| {
                    assert_eq!(before, inherited);
                    assert_eq!(controls(), inherited, "entry callback runs before reset");
                });
                (inherited, controls())
            }).join().unwrap();
            unsafe { set(original); }
            assert_eq!(child.0, changed);
            assert_eq!(child.1, GUEST);
        }).join().unwrap();
    }
}
