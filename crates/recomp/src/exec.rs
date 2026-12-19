//! Running translated code in this (native arm64) process: executable memory, and the harness
//! that loads a [`Cpu`] into the host registers, runs a translation and stores them back.

#![cfg(target_arch = "aarch64")]

use crate::a64::{Asm, Cond, ZR};
use crate::state::{Cpu, host, off};

unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut u8, len: usize);
}

/// Executable memory holding one piece of code.
pub struct Code {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Code {}
unsafe impl Sync for Code {}

impl Code {
    pub fn new(words: &[u32]) -> Code {
        let len = (words.len() * 4).div_ceil(16384).max(1) * 16384;
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0);
            assert!(p != libc::MAP_FAILED, "mmap MAP_JIT");
            let p = p as *mut u8;
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, p, words.len() * 4);
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(p, len);
            Code { ptr: p, len }
        }
    }
    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }
}

impl Drop for Code {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut _, self.len) };
    }
}

/// The harness: `fn(cpu: *mut Cpu, body: u64)`. Saves the host's callee-saved registers, loads
/// the guest's from `cpu` (RFLAGS into NZCV and the PF/AF register), calls `body` (which returns
/// with `ret`), stores the guest's registers back and restores the host's.
fn harness() -> Asm {
    use host::{CPU, PFAF};
    let mut a = Asm::new();
    let (t0, t1, t2, t3) = (16, 17, 19, 20);
    a.stp_pre(29, 30, 31, -16);
    a.stp_pre(19, 20, 31, -16);
    a.stp_pre(21, 22, 31, -16);
    a.stp_pre(23, 24, 31, -16);
    a.stp_pre(25, 26, 31, -16);
    a.stp_pre(27, 28, 31, -16);
    a.sub_imm(true, 31, 31, 128);
    for i in 0..8 {
        a.str_q(8 + i, 31, 16 * i);
    }
    a.mov(true, CPU, 0);
    a.mov(true, t1, 1);
    // The host's FPCR kept in x28's slot (x28 is restored last), the guest's from MXCSR.
    a.mrs_fpcr(28);
    a.ldr(crate::a64::Size::W, t0, CPU, off::MXCSR as i64);
    guest_fpcr(&mut a, t2, t0, t3);
    a.msr_fpcr(t2);
    // RFLAGS -> NZCV (C holds !CF: the polarity of subtraction) and PFAF.
    a.ldr(crate::a64::Size::X, t0, CPU, off::RFLAGS as i64);
    a.movz(false, t3, 0, 0);
    a.ubfx(false, t2, t0, 7, 1);
    a.bfi(false, t3, t2, 31, 1);
    a.ubfx(false, t2, t0, 6, 1);
    a.bfi(false, t3, t2, 30, 1);
    a.ubfx(false, t2, t0, 0, 1);
    a.eor_imm(false, t2, t2, 1);
    a.bfi(false, t3, t2, 29, 1);
    a.ubfx(false, t2, t0, 11, 1);
    a.bfi(false, t3, t2, 28, 1);
    a.msr_nzcv(t3);
    a.mov_imm(true, t2, 0x14);
    a.and(true, PFAF, t0, t2);
    for i in 0..16 {
        a.ldr_q(host::xmm(i), CPU, off::XMM + 16 * i);
    }
    for i in 0..16 {
        a.ldr(crate::a64::Size::X, host::gpr(i), CPU, (off::GPR + 8 * i) as i64);
    }
    a.blr(t1);
    // (A fault or trap in the body resumes here: see `run`.)
    RESUME.store(a.len() as u64 * 4, std::sync::atomic::Ordering::Relaxed);
    for i in 0..16 {
        a.str(crate::a64::Size::X, host::gpr(i), CPU, (off::GPR + 8 * i) as i64);
    }
    for i in 0..16 {
        a.str_q(host::xmm(i), CPU, off::XMM + 16 * i);
    }
    a.msr_fpcr(28);
    // NZCV and PFAF -> RFLAGS (the other bits as they were).
    a.mrs_nzcv(t0);
    a.ldr(crate::a64::Size::X, t1, CPU, off::RFLAGS as i64);
    a.mov_imm(true, t2, !0x8d5u64);
    a.and(true, t1, t1, t2);
    a.ubfx(false, t2, t0, 31, 1);
    a.bfi(true, t1, t2, 7, 1);
    a.ubfx(false, t2, t0, 30, 1);
    a.bfi(true, t1, t2, 6, 1);
    a.ubfx(false, t2, t0, 29, 1);
    a.eor_imm(false, t2, t2, 1);
    a.bfi(true, t1, t2, 0, 1);
    a.ubfx(false, t2, t0, 28, 1);
    a.bfi(true, t1, t2, 11, 1);
    a.mov_imm(true, t2, 0x14);
    a.and(true, t2, PFAF, t2);
    a.orr(true, t1, t1, t2);
    a.str(crate::a64::Size::X, t1, CPU, off::RFLAGS as i64);
    for i in 0..8 {
        a.ldr_q(8 + i, 31, 16 * i);
    }
    a.add_imm(true, 31, 31, 128);
    a.ldp_post(27, 28, 31, 16);
    a.ldp_post(25, 26, 31, 16);
    a.ldp_post(23, 24, 31, 16);
    a.ldp_post(21, 22, 31, 16);
    a.ldp_post(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 16);
    a.ret();
    let _ = (Cond::Al, ZR);
    a
}

/// The FPCR guest code runs with, from MXCSR (in `mxcsr`) into `d` (`t` scratch):
/// AH (x86's NaN, min/max and estimate behaviour), NEP (scalar operations keep the upper
/// elements, as VEX scalar operations do), FIZ from DAZ, FZ from FTZ, the rounding mode
/// from RC (x86 01 down, 10 up; arm64's RMode 01 up, 10 down).
pub fn guest_fpcr(a: &mut Asm, d: u32, mxcsr: u32, t: u32) {
    a.movz(false, d, 0b110, 0);
    a.ubfx(false, t, mxcsr, 6, 1);
    a.orr(false, d, d, t);
    a.ubfx(false, t, mxcsr, 15, 1);
    a.bfi(false, d, t, 24, 1);
    a.ubfx(false, t, mxcsr, 13, 1);
    a.bfi(false, d, t, 23, 1);
    a.ubfx(false, t, mxcsr, 14, 1);
    a.bfi(false, d, t, 22, 1);
}

static HARNESS: std::sync::OnceLock<Code> = std::sync::OnceLock::new();
/// The harness's offset after the call of the body.
static RESUME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// While a body runs: the signal that stopped it, if one did.
    static TRAPPED: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    static RUNNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A signal in a running body: recorded, and the harness resumed after its call (the body
/// never moves the host stack, so the harness's frame is intact).
extern "C" fn on_signal(sig: i32, _info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    if !RUNNING.with(|r| r.get()) {
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
        return;
    }
    TRAPPED.with(|t| t.set(sig));
    // ucontext_t.uc_mcontext (offset 48) -> mcontext64.__ss.__pc (offset 272).
    unsafe {
        let mc = *((ctx as *const u8).add(48) as *const *mut u8);
        let pc = mc.add(272) as *mut u64;
        *pc = HARNESS.get().unwrap().addr() + RESUME.load(std::sync::atomic::Ordering::Relaxed);
    }
}

fn install_handlers() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        for sig in [libc::SIGTRAP, libc::SIGILL, libc::SIGSEGV, libc::SIGBUS, libc::SIGFPE] {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_signal as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO;
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    });
}

/// Runs `body` (translated code ending in `ret`) on `cpu`. A fault or trap in it ends it and
/// is returned (its signal number).
pub fn run(cpu: &mut Cpu, body: &Code) -> Result<(), i32> {
    let h = HARNESS.get_or_init(|| Code::new(&harness().code));
    install_handlers();
    let f: extern "C" fn(*mut Cpu, u64) = unsafe { std::mem::transmute(h.addr()) };
    TRAPPED.with(|t| t.set(0));
    RUNNING.with(|r| r.set(true));
    f(cpu, body.addr());
    RUNNING.with(|r| r.set(false));
    match TRAPPED.with(|t| t.get()) {
        0 => Ok(()),
        s => Err(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harness_round_trip() {
        // An empty body: the state comes back as it went in, flags included.
        let mut a = Asm::new();
        a.ret();
        let body = Code::new(&a.code);
        for rflags in [0x202u64, 0x202 | 0x8d5, 0x202 | 0x41, 0x202 | 0x880, 0x202 | 0x14] {
            let mut c = Cpu { rflags, ..Default::default() };
            for i in 0..16 {
                c.gpr[i] = 0x1111_1111_1111_1111u64.wrapping_mul(i as u64).wrapping_add(7);
                c.xmm[i] = [i as u64 * 3, !(i as u64)];
            }
            let before = c;
            run(&mut c, &body).unwrap();
            assert_eq!(c, before, "rflags {rflags:#x}");
        }
    }

    #[test]
    fn body_changes_registers() {
        // add x0, x0, x1; subs (flags) on w2, w3.
        let mut a = Asm::new();
        a.add(true, 0, 0, 1);
        a.subs(false, 2, 2, 3);
        a.ret();
        let body = Code::new(&a.code);
        let mut c = Cpu::default();
        c.gpr[0] = 5;
        c.gpr[1] = 6;
        c.gpr[2] = 1;
        c.gpr[3] = 2;
        run(&mut c, &body).unwrap();
        assert_eq!(c.gpr[0], 11);
        assert_eq!(c.gpr[2], 0xffff_ffff);
        // 1 - 2: borrow (CF), negative (SF), no overflow.
        assert_eq!(c.rflags & 0x8c1, 0x81);
    }

    #[test]
    fn trap_is_caught() {
        let mut a = Asm::new();
        a.movz(true, 0, 42, 0);
        a.brk(1);
        a.ret();
        let body = Code::new(&a.code);
        let mut c = Cpu::default();
        assert_eq!(run(&mut c, &body), Err(libc::SIGTRAP));
        assert_eq!(c.gpr[0], 42);
        // And the harness still works after.
        let mut b = Asm::new();
        b.ret();
        let body = Code::new(&b.code);
        assert!(run(&mut c, &body).is_ok());
    }
}
