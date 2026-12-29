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
    use host::CPU;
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
    // (Where to put the host stack back if the body is stopped by a signal.)
    a.mov_from_sp(t0);
    a.str(crate::a64::Size::X, t0, CPU, off::HOST_SP as i64);
    // The host's FPCR kept in x28's slot (x28 is restored last), the guest's from MXCSR.
    a.mrs_fpcr(28);
    a.ldr(crate::a64::Size::W, t0, CPU, off::MXCSR as i64);
    crate::lift::guest_fpcr(&mut a, t2, t0, t3);
    a.msr_fpcr(t2);
    crate::glue::load_flags(&mut a, t0, t2, t3);
    for i in 0..16 {
        a.ldr_q(host::xmm(i), CPU, off::XMM + 16 * i);
    }
    for i in 0..16 {
        a.ldr(crate::a64::Size::X, host::gpr(i), CPU, (off::GPR + 8 * i) as i64);
    }
    a.blr(t1);
    // (The body returned: the stack is as it was. Only a body stopped by a signal resumes at
    // RESUME, with the stack put back from the `Cpu`; not on return, as other calls on the
    // same `Cpu` (fibers on its thread) may have set it since.)
    let back = a.label();
    a.b(back);
    RESUME.store(a.len() as u64 * 4, std::sync::atomic::Ordering::Relaxed);
    a.ldr(crate::a64::Size::X, t0, CPU, off::HOST_SP as i64);
    a.mov_to_sp(t0);
    a.bind(back);
    for i in 0..16 {
        a.str(crate::a64::Size::X, host::gpr(i), CPU, (off::GPR + 8 * i) as i64);
    }
    for i in 0..16 {
        a.str_q(host::xmm(i), CPU, off::XMM + 16 * i);
    }
    a.msr_fpcr(28);
    crate::glue::store_flags(&mut a, t0, t1, t2);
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
    a.finish().expect("the harness");
    a
}

static HARNESS: std::sync::OnceLock<Code> = std::sync::OnceLock::new();
/// The harness's offset after the call of the body.
static RESUME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// While a body runs: the signal that stopped it, if one did.
    static TRAPPED: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    static RUNNING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Where the last signal stopped a body (its pc).
    static TRAPPED_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Translated code's address ranges (blobs), for the signal handler: a timer signal stops
/// only translated code (in host code, such as the interpreter, it could leave a lock held).
static GUEST_CODE: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Records `[start, end)` as translated code.
pub fn add_guest_code(start: u64, end: u64) {
    use std::sync::atomic::Ordering::SeqCst;
    for k in (0..16).step_by(2) {
        if GUEST_CODE[k].load(SeqCst) == start || GUEST_CODE[k].load(SeqCst) == 0 {
            GUEST_CODE[k + 1].store(end, SeqCst);
            GUEST_CODE[k].store(start, SeqCst);
            return;
        }
    }
}

fn in_guest_code(pc: u64) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    (0..16).step_by(2).any(|k| {
        let s = GUEST_CODE[k].load(SeqCst);
        s != 0 && pc >= s && pc < GUEST_CODE[k + 1].load(SeqCst)
    })
}

thread_local! {
    /// The `Cpu` of the body running on this thread.
    static CURRENT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The host address the last signal in a body stopped it at.
pub fn trapped_at() -> u64 {
    TRAPPED_AT.with(|t| t.get())
}

/// A signal in a running body: recorded, and the harness resumed after its call (which puts
/// the host stack back where it was).
extern "C" fn on_signal(sig: i32, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    // A first write to watched memory (crate::dirty): noted, and done.
    if (sig == libc::SIGSEGV || sig == libc::SIGBUS) && crate::dirty::on_fault(unsafe { (*info).si_addr } as u64) {
        return;
    }
    if !RUNNING.with(|r| r.get()) {
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
        return;
    }
    if sig == libc::SIGBUS && unsafe { crate::rt::fix_unaligned(ctx) } {
        return;
    }
    // ucontext_t.uc_mcontext (offset 48) -> mcontext64.__ss: x0-x28 at 16, pc at 272.
    let mc = unsafe { *((ctx as *const u8).add(48) as *const *mut u8) };
    let pc = unsafe { mc.add(272) as *mut u64 };
    if sig == libc::SIGALRM && !in_guest_code(unsafe { *pc }) {
        // In host code: again shortly.
        let t = libc::itimerval { it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 }, it_value: libc::timeval { tv_sec: 0, tv_usec: 1000 } };
        unsafe { libc::setitimer(libc::ITIMER_REAL, &t, std::ptr::null_mut()) };
        return;
    }
    TRAPPED.with(|t| t.set(sig));
    unsafe {
        TRAPPED_AT.with(|t| t.set(*pc));
        // The harness's registers as it expects them (host code may have been using them).
        *(mc.add(16 + 8 * host::CPU as usize) as *mut u64) = CURRENT.with(|c| c.get());
        *(mc.add(16 + 8 * 28) as *mut u64) = 0;
        *pc = HARNESS.get().unwrap().addr() + RESUME.load(std::sync::atomic::Ordering::Relaxed);
    }
}

fn install_handlers() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        for sig in [libc::SIGTRAP, libc::SIGILL, libc::SIGSEGV, libc::SIGBUS, libc::SIGFPE, libc::SIGALRM] {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_signal as *const () as usize;
            // (On their own stack: the fault may be the thread's stack running out.)
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    });
    // A signal stack for this thread, once.
    thread_local! {
        static ALT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if !ALT.with(|a| a.replace(true)) {
        const SIZE: usize = 256 << 10;
        let mem: &'static mut [u8] = Box::leak(vec![0u8; SIZE].into_boxed_slice());
        let st = libc::stack_t { ss_sp: mem.as_mut_ptr() as *mut _, ss_size: SIZE, ss_flags: 0 };
        unsafe { libc::sigaltstack(&st, std::ptr::null_mut()) };
    }
}

/// Runs `body` (translated code ending in `ret`) on `cpu`. A fault or trap in it ends it and
/// is returned (its signal number).
pub fn run(cpu: &mut Cpu, body: &Code) -> Result<(), i32> {
    run_at(cpu, body.addr())
}

/// Runs code at `body` on `cpu` through the harness, with no signal handling of its own (the
/// caller's handler sees what goes wrong; a runtime's, which calls
/// [`crate::rt::fix_unaligned`]).
pub fn enter_at(cpu: &mut Cpu, body: u64) {
    let h = HARNESS.get_or_init(|| Code::new(&harness().code));
    let f: extern "C" fn(*mut Cpu, u64) = unsafe { std::mem::transmute(h.addr()) };
    f(cpu, body);
}

/// [`run`] for code at `body`.
pub fn run_at(cpu: &mut Cpu, body: u64) -> Result<(), i32> {
    let h = HARNESS.get_or_init(|| Code::new(&harness().code));
    install_handlers();
    let f: extern "C" fn(*mut Cpu, u64) = unsafe { std::mem::transmute(h.addr()) };
    // (Nests: host code guest code called may run guest code again.)
    let outer = (TRAPPED.with(|t| t.replace(0)), CURRENT.with(|c| c.replace(cpu as *mut Cpu as u64)), RUNNING.with(|r| r.replace(true)));
    f(cpu, body);
    let trapped = TRAPPED.with(|t| t.replace(outer.0));
    CURRENT.with(|c| c.set(outer.1));
    RUNNING.with(|r| r.set(outer.2));
    match trapped {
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
            c.host_sp = 0;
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

    fn lifted(bytes: &[u8]) -> Code {
        let ins = iced_x86::Decoder::with_ip(64, bytes, crate::state::TEST_RIP, iced_x86::DecoderOptions::NONE).decode();
        assert_eq!(ins.len(), bytes.len());
        let mut a = Asm::new();
        crate::lift::Lifter::new(&mut a, crate::state::flag::ARITH).lift(&ins).unwrap();
        a.ret();
        a.finish().unwrap();
        Code::new(&a.code)
    }

    #[test]
    fn clzero_clears_the_line_alone() {
        #[repr(align(64))]
        struct Lines([u8; 192]);
        let body = lifted(&[0x0f, 0x01, 0xfc]);
        for at in [64, 65, 100, 127] {
            let mut m = Lines([0xaa; 192]);
            let mut c = Cpu { rflags: 0x202, ..Default::default() };
            c.gpr[0] = m.0.as_mut_ptr() as u64 + at;
            let rax = c.gpr[0];
            run(&mut c, &body).unwrap();
            assert_eq!(c.gpr[0], rax);
            let m = std::hint::black_box(&m);
            assert!(m.0[..64].iter().chain(&m.0[128..]).all(|&b| b == 0xaa) && m.0[64..128].iter().all(|&b| b == 0), "rax + {at}");
        }
    }

    #[test]
    fn pdep_and_pext() {
        // pdep ebx, esi, edi / pext ebx, esi, edi, and the 64-bit forms.
        for (w, x64) in [(0u8, false), (0x80, true)] {
            let dep = lifted(&[0xc4, 0xe2, 0x4b | w, 0xf5, 0xdf]);
            let ext = lifted(&[0xc4, 0xe2, 0x4a | w, 0xf5, 0xdf]);
            for (s, m) in [(0u64, 0u64), (!0, !0), (0x1234_5678_9abc_def0, 0x0f0f_00ff_8000_0001), (0xb5, 0xf0f0_f0f0), (!0, 1 << 63 | 1 << 31), (5, 0x7000_0000_0000_0007)] {
                let (mut want_dep, mut want_ext, mut k) = (0u64, 0u64, 0);
                for b in 0..if x64 { 64 } else { 32 } {
                    if m >> b & 1 != 0 {
                        want_dep |= (s >> k & 1) << b;
                        want_ext |= (s >> b & 1) << k;
                        k += 1;
                    }
                }
                for (body, want) in [(&dep, want_dep), (&ext, want_ext)] {
                    let mut c = Cpu { rflags: 0x202 | crate::state::flag::CF | crate::state::flag::ZF, ..Default::default() };
                    (c.gpr[3], c.gpr[6], c.gpr[7]) = (!0, s, m);
                    let before = c.rflags;
                    run(&mut c, body).unwrap();
                    assert_eq!((c.gpr[3], c.gpr[6], c.gpr[7]), (want, s, m), "{s:#x} {m:#x}");
                    assert_eq!(c.rflags & crate::state::flag::ARITH, before & crate::state::flag::ARITH);
                }
            }
        }
    }

    #[test]
    fn gathers_load_the_masked_lanes_alone() {
        let table: Vec<u32> = (0..65).map(|x| 0x1000 + x).collect();
        let table = std::hint::black_box(&table);
        let mid = table[32..].as_ptr() as u64;
        let q = |v: [u32; 4]| [v[0] as u64 | (v[1] as u64) << 32, v[2] as u64 | (v[3] as u64) << 32];
        let idx: [i32; 8] = [0, -32, 31, 7, -1, 2, 30, -5];
        let mask: [u32; 8] = [1 << 31, 0x7fff_ffff, !0, 0, !0, 1 << 31, 0, 1 << 31];
        let old: [u32; 8] = std::array::from_fn(|k| 0xaa00 + k as u32);
        let halves = |v: [u32; 8]| (q(v[..4].try_into().unwrap()), q(v[4..].try_into().unwrap()));
        let cpu = |ymm: bool| {
            let mut c = Cpu { rflags: 0x202, ..Default::default() };
            c.gpr[0] = mid - 8;
            for (r, v) in [(1, old), (2, idx.map(|x| x as u32)), (3, mask)] {
                (c.xmm[r], c.ymm_hi[r]) = halves(v);
            }
            if !ymm {
                c.ymm_hi[1] = [0; 2];
            }
            c
        };
        // vgatherdps and vpgatherdd: 1, [rax + 2 * 4 + 8], 3; 256 and 128 bits.
        for op in [0x92u8, 0x90] {
            for (l, n) in [(4u8, 8usize), (0, 4)] {
                let mut c = cpu(n == 8);
                run(&mut c, &lifted(&[0xc4, 0xe2, 0x61 | l, op, 0x4c, 0x90, 0x08])).unwrap();
                let want: [u32; 8] = std::array::from_fn(|k| if k >= n { 0 } else if mask[k] >> 31 != 0 { table[(32 + idx[k]) as usize] } else { old[k] });
                assert_eq!((c.xmm[1], c.ymm_hi[1]), halves(want), "{op:#x}, {n} lanes");
                assert_eq!((c.xmm[3], c.ymm_hi[3], c.xmm[2]), ([0; 2], [0; 2], halves(idx.map(|x| x as u32)).0), "the mask cleared, the indices kept");
            }
        }
        // vpgatherdq ymm1, [rax + xmm2 * 4 + 8], ymm3: 64-bit lanes, 32-bit indices.
        let mut c = cpu(true);
        run(&mut c, &lifted(&[0xc4, 0xe2, 0xe5, 0x90, 0x4c, 0x90, 0x08])).unwrap();
        let olds = [halves(old).0, halves(old).1].concat();
        let want: Vec<u64> = (0..4)
            .map(|k| {
                let at = (32 + idx[k]) as usize;
                if mask[2 * k + 1] >> 31 != 0 { table[at] as u64 | (table[at + 1] as u64) << 32 } else { olds[k] }
            })
            .collect();
        assert_eq!([c.xmm[1], c.ymm_hi[1]].concat(), want);
    }

    #[test]
    fn carryless_multiply() {
        let (x, y) = ([0x1234_5678_9abc_def0u64, 0x8000_0000_0000_0001], [0xffff_0000_1111_2222u64, 0xdead_beef_0bad_f00d]);
        for imm in [0u8, 1, 0x10, 0x11] {
            let mut c = Cpu { rflags: 0x202, ..Default::default() };
            (c.xmm[1], c.xmm[0]) = (x, y);
            // pclmulqdq xmm1, xmm0, imm
            run(&mut c, &lifted(&[0x66, 0x0f, 0x3a, 0x44, 0xc8, imm])).unwrap();
            let (a, b) = (x[(imm & 1) as usize], y[(imm >> 4) as usize]);
            let want = (0..64).filter(|k| b >> k & 1 != 0).fold(0u128, |r, k| r ^ (a as u128) << k);
            assert_eq!(c.xmm[1], [want as u64, (want >> 64) as u64], "imm {imm:#x}");
            assert_eq!(c.xmm[0], y);
        }
    }

    #[test]
    fn double_shifts_of_16_bits() {
        use crate::state::flag;
        // shld si, cx, n and shrd dx, cx, n, against the definition by hand.
        for n in 1..16u32 {
            for (op, modrm, d, left) in [(0xa4u8, 0xceu8, 6, true), (0xac, 0xca, 2, false)] {
                let body = lifted(&[0x66, 0x0f, op, modrm, n as u8]);
                for (x, y) in [(0x1234u32, 0xabcdu32), (0, 0), (0xffff, 0), (0, 0xffff), (0x8000, 1), (1, 0x8000), (0x7fff, 0xffff)] {
                    let mut c = Cpu { rflags: 0x202 | flag::ARITH, ..Default::default() };
                    let high = 0x5555_6666_7777_0000u64;
                    (c.gpr[d], c.gpr[1]) = (high | x as u64, high | y as u64);
                    run(&mut c, &body).unwrap();
                    let (want, cf) = if left { ((x << n | y >> (16 - n)) & 0xffff, x >> (16 - n) & 1) } else { ((x >> n | y << (16 - n)) & 0xffff, x >> (n - 1) & 1) };
                    assert_eq!(c.gpr[d], high | want as u64, "{x:#x} {y:#x} by {n}, left {left}");
                    let mut f = 0;
                    for (on, bit) in [(cf != 0, flag::CF), (want == 0, flag::ZF), (want & 0x8000 != 0, flag::SF), ((want as u8).count_ones() % 2 == 0, flag::PF)] {
                        f |= if on { bit } else { 0 };
                    }
                    // (OF is defined for a shift by 1 only, AF never.)
                    let mut mask = flag::ARITH & !flag::AF & !flag::OF;
                    if n == 1 {
                        mask |= flag::OF;
                        f |= if (want ^ x) & 0x8000 != 0 { flag::OF } else { 0 };
                    }
                    assert_eq!(c.rflags & mask, f, "flags: {x:#x} {y:#x} by {n}, left {left}");
                }
            }
        }
    }

    #[test]
    fn adcx_changes_the_carry_alone() {
        use crate::state::flag;
        // adcx rbx, rax; adcx r9d, r8d (Rosetta has no ADX: x86's results by hand).
        let cases = [(&[0x66u8, 0x48, 0x0f, 0x38, 0xf6, 0xd8][..], 3, 0, u64::MAX), (&[0x66, 0x45, 0x0f, 0x38, 0xf6, 0xc8][..], 9, 8, u32::MAX as u64)];
        for (bytes, d, s, max) in cases {
            let ins = iced_x86::Decoder::with_ip(64, bytes, crate::state::TEST_RIP, iced_x86::DecoderOptions::NONE).decode();
            assert_eq!(ins.mnemonic(), iced_x86::Mnemonic::Adcx);
            let mut a = Asm::new();
            crate::lift::Lifter::new(&mut a, flag::ARITH).lift(&ins).unwrap();
            a.ret();
            a.finish().unwrap();
            let body = Code::new(&a.code);
            for (x, y) in [(5, 6), (max, 0), (max, 1), (max, max), (0, 0)] {
                for other in [0, flag::ARITH & !flag::CF, flag::ZF, flag::OF | flag::SF] {
                    for cf in [0, flag::CF] {
                        let mut c = Cpu { rflags: 0x202 | other | cf, ..Default::default() };
                        c.gpr[d] = x;
                        c.gpr[s] = y;
                        run(&mut c, &body).unwrap();
                        let sum = x as u128 + y as u128 + (cf != 0) as u128;
                        assert_eq!(c.gpr[d], sum as u64 & max);
                        let carry = if sum > max as u128 { flag::CF } else { 0 };
                        assert_eq!(c.rflags & flag::ARITH, other | carry, "{x:#x} + {y:#x}, flags {other:#x}, cf {cf}");
                    }
                }
            }
        }
    }

    /// SHA-1's instructions against Intel's definitions of them, in plain arithmetic (Rosetta
    /// has none to compare with).
    #[test]
    fn sha1_instructions() {
        // Lanes, the lowest first.
        fn rounds(x: [u32; 4], w: [u32; 4], k: usize) -> [u32; 4] {
            let [mut d, mut c, mut b, mut a] = x;
            let mut e = 0u32;
            for r in 0..4 {
                let f = match k {
                    0 => (b & c) ^ (!b & d),
                    2 => (b & c) ^ (b & d) ^ (c & d),
                    _ => b ^ c ^ d,
                };
                let t = f.wrapping_add(a.rotate_left(5)).wrapping_add(w[3 - r]).wrapping_add(e).wrapping_add([0x5a82_7999, 0x6ed9_eba1, 0x8f1b_bcdc, 0xca62_c1d6][k]);
                (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
            }
            [d, c, b, a]
        }
        let nexte = |x: [u32; 4], y: [u32; 4]| [y[0], y[1], y[2], y[3].wrapping_add(x[3].rotate_left(30))];
        let msg1 = |x: [u32; 4], y: [u32; 4]| [y[2] ^ x[0], y[3] ^ x[1], x[0] ^ x[2], x[1] ^ x[3]];
        let msg2 = |x: [u32; 4], y: [u32; 4]| {
            let w16 = (x[3] ^ y[2]).rotate_left(1);
            [(x[0] ^ w16).rotate_left(1), (x[1] ^ y[0]).rotate_left(1), (x[2] ^ y[1]).rotate_left(1), w16]
        };
        let pack = |v: [u32; 4]| [v[0] as u64 | (v[1] as u64) << 32, v[2] as u64 | (v[3] as u64) << 32];
        let vals = [[0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476], [0x8000_0001, 0xffff_ffff, 0, 0x7fff_fffe], [0xc3d2_e1f0, 0x6162_6380, 0x18, 0xdead_beef]];
        // op xmm1, xmm2 and op xmm3, xmm3 (one register twice).
        for (tail, d, s) in [(&[0xcau8][..], 1usize, 2usize), (&[0xdb][..], 3, 3)] {
            for op in 0..7usize {
                let mut bytes = match op {
                    0..4 => vec![0x0f, 0x3a, 0xcc],
                    _ => vec![0x0f, 0x38, [0xc8, 0xc9, 0xca][op - 4]],
                };
                bytes.extend_from_slice(tail);
                if op < 4 {
                    bytes.push(op as u8);
                }
                let ins = iced_x86::Decoder::with_ip(64, &bytes, crate::state::TEST_RIP, iced_x86::DecoderOptions::NONE).decode();
                let mut a = Asm::new();
                crate::lift::Lifter::new(&mut a, 0).lift(&ins).unwrap();
                a.ret();
                a.finish().unwrap();
                let body = Code::new(&a.code);
                for x in vals {
                    for y in vals {
                        let y = if d == s { x } else { y };
                        let mut c = Cpu::default();
                        c.xmm[s] = pack(y);
                        c.xmm[d] = pack(x);
                        c.ymm_hi[d] = [5, 6];
                        run(&mut c, &body).unwrap();
                        let want = match op {
                            0..4 => rounds(x, y, op),
                            4 => nexte(x, y),
                            5 => msg1(x, y),
                            _ => msg2(x, y),
                        };
                        assert_eq!(c.xmm[d], pack(want), "{ins}: {x:x?} {y:x?}");
                        assert_eq!(c.ymm_hi[d], [5, 6], "{ins}: the upper half stays");
                    }
                }
            }
        }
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
