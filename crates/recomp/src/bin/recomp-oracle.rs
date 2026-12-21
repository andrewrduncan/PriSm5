//! The x86 side of the instruction tests: an x86-64 process that runs one instruction on a given
//! state and reports the state after it. On macOS, the x86_64 binary can run under Rosetta.
//!
//! Requests on stdin, one at a time, each led by its kind (a byte):
//! - 0, an instruction: the instruction (1 length byte, 15 bytes, encoded for [`TEST_RIP`]), a
//!   [`Cpu`] and the [`TEST_MEM_SIZE`] bytes of memory at [`TEST_MEM`]. Reply: the `Cpu` and the
//!   memory after the instruction.
//! - 1, a module's image for function calls: its length (u64) and bytes (relocated for
//!   [`FN_IMAGE`]), the count of its writable ranges (u64) and each range (two u64). Reply: a
//!   byte.
//! - 2, a function call: the function's address (u64), a `Cpu` (its `rsp` in the window, the
//!   return address [`FN_EXIT`] on its stack) and the [`FN_WINDOW_SIZE`] bytes at [`FN_WINDOW`].
//!   The writable ranges are as loaded (each call puts back what it wrote). Reply: the signal
//!   that stopped the call (i32, 0 if it returned) and where (u64), the `Cpu`, the window, a
//!   hash of what the call changed in the writable ranges, and the address of the fault that
//!   stopped it (u64, 0 for none).
//!
//! - 3, memory to map read-only (what the other process has mapped near the image, so the two
//!   see the same memory): its address (u64), length (u64) and bytes. Reply: a byte.
//!
//! - 4, the time a call may take (u64 ms; 250 at first). Reply: a byte.
//!
//! `fs_base` is not applied.

#[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
fn main() {
    eprintln!("recomp-oracle uses the macOS x86_64 signal ABI: build it for x86_64-apple-darwin");
    std::process::exit(2);
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
fn main() {
    oracle::main();
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
mod oracle {
    use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Instruction, InstructionBlock, MemoryOperand, Register};
    use recomp::state::{Cpu, FN_IMAGE, FN_IMPORT, FN_WINDOW, FN_WINDOW_SIZE, TEST_MEM, TEST_MEM_SIZE, TEST_RIP, off};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

    static RUNNING: AtomicBool = AtomicBool::new(false);
    static STOPPED_BY: AtomicI32 = AtomicI32::new(0);
    static STOPPED_AT: AtomicU64 = AtomicU64::new(0);
    /// The address a fault was on (si_addr).
    static FAULT_ADDR: AtomicU64 = AtomicU64::new(0);
    /// The host's stack pointer and MXCSR as the entry stub keeps them at HOST_RSP and
    /// HOST_MXCSR, from the last call that returned (0: none yet), and the stubs' bytes.
    static GOOD_RSP: AtomicU64 = AtomicU64::new(0);
    static GOOD_MXCSR: AtomicU64 = AtomicU64::new(0);
    static STUB_CODE: std::sync::OnceLock<(Vec<u8>, Vec<u8>)> = std::sync::OnceLock::new();
    /// Added to the signal reported when the called code wrote over the stubs' data (the call
    /// got home only with what was kept here).
    pub const CLOBBERED: i32 = 0x100;

    unsafe extern "C" {
        /// Sets the thread's `gs` base (its pthread TSD base, on macOS).
        fn _thread_set_tsd_base(base: *mut libc::c_void);
    }
    /// This thread's own `gs` base (set once), and the called code's while it runs (0: none).
    static HOST_GS: AtomicU64 = AtomicU64::new(0);
    static GUEST_GS: AtomicU64 = AtomicU64::new(0);

    /// The thread's TSD base: where a pthread key's value is, less the key's slot.
    fn find_host_gs() -> u64 {
        unsafe {
            let mut k: libc::pthread_key_t = 0;
            assert_eq!(libc::pthread_key_create(&mut k, None), 0);
            const MARK: u64 = 0x5eed_0bad_c0de_1234;
            libc::pthread_setspecific(k, MARK as *const _);
            let me = libc::pthread_self() as *const u64;
            let i = (0..4096).find(|&i| *me.add(i) == MARK).expect("finding the thread's TSD");
            libc::pthread_setspecific(k, std::ptr::null());
            me.add(i) as u64 - 8 * k as u64
        }
    }

    fn set_gs(b: u64) {
        unsafe { _thread_set_tsd_base(b as *mut _) };
    }

    /// A signal in a called function: recorded, and the function left through the way back.
    extern "C" fn on_signal(sig: i32, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
        // (The host's own `gs` first: the called code may have had its thread pointer there.)
        let guest_gs = GUEST_GS.load(Ordering::SeqCst);
        if guest_gs != 0 {
            set_gs(HOST_GS.load(Ordering::SeqCst));
        }
        // A first write to the module's data: noted, and done.
        if (sig == libc::SIGSEGV || sig == libc::SIGBUS) && recomp::dirty::on_fault(unsafe { (*info).si_addr } as u64) {
            if guest_gs != 0 {
                set_gs(guest_gs);
            }
            return;
        }
        if !RUNNING.load(Ordering::SeqCst) {
            unsafe {
                libc::signal(sig, libc::SIG_DFL);
                libc::raise(sig);
            }
            return;
        }
        unsafe {
            let uc = ctx as *mut libc::ucontext_t;
            let mc = (*uc).uc_mcontext;
            // The way back itself faulting: the called code wrote over the stubs or their
            // data (the host stack pointer, say). Both put back as they were, and home; the
            // call's own stop stays as recorded.
            let rip = (*mc).__ss.__rip;
            let (entry, back) = STUB_CODE.get().map(|c| (c.0.len() as u64, c.1.len() as u64)).unwrap_or((0, 0));
            if (rip >= STUB && rip < STUB + entry) || (rip >= BACK && rip < BACK + back) {
                let rsp = GOOD_RSP.load(Ordering::SeqCst);
                if rsp == 0 {
                    libc::abort();
                }
                let c = STUB_CODE.get().unwrap();
                std::ptr::copy_nonoverlapping(c.0.as_ptr(), STUB as *mut u8, c.0.len());
                std::ptr::copy_nonoverlapping(c.1.as_ptr(), BACK as *mut u8, c.1.len());
                *(FN_IMPORT as *mut [u8; 2]) = [0x0f, 0x0b];
                *(HOST_RSP as *mut u64) = rsp;
                *(HOST_MXCSR as *mut u32) = GOOD_MXCSR.load(Ordering::SeqCst) as u32;
                STOPPED_BY.fetch_or(CLOBBERED, Ordering::SeqCst);
                GUEST_GS.store(0, Ordering::SeqCst);
                (*mc).__ss.__rip = BACK;
                return;
            }
            STOPPED_BY.store(sig, Ordering::SeqCst);
            STOPPED_AT.store((*mc).__ss.__rip, Ordering::SeqCst);
            FAULT_ADDR.store((*info).si_addr as u64, Ordering::SeqCst);
            GUEST_GS.store(0, Ordering::SeqCst);
            (*mc).__ss.__rip = BACK;
        }
    }

    fn set_timer(ms: i64) {
        let t = libc::itimerval { it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 }, it_value: libc::timeval { tv_sec: ms / 1000, tv_usec: ((ms % 1000) * 1000) as i32 } };
        unsafe { libc::setitimer(libc::ITIMER_REAL, &t, std::ptr::null_mut()) };
    }

    fn page_of(img: &[u8], p: u64) -> Vec<u8> {
        recomp::dirty::page_in(img, FN_IMAGE, p)
    }
    use std::io::{Read, Write};

    const STUB: u64 = TEST_MEM + 0x10_0000;
    const BACK: u64 = TEST_MEM + 0x10_0c00;
    const DATA: u64 = TEST_MEM + 0x10_1000;
    const IN: u64 = DATA;
    const OUT: u64 = DATA + 0x400;
    const HOST_RSP: u64 = DATA + 0x800;
    const HOST_MXCSR: u64 = DATA + 0x808;
    /// The x87 state, as an fxsave image.
    const FX: u64 = DATA + 0xa00;
    const SPAN: usize = 0x10_2000;

    fn m(addr: u64) -> MemoryOperand {
        MemoryOperand::with_base_displ(Register::RIP, addr as i64)
    }

    const GPRS: [Register; 16] = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::RBX,
        Register::RSP,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    const SAVED: [Register; 6] = [Register::RBX, Register::RBP, Register::R12, Register::R13, Register::R14, Register::R15];

    fn xmm(i: usize) -> Register {
        unsafe { std::mem::transmute::<u8, Register>(Register::XMM0 as u8 + i as u8) }
    }
    fn ymm(i: usize) -> Register {
        unsafe { std::mem::transmute::<u8, Register>(Register::YMM0 as u8 + i as u8) }
    }

    fn encode(ip: u64, list: &[Instruction]) -> Vec<u8> {
        let block = InstructionBlock::new(list, ip);
        BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).expect("stub encodes").code_buffer
    }

    /// The entry (at STUB) and the return path (at BACK).
    fn stubs() -> (Vec<u8>, Vec<u8>) {
        let i1 = |c, a: MemoryOperand| Instruction::with1(c, a).unwrap();
        let r1 = |c, a: Register| Instruction::with1(c, a).unwrap();
        let mut e = Vec::new();
        for r in SAVED {
            e.push(r1(Code::Push_r64, r));
        }
        e.push(Instruction::with2(Code::Mov_rm64_r64, m(HOST_RSP), Register::RSP).unwrap());
        e.push(i1(Code::Stmxcsr_m32, m(HOST_MXCSR)));
        e.push(i1(Code::Fxrstor64_m512byte, m(FX)));
        e.push(i1(Code::Ldmxcsr_m32, m(IN + off::MXCSR as u64)));
        e.push(i1(Code::Push_rm64, m(IN + off::RFLAGS as u64)));
        e.push(Instruction::with(Code::Popfq));
        for i in 0..16 {
            e.push(Instruction::with2(Code::VEX_Vmovdqu_xmm_xmmm128, xmm(i), m(IN + (off::XMM + 16 * i as u32) as u64)).unwrap());
            e.push(Instruction::with4(Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8, ymm(i), ymm(i), m(IN + (off::YMM_HI + 16 * i as u32) as u64), 1).unwrap());
        }
        for (i, r) in GPRS.iter().enumerate() {
            e.push(Instruction::with2(Code::Mov_r64_rm64, *r, m(IN + 8 * i as u64)).unwrap());
        }
        e.push(Instruction::with_branch(Code::Jmp_rel32_64, TEST_RIP).unwrap());
        let mut b = Vec::new();
        for (i, r) in GPRS.iter().enumerate() {
            b.push(Instruction::with2(Code::Mov_rm64_r64, m(OUT + 8 * i as u64), *r).unwrap());
        }
        b.push(Instruction::with2(Code::Mov_r64_rm64, Register::RSP, m(HOST_RSP)).unwrap());
        b.push(Instruction::with(Code::Pushfq));
        b.push(i1(Code::Pop_rm64, m(OUT + off::RFLAGS as u64)));
        b.push(Instruction::with(Code::Cld));
        for i in 0..16 {
            b.push(Instruction::with2(Code::VEX_Vmovdqu_xmmm128_xmm, m(OUT + (off::XMM + 16 * i as u32) as u64), xmm(i)).unwrap());
            b.push(Instruction::with3(Code::VEX_Vextractf128_xmmm128_ymm_imm8, m(OUT + (off::YMM_HI + 16 * i as u32) as u64), ymm(i), 1).unwrap());
        }
        b.push(i1(Code::Stmxcsr_m32, m(OUT + off::MXCSR as u64)));
        b.push(i1(Code::Fxsave64_m512byte, m(FX)));
        b.push(i1(Code::Ldmxcsr_m32, m(HOST_MXCSR)));
        b.push(Instruction::with(Code::VEX_Vzeroupper));
        for r in SAVED.iter().rev() {
            b.push(r1(Code::Pop_r64, *r));
        }
        b.push(Instruction::with(Code::Retnq));
        (encode(STUB, &e), encode(BACK, &b))
    }

    pub fn main() {
        unsafe {
            let p = libc::mmap(TEST_MEM as *mut _, SPAN, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
            assert_eq!(p as u64, TEST_MEM, "mapping the test window");
        }
        HOST_GS.store(find_host_gs(), Ordering::SeqCst);
        let (entry, back) = stubs();
        let put = |at: u64, b: &[u8]| unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len()) };
        put(STUB, &entry);
        put(BACK, &back);
        let _ = STUB_CODE.set((entry.clone(), back.clone()));
        let run: extern "C" fn() = unsafe { std::mem::transmute(STUB) };
        unsafe {
            // (On a stack of their own: the guest's is the window, compared after.)
            let alt = vec![0u8; 1 << 20].leak();
            let ss = libc::stack_t { ss_sp: alt.as_mut_ptr() as *mut _, ss_size: alt.len(), ss_flags: 0 };
            libc::sigaltstack(&ss, std::ptr::null_mut());
            for sig in [libc::SIGTRAP, libc::SIGILL, libc::SIGSEGV, libc::SIGBUS, libc::SIGFPE, libc::SIGALRM] {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = on_signal as *const () as usize;
                sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigaction(sig, &sa, std::ptr::null_mut());
            }
        }
        // ud2 where imports are bound.
        put(FN_IMPORT, &[0x0f, 0x0b]);
        // The page of the stubs, the way back and that ud2, as set up: put back before every
        // function call (called code may write anywhere).
        let stub_page: Vec<u8> = unsafe { std::slice::from_raw_parts(STUB as *const u8, 0x1000) }.to_vec();
        let mut stdin = std::io::stdin().lock();
        let mut stdout = std::io::stdout().lock();
        let mut req = vec![0u8; 16 + off::SIZE as usize + TEST_MEM_SIZE];
        let mut pristine: Vec<u8> = Vec::new();
        let mut timeout_ms: i64 = 250;
        let set_fx = |cpu: &[u8]| {
            // The x87 part of the fxsave image from the Cpu's (MXCSR valid in it).
            let x87 = &cpu[off::X87 as usize..off::X87 as usize + 160];
            let mut fx = [0u8; 160];
            fx.copy_from_slice(x87);
            fx[6..24].fill(0);
            fx[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
            fx[28..32].copy_from_slice(&0xffffu32.to_le_bytes());
            put(FX, &fx);
        };
        let out_cpu = || {
            let out = unsafe { std::slice::from_raw_parts(OUT as *const u8, off::SIZE as usize) };
            let mut cpu = Cpu::from_bytes(out);
            cpu.fs_base = 0;
            let fx = unsafe { std::slice::from_raw_parts(FX as *const u8, 160) };
            cpu.x87[0..6].copy_from_slice(&fx[0..6]);
            cpu.x87[32..160].copy_from_slice(&fx[32..160]);
            cpu
        };
        let u64_in = |r: &mut dyn Read| -> Option<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).ok()?;
            Some(u64::from_le_bytes(b))
        };
        loop {
            let mut kind = [0u8; 1];
            if stdin.read_exact(&mut kind).is_err() {
                return;
            }
            match kind[0] {
                0 => {
                    if stdin.read_exact(&mut req).is_err() {
                        return;
                    }
                    let n = req[0] as usize;
                    let mut code = req[1..1 + n].to_vec();
                    // jmp BACK
                    let rel = (BACK as i64 - (TEST_RIP as i64 + n as i64 + 5)) as i32;
                    code.push(0xe9);
                    code.extend_from_slice(&rel.to_le_bytes());
                    put(TEST_RIP, &code);
                    put(IN, &req[16..16 + off::SIZE as usize]);
                    set_fx(&req[16..16 + off::SIZE as usize]);
                    put(TEST_MEM, &req[16 + off::SIZE as usize..]);
                    run();
                    let cpu = out_cpu();
                    let mem = unsafe { std::slice::from_raw_parts(TEST_MEM as *const u8, TEST_MEM_SIZE) };
                    stdout.write_all(cpu.as_bytes()).unwrap();
                    stdout.write_all(mem).unwrap();
                }
                1 => {
                    let Some(len) = u64_in(&mut stdin) else { return };
                    let mut img = vec![0u8; len as usize];
                    if stdin.read_exact(&mut img).is_err() {
                        return;
                    }
                    let Some(n) = u64_in(&mut stdin) else { return };
                    let mut ranges = Vec::new();
                    for _ in 0..n {
                        let (Some(a), Some(b)) = (u64_in(&mut stdin), u64_in(&mut stdin)) else { return };
                        ranges.push((a, b));
                    }
                    unsafe {
                        let span = (len as usize).div_ceil(0x4000) * 0x4000;
                        let p = libc::mmap(FN_IMAGE as *mut _, span, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
                        assert_eq!(p as u64, FN_IMAGE, "mapping the image");
                        let p = libc::mmap(FN_WINDOW as *mut _, FN_WINDOW_SIZE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
                        assert_eq!(p as u64, FN_WINDOW, "mapping the window");
                    }
                    put(FN_IMAGE, &img);
                    recomp::dirty::track(&ranges.iter().map(|&(a, b)| (FN_IMAGE + a, FN_IMAGE + b)).collect::<Vec<_>>());
                    pristine = img;
                    stdout.write_all(&[1]).unwrap();
                }
                2 => {
                    let Some(rip) = u64_in(&mut stdin) else { return };
                    let mut c = vec![0u8; off::SIZE as usize];
                    let mut w = vec![0u8; FN_WINDOW_SIZE];
                    if stdin.read_exact(&mut c).is_err() || stdin.read_exact(&mut w).is_err() {
                        return;
                    }
                    put(STUB, &stub_page);
                    put(FN_WINDOW, &w);
                    // jmp [rip+0]; the function's address.
                    let mut code = vec![0xff, 0x25, 0, 0, 0, 0];
                    code.extend_from_slice(&rip.to_le_bytes());
                    put(TEST_RIP, &code);
                    put(IN, &c);
                    set_fx(&c);
                    STOPPED_BY.store(0, Ordering::SeqCst);
                    STOPPED_AT.store(0, Ordering::SeqCst);
                    FAULT_ADDR.store(0, Ordering::SeqCst);
                    recomp::dirty::arm();
                    RUNNING.store(true, Ordering::SeqCst);
                    set_timer(timeout_ms);
                    // The call's thread pointer in `gs` (the image has `gs:` for `fs:`).
                    let tp = u64::from_le_bytes(c[off::FS_BASE as usize..off::FS_BASE as usize + 8].try_into().unwrap());
                    if tp != 0 {
                        GUEST_GS.store(tp, Ordering::SeqCst);
                        set_gs(tp);
                    }
                    run();
                    if tp != 0 {
                        GUEST_GS.store(0, Ordering::SeqCst);
                        set_gs(HOST_GS.load(Ordering::SeqCst));
                    }
                    set_timer(0);
                    RUNNING.store(false, Ordering::SeqCst);
                    if STOPPED_BY.load(Ordering::SeqCst) & CLOBBERED == 0 {
                        GOOD_RSP.store(unsafe { *(HOST_RSP as *const u64) }, Ordering::SeqCst);
                        GOOD_MXCSR.store(unsafe { *(HOST_MXCSR as *const u32) } as u64, Ordering::SeqCst);
                    }
                    let cpu = out_cpu();
                    // (What the call changed in the module's data, put back.)
                    let h = recomp::dirty::settle(|p| page_of(&pristine, p));
                    stdout.write_all(&STOPPED_BY.load(Ordering::SeqCst).to_le_bytes()).unwrap();
                    stdout.write_all(&STOPPED_AT.load(Ordering::SeqCst).to_le_bytes()).unwrap();
                    stdout.write_all(cpu.as_bytes()).unwrap();
                    stdout.write_all(unsafe { std::slice::from_raw_parts(FN_WINDOW as *const u8, FN_WINDOW_SIZE) }).unwrap();
                    stdout.write_all(&h.to_le_bytes()).unwrap();
                    stdout.write_all(&FAULT_ADDR.load(Ordering::SeqCst).to_le_bytes()).unwrap();
                }
                4 => {
                    let Some(ms) = u64_in(&mut stdin) else { return };
                    timeout_ms = ms as i64;
                    stdout.write_all(&[1]).unwrap();
                }
                3 => {
                    let (Some(at), Some(len)) = (u64_in(&mut stdin), u64_in(&mut stdin)) else { return };
                    let mut b = vec![0u8; len as usize];
                    if stdin.read_exact(&mut b).is_err() {
                        return;
                    }
                    unsafe {
                        let span = (len as usize).div_ceil(0x4000) * 0x4000;
                        let p = libc::mmap(at as *mut _, span, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
                        assert_eq!(p as u64, at, "mapping {at:#x}");
                        std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len());
                        libc::mprotect(p, span, libc::PROT_READ);
                    }
                    stdout.write_all(&[1]).unwrap();
                }
                k => panic!("request kind {k}"),
            }
            stdout.flush().unwrap();
        }
    }
}
