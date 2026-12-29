//! Translated code and host code calling each other, for a runtime that runs a title's code
//! translated (native arm64): bridges that let guest code call host functions (the runtime's
//! HLE, `extern "C"`) as if they were guest functions, and calls from the host into guest code.
//!
//! A host function is bound to a guest address (the value the loader writes in the import's
//! slot, normally the host function's own address): [`bind_host`]. Guest code calling or
//! jumping there goes through `dispatch` to the function's bridge, which
//! - keeps the guest's callee-saved registers (rbx, rbp, rsp, r12-r15: x3, x5, x4, x12-x15,
//!   which AAPCS64 doesn't keep) and its FPCR, and puts the host's FPCR in place;
//! - moves the integer arguments from the SysV registers (rdi, rsi, rdx, rcx, r8, r9) into
//!   x0-x5, the first two the guest passed on its stack into x6 and x7, and the next eight
//!   onto the host's stack (where AAPCS64 passes the 9th on); vector arguments are in place
//!   (xmm0-7 are v0-v7);
//! - calls the function, its result left where the guest expects it (x0 is rax, v0 xmm0; a
//!   second word, x1, goes to rdx);
//! - and returns as a translated `ret` does.
//!
//! The guest's stack pointer is also stored in its `Cpu` while the host function runs, so a
//! call back into guest code from it ([`call`]) runs below the caller's frame; so are the
//! registers a call keeps, for what reads the title's state at a call (a collector's roots).

use crate::a64::{Asm, Label, Shift, Size, SP};
use crate::state::{Cpu, host, off};
use std::sync::Mutex;

/// The pthread key whose value is the running thread's `Cpu` ([`set_current`]): bridges read
/// it back after the host function (which may have moved the guest's context to another
/// thread: a fiber resumed there).
static CPU_KEY: std::sync::OnceLock<libc::pthread_key_t> = std::sync::OnceLock::new();

fn cpu_key() -> libc::pthread_key_t {
    *CPU_KEY.get_or_init(|| {
        let mut k: libc::pthread_key_t = 0;
        assert_eq!(unsafe { libc::pthread_key_create(&mut k, None) }, 0, "a pthread key for the Cpu");
        assert!(k < 4000, "pthread key {k} beyond a load's reach");
        k
    })
}

/// Makes `cpu` the running thread's: the one translated code uses from its next host call on.
pub fn set_current(cpu: *mut Cpu) {
    unsafe { libc::pthread_setspecific(cpu_key(), cpu as *const _) };
}

/// The running thread's `Cpu` ([`set_current`]; null: none).
pub fn current() -> *mut Cpu {
    unsafe { libc::pthread_getspecific(cpu_key()) as *mut Cpu }
}

/// The guest address host code's calls into guest code return to (no code is there: it
/// resolves to a module's `exit` stub).
pub const GUEST_EXIT: u64 = 0x7ff0_dead_0000;

struct Bridges {
    /// The JIT region bridges are written into, and how much of it is used.
    at: u64,
    used: u64,
    /// The shared part of every bridge.
    shared: u64,
}

const REGION: u64 = 1 << 20;
static BRIDGES: Mutex<Option<Bridges>> = Mutex::new(None);

/// Writes `words` at the end of the bridges' region; their address.
fn put(b: &mut Bridges, words: &[u32]) -> u64 {
    let at = b.at + b.used;
    assert!(b.used + 4 * words.len() as u64 <= REGION, "out of room for host bridges");
    unsafe { crate::rt::write_code(at, words) };
    b.used += (4 * words.len() as u64).next_multiple_of(16);
    at
}

/// `d` = the host address of the guest address in `g` (`platform::guestspace`: a table entry
/// per window says whether it is relocated), with `t` as scratch (d, t distinct from g unless
/// d is g). Just a copy when relocation is off. `t` must not be `d`.
pub fn host_address(a: &mut Asm, d: u32, g: u32, t: u32) {
    let table = platform::guestspace::table();
    if table == 0 {
        if d != g {
            a.mov(true, d, g);
        }
        return;
    }
    use platform::guestspace::{ADDRESS_BITS, WINDOW_SHIFT};
    a.mov_imm(true, t, table);
    a.ubfx(true, d, g, WINDOW_SHIFT, ADDRESS_BITS - WINDOW_SHIFT);
    a.ldr_reg(Size::B, d, t, d, false);
    a.add_sh(true, d, g, d, Shift::Lsl, platform::guestspace::base_shift());
}

/// The shared bridge: x16 = the host function. Entered as a guest function is (`dispatch`
/// branched here; the call's host-stack pair on top, lr its host return address).
fn shared(ret_miss: u64, key: u64) -> Vec<u32> {
    let mut a = Asm::new();
    let (rsp, cpu) = (host::gpr(4), host::CPU);
    // Frame: [0, 64) the stack arguments, [64, 128) x3 x4 x5 x12 x13 x14 x15 and the guest's
    // FPCR, [128, 144) its MXCSR and x87 control word. (Those two are in the thread's `Cpu`,
    // which the thread's fibers share: a fiber switched away from in the call gets its own
    // back with its FPCR, as the x86 switch keeps them per fiber.)
    a.sub_imm(true, SP, SP, 144);
    a.stp(3, 4, SP, 64);
    a.stp(5, 12, SP, 80);
    a.stp(13, 14, SP, 96);
    a.mrs_fpcr(17);
    a.stp(15, 17, SP, 112);
    a.ldr(Size::W, 17, cpu, off::MXCSR as i64);
    a.str(Size::W, 17, SP, 128);
    a.ldr(Size::H, 17, cpu, off::X87 as i64);
    a.str(Size::H, 17, SP, 136);
    // (rbx and rsp, rbp, r12 to r15.)
    const { assert!(host::gpr(3) == 3 && host::gpr(5) == 5 && host::gpr(12) == 12 && host::gpr(15) == 15) };
    a.stp(3, rsp, cpu, off::GPR as i32 + 8 * 3);
    a.str(Size::X, 5, cpu, (off::GPR + 8 * 5) as i64);
    a.stp(12, 13, cpu, off::GPR as i32 + 8 * 12);
    a.stp(14, 15, cpu, off::GPR as i32 + 8 * 14);
    // (The guest's stack arguments: the 7th and 8th go in x6 and x7, the rest on the host's
    // stack.)
    // (x20: the guest stack's host address, `host_address`.)
    host_address(&mut a, 20, rsp, 17);
    for k in 0..4 {
        a.ldp(17, 19, 20, 24 + 16 * k);
        a.stp(17, 19, SP, 16 * k);
    }
    a.mov(true, 19, 16);
    a.mov(true, 16, host::gpr(1));
    a.mov(true, 17, host::gpr(2));
    a.mov(true, 0, host::gpr(7));
    a.mov(true, 1, host::gpr(6));
    a.mov(true, 2, 17);
    a.mov(true, 3, 16);
    a.mov(true, 4, host::gpr(8));
    a.mov(true, 5, host::gpr(9));
    a.ldp(6, 7, 20, 8);
    // (The host's FPCR: x28 holds it while guest code runs.)
    a.msr_fpcr(28);
    // (Barriers around the host function: its plain accesses of guest memory stay after the
    // guest's before it and before the guest's after it, as x86's order has them.)
    a.dmb_ish();
    a.blr(19);
    a.dmb_ish();
    a.mov(true, host::gpr(2), 1);
    // The thread's `Cpu` (this may be another thread than the call came from): its pthread
    // key's slot, from the thread's TSD base (TPIDRRO_EL0; its low 3 bits aren't the base's).
    a.emit(0xd53b_d060 | 16); // mrs x16, tpidrro_el0
    a.and_imm(true, 16, 16, !7u64);
    a.ldr(Size::X, cpu, 16, 8 * key as i64);
    a.ldr(Size::W, 16, SP, 128);
    a.str(Size::W, 16, cpu, off::MXCSR as i64);
    a.ldr(Size::H, 16, SP, 136);
    a.str(Size::H, 16, cpu, off::X87 as i64);
    a.ldp(15, 17, SP, 112);
    a.msr_fpcr(17);
    a.ldp(13, 14, SP, 96);
    a.ldp(5, 12, SP, 80);
    a.ldp(3, 4, SP, 64);
    a.add_imm(true, SP, SP, 144);
    // ret: the guest return address popped, then the host-stack pair.
    let miss: Label = a.label();
    host_address(&mut a, 16, rsp, 17);
    a.ldr(Size::X, 16, 16, 0);
    a.add_imm(true, rsp, rsp, 8);
    a.ldp_post(17, 30, SP, 16);
    a.eor(true, 17, 17, 16);
    a.cbnz(true, 17, miss);
    a.ret();
    a.bind(miss);
    a.mov_imm(true, 19, ret_miss);
    a.br(19);
    a.finish().expect("host bridge");
    a.code
}

/// Lets guest code call host function `f` (`extern "C"`, not variadic: integer and
/// floating-point arguments, at most 16 integer ones) at guest address
/// `guest` (normally `f` itself: what the loader binds the import to). At least one module's
/// translation must be loaded ([`crate::rt::register`]).
pub fn bind_host(guest: u64, f: u64) {
    let mut g = BRIDGES.lock().unwrap();
    let b = g.get_or_insert_with(|| {
        let (code, stubs) = crate::rt::any_stubs().expect("a translation loaded before host bridges");
        let at = unsafe { libc::mmap(std::ptr::null_mut(), REGION as usize, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0) };
        assert!(at != libc::MAP_FAILED, "mapping the host bridges");
        let mut b = Bridges { at: at as u64, used: 0, shared: 0 };
        b.shared = put(&mut b, &shared(code + 4 * stubs.ret_miss as u64, cpu_key() as u64));
        crate::rt::special(GUEST_EXIT, code + 4 * stubs.exit as u64);
        b
    });
    let mut a = Asm::new();
    a.mov_imm(true, 16, f);
    a.mov_imm(true, 17, b.shared);
    a.br(17);
    let stub = put(b, &a.code);
    crate::rt::special(guest, stub);
}

/// Calls the guest function at `entry` with integer arguments `args` (at most 6) on `cpu`,
/// whose stack pointer (`gpr[4]`) is where the call's frame goes; its rax.
///
/// The guest's other registers come from `cpu` as they are. `cpu.lookup` and its other
/// host fields must be set. The guest's return address is [`GUEST_EXIT`]. Nests: a host
/// function guest code called may call guest code again on the same `cpu`.
///
/// The thread's `Cpu` must be `cpu` ([`set_current`]).
pub fn call(cpu: &mut Cpu, entry: u64, args: &[u64]) -> u64 {
    call_with(cpu, entry, args, |cpu, at| {
        crate::exec::enter_at(cpu, at);
        Ok(())
    })
    .unwrap()
}

/// [`call`], run by `run` (with the harness: [`crate::exec::run_at`] in tests, which stops at
/// a signal).
pub fn call_with(cpu: &mut Cpu, entry: u64, args: &[u64], run: impl FnOnce(&mut Cpu, u64) -> Result<(), i32>) -> Result<u64, i32> {
    const ARGS: [usize; 6] = [7, 6, 2, 1, 8, 9];
    assert!(args.len() <= 6);
    let (code, stubs) = crate::rt::any_stubs().expect("a translation loaded");
    let saved = (cpu.gpr, cpu.rip, cpu.host_sp, cpu.rflags);
    for (k, &v) in args.iter().enumerate() {
        cpu.gpr[ARGS[k]] = v;
    }
    // (A 16-byte-aligned frame, as at a call: the return address below it.)
    let rsp = (cpu.gpr[4] & !15) - 8;
    unsafe { *(platform::guestspace::host(rsp) as *mut u64) = GUEST_EXIT };
    cpu.gpr[4] = rsp;
    cpu.rip = entry;
    cpu.rflags &= !(1 << 10);
    let r = run(cpu, code + 4 * stubs.enter as u64);
    // (The thread's `Cpu` now: the guest code may have moved to another thread, a fiber
    // resumed there.)
    let now = current();
    let cpu: &mut Cpu = if now.is_null() { cpu } else { unsafe { &mut *now } };
    let rax = cpu.gpr[0];
    // (The caller's registers: those a call keeps and those the bridge reads back.)
    (cpu.gpr, cpu.rip, cpu.host_sp, cpu.rflags) = (saved.0, saved.1, saved.2, saved.3);
    r.map(|_| rax)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Image;
    use iced_x86::code_asm::*;

    const BASE: u64 = 0x300_0000_0000;
    const STACK: u64 = 0x301_0000_0000;
    const SLOT: u64 = 0x800;

    /// Host functions the test module calls.
    extern "C" fn mix(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64) -> u64 {
        KEPT.with(|k| k.set(unsafe { (*CPU.with(|c| c.get())).gpr }));
        a + 10 * b + 100 * c + 1000 * d + 10_000 * e + 100_000 * f + 1_000_000 * g + 10_000_000 * h
    }
    extern "C" fn scale(x: f64, k: u64) -> f64 {
        x * k as f64
    }
    /// Calls guest function `g` back with (a, a + 1).
    extern "C" fn back(g: u64, a: u64) -> u64 {
        let cpu = unsafe { &mut *CPU.with(|c| c.get()) };
        call(cpu, g, &[a, a + 1]) * 2
    }
    thread_local! {
        /// The registers in the `Cpu` while `mix` ran.
        static KEPT: std::cell::Cell<[u64; 16]> = const { std::cell::Cell::new([0; 16]) };
        static CPU: std::cell::Cell<*mut Cpu> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    }

    /// A module: functions at 0x0 (calls `mix` with 8 arguments, rbx kept across), 0x100
    /// (calls `scale`), 0x200 (calls `back` with function 0x300), 0x300 (rdi * rsi + rbx).
    fn module() -> (Image, Vec<(u64, u64)>) {
        let mut out = vec![0u8; 0x1000];
        let mut put = |at: u64, f: &dyn Fn(&mut CodeAssembler)| {
            let mut c = CodeAssembler::new(64).unwrap();
            f(&mut c);
            let b = c.assemble(BASE + at).unwrap();
            out[at as usize..at as usize + b.len()].copy_from_slice(&b);
            (at, at + b.len() as u64)
        };
        let slot = |k: u64| BASE + SLOT + 8 * k;
        let f0 = put(0x0, &|c| {
            c.push(rbx).unwrap();
            c.mov(rbx, 77u64).unwrap();
            c.push(8u32 as i32).unwrap();
            c.push(7u32 as i32).unwrap();
            c.mov(edi, 1).unwrap();
            c.mov(esi, 2).unwrap();
            c.mov(edx, 3).unwrap();
            c.mov(ecx, 4).unwrap();
            c.mov(r8d, 5).unwrap();
            c.mov(r9d, 6).unwrap();
            c.mov(r11, slot(0)).unwrap();
            c.call(qword_ptr(r11)).unwrap();
            c.add(rsp, 16).unwrap();
            c.add(rax, rbx).unwrap();
            c.pop(rbx).unwrap();
            c.ret().unwrap();
        });
        let f1 = put(0x100, &|c| {
            c.sub(rsp, 8).unwrap();
            c.mov(edi, 3).unwrap();
            c.mov(r11, slot(1)).unwrap();
            c.call(qword_ptr(r11)).unwrap();
            c.add(rsp, 8).unwrap();
            c.ret().unwrap();
        });
        let f2 = put(0x200, &|c| {
            c.push(rbx).unwrap();
            c.mov(rbx, 1000u64).unwrap();
            c.mov(rsi, rdi).unwrap();
            c.mov(rdi, BASE + 0x300).unwrap();
            c.mov(r11, slot(2)).unwrap();
            c.call(qword_ptr(r11)).unwrap();
            c.add(rax, rbx).unwrap();
            c.pop(rbx).unwrap();
            c.ret().unwrap();
        });
        let f3 = put(0x300, &|c| {
            c.push(rbx).unwrap();
            c.mov(rbx, 5u64).unwrap();
            c.mov(rax, rdi).unwrap();
            c.imul_2(rax, rsi).unwrap();
            c.add(rax, rbx).unwrap();
            c.pop(rbx).unwrap();
            c.ret().unwrap();
        });
        // Code no analysis finds (reached only through an address computed at run time), and
        // the function that computes it.
        put(0x400, &|c| {
            c.lea(eax, dword_ptr(rdi + 42)).unwrap();
            c.ret().unwrap();
        });
        let f4 = put(0x500, &|c| {
            c.mov(rax, BASE + 0x3f0).unwrap();
            c.add(rax, 0x10).unwrap();
            c.sub(rsp, 8).unwrap();
            c.call(rax).unwrap();
            c.add(rsp, 8).unwrap();
            c.add(eax, 1).unwrap();
            c.ret().unwrap();
        });
        // Its function table entry ends inside its `add rsp, 8` (4 bytes, the `ret` after them).
        let f5 = put(0x600, &|c| {
            c.lea(eax, dword_ptr(rdi + 7)).unwrap();
            c.sub(rsp, 8).unwrap();
            c.add(rsp, 8).unwrap();
            c.ret().unwrap();
        });
        let f5 = (f5.0, f5.1 - 2);
        let funcs = vec![f0, f1, f2, f3, f4, f5];
        let img = Image { bytes: out, code: (0, 0x800), entry: 0, eh_frame_hdr: None, writable: vec![(0x800, 0x1000)], relocs: Vec::new(), symbols: Vec::new(), init: Vec::new(), function_list: Some(funcs.clone()) };
        (img, funcs)
    }

    /// Functions no function list has are translated ahead where their address is taken or they
    /// are called, and can be entered from outside: code translated at run time calls them too.
    #[test]
    fn unlisted_functions_are_entry_points() {
        let mut bytes = vec![0xcc; 0x800];
        let mut put = |at: usize, b: &[u8]| bytes[at..at + b.len()].copy_from_slice(b);
        // The one listed function takes the address of the one at 0x100, which calls 0x200's.
        let first = [0x48, 0x8d, 0x05, 0xf9, 0, 0, 0, 0xc3]; // lea rax, [rip + 0xf9]; ret
        let n = first.len();
        put(0, &first);
        put(0x100, &[0xe8, 0xfb, 0, 0, 0, 0xc3]); // call +0xfb; ret
        put(0x200, &[0xc3]);
        let img = Image { bytes, code: (0, 0x800), entry: 0, eh_frame_hdr: None, writable: Vec::new(), relocs: Vec::new(), symbols: Vec::new(), init: Vec::new(), function_list: Some(vec![(0, n as u64)]) };
        let tr = crate::translate::translate(&img).unwrap();
        for at in [0, 0x100, 0x200] {
            assert!(tr.entries.iter().any(|e| e.0 == at), "{at:#x} is not an entry point: {:x?}", tr.entries);
        }
    }

    #[test]
    fn guest_and_host_call_each_other() {
        let (img, _) = module();
        let tr = crate::translate::translate(&img).unwrap();
        assert!(tr.entries.binary_search_by_key(&0x400, |e| e.0).is_err(), "0x400 found by the analysis");
        let more = crate::translate::More::new(module().0).unwrap();
        assert_eq!(tr.stats.untranslated_count(), 0);
        unsafe {
            let p = libc::mmap(BASE as *mut _, tr.blob_offset as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
            assert_eq!(p as u64, BASE);
            std::ptr::copy_nonoverlapping(img.bytes.as_ptr(), BASE as *mut u8, img.bytes.len());
            for (k, f) in [mix as *const () as u64, scale as *const () as u64, back as *const () as u64].iter().enumerate() {
                *((BASE + SLOT + 8 * k as u64) as *mut u64) = *f;
            }
            let code = BASE + tr.blob_offset;
            let len = (4 * tr.code.len() + 0x10000).next_multiple_of(0x4000);
            let p = libc::mmap(code as *mut _, len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT, -1, 0);
            assert_eq!(p as u64, code);
            crate::rt::write_code(code, &tr.code);
            crate::rt::register(crate::rt::Loaded { base: BASE, span: tr.blob_offset, code, entries: tr.entries.clone(), code_len: 4 * tr.code.len() as u64, stubs: tr.stubs, pcmap: tr.pcmap.clone(), more: Some(Box::new(more)), room: len as u64 - 4 * tr.code.len() as u64 });
            let p = libc::mmap(STACK as *mut _, 0x10000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
            assert_eq!(p as u64, STACK);
        }
        for f in [mix as *const () as u64, scale as *const () as u64, back as *const () as u64] {
            bind_host(f, f);
        }
        let mut lookup = crate::rt::new_lookup();
        let mut cpu = Cpu { lookup: lookup.as_mut_ptr() as u64, resolve: crate::rt::resolve as *const () as u64, interp: crate::interp::entry as *const () as u64, ..Default::default() };
        cpu.gpr[4] = STACK + 0x10000 - 64;
        cpu.gpr[3] = 0x1234;
        for r in [5, 12, 13, 14, 15] {
            cpu.gpr[r] = 0x5000 + r as u64;
        }
        CPU.with(|c| c.set(&mut cpu));
        set_current(&mut cpu);
        // Eight arguments, two of them on the stack; rbx kept.
        let run = |cpu: &mut Cpu, at| crate::exec::run_at(cpu, at);
        assert_eq!(call_with(&mut cpu, BASE, &[], run), Ok(87_654_321 + 77));
        assert_eq!(cpu.gpr[3], 0x1234);
        // (The host function saw the registers a call keeps as the guest code had them.)
        let kept = KEPT.with(|k| k.get());
        assert_eq!(kept[3], 77);
        assert_eq!([5, 12, 13, 14, 15].map(|r| kept[r]), [0x5005, 0x500c, 0x500d, 0x500e, 0x500f]);
        assert_eq!(unsafe { *((kept[4] + 8) as *const [u64; 2]) }, [7, 8], "the stack pointer at the call");
        // A double argument and result: xmm0 = 2.5 * 3.
        cpu.xmm[0] = [2.5f64.to_bits(), 0];
        call_with(&mut cpu, BASE + 0x100, &[], run).unwrap();
        assert_eq!(f64::from_bits(cpu.xmm[0][0]), 7.5);
        // Host calling guest calling host calling guest: (9 * 10 + 5) * 2 + 1000.
        assert_eq!(call_with(&mut cpu, BASE + 0x200, &[9], run), Ok(95 * 2 + 1000));
        assert_eq!(cpu.gpr[4], STACK + 0x10000 - 64);
        // Code the translation lacks, translated when reached: (7 + 42) + 1.
        assert_eq!(call_with(&mut cpu, BASE + 0x500, &[7], run), Ok(50));
        assert_eq!(crate::rt::MORE_CHUNKS.load(std::sync::atomic::Ordering::Relaxed), 1);
        // (Its `ret`, past the entry's end, translated when reached.)
        assert_eq!(call_with(&mut cpu, BASE + 0x600, &[5], run), Ok(12), "past the function table's end");
        drop(lookup);
    }
}
