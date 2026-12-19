//! Code shared by everything that moves the guest's state between host registers and its
//! `Cpu` block: the test harness, and translated code calling into the host (the interpreter
//! for instructions not translated, later the HLE bridges).

use crate::a64::{Asm, Size};
use crate::state::{host, off};

/// RFLAGS (from the `Cpu`) into NZCV (C holds !CF: subtraction's polarity) and the PF/AF
/// register. Uses `t0`, `t2`, `t3`.
pub fn load_flags(a: &mut Asm, t0: u32, t2: u32, t3: u32) {
    let cpu = host::CPU;
    a.ldr(Size::X, t0, cpu, off::RFLAGS as i64);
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
    a.and(true, host::PFAF, t0, t2);
}

/// NZCV and the PF/AF register into RFLAGS in the `Cpu` (its other bits kept). Uses `t0`,
/// `t1`, `t2`.
pub fn store_flags(a: &mut Asm, t0: u32, t1: u32, t2: u32) {
    let cpu = host::CPU;
    a.mrs_nzcv(t0);
    a.ldr(Size::X, t1, cpu, off::RFLAGS as i64);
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
    a.and(true, t2, host::PFAF, t2);
    a.orr(true, t1, t1, t2);
    a.str(Size::X, t1, cpu, off::RFLAGS as i64);
}

/// The guest's general and vector registers into the `Cpu`.
pub fn store_regs(a: &mut Asm) {
    for i in (0..16).step_by(2) {
        a.stp(host::gpr(i), host::gpr(i + 1), host::CPU, (off::GPR + 8 * i) as i32);
    }
    for i in 0..16 {
        a.str_q(host::xmm(i), host::CPU, off::XMM + 16 * i);
    }
}

/// The guest's general and vector registers from the `Cpu`.
pub fn load_regs(a: &mut Asm) {
    for i in 0..16 {
        a.ldr_q(host::xmm(i), host::CPU, off::XMM + 16 * i);
    }
    for i in (0..16).step_by(2) {
        a.ldp(host::gpr(i), host::gpr(i + 1), host::CPU, (off::GPR + 8 * i) as i32);
    }
}

/// The FPCR guest code runs with, from MXCSR (in `mxcsr`) into `d` (`t` scratch).
pub fn guest_fpcr(a: &mut Asm, d: u32, mxcsr: u32, t: u32) {
    crate::lift::guest_fpcr(a, d, mxcsr, t);
}

/// A call from translated code to the host: `fn(cpu: *mut Cpu, arg: u64)` at `Cpu`'s
/// `field` offset, with the guest's whole state in the `Cpu` across it (the function may
/// change any of it) and the host's FPCR while it runs.
pub fn call_host(a: &mut Asm, field: u32, arg: u64) {
    call_host_with(a, field, |a| a.mov_imm(true, 1, arg));
}

/// [`call_host`] with the argument (x1) set by `arg`.
pub fn call_host_with(a: &mut Asm, field: u32, arg: impl FnOnce(&mut Asm)) {
    call_host_full(a, field, arg, None);
}

/// [`call_host_with`], and when `trap` is given: if the function returns non-zero, `brk #trap`
/// (with the guest's state as it left it).
pub fn call_host_full(a: &mut Asm, field: u32, arg: impl FnOnce(&mut Asm), trap: Option<u16>) {
    let [t0, t1, t2, t3, ..] = host::T;
    // (lr: translated code's own return address.)
    a.stp_pre(29, 30, 31, -16);
    store_flags(a, t0, t1, t2);
    store_regs(a);
    a.msr_fpcr(crate::a64::ZR);
    a.mov(true, 0, host::CPU);
    arg(a);
    a.ldr(Size::X, t0, host::CPU, field as i64);
    a.blr(t0);
    // (x22 is callee-saved, and nothing below uses it.)
    let status = host::T[5];
    if trap.is_some() {
        a.mov(true, status, 0);
    }
    a.ldr(Size::W, t0, host::CPU, off::MXCSR as i64);
    guest_fpcr(a, t2, t0, t3);
    a.msr_fpcr(t2);
    load_flags(a, t0, t2, t3);
    load_regs(a);
    a.ldp_post(29, 30, 31, 16);
    if let Some(code) = trap {
        let ok = a.label();
        a.cbz(true, status, ok);
        a.brk(code);
        a.bind(ok);
    }
}
