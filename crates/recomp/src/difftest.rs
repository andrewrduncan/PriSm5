//! Instruction tests against x86 itself: instructions sampled from a title's code, each run on
//! random states by the x86 oracle (`recomp-oracle`, an x86-64 process) and by its translation
//! here, and the results compared (registers, the defined flags, memory).

#![cfg(target_arch = "aarch64")]

use crate::a64::Asm;
use crate::exec::{Code, run};
use crate::lift::{Lifter, x86_flags};
use crate::state::{Cpu, TEST_MEM, TEST_MEM_SIZE, TEST_RIP, flag, off};
use iced_x86::{Code as XCode, Encoder, FlowControl, Instruction, Mnemonic, OpKind, Register};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Oracle {
    _child: Child,
    inp: ChildStdin,
    out: ChildStdout,
    /// The address the last call's fault was on (0: none).
    pub fault_addr: u64,
    path: std::path::PathBuf,
}

impl Oracle {
    pub fn spawn(path: &std::path::Path) -> std::io::Result<Oracle> {
        let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let inp = child.stdin.take().unwrap();
        let out = child.stdout.take().unwrap();
        Ok(Oracle { _child: child, inp, out, fault_addr: 0, path: path.to_path_buf() })
    }

    /// A new oracle process in place of this one (which may have died: Rosetta has crashed on
    /// some code), with nothing loaded.
    pub fn respawn(&mut self) -> std::io::Result<()> {
        let _ = self._child.kill();
        let _ = self._child.wait();
        *self = Oracle::spawn(&self.path.clone())?;
        Ok(())
    }

    /// Runs the encoded instruction on `cpu` and `mem`; the state after it.
    pub fn run(&mut self, code: &[u8], cpu: &Cpu, mem: &[u8]) -> std::io::Result<(Cpu, Vec<u8>)> {
        let mut req = vec![0u8; 17];
        req[1] = code.len() as u8;
        req[2..2 + code.len()].copy_from_slice(code);
        req.extend_from_slice(cpu.as_bytes());
        req.extend_from_slice(mem);
        self.inp.write_all(&req)?;
        self.inp.flush()?;
        let mut resp = vec![0u8; off::SIZE as usize + TEST_MEM_SIZE];
        self.out.read_exact(&mut resp)?;
        Ok((Cpu::from_bytes(&resp), resp[off::SIZE as usize..].to_vec()))
    }

    /// Loads a module's image (relocated for `FN_IMAGE`) for function calls; `writable` its
    /// ranges put back before each call.
    pub fn load_image(&mut self, img: &[u8], writable: &[(u64, u64)]) -> std::io::Result<()> {
        let mut req = vec![1u8];
        req.extend_from_slice(&(img.len() as u64).to_le_bytes());
        req.extend_from_slice(img);
        req.extend_from_slice(&(writable.len() as u64).to_le_bytes());
        for (a, b) in writable {
            req.extend_from_slice(&a.to_le_bytes());
            req.extend_from_slice(&b.to_le_bytes());
        }
        self.inp.write_all(&req)?;
        self.inp.flush()?;
        let mut ack = [0u8; 1];
        self.out.read_exact(&mut ack)
    }

    /// How long a call may run in the oracle before it counts as a timeout.
    pub fn set_timeout(&mut self, ms: u64) -> std::io::Result<()> {
        let mut req = vec![4u8];
        req.extend_from_slice(&ms.to_le_bytes());
        self.inp.write_all(&req)?;
        self.inp.flush()?;
        let mut ack = [0u8; 1];
        self.out.read_exact(&mut ack)
    }

    /// Maps `bytes` read-only at `at` in the oracle.
    pub fn mirror(&mut self, at: u64, bytes: &[u8]) -> std::io::Result<()> {
        let mut req = vec![3u8];
        req.extend_from_slice(&at.to_le_bytes());
        req.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        req.extend_from_slice(bytes);
        self.inp.write_all(&req)?;
        self.inp.flush()?;
        let mut ack = [0u8; 1];
        self.out.read_exact(&mut ack)
    }

    /// Calls the function at `rip` (in the loaded image) on `cpu` and the window `win`: the
    /// signal that stopped it (0: it returned) and where, the state after, the window after and
    /// a hash of the image's writable ranges.
    pub fn call(&mut self, rip: u64, cpu: &Cpu, win: &[u8]) -> std::io::Result<(i32, u64, Cpu, Vec<u8>, u64)> {
        let mut req = vec![2u8];
        req.extend_from_slice(&rip.to_le_bytes());
        req.extend_from_slice(cpu.as_bytes());
        req.extend_from_slice(win);
        self.inp.write_all(&req)?;
        self.inp.flush()?;
        let mut head = [0u8; 12];
        self.out.read_exact(&mut head)?;
        let mut c = vec![0u8; off::SIZE as usize];
        self.out.read_exact(&mut c)?;
        let mut w = vec![0u8; win.len()];
        self.out.read_exact(&mut w)?;
        let mut h = [0u8; 8];
        self.out.read_exact(&mut h)?;
        let mut fa = [0u8; 8];
        self.out.read_exact(&mut fa)?;
        self.fault_addr = u64::from_le_bytes(fa);
        Ok((i32::from_le_bytes(head[0..4].try_into().unwrap()), u64::from_le_bytes(head[4..12].try_into().unwrap()), Cpu::from_bytes(&c), w, u64::from_le_bytes(h)))
    }
}

/// Maps the test window in this process (once).
fn test_mem() -> &'static mut [u8] {
    static MAPPED: std::sync::Once = std::sync::Once::new();
    MAPPED.call_once(|| unsafe {
        let p = libc::mmap(TEST_MEM as *mut _, 0x10000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
        assert_eq!(p as u64, TEST_MEM, "mapping the test window");
        // The instruction's page (the interpreter decodes it there).
        let page = TEST_RIP & !0x3fff;
        let p = libc::mmap(page as *mut _, 0x4000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
        assert_eq!(p as u64, page, "mapping the instruction page");
    });
    unsafe { std::slice::from_raw_parts_mut(TEST_MEM as *mut u8, TEST_MEM_SIZE) }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// A register value: random, or one of the edge cases.
    fn value(&mut self) -> u64 {
        match self.below(10) {
            0 => 0,
            1 => u64::MAX,
            2 => 1 << self.below(64),
            3 => self.below(256),
            4 => 0x8000_0000 + self.below(3) - 1,
            5 => 0x7fff_ffff_ffff_ffff + self.below(3),
            6 => self.next() & 0xffff_ffff,
            7 => (self.below(3) as i64 - 1) as u64,
            _ => self.next(),
        }
    }
}

/// Whether `i` can be tested in isolation here.
fn testable(i: &Instruction) -> Result<(), &'static str> {
    if i.flow_control() != FlowControl::Next {
        return Err("control flow");
    }
    let has_mem = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory);
    if has_mem {
        if matches!(i.memory_segment(), Register::FS | Register::GS) {
            return Err("fs/gs");
        }
        if i.memory_base() == Register::None && i.memory_index() == Register::None {
            return Err("absolute address");
        }
        if i.memory_base() != Register::RIP && i.memory_base() != Register::None && !i.memory_base().is_gpr64() {
            return Err("32-bit addressing");
        }
    }
    if matches!(i.mnemonic(), Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc) && i.op_kind(0) == OpKind::Memory && i.op_kind(1) == OpKind::Register {
        // (A register bit index addresses up to 256 MiB either side: past the test window.)
        return Err("bit index past the window");
    }
    if matches!(i.mnemonic(), Mnemonic::Insertq | Mnemonic::Extrq) {
        return Err("SSE4a (not in Rosetta)");
    }
    if matches!(i.mnemonic(), Mnemonic::Sha1rnds4 | Mnemonic::Sha1nexte | Mnemonic::Sha1msg1 | Mnemonic::Sha1msg2) {
        return Err("SHA (not in Rosetta)");
    }
    if i.mnemonic() == Mnemonic::Adcx {
        return Err("ADX (not in Rosetta)");
    }
    if matches!(i.mnemonic(), Mnemonic::Monitorx | Mnemonic::Mwaitx | Mnemonic::Cpuid | Mnemonic::Rdtsc | Mnemonic::Rdtscp | Mnemonic::Ud2 | Mnemonic::Int3 | Mnemonic::Xgetbv | Mnemonic::Syscall | Mnemonic::Hlt) {
        return Err("system");
    }
    if (i.op_count() > 0 && i.op_kind(0) == OpKind::Register && i.op_register(0) == Register::RSP) || (i.op_count() > 1 && i.mnemonic() == Mnemonic::Xchg && i.op_register(1) == Register::RSP) {
        return Err("writes rsp");
    }
    Ok(())
}

/// A state for `i` (and `i` adjusted so that its memory operand lands in the test window);
/// None when the operands can't be arranged.
fn arrange(i: &Instruction, rng: &mut Rng) -> Option<(Instruction, Cpu, Vec<u8>)> {
    let mut ins = *i;
    ins.set_ip(TEST_RIP);
    let mut cpu = Cpu::default();
    for r in cpu.gpr.iter_mut() {
        *r = rng.value();
    }
    cpu.gpr[4] = TEST_MEM + 0xc00;
    cpu.rflags = 0x202 | (rng.next() & flag::ARITH);
    for x in cpu.xmm.iter_mut().chain(cpu.ymm_hi.iter_mut()) {
        *x = [rng.value(), rng.value()];
    }
    let mut mem = vec![0u8; TEST_MEM_SIZE];
    for c in mem.chunks_mut(8) {
        c.copy_from_slice(&rng.next().to_le_bytes());
    }
    let mut target = None;
    if (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory) {
        let size = (i.memory_size().size() as u64).max(1);
        let t = TEST_MEM + 0x400 + (rng.below(0x300) & !(size.next_power_of_two().min(16) - 1));
        target = Some(t);
        let disp = i.memory_displacement64() as i64;
        let idx = |r: Register| r.full_register() as usize - Register::RAX as usize;
        if i.memory_base() == Register::RIP {
            ins.set_memory_displacement64(t);
        } else {
            let scale = i.memory_index_scale() as u64;
            let ival = if i.memory_index() != Register::None { rng.below(8) } else { 0 };
            match (i.memory_base(), i.memory_index()) {
                (b, x) if b != Register::None && b == x => {
                    // base == index: v * (1 + scale) = t - disp.
                    let want = (t as i64 - disp) as u64;
                    if want % (1 + scale) != 0 {
                        return None;
                    }
                    cpu.gpr[idx(b)] = want / (1 + scale);
                }
                (b, x) => {
                    if x != Register::None {
                        cpu.gpr[idx(x)] = ival;
                    }
                    if b != Register::None {
                        cpu.gpr[idx(b)] = (t as i64 - disp - (ival * scale) as i64) as u64;
                    } else if (t as i64 - disp) as u64 != ival * scale {
                        return None;
                    }
                }
            }
            if i.memory_base() == Register::RSP && !(TEST_MEM + 0x100..TEST_MEM + 0xf00).contains(&cpu.gpr[4]) {
                return None;
            }
        }
    }
    // String instructions: rsi and rdi in the window (room for 16 elements either way), a
    // short count, DF either way; for the compares, the two strings often alike.
    if crate::lift::Lifter::is_string(i) {
        let bytes = i.memory_size().size().max(1) as u64;
        cpu.gpr[6] = TEST_MEM + 0x480 + rng.below(0x100) / bytes * bytes;
        cpu.gpr[7] = TEST_MEM + 0x880 + rng.below(0x100) / bytes * bytes;
        cpu.gpr[1] = rng.below(16);
        if rng.below(4) == 0 {
            cpu.rflags |= flag::DF;
        }
        if rng.below(2) == 0 {
            let (s, d) = ((cpu.gpr[6] - TEST_MEM) as usize, (cpu.gpr[7] - TEST_MEM) as usize);
            let n = rng.below(16 * bytes) as usize;
            let (lo_s, lo_d) = if cpu.rflags & flag::DF != 0 { (s - n.min(s - 0x380), d - n.min(d - 0x780)) } else { (s, d) };
            let tmp = mem[lo_s..lo_s + n].to_vec();
            mem[lo_d..lo_d + n].copy_from_slice(&tmp);
            // scas: rax's value at the start, repeated.
            let v = cpu.gpr[0].to_le_bytes();
            for k in 0..n.min(0x40) {
                if matches!(i.mnemonic(), Mnemonic::Scasb | Mnemonic::Scasw | Mnemonic::Scasd | Mnemonic::Scasq) {
                    mem[lo_d + k] = v[k % bytes as usize];
                }
            }
        }
    }
    if crate::interp::supports(i) {
        x87_state(i, &mut cpu, rng);
    }
    // MXCSR: exceptions masked; the rounding mode, FTZ and DAZ varied (a quarter of the
    // states not the default), so the FPCR mapping is tested too.
    if rng.below(4) == 0 {
        cpu.mxcsr = 0x1f80 | (rng.below(4) as u32) << 13 | (rng.below(2) as u32) << 15 | (rng.below(2) as u32) << 6;
    }
    // ldmxcsr of reserved bits faults: a valid value.
    if matches!(i.mnemonic(), Mnemonic::Vldmxcsr | Mnemonic::Ldmxcsr) {
        let v = 0x1f80 | (rng.below(4) as u32) << 13 | (rng.below(2) as u32) << 15 | (rng.below(2) as u32) << 6;
        let t = (target.unwrap() - TEST_MEM) as usize;
        mem[t..t + 4].copy_from_slice(&v.to_le_bytes());
    }
    // Rosetta takes only the low 32 bits of the counts (x86 all 64: larger counts give 0):
    // counts below 2^32.
    if matches!(i.mnemonic(), Mnemonic::Vpsllvq | Mnemonic::Vpsrlvq) {
        match i.op_kind(2) {
            OpKind::Register => {
                let n = (i.op_register(2) as usize) - if i.op_register(2).is_ymm() { Register::YMM0 as usize } else { Register::XMM0 as usize };
                for q in cpu.xmm[n].iter_mut().chain(cpu.ymm_hi[n].iter_mut()) {
                    *q &= 0xffff_ffff;
                }
            }
            _ => {
                let t = (target.unwrap() - TEST_MEM) as usize;
                for k in (0..i.memory_size().size()).step_by(8) {
                    mem[t + k + 4..t + k + 8].fill(0);
                }
            }
        }
    }
    // Division: a divisor that isn't zero and a dividend whose quotient fits, over the whole
    // range (a dividend wider than the divisor included: 128-bit for the 64-bit forms).
    if matches!(i.mnemonic(), Mnemonic::Div | Mnemonic::Idiv) {
        let bits = if i.op_kind(0) == OpKind::Memory { i.memory_size().size() as u32 * 8 } else { i.op_register(0).size() as u32 * 8 };
        let signed = i.mnemonic() == Mnemonic::Idiv;
        let m = crate::lift::mask(bits) as u128;
        // Sizes vary: small, mid, full.
        let pick = |rng: &mut Rng| -> u128 {
            let v = (rng.next() as u128) & m;
            match rng.below(3) {
                0 => v & 0xff,
                1 => v >> (bits / 2),
                _ => v,
            }
        };
        let (d, n) = if signed {
            let sx = |v: u128| ((v << (128 - bits)) as i128) >> (128 - bits);
            let d = sx(pick(rng).max(1));
            let d = if d == 0 { 1 } else { d };
            let q = sx(pick(rng));
            let r0 = (pick(rng) as i128).rem_euclid(d.abs());
            let n0 = d * q;
            let n = if n0 >= 0 { n0 + r0 } else { n0 - r0 };
            // (Must give q back, and fit twice the width.)
            if n / d != q || n >= 1i128 << (2 * bits - 1) || n < -(1i128 << (2 * bits - 1)) {
                return None;
            }
            (d as u128 & m, n as u128)
        } else {
            let d = pick(rng).max(1);
            let q = pick(rng);
            let r = pick(rng) % d;
            (d, d * q + r)
        };
        let d = d as u64;
        match i.op_kind(0) {
            OpKind::Register => {
                let g = i.op_register(0);
                let k = g.full_register() as usize - Register::RAX as usize;
                if matches!(g, Register::AH | Register::CH | Register::DH | Register::BH) {
                    cpu.gpr[k] = (cpu.gpr[k] & !0xff00) | d << 8;
                } else {
                    cpu.gpr[k] = (cpu.gpr[k] & !crate::lift::mask(bits)) | d;
                }
                if k == 0 || k == 2 {
                    return None;
                }
            }
            _ => {
                let t = (target.unwrap() - TEST_MEM) as usize;
                mem[t..t + bits as usize / 8].copy_from_slice(&d.to_le_bytes()[..bits as usize / 8]);
            }
        }
        let n_lo = (n & m) as u64;
        let n_hi = ((n >> bits) & m) as u64;
        match bits {
            8 => cpu.gpr[0] = (cpu.gpr[0] & !0xffff) | (n & 0xffff) as u64,
            16 => {
                cpu.gpr[0] = (cpu.gpr[0] & !0xffff) | n_lo;
                cpu.gpr[2] = (cpu.gpr[2] & !0xffff) | n_hi;
            }
            _ => {
                cpu.gpr[0] = n_lo;
                cpu.gpr[2] = n_hi;
            }
        }
    }
    Some((ins, cpu, mem))
}

/// An x87 state: a precision and rounding mode (mostly the defaults), a stack position, some
/// registers in use with values of every kind.
fn x87_state(i: &Instruction, cpu: &mut Cpu, rng: &mut Rng) {
    let pc = [3u16, 3, 2, 0][rng.below(4) as usize];
    let rc = if rng.below(4) == 0 { rng.below(4) as u16 } else { 0 };
    let fcw = 0x7f | pc << 8 | rc << 10;
    let top = rng.below(8) as u16;
    // Instructions that only read the stack see it full: Rosetta reads an empty register as
    // the indefinite and goes on (the x87 writes the indefinite as the result), so stack
    // underflow is left to the check on real x86. Loads see it at any depth, full included.
    let pushes = matches!(i.mnemonic(), Mnemonic::Fld | Mnemonic::Fild | Mnemonic::Fld1 | Mnemonic::Fldz | Mnemonic::Fxtract);
    let n = if pushes { [0u64, 1, 2, 2, 3, 3, 4, 5, 7, 8][rng.below(10) as usize] as u32 } else { 8 };
    let x = &mut cpu.x87;
    x.fill(0);
    x[0..2].copy_from_slice(&fcw.to_le_bytes());
    x[2..4].copy_from_slice(&(top << 11).to_le_bytes());
    let mut ftw = 0u8;
    for k in 0..8u32 {
        if k < n {
            ftw |= 1 << ((top as u32 + k) & 7);
            let mut f = 0;
            let v = match rng.below(10) {
                0 => crate::f80::F80 { se: rng.next() as u16, sig: rng.next() | 1 << 63 },
                1 => crate::f80::F80::zero(rng.below(2) == 1),
                2 => crate::f80::F80::inf(rng.below(2) == 1),
                3 => crate::f80::F80 { se: 0x7fff | (rng.below(2) as u16) << 15, sig: rng.next() | 1 << 63 },
                4 => crate::f80::from_int(rng.value() as i32 as i64),
                5 => crate::f80::F80 { se: (rng.below(2) as u16) << 15 | (16383 - 40 + rng.below(80) as u16), sig: rng.next() | 1 << 63 },
                _ => crate::f80::from_f64((rng.below(2) << 63) | (1013 + rng.below(20)) << 52 | rng.next() >> 12, &mut f),
            };
            x[32 + 16 * k as usize..42 + 16 * k as usize].copy_from_slice(&v.to_bytes());
        }
    }
    x[4] = ftw;
    if let Ok(v) = std::env::var("RECOMP_X87_SEED") {
        // (Experiments: "se0:sig0,se1:sig1" as st(0), st(1).)
        for (k, p) in v.split(',').enumerate() {
            let (se, sig) = p.split_once(':').unwrap();
            let v = crate::f80::F80 { se: u16::from_str_radix(se, 16).unwrap(), sig: u64::from_str_radix(sig, 16).unwrap() };
            let at = 32 + 16 * ((top as usize + k) & 7);
            x[at..at + 10].copy_from_slice(&v.to_bytes());
        }
    }
}

#[derive(Default)]
pub struct Tally {
    pub samples: usize,
    pub states: usize,
    pub pass: usize,
    pub fail: usize,
    pub unsupported: usize,
    pub first_failure: Option<String>,
    pub first_unsupported: Option<String>,
}

fn diff(i: &Instruction, before: &Cpu, want: &Cpu, got: &Cpu, wmem: &[u8], gmem: &[u8]) -> Option<String> {
    let mut out = String::new();
    const NAMES: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    for k in 0..16 {
        if want.gpr[k] != got.gpr[k] {
            out += &format!("  {}: x86 {:#x}, ours {:#x} (before {:#x})\n", NAMES[k], want.gpr[k], got.gpr[k], before.gpr[k]);
        }
    }
    let undefined = x86_flags(i.rflags_undefined());
    let m = (flag::ARITH | flag::DF) & !undefined & !rosetta_deviates(i);
    if want.rflags & m != got.rflags & m {
        out += &format!("  flags: x86 {}, ours {} (before {}; undefined {})\n", fl(want.rflags & m), fl(got.rflags & m), fl(before.rflags & flag::ARITH), fl(undefined));
    }
    for k in 0..16 {
        if want.xmm[k] != got.xmm[k] || want.ymm_hi[k] != got.ymm_hi[k] {
            out += &format!("  ymm{k}: x86 {:016x}{:016x}:{:016x}{:016x}, ours {:016x}{:016x}:{:016x}{:016x}\n", want.ymm_hi[k][1], want.ymm_hi[k][0], want.xmm[k][1], want.xmm[k][0], got.ymm_hi[k][1], got.ymm_hi[k][0], got.xmm[k][1], got.xmm[k][0]);
        }
    }
    // (MXCSR's exception flags are not kept: no title found reading them yet.)
    if crate::interp::supports(i) {
        let (w, g) = (&want.x87, &got.x87);
        let fsw = |b: &[u8; 160]| u16::from_le_bytes([b[2], b[3]]);
        // C0-C3 and TOP (C0, C2, C3 only where defined: compares, fprem, fxam), the exception
        // flags; the control word; the tags; the registers in use.
        let cc = if matches!(i.mnemonic(), Mnemonic::Fcom | Mnemonic::Fcomp | Mnemonic::Fcompp | Mnemonic::Fucom | Mnemonic::Fucomp | Mnemonic::Fucompp | Mnemonic::Ficom | Mnemonic::Ficomp | Mnemonic::Ftst | Mnemonic::Fxam | Mnemonic::Fprem | Mnemonic::Fprem1) { 0x4500 } else { 0 };
        // (fxtract of zero on a full stack: Rosetta reports ZE too; the stack fault comes first.)
        let ze = if i.mnemonic() == Mnemonic::Fxtract && fsw(w) & 0x40 != 0 { 4 } else { 0 };
        let mask = (0x3a00 | cc | 0x3f) & !ze;
        if fsw(w) & mask != fsw(g) & mask || w[0..2] != g[0..2] || w[4] != g[4] {
            out += &format!("  x87: x86 fcw {:#x} fsw {:#x} ftw {:#x}, ours fcw {:#x} fsw {:#x} ftw {:#x}\n", u16::from_le_bytes([w[0], w[1]]), fsw(w), w[4], u16::from_le_bytes([g[0], g[1]]), fsw(g), g[4]);
        }
        let top = (fsw(w) >> 11) & 7;
        let before_x87 = {
            let b = &before.x87;
            let t = (fsw(b) >> 11) & 7;
            (0..8usize).filter(|k| b[4] >> ((t as usize + k) & 7) & 1 != 0).map(|k| { let v = crate::f80::F80::from_bytes(&b[32 + 16 * k..]); format!("st{k}={:04x}:{:016x}", v.se, v.sig) }).collect::<Vec<_>>().join(" ")
        };
        let len0 = out.len();
        for k in 0..8usize {
            let p = (top as usize + k) & 7;
            if w[4] >> p & 1 != 0 && w[32 + 16 * k..42 + 16 * k] != g[32 + 16 * k..42 + 16 * k] {
                let v = |b: &[u8]| crate::f80::F80::from_bytes(b);
                let (a, b) = (v(&w[32 + 16 * k..]), v(&g[32 + 16 * k..]));
                out += &format!("  st({k}): x86 {:04x}:{:016x}, ours {:04x}:{:016x}\n", a.se, a.sig, b.se, b.sig);
            }
        }
        if out.len() > len0 || !out.is_empty() {
            out += &format!("  before: fcw {:#x} {before_x87}\n", u16::from_le_bytes([before.x87[0], before.x87[1]]));
        }
    }
    if want.mxcsr & !0x3f != got.mxcsr & !0x3f {
        out += &format!("  mxcsr: x86 {:#x}, ours {:#x}\n", want.mxcsr, got.mxcsr);
    }
    // fnstenv: the instruction and operand pointers (Rosetta leaves them unwritten) not compared.
    // The tag word: Rosetta tags every register in use "zero" (the x87 classifies them), so
    // only which are empty is compared.
    let (ignored, tags) = if i.mnemonic() == Mnemonic::Fnstenv {
        let a = (crate::interp::ea(before, i) - TEST_MEM) as usize;
        (a + 8..a + 28, Some(a + 8))
    } else {
        (0..0, None)
    };
    if let Some(t) = tags {
        let empty = |m: &[u8]| {
            let w = u16::from_le_bytes([m[t], m[t + 1]]);
            (0..8).filter(|p| (w >> (2 * p)) & 3 == 3).fold(0u8, |a, p| a | 1 << p)
        };
        if empty(wmem) != empty(gmem) {
            out += &format!("  fnstenv tags: x86 {:02x?}, ours {:02x?}\n", &wmem[t..t + 2], &gmem[t..t + 2]);
        }
    }
    if let Some(p) = (0..wmem.len()).find(|&p| wmem[p] != gmem[p] && !ignored.contains(&p)) {
        out += &format!("  memory at +{p:#x}: x86 {:02x?}, ours {:02x?}\n", &wmem[p..(p + 8).min(wmem.len())], &gmem[p..(p + 8).min(gmem.len())]);
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Flags Rosetta (the oracle on a Mac) is known to compute differently from x86 processors,
/// left out of the comparison here (to be checked against a real x86 processor).
///
/// - cmpxchg: Rosetta's flags are those of `dest - accumulator`; Intel's description, QEMU and
///   Bochs give `accumulator - dest` (ZF agrees either way).
/// - ptest, vtestps, vtestpd: Intel clears AF, OF, PF and SF; Rosetta keeps them.
fn rosetta_deviates(i: &Instruction) -> u64 {
    match i.mnemonic() {
        Mnemonic::Cmpxchg => flag::CF | flag::PF | flag::AF | flag::SF | flag::OF,
        Mnemonic::Vptest | Mnemonic::Vtestps | Mnemonic::Vtestpd | Mnemonic::Ptest => flag::PF | flag::AF | flag::SF | flag::OF,
        _ => 0,
    }
}

fn fl(f: u64) -> String {
    let mut s = String::new();
    for (b, n) in [(flag::CF, "C"), (flag::PF, "P"), (flag::AF, "A"), (flag::ZF, "Z"), (flag::SF, "S"), (flag::OF, "O"), (flag::DF, "D")] {
        if f & b != 0 {
            s += n;
        }
    }
    if s.is_empty() { "-".into() } else { s }
}

/// Tests the instructions sampled from `insns`: up to `per` distinct encodings of each
/// instruction form, `states` random states each. Results by mnemonic.
pub fn run_tests(oracle: &mut Oracle, insns: &[Instruction], per: usize, states: usize, filter: Option<&str>, seed: u64) -> BTreeMap<String, Tally> {
    let mut by_code: BTreeMap<u32, Vec<Instruction>> = BTreeMap::new();
    let mut skipped: BTreeMap<&'static str, usize> = BTreeMap::new();
    for i in insns {
        if let Some(f) = filter {
            if !format!("{:?}", i.mnemonic()).eq_ignore_ascii_case(f) {
                continue;
            }
        }
        if let Err(why) = testable(i) {
            *skipped.entry(why).or_default() += 1;
            continue;
        }
        let v = by_code.entry(i.code() as u32).or_default();
        if v.len() < per && !v.iter().any(|x| x.op0_register() == i.op0_register() && x.op1_register() == i.op1_register() && x.memory_base() == i.memory_base() && x.memory_index() == i.memory_index()) {
            v.push(*i);
        }
    }
    let mut rng = Rng(seed | 1);
    let mut tally: BTreeMap<String, Tally> = BTreeMap::new();
    let mem = test_mem();
    for list in by_code.values() {
        for i in list {
            let t = tally.entry(format!("{:?}", i.mnemonic())).or_default();
            t.samples += 1;
            let mut ok_states = 0;
            for _ in 0..states * 3 {
                if ok_states == states {
                    break;
                }
                let Some((ins, cpu, m0)) = arrange(i, &mut rng) else { continue };
                ok_states += 1;
                t.states += 1;
                let mut enc = Encoder::new(64);
                let Ok(n) = enc.encode(&ins, TEST_RIP) else {
                    t.unsupported += 1;
                    break;
                };
                let bytes = enc.take_buffer();
                debug_assert_eq!(n, bytes.len());
                let mut a = Asm::new();
                // Every other state with the flags dead after it (the translation may then skip
                // them: they aren't compared).
                let flags_live = ok_states % 2 == 1;
                let lifted = Lifter::new(&mut a, if flags_live { flag::ARITH } else { 0 }).lift(&ins);
                if let Err(e) = lifted {
                    t.unsupported += 1;
                    if t.first_unsupported.is_none() {
                        t.first_unsupported = Some(format!("{ins}: {}", e.0));
                    }
                    break;
                }
                a.ret();
                if let Err(e) = a.finish() {
                    t.unsupported += 1;
                    t.first_unsupported.get_or_insert(format!("{ins}: {e}"));
                    break;
                }
                let (want, wmem) = match oracle.run(&bytes, &cpu, &m0) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("oracle failed on {ins} ({:02x?}): {e}", bytes);
                        std::process::exit(1);
                    }
                };
                let body = Code::new(&a.code);
                mem.copy_from_slice(&m0);
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), TEST_RIP as *mut u8, bytes.len()) };
                let mut got = cpu;
                got.interp = crate::interp::entry as *const () as u64;
                let trapped = run(&mut got, &body).err();
                got.rip = want.rip;
                let d = match trapped {
                    Some(sig) => Some(format!("  the translation stopped on signal {sig}\n")),
                    None => {
                        if !flags_live {
                            got.rflags = (got.rflags & !flag::ARITH) | (want.rflags & flag::ARITH);
                        }
                        diff(&ins, &cpu, &want, &got, &wmem, mem)
                    }
                };
                match d {
                    None => t.pass += 1,
                    Some(d) => {
                        t.fail += 1;
                        if t.first_failure.is_none() {
                            t.first_failure = Some(format!("{ins}  [{:02x?}]\n{d}", bytes));
                        }
                    }
                }
            }
        }
    }
    if !skipped.is_empty() {
        eprintln!("not tested in isolation: {}", skipped.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    }
    let _ = XCode::INVALID;
    tally
}
