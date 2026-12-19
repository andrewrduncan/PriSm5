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
}

impl Oracle {
    pub fn spawn(path: &std::path::Path) -> std::io::Result<Oracle> {
        let mut child = Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let inp = child.stdin.take().unwrap();
        let out = child.stdout.take().unwrap();
        Ok(Oracle { _child: child, inp, out })
    }

    /// Runs the encoded instruction on `cpu` and `mem`; the state after it.
    pub fn run(&mut self, code: &[u8], cpu: &Cpu, mem: &[u8]) -> std::io::Result<(Cpu, Vec<u8>)> {
        let mut req = vec![0u8; 16];
        req[0] = code.len() as u8;
        req[1..1 + code.len()].copy_from_slice(code);
        req.extend_from_slice(cpu.as_bytes());
        req.extend_from_slice(mem);
        self.inp.write_all(&req)?;
        self.inp.flush()?;
        let mut resp = vec![0u8; off::SIZE as usize + TEST_MEM_SIZE];
        self.out.read_exact(&mut resp)?;
        Ok((Cpu::from_bytes(&resp), resp[off::SIZE as usize..].to_vec()))
    }
}

/// Maps the test window in this process (once).
fn test_mem() -> &'static mut [u8] {
    static MAPPED: std::sync::Once = std::sync::Once::new();
    MAPPED.call_once(|| unsafe {
        let p = libc::mmap(TEST_MEM as *mut _, 0x10000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
        assert_eq!(p as u64, TEST_MEM, "mapping the test window");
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
    if matches!(i.mnemonic(), Mnemonic::Cpuid | Mnemonic::Rdtsc | Mnemonic::Rdtscp | Mnemonic::Ud2 | Mnemonic::Int3 | Mnemonic::Xgetbv | Mnemonic::Syscall) {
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
    // Division: a divisor that isn't zero and a dividend whose quotient fits.
    if matches!(i.mnemonic(), Mnemonic::Div | Mnemonic::Idiv) {
        let bits = if i.op_kind(0) == OpKind::Memory { i.memory_size().size() as u32 * 8 } else { i.op_register(0).size() as u32 * 8 };
        let d = 1 + rng.below(if bits == 8 { 0x7f } else { 0x7fff });
        let q = rng.below(1 << (bits.min(32) - 2)) & (crate::lift::mask(bits) >> 16).max(0xff);
        let r = rng.below(d);
        let dividend = d * q + r;
        match i.op_kind(0) {
            OpKind::Register => {
                let g = i.op_register(0);
                let n = g.full_register() as usize - Register::RAX as usize;
                if matches!(g, Register::AH | Register::CH | Register::DH | Register::BH) {
                    cpu.gpr[n] = (cpu.gpr[n] & !0xff00) | d << 8;
                } else {
                    cpu.gpr[n] = (cpu.gpr[n] & !crate::lift::mask(bits)) | d;
                }
                if n == 0 || n == 2 {
                    return None;
                }
            }
            _ => {
                let t = (target.unwrap() - TEST_MEM) as usize;
                mem[t..t + bits as usize / 8].copy_from_slice(&d.to_le_bytes()[..bits as usize / 8]);
            }
        }
        match bits {
            8 => cpu.gpr[0] = (cpu.gpr[0] & !0xffff) | dividend,
            16 => {
                cpu.gpr[0] = (cpu.gpr[0] & !0xffff) | (dividend & 0xffff);
                cpu.gpr[2] = (cpu.gpr[2] & !0xffff) | (dividend >> 16);
            }
            _ => {
                cpu.gpr[0] = dividend;
                cpu.gpr[2] = 0;
            }
        }
    }
    Some((ins, cpu, mem))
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
    if want.mxcsr & !0x3f != got.mxcsr & !0x3f {
        out += &format!("  mxcsr: x86 {:#x}, ours {:#x}\n", want.mxcsr, got.mxcsr);
    }
    if let Some(p) = (0..wmem.len()).find(|&p| wmem[p] != gmem[p]) {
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
                let lifted = Lifter::new(&mut a, flag::ARITH).lift(&ins);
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
                let mut got = cpu;
                let trapped = run(&mut got, &body).err();
                got.rip = want.rip;
                let d = match trapped {
                    Some(sig) => Some(format!("  the translation stopped on signal {sig}\n")),
                    None => diff(&ins, &cpu, &want, &got, &wmem, mem),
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
