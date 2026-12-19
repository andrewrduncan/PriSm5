//! The interpreter translated code calls for the instructions it does not translate: the x87
//! unit (rare in PS5 code: long double arithmetic in libc), run on the guest state in the
//! `Cpu` with the soft-float in [`crate::f80`].

use crate::f80::{self, Ctl, F80, INDEFINITE, Rc, fl};
use crate::state::{Cpu, flag};
use iced_x86::{CpuidFeature, Decoder, DecoderOptions, Instruction, MemorySize, Mnemonic, OpKind, Register};
use std::cmp::Ordering;

/// Whether translated code leaves `i` to the interpreter.
pub fn supports(i: &Instruction) -> bool {
    (i.mnemonic() == Mnemonic::Wait || i.cpuid_features().iter().any(|f| matches!(f, CpuidFeature::FPU | CpuidFeature::FPU287 | CpuidFeature::FPU387))) && !matches!(i.mnemonic(), Mnemonic::Fsin | Mnemonic::Fcos | Mnemonic::Fsincos | Mnemonic::Fptan | Mnemonic::Fpatan | Mnemonic::F2xm1 | Mnemonic::Fyl2x | Mnemonic::Fyl2xp1)
}

/// The entry translated code calls: runs the instruction at `rip` and leaves `rip` after it.
///
/// # Safety
/// `cpu` points to the running thread's `Cpu`; `rip` to guest code.
pub unsafe extern "C" fn entry(cpu: *mut Cpu, rip: u64) {
    let cpu = unsafe { &mut *cpu };
    let bytes = unsafe { std::slice::from_raw_parts(rip as *const u8, 15) };
    let mut d = Decoder::with_ip(64, bytes, rip, DecoderOptions::NONE);
    let i = d.decode();
    cpu.rip = rip + i.len() as u64;
    if let Err(e) = exec(cpu, &i) {
        eprintln!("recomp interpreter: {i}: {e}");
        std::process::abort();
    }
}

fn gpr(cpu: &Cpu, r: Register) -> u64 {
    let n = r.full_register() as usize - Register::RAX as usize;
    let v = cpu.gpr[n];
    match r.size() {
        8 => v,
        4 => v & 0xffff_ffff,
        2 => v & 0xffff,
        _ => v & 0xff,
    }
}

pub fn ea(cpu: &Cpu, i: &Instruction) -> u64 {
    let mut a = i.memory_displacement64();
    if i.memory_base() != Register::RIP {
        if i.memory_base() != Register::None {
            a = a.wrapping_add(gpr(cpu, i.memory_base()));
        }
        if i.memory_index() != Register::None {
            a = a.wrapping_add(gpr(cpu, i.memory_index()).wrapping_mul(i.memory_index_scale() as u64));
        }
    }
    if i.memory_segment() == Register::FS {
        a = a.wrapping_add(cpu.fs_base);
    }
    a
}

fn rd<const N: usize>(a: u64) -> [u8; N] {
    unsafe { std::ptr::read_unaligned(a as *const [u8; N]) }
}
fn wr(a: u64, b: &[u8]) {
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), a as *mut u8, b.len()) }
}

/// The x87 state, unpacked from the `Cpu`'s fxsave image.
struct Fpu {
    fcw: u16,
    fsw: u16,
    ftw: u8,
    st: [F80; 8],
    /// Flags raised by the current instruction (exceptions and C1).
    f: u16,
}

const C0: u16 = 0x100;
const C1: u16 = 0x200;
const C2: u16 = 0x400;
const C3: u16 = 0x4000;

impl Fpu {
    fn load(cpu: &Cpu) -> Fpu {
        let b = &cpu.x87;
        let mut st = [F80::default(); 8];
        for (k, s) in st.iter_mut().enumerate() {
            *s = F80::from_bytes(&b[32 + 16 * k..42 + 16 * k]);
        }
        Fpu { fcw: u16::from_le_bytes([b[0], b[1]]), fsw: u16::from_le_bytes([b[2], b[3]]), ftw: b[4], st, f: 0 }
    }
    fn store(&self, cpu: &mut Cpu) {
        let b = &mut cpu.x87;
        b[0..2].copy_from_slice(&self.fcw.to_le_bytes());
        b[2..4].copy_from_slice(&self.fsw.to_le_bytes());
        b[4] = self.ftw;
        for (k, s) in self.st.iter().enumerate() {
            b[32 + 16 * k..42 + 16 * k].copy_from_slice(&s.to_bytes());
            b[42 + 16 * k..48 + 16 * k].fill(0);
        }
    }
    fn top(&self) -> u32 {
        (self.fsw >> 11) as u32 & 7
    }
    fn set_top(&mut self, t: u32) {
        self.fsw = (self.fsw & !0x3800) | ((t & 7) as u16) << 11;
    }
    /// A new TOP with the physical registers kept (the ST-relative array rotated).
    fn move_top(&mut self, t: u32) {
        let d = ((t + 8 - self.top()) & 7) as usize;
        self.st.rotate_left(d);
        self.set_top(t);
    }
    fn phys(&self, i: u32) -> u32 {
        (self.top() + i) & 7
    }
    fn valid(&self, i: u32) -> bool {
        self.ftw >> self.phys(i) & 1 != 0
    }
    fn ctl(&self) -> Ctl {
        Ctl::from_fcw(self.fcw)
    }
    fn rc(&self) -> Rc {
        Rc::from_bits(self.fcw >> 10)
    }
    /// ST(i), or None (stack underflow, recorded) when empty.
    fn get(&mut self, i: u32) -> Option<F80> {
        if self.valid(i) {
            Some(self.st[i as usize])
        } else {
            self.f = (self.f | fl::IE | fl::SF) & !fl::C1;
            None
        }
    }
    fn set(&mut self, i: u32, v: F80) {
        self.st[i as usize] = v;
        self.ftw |= 1 << self.phys(i);
    }
    fn push(&mut self, v: F80) {
        let t = (self.top() + 7) & 7;
        let v = if self.ftw >> t & 1 != 0 {
            self.f |= fl::IE | fl::SF | fl::C1;
            INDEFINITE
        } else {
            v
        };
        self.st.rotate_right(1);
        self.set_top(t);
        self.set(0, v);
    }
    fn pop(&mut self) {
        self.ftw &= !(1 << self.phys(0));
        self.st.rotate_left(1);
        self.set_top(self.top() + 1);
    }
    /// The instruction's flags into FSW: exceptions accumulate; C1 as the instruction left it.
    fn finish(&mut self) {
        self.fsw = (self.fsw & !C1) | (self.f & C1) | (self.f & 0x7f);
        if self.fsw & 0x3f & !(self.fcw & 0x3f) != 0 {
            self.fsw |= 0x8080;
        }
    }
    fn set_cc(&mut self, c0: bool, c2: bool, c3: bool) {
        self.fsw = (self.fsw & !(C0 | C2 | C3)) | (c0 as u16) << 8 | (c2 as u16) << 10 | (c3 as u16) << 14;
    }
    /// The full 16-bit tag word (2 bits per physical register).
    fn full_tags(&self) -> u16 {
        let mut t = 0u16;
        for p in 0..8u32 {
            let tag = if self.ftw >> p & 1 == 0 {
                3
            } else {
                let v = self.st[((p + 8 - self.top()) & 7) as usize];
                if v.is_zero() {
                    1
                } else if v.exp() == 0x7fff || v.exp() == 0 || v.is_unsupported() {
                    2
                } else {
                    0
                }
            };
            t |= tag << (2 * p);
        }
        t
    }
}

/// A memory operand as an 80-bit value.
fn load_mem(f: &mut u16, i: &Instruction, a: u64) -> Result<F80, String> {
    Ok(match i.memory_size() {
        MemorySize::Float32 => f80::from_f32(u32::from_le_bytes(rd(a)), f),
        MemorySize::Float64 => f80::from_f64(u64::from_le_bytes(rd(a)), f),
        MemorySize::Float80 => F80::from_bytes(&rd::<10>(a)),
        MemorySize::Int16 => f80::from_int(i16::from_le_bytes(rd(a)) as i64),
        MemorySize::Int32 => f80::from_int(i32::from_le_bytes(rd(a)) as i64),
        MemorySize::Int64 => f80::from_int(i64::from_le_bytes(rd(a))),
        m => return Err(format!("memory operand {m:?}")),
    })
}

fn st_index(r: Register) -> u32 {
    r as u32 - Register::ST0 as u32
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    Sub,
    SubR,
    Mul,
    Div,
    DivR,
}

fn arith(op: Op, d: F80, s: F80, c: Ctl, f: &mut u16) -> F80 {
    match op {
        Op::Add => f80::add(d, s, c, f),
        Op::Sub => f80::sub(d, s, c, f),
        Op::SubR => f80::sub(s, d, c, f),
        Op::Mul => f80::mul(d, s, c, f),
        Op::Div => f80::div(d, s, c, f),
        Op::DivR => f80::div(s, d, c, f),
    }
}

/// Compare for the fcom family: `quiet` (fucom) raises invalid only for signaling NaNs.
fn compare(x: &mut Fpu, a: F80, b: F80, quiet: bool) -> Option<Ordering> {
    let r = f80::cmp(a, b);
    if r.is_none() && (!quiet || a.is_snan() || b.is_snan() || a.is_unsupported() || b.is_unsupported()) {
        x.f |= fl::IE;
    }
    if a.is_denormal() || b.is_denormal() {
        x.f |= fl::DE;
    }
    r
}

fn cc_of(r: Option<Ordering>) -> (bool, bool, bool) {
    // (C0 / CF, C2 / PF, C3 / ZF)
    match r {
        Some(Ordering::Greater) => (false, false, false),
        Some(Ordering::Less) => (true, false, false),
        Some(Ordering::Equal) => (false, false, true),
        None => (true, true, true),
    }
}

pub fn exec(cpu: &mut Cpu, i: &Instruction) -> Result<(), String> {
    use Mnemonic as M;
    let mut x = Fpu::load(cpu);
    let c = x.ctl();
    let m = i.mnemonic();
    let mem = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory);
    let addr = if mem { ea(cpu, i) } else { 0 };
    let reg = |k: u32| st_index(i.op_register(k));
    match m {
        M::Fld | M::Fild => {
            let v = if mem {
                load_mem(&mut x.f, i, addr)?
            } else {
                match x.get(reg(0)) {
                    Some(v) => v,
                    None => INDEFINITE,
                }
            };
            // (A signaling NaN loaded from memory is quieted; from a register it is copied.)
            let v = if mem && v.is_snan() && i.memory_size() != MemorySize::Float80 {
                x.f |= fl::IE;
                v.quiet()
            } else {
                if !mem && v.is_denormal() {
                    x.f |= fl::DE;
                }
                v
            };
            x.f &= !fl::C1;
            x.push(v);
        }
        M::Fld1 | M::Fldz => {
            x.f &= !fl::C1;
            x.push(if m == M::Fld1 { F80::one() } else { F80::zero(false) });
        }
        M::Fst | M::Fstp => {
            let v = x.get(0);
            if mem {
                let v = v.unwrap_or(INDEFINITE);
                let mut g = 0;
                match i.memory_size() {
                    MemorySize::Float32 => wr(addr, &(f80::to_ieee(v, 23, 8, x.rc(), &mut g) as u32).to_le_bytes()),
                    MemorySize::Float64 => wr(addr, &f80::to_ieee(v, 52, 11, x.rc(), &mut g).to_le_bytes()),
                    MemorySize::Float80 => wr(addr, &v.to_bytes()),
                    s => return Err(format!("fst {s:?}")),
                }
                if v != INDEFINITE || x.valid(0) {
                    x.f = (x.f & !fl::C1) | g;
                }
            } else {
                let d = reg(0);
                x.set(d, v.unwrap_or(INDEFINITE));
                if x.valid(0) {
                    x.f &= !fl::C1;
                }
            }
            if m == M::Fstp {
                x.pop();
            }
        }
        M::Fist | M::Fistp | M::Fisttp => {
            let v = x.get(0).unwrap_or(INDEFINITE);
            let bits = i.memory_size().size() as u32 * 8;
            let rc = if m == M::Fisttp { Rc::Zero } else { x.rc() };
            let mut g = 0;
            let n = f80::to_int(v, bits, rc, &mut g);
            wr(addr, &n.to_le_bytes()[..bits as usize / 8]);
            if x.valid(0) {
                x.f = (x.f & !fl::C1) | g;
            }
            if m != M::Fist {
                x.pop();
            }
        }
        M::Fadd | M::Fsub | M::Fsubr | M::Fmul | M::Fdiv | M::Fdivr | M::Faddp | M::Fsubp | M::Fsubrp | M::Fmulp | M::Fdivp | M::Fdivrp | M::Fiadd | M::Fisub | M::Fisubr | M::Fimul | M::Fidiv | M::Fidivr => {
            let op = match m {
                M::Fadd | M::Faddp | M::Fiadd => Op::Add,
                M::Fsub | M::Fsubp | M::Fisub => Op::Sub,
                M::Fsubr | M::Fsubrp | M::Fisubr => Op::SubR,
                M::Fmul | M::Fmulp | M::Fimul => Op::Mul,
                M::Fdiv | M::Fdivp | M::Fidiv => Op::Div,
                _ => Op::DivR,
            };
            let pop = matches!(m, M::Faddp | M::Fsubp | M::Fsubrp | M::Fmulp | M::Fdivp | M::Fdivrp);
            // (destination, source)
            let (d, s) = if mem {
                (0, None)
            } else if i.op_count() == 2 {
                (reg(0), Some(reg(1)))
            } else {
                (reg(0), Some(0))
            };
            let src = match s {
                None => Some(load_mem(&mut x.f, i, addr)?),
                Some(k) => x.get(k),
            };
            let dst = x.get(d);
            let r = match (dst, src) {
                (Some(a), Some(b)) => {
                    let mut g = 0;
                    let r = arith(op, a, b, c, &mut g);
                    x.f = (x.f & !fl::C1) | g;
                    r
                }
                _ => INDEFINITE,
            };
            x.set(d, r);
            if pop {
                x.pop();
            }
        }
        M::Fxch => {
            let k = if i.op_count() == 2 { reg(1) } else { 1 };
            let a = x.get(0).unwrap_or(INDEFINITE);
            let b = x.get(k).unwrap_or(INDEFINITE);
            if x.f & fl::SF == 0 {
                x.f &= !fl::C1;
            }
            x.set(0, b);
            x.set(k, a);
        }
        M::Fucomi | M::Fucomip | M::Fcomi | M::Fcomip => {
            let quiet = matches!(m, M::Fucomi | M::Fucomip);
            let (a, b) = (x.get(0), x.get(reg(1)));
            let r = match (a, b) {
                (Some(a), Some(b)) => compare(&mut x, a, b, quiet),
                _ => None,
            };
            let (cf, pf, zf) = cc_of(r);
            let fs = &mut cpu.rflags;
            *fs &= !(flag::ARITH);
            *fs |= ((cf as u64) * flag::CF) | ((pf as u64) * flag::PF) | ((zf as u64) * flag::ZF);
            x.f &= !fl::C1;
            if matches!(m, M::Fucomip | M::Fcomip) {
                x.pop();
            }
        }
        M::Fucom | M::Fucomp | M::Fucompp | M::Fcom | M::Fcomp | M::Fcompp | M::Ficom | M::Ficomp | M::Ftst => {
            let quiet = matches!(m, M::Fucom | M::Fucomp | M::Fucompp);
            let a = x.get(0);
            let b = if m == M::Ftst {
                Some(F80::zero(false))
            } else if mem {
                Some(load_mem(&mut x.f, i, addr)?)
            } else if i.op_count() >= 2 {
                x.get(reg(1))
            } else if i.op_count() == 1 {
                x.get(reg(0))
            } else {
                x.get(1)
            };
            let r = match (a, b) {
                (Some(a), Some(b)) => compare(&mut x, a, b, quiet),
                _ => None,
            };
            let (c0, c2, c3) = cc_of(r);
            x.set_cc(c0, c2, c3);
            x.f &= !fl::C1;
            match m {
                M::Fucomp | M::Fcomp | M::Ficomp => x.pop(),
                M::Fucompp | M::Fcompp => {
                    x.pop();
                    x.pop();
                }
                _ => {}
            }
        }
        M::Fcmovb | M::Fcmove | M::Fcmovbe | M::Fcmovu | M::Fcmovnb | M::Fcmovne | M::Fcmovnbe | M::Fcmovnu => {
            let r = cpu.rflags;
            let (cf, zf, pf) = (r & flag::CF != 0, r & flag::ZF != 0, r & flag::PF != 0);
            let take = match m {
                M::Fcmovb => cf,
                M::Fcmove => zf,
                M::Fcmovbe => cf || zf,
                M::Fcmovu => pf,
                M::Fcmovnb => !cf,
                M::Fcmovne => !zf,
                M::Fcmovnbe => !cf && !zf,
                _ => !pf,
            };
            let a = x.get(0);
            let b = x.get(reg(1));
            if a.is_none() || b.is_none() {
                // (Underflow: ST(0) becomes the indefinite.)
                x.set(0, INDEFINITE);
            } else {
                x.f &= !fl::C1;
                if take {
                    x.set(0, b.unwrap());
                }
            }
        }
        M::Fabs | M::Fchs => {
            match x.get(0) {
                Some(v) => {
                    x.f &= !fl::C1;
                    x.set(0, if m == M::Fabs { v.abs() } else { v.neg() });
                }
                None => x.set(0, INDEFINITE),
            }
        }
        M::Fsqrt | M::Frndint => match x.get(0) {
            Some(v) => {
                let mut g = 0;
                let r = if m == M::Fsqrt { f80::sqrt(v, c, &mut g) } else { f80::round_to_int(v, x.rc(), &mut g) };
                x.f = (x.f & !fl::C1) | g;
                x.set(0, r);
            }
            None => x.set(0, INDEFINITE),
        },
        M::Fscale => match (x.get(0), x.get(1)) {
            (Some(a), Some(b)) => {
                let mut g = 0;
                let r = f80::scale(a, b, c, &mut g);
                x.f = (x.f & !fl::C1) | g;
                x.set(0, r);
            }
            _ => x.set(0, INDEFINITE),
        },
        M::Fxtract => match x.get(0) {
            // (A full stack: both results the indefinite.)
            Some(_) if x.ftw >> x.phys(7) & 1 != 0 => {
                x.f |= fl::IE | fl::SF | fl::C1;
                x.set(0, INDEFINITE);
                x.push(INDEFINITE);
            }
            Some(v) => {
                let mut g = 0;
                let (e, s) = f80::extract(v, &mut g);
                x.f = (x.f & !fl::C1) | g;
                x.set(0, e);
                x.push(s);
            }
            None => {
                x.set(0, INDEFINITE);
                x.push(INDEFINITE);
            }
        },
        M::Fprem | M::Fprem1 => match (x.get(0), x.get(1)) {
            (Some(a), Some(b)) => {
                let mut g = 0;
                let (r, q, partial) = f80::rem(a, b, m == M::Fprem1, &mut g);
                // C0 = Q2, C3 = Q1, C1 = Q0.
                x.f = (x.f & !fl::C1) | (g & !fl::C1) | ((q as u16 & 1) << 9);
                x.set_cc(q >> 2 & 1 != 0, partial, q >> 1 & 1 != 0);
                x.set(0, r);
            }
            _ => x.set(0, INDEFINITE),
        },
        M::Fxam => {
            // C3 C2 C0: unsupported 000, NaN 001, normal 010, infinity 011, zero 100, empty 101,
            // denormal 110; C1 the sign.
            let p = x.phys(0);
            let v = x.st[0];
            let (c3, c2, c0) = if x.ftw >> p & 1 == 0 {
                (true, false, true)
            } else if v.is_unsupported() {
                (false, false, false)
            } else if v.is_nan() {
                (false, false, true)
            } else if v.is_inf() {
                (false, true, true)
            } else if v.is_zero() {
                (true, false, false)
            } else if v.exp() == 0 {
                (true, true, false)
            } else {
                (false, true, false)
            };
            x.set_cc(c0, c2, c3);
            x.f = (x.f & !fl::C1) | if v.sign() { fl::C1 } else { 0 };
        }
        M::Fldcw => {
            // (Reserved bits: 6 reads as 1, 13-15 as 0.)
            x.fcw = (u16::from_le_bytes(rd(addr)) & 0x1f3f) | 0x40;
            x.f = x.fsw & fl::C1;
        }
        M::Fnstcw => {
            wr(addr, &x.fcw.to_le_bytes());
            x.f = x.fsw & fl::C1;
        }
        M::Fnstsw => {
            let v = x.fsw;
            if mem {
                wr(addr, &v.to_le_bytes());
            } else {
                cpu.gpr[0] = (cpu.gpr[0] & !0xffff) | v as u64;
            }
            x.f = x.fsw & fl::C1;
        }
        M::Fnclex => {
            x.fsw &= !0x80ff;
            x.f = x.fsw & fl::C1;
        }
        M::Fninit => {
            x.fcw = 0x37f;
            x.fsw = 0;
            x.ftw = 0;
        }
        M::Fnstenv => {
            // (The upper halves of the first three fields and the pointers written as zero.)
            let mut e = [0u8; 28];
            e[0..2].copy_from_slice(&x.fcw.to_le_bytes());
            e[4..6].copy_from_slice(&x.fsw.to_le_bytes());
            e[8..10].copy_from_slice(&x.full_tags().to_le_bytes());
            wr(addr, &e);
            x.fcw |= 0x3f;
            x.f = x.fsw & fl::C1;
        }
        M::Fldenv => {
            let e: [u8; 28] = rd(addr);
            x.fcw = (u16::from_le_bytes([e[0], e[1]]) & 0x1f3f) | 0x40;
            let fsw = u16::from_le_bytes([e[4], e[5]]);
            x.move_top((fsw >> 11) as u32 & 7);
            x.fsw = fsw;
            let t = u16::from_le_bytes([e[8], e[9]]);
            x.ftw = (0..8).fold(0u8, |a, p| a | (((t >> (2 * p)) & 3 != 3) as u8) << p);
            x.f = x.fsw & fl::C1;
        }
        M::Ffree => {
            x.ftw &= !(1 << x.phys(reg(0)));
            x.f = x.fsw & fl::C1;
        }
        M::Fincstp | M::Fdecstp => {
            let t = x.top();
            x.move_top(if m == M::Fincstp { t + 1 } else { t + 7 });
            x.f &= !fl::C1;
            x.finish();
        }
        M::Wait | M::Fnop => {
            x.f = x.fsw & fl::C1;
        }
        _ => return Err("not interpreted".into()),
    }
    if !matches!(m, M::Fninit | M::Fldenv | M::Fincstp | M::Fdecstp) {
        x.finish();
    }
    x.store(cpu);
    Ok(())
}
