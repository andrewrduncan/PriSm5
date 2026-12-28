//! The interpreter translated code calls for the instructions it does not translate: the x87
//! unit (rare in PS5 code: long double arithmetic in libc), run on the guest state in the
//! `Cpu` with the soft-float in [`crate::f80`].

use crate::f80::{self, Ctl, F80, INDEFINITE, Rc, fl};
use crate::state::{Cpu, flag};
use iced_x86::{CpuidFeature, Decoder, DecoderOptions, Instruction, MemorySize, Mnemonic, OpKind, Register};
use std::cmp::Ordering;

/// Whether translated code leaves `i` to the interpreter.
pub fn supports(i: &Instruction) -> bool {
    use Mnemonic as M;
    if crate::mmx::is_mmx(i) {
        return true;
    }
    if matches!(i.mnemonic(), M::Cpuid | M::Xgetbv | M::Rdtsc | M::Rdtscp | M::Fxsave | M::Fxsave64 | M::Fxrstor | M::Fxrstor64) {
        return true;
    }
    if matches!(i.mnemonic(), M::Pcmpistri | M::Pcmpestri | M::Pcmpistrm | M::Pcmpestrm | M::Vpcmpistri | M::Vpcmpestri | M::Vpcmpistrm | M::Vpcmpestrm | M::Insertq | M::Extrq) {
        return true;
    }
    (i.mnemonic() == Mnemonic::Wait || i.cpuid_features().iter().any(|f| matches!(f, CpuidFeature::FPU | CpuidFeature::FPU287 | CpuidFeature::FPU387))) && !matches!(i.mnemonic(), Mnemonic::Fsin | Mnemonic::Fcos | Mnemonic::Fsincos | Mnemonic::Fptan | Mnemonic::Fpatan | Mnemonic::F2xm1 | Mnemonic::Fyl2x | Mnemonic::Fyl2xp1)
}

/// The entry translated code calls: runs the instruction at `rip` and leaves `rip` after it.
///
/// # Safety
/// `cpu` points to the running thread's `Cpu`; `rip` to guest code.
/// Returns 0, or [`DIVIDE_ERROR`] for x86's #DE (the caller traps).
pub unsafe extern "C" fn entry(cpu: *mut Cpu, rip: u64) -> u64 {
    let cpu = unsafe { &mut *cpu };
    let bytes = unsafe { std::slice::from_raw_parts(platform::guestspace::host(rip) as *const u8, 15) };
    let mut d = Decoder::with_ip(64, bytes, rip, DecoderOptions::NONE);
    let i = d.decode();
    cpu.rip = rip + i.len() as u64;
    match exec(cpu, &i) {
        Ok(()) => 0,
        Err(e) if e == DE => DIVIDE_ERROR,
        Err(e) => {
            eprintln!("recomp interpreter: {i}: {e}");
            std::process::abort();
        }
    }
}

const DE: &str = "#DE";
/// [`entry`]'s result for a divide error.
pub const DIVIDE_ERROR: u64 = 1;

/// 64-bit div/idiv with a dividend wider than 64 bits (rdx:rax), which translated code leaves
/// to here: the quotient must fit 64 bits, or #DE.
fn div64(cpu: &mut Cpu, i: &Instruction) -> Result<(), String> {
    let s = if i.op0_kind() == OpKind::Memory { u64::from_le_bytes(rd(ea(cpu, i))) } else { gpr(cpu, i.op0_register()) };
    let n = (cpu.gpr[2] as u128) << 64 | cpu.gpr[0] as u128;
    if s == 0 {
        return Err(DE.into());
    }
    if i.mnemonic() == Mnemonic::Div {
        let q = n / s as u128;
        if q >> 64 != 0 {
            return Err(DE.into());
        }
        cpu.gpr[0] = q as u64;
        cpu.gpr[2] = (n % s as u128) as u64;
    } else {
        let (n, s) = (n as i128, s as i64 as i128);
        if n == i128::MIN && s == -1 {
            return Err(DE.into());
        }
        let q = n / s;
        if q != q as i64 as i128 {
            return Err(DE.into());
        }
        cpu.gpr[0] = q as u64;
        cpu.gpr[2] = (n % s) as u64;
    }
    Ok(())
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
    unsafe { std::ptr::read_unaligned(platform::guestspace::host(a) as *const [u8; N]) }
}
fn wr(a: u64, b: &[u8]) {
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), platform::guestspace::host(a) as *mut u8, b.len()) }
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
        // (An invalid operation outranks a denormal operand: that isn't reported with it.)
        x.f |= fl::IE;
    } else if a.is_denormal() || b.is_denormal() {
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

thread_local! {
    /// Set when the guest reads the clock or asks what the CPU is: what follows can't be
    /// compared with another process (or with Rosetta, whose CPU is another).
    pub static READ_HOST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Bytes written whose value Rosetta leaves undefined (`fxsave`'s and `fnstenv`'s
    /// last-instruction pointers: it doesn't write them): set by those instructions, for tests.
    pub static UNDEFINED: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn exec(cpu: &mut Cpu, i: &Instruction) -> Result<(), String> {
    use Mnemonic as M;
    if crate::mmx::is_mmx(i) {
        return crate::mmx::exec(cpu, i, gpr, ea);
    }
    match i.mnemonic() {
        M::Pcmpistri | M::Pcmpestri | M::Pcmpistrm | M::Pcmpestrm | M::Vpcmpistri | M::Vpcmpestri | M::Vpcmpistrm | M::Vpcmpestrm => return pcmpstr(cpu, i),
        M::Insertq | M::Extrq => return sse4a(cpu, i),
        M::Rdtsc | M::Rdtscp => {
            READ_HOST.set(true);
            let t = guest_tsc();
            cpu.gpr[0] = t & 0xffff_ffff;
            cpu.gpr[2] = t >> 32;
            if i.mnemonic() == M::Rdtscp {
                // (TSC_AUX: the processor number, 0.)
                cpu.gpr[1] = 0;
            }
            return Ok(());
        }
        M::Div | M::Idiv => return div64(cpu, i),
        M::Fxsave | M::Fxsave64 => {
            // The x87 part as kept (the last instruction's pointers as zero), MXCSR and its
            // mask, xmm0-15; the reserved and available bytes are left alone.
            let a = ea(cpu, i);
            let mut b = [0u8; 416];
            b[0..160].copy_from_slice(&cpu.x87);
            b[6..24].fill(0);
            UNDEFINED.with(|u| u.borrow_mut().push((a + 6, a + 24)));
            b[24..28].copy_from_slice(&cpu.mxcsr.to_le_bytes());
            b[28..32].copy_from_slice(&0xffffu32.to_le_bytes());
            for (k, x) in cpu.xmm.iter().enumerate() {
                b[160 + 16 * k..168 + 16 * k].copy_from_slice(&x[0].to_le_bytes());
                b[168 + 16 * k..176 + 16 * k].copy_from_slice(&x[1].to_le_bytes());
            }
            wr(a, &b);
            return Ok(());
        }
        M::Fxrstor | M::Fxrstor64 => {
            let a = ea(cpu, i);
            let b: [u8; 416] = rd(a);
            cpu.x87[0..6].copy_from_slice(&b[0..6]);
            cpu.x87[32..160].copy_from_slice(&b[32..160]);
            // (Error summary and busy cleared, as fldenv.)
            let fsw = u16::from_le_bytes([b[2], b[3]]);
            cpu.x87[2..4].copy_from_slice(&(fsw & !0x8080).to_le_bytes());
            cpu.mxcsr = u32::from_le_bytes(b[24..28].try_into().unwrap()) & 0xffff;
            for (k, x) in cpu.xmm.iter_mut().enumerate() {
                x[0] = u64::from_le_bytes(b[160 + 16 * k..168 + 16 * k].try_into().unwrap());
                x[1] = u64::from_le_bytes(b[168 + 16 * k..176 + 16 * k].try_into().unwrap());
            }
            return Ok(());
        }
        // XCR0: x87, SSE and AVX state enabled (the AVX2 CPU `cpuid` reports, no AVX-512).
        M::Xgetbv => {
            cpu.gpr[0] = 7;
            cpu.gpr[2] = 0;
            return Ok(());
        }
        M::Cpuid => {
            READ_HOST.set(true);
            let r = cpuid(cpu.gpr[0] as u32, cpu.gpr[1] as u32);
            for (k, v) in [0, 3, 1, 2].into_iter().zip(r) {
                cpu.gpr[k] = v as u64;
            }
            return Ok(());
        }
        _ => {}
    }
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
                // (No denormal exception from an 80-bit source: a register or m80.)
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
            UNDEFINED.with(|u| u.borrow_mut().push((addr + 12, addr + 28)));
            x.fcw |= 0x3f;
            x.f = x.fsw & fl::C1;
        }
        M::Fldenv => {
            let e: [u8; 28] = rd(addr);
            x.fcw = (u16::from_le_bytes([e[0], e[1]]) & 0x1f3f) | 0x40;
            let fsw = u16::from_le_bytes([e[4], e[5]]);
            x.move_top((fsw >> 11) as u32 & 7);
            // (Error summary and busy cleared: unmasked exceptions aren't raised, as under
            // Rosetta. Real x86 keeps them, and faults at the next x87 instruction.)
            x.fsw = fsw & !0x8080;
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

fn xmm(cpu: &Cpu, r: Register) -> u128 {
    let n = r as usize - Register::XMM0 as usize;
    cpu.xmm[n][0] as u128 | (cpu.xmm[n][1] as u128) << 64
}
fn set_xmm(cpu: &mut Cpu, n: usize, v: u128) {
    cpu.xmm[n] = [v as u64, (v >> 64) as u64];
}

/// The SSE4.2 string compares (pcmp[ie]str[im]).
fn pcmpstr(cpu: &mut Cpu, i: &Instruction) -> Result<(), String> {
    use Mnemonic as M;
    let m = i.mnemonic();
    let explicit = matches!(m, M::Pcmpestri | M::Pcmpestrm | M::Vpcmpestri | M::Vpcmpestrm);
    let index = matches!(m, M::Pcmpistri | M::Pcmpestri | M::Vpcmpistri | M::Vpcmpestri);
    let imm = i.immediate(2) as u32;
    let a = xmm(cpu, i.op_register(0));
    let b = if i.op_kind(1) == OpKind::Memory { u128::from_le_bytes(rd(ea(cpu, i))) } else { xmm(cpu, i.op_register(1)) };
    let words = imm & 1 != 0;
    let signed = imm & 2 != 0;
    let n = if words { 8 } else { 16 };
    let el = |v: u128, k: u32| -> i64 {
        if words {
            let x = (v >> (16 * k)) as u16;
            if signed { x as i16 as i64 } else { x as i64 }
        } else {
            let x = (v >> (8 * k)) as u8;
            if signed { x as i8 as i64 } else { x as i64 }
        }
    };
    let len = |v: u128| (0..n).find(|&k| el(v, k) == 0).unwrap_or(n);
    let (la, lb) = if explicit {
        // rax/rdx (eax/edx without REX.W), absolute values saturated at n.
        let wide = matches!(i.code(), iced_x86::Code::Pcmpestri64_xmm_xmmm128_imm8 | iced_x86::Code::Pcmpestrm64_xmm_xmmm128_imm8 | iced_x86::Code::VEX_Vpcmpestri64_xmm_xmmm128_imm8 | iced_x86::Code::VEX_Vpcmpestrm64_xmm_xmmm128_imm8);
        let get = |r: u64| -> u32 {
            let v = if wide { r as i64 } else { r as i32 as i64 };
            v.unsigned_abs().min(n as u64) as u32
        };
        (get(cpu.gpr[0]), get(cpu.gpr[2]))
    } else {
        (len(a), len(b))
    };
    let agg = (imm >> 2) & 3;
    let mut res1: u32 = 0;
    for j in 0..n {
        let bv = j < lb;
        let r = match agg {
            0 => bv && (0..la).any(|k| el(a, k) == el(b, j)),
            1 => bv && (0..la / 2 * 2).step_by(2).any(|k| el(a, k) <= el(b, j) && el(b, j) <= el(a, k + 1)),
            2 => {
                let av = j < la;
                match (av, bv) {
                    (false, false) => true,
                    (true, true) => el(a, j) == el(b, j),
                    _ => false,
                }
            }
            _ => (0..n - j).all(|k| {
                if k >= la {
                    true
                } else if j + k >= lb {
                    false
                } else {
                    el(a, k) == el(b, j + k)
                }
            }),
        };
        res1 |= (r as u32) << j;
    }
    let all = (1u32 << n) - 1;
    let res2 = match (imm >> 4) & 3 {
        1 => !res1 & all,
        3 => res1 ^ ((1u32 << lb) - 1),
        _ => res1,
    };
    if index {
        let idx = if res2 == 0 {
            n
        } else if imm & 0x40 != 0 {
            31 - res2.leading_zeros()
        } else {
            res2.trailing_zeros()
        };
        cpu.gpr[1] = idx as u64;
    } else {
        let v: u128 = if imm & 0x40 != 0 {
            (0..n).filter(|j| res2 >> j & 1 != 0).fold(0u128, |acc, j| acc | if words { 0xffffu128 << (16 * j) } else { 0xffu128 << (8 * j) })
        } else {
            res2 as u128
        };
        set_xmm(cpu, 0, v);
        if i.encoding() == iced_x86::EncodingKind::VEX {
            cpu.ymm_hi[0] = [0, 0];
        }
    }
    let f = &mut cpu.rflags;
    *f &= !flag::ARITH;
    *f |= ((res2 != 0) as u64 * flag::CF) | (((lb < n) as u64) * flag::ZF) | (((la < n) as u64) * flag::SF) | ((res2 & 1) as u64 * flag::OF);
    Ok(())
}

/// AMD's SSE4a insertq and extrq: a bit field in the low quadword.
fn sse4a(cpu: &mut Cpu, i: &Instruction) -> Result<(), String> {
    let d = i.op_register(0) as usize - Register::XMM0 as usize;
    let dv = xmm(cpu, i.op_register(0));
    let (len, idx, src) = match (i.mnemonic(), i.op_count()) {
        (Mnemonic::Insertq, 4) => (i.immediate(2) as u32 & 63, i.immediate(3) as u32 & 63, xmm(cpu, i.op_register(1))),
        (Mnemonic::Insertq, _) => {
            let s = xmm(cpu, i.op_register(1));
            ((s >> 64) as u32 & 63, (s >> 72) as u32 & 63, s)
        }
        (_, 3) => (i.immediate(1) as u32 & 63, i.immediate(2) as u32 & 63, 0),
        _ => {
            let s = xmm(cpu, i.op_register(1));
            (s as u32 & 63, (s >> 8) as u32 & 63, 0)
        }
    };
    let len = if len == 0 { 64 } else { len };
    let mask = if len == 64 { u64::MAX } else { (1u64 << len) - 1 };
    let lo = dv as u64;
    let v = if i.mnemonic() == Mnemonic::Insertq {
        let field = (src as u64 & mask).wrapping_shl(idx);
        let m = mask.wrapping_shl(idx);
        (lo & !m) | (field & m)
    } else {
        (lo >> idx) & mask
    };
    // (The upper quadword is undefined after both; it is left as it was.)
    set_xmm(cpu, d, (dv & !(u64::MAX as u128)) | v as u128);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insertq_extrq() {
        let run = |bytes: &[u8], cpu: &mut Cpu| {
            let i = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE).decode();
            exec(cpu, &i).unwrap();
        };
        let mut cpu = Cpu::default();
        cpu.xmm[3] = [0x1111_2222_3333_4444, 0x55];
        cpu.xmm[4] = [0xabcd, 0];
        // insertq xmm3, xmm4, 16, 8: bits 8-23 from xmm4's low 16.
        run(&[0xf2, 0x0f, 0x78, 0xdc, 16, 8], &mut cpu);
        assert_eq!(cpu.xmm[3], [0x1111_2222_33ab_cd44, 0x55]);
        // extrq xmm3, 8, 4: bits 4-11.
        run(&[0x66, 0x0f, 0x78, 0xc3, 8, 4], &mut cpu);
        assert_eq!(cpu.xmm[3][0], 0xd4);
    }

    #[test]
    fn cpuid_and_tsc() {
        let v = cpuid(0, 0);
        assert_eq!(&[v[1], v[3], v[2]].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()[..], b"AuthenticAMD");
        let name: Vec<u8> = (0x8000_0002..=0x8000_0004).flat_map(|l| cpuid(l, 0)).flat_map(|w| w.to_le_bytes()).collect();
        assert!(name.starts_with(b"AMD Zen 2"));
        assert_eq!(name.len(), 48);
        let (a, b) = (tsc(), tsc());
        assert!(b >= a);
        // 1 GHz: against the host's clock over the same interval (a sleep may last much longer
        // than asked on a busy machine, CI's).
        let (t0, i0) = (tsc(), std::time::Instant::now());
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (t1, wall) = (tsc(), i0.elapsed().as_secs_f64() * 1e3);
        let ms = (t1 - t0) as f64 / 1e6;
        assert!(ms >= 19.0 && (ms / wall - 1.0).abs() < 0.05, "{ms} ms counted, {wall} ms passed");
    }
}

/// Where the guest's counter stands still (0: it runs), and the counts it stood still for.
static TSC_STOPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TSC_LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `rdtsc`'s value: `tsc` less what it stood still for.
pub fn guest_tsc() -> u64 {
    use std::sync::atomic::Ordering::Acquire;
    match TSC_STOPPED.load(Acquire) {
        0 => tsc().wrapping_sub(TSC_LOST.load(Acquire)),
        t => t,
    }
}

/// `rdtsc` stands still from now on, or goes on from there (the runtime's `time::stop_clock`,
/// which is the only caller, under its lock).
pub fn stop_tsc(stop: bool) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let at = TSC_STOPPED.load(Acquire);
    if stop && at == 0 {
        TSC_STOPPED.store(guest_tsc().max(1), Release);
    } else if !stop && at != 0 {
        TSC_LOST.store(tsc().wrapping_sub(at), Release);
        TSC_STOPPED.store(0, Release);
    }
}

/// The host's side of the guest's time-stamp counter: a 1 GHz count (what the native runtime reports as the TSC
/// frequency), from the host's system counter.
pub fn tsc() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let (cnt, frq): (u64, u64);
        unsafe {
            std::arch::asm!("isb", "mrs {c}, cntvct_el0", "mrs {f}, cntfrq_el0", c = out(reg) cnt, f = out(reg) frq);
        }
        // (The runtime's `hostarch::cycles` on ARM: the same formula, so the two clocks agree.)
        let k = ((1_000_000_000u128 << 32) / frq as u128) as u64;
        ((cnt as u128 * k as u128) >> 32) as u64
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

/// cpuid (eax, ebx, ecx, edx) for leaf `l`, subleaf `s`: an AMD Zen 2 (the PS5's core)
/// advertising what the translator implements: SSE to SSE4.2 and SSE4a, AVX, AVX2, FMA, F16C,
/// BMI1/2, LZCNT, POPCNT, MOVBE, CMPXCHG16B, x87.
pub fn cpuid(l: u32, s: u32) -> [u32; 4] {
    let s4 = |t: &[u8; 12]| [u32::from_le_bytes(t[0..4].try_into().unwrap()), u32::from_le_bytes(t[4..8].try_into().unwrap()), u32::from_le_bytes(t[8..12].try_into().unwrap())];
    match l {
        0 => {
            // "AuthenticAMD" in ebx, edx, ecx.
            let v = s4(b"AuthenticAMD");
            [0xd, v[0], v[2], v[1]]
        }
        1 => {
            // Family 17h; ecx: SSE3, PCLMUL, SSSE3, FMA, CX16, SSE4.1, SSE4.2, MOVBE, POPCNT,
            // AES, XSAVE, OSXSAVE, AVX, F16C; edx: FPU, TSC, CX8, CMOV, CLFLUSH, MMX, FXSR, SSE,
            // SSE2, HTT.
            let ecx = 1 | 1 << 1 | 1 << 9 | 1 << 12 | 1 << 13 | 1 << 19 | 1 << 20 | 1 << 22 | 1 << 23 | 1 << 25 | 1 << 26 | 1 << 27 | 1 << 28 | 1 << 29;
            let edx = 1 | 1 << 4 | 1 << 8 | 1 << 15 | 1 << 19 | 1 << 23 | 1 << 24 | 1 << 25 | 1 << 26 | 1 << 28;
            [0x0084_0f10, 0x0010_0800, ecx, edx]
        }
        7 if s == 0 => {
            // ebx: BMI1, AVX2, BMI2.
            [0, 1 << 3 | 1 << 5 | 1 << 8, 0, 0]
        }
        0xd if s == 0 => [0x7, 0x340, 0, 0x340],
        0xd if s == 1 => [0x1, 0, 0, 0],
        0x8000_0000 => [0x8000_0008, 0, 0, 0],
        // ecx: LAHF in 64-bit mode, ABM (LZCNT), SSE4a, prefetchw; edx: syscall, NX, RDTSCP,
        // long mode.
        0x8000_0001 => [0x0084_0f10, 0, 1 | 1 << 5 | 1 << 6 | 1 << 8, 1 << 11 | 1 << 20 | 1 << 27 | 1 << 29],
        0x8000_0002..=0x8000_0004 => {
            let name = *b"AMD Zen 2 (PS5, translated)\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
            let k = (l - 0x8000_0002) as usize * 16;
            let w = |o: usize| u32::from_le_bytes(name[k + o..k + o + 4].try_into().unwrap());
            [w(0), w(4), w(8), w(12)]
        }
        0x8000_0008 => [0x3030, 0, 7, 0],
        _ => [0; 4],
    }
}

#[cfg(test)]
mod tsc_tests {
    /// `stop_tsc`: `rdtsc` stands still, and goes on from there without the time in between.
    #[test]
    fn a_stopped_counter_goes_on_from_where_it_stood() {
        super::stop_tsc(true);
        let at = super::guest_tsc();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(super::guest_tsc(), at);
        let host = super::tsc();
        super::stop_tsc(false);
        let on = super::guest_tsc();
        assert!(on >= at && host - on >= 29_000_000, "{at} {on} {host}");
    }
}
