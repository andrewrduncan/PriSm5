//! x86-64 instructions to arm64, one at a time.
//!
//! Guest state lives in host registers ([`crate::state::host`]): general registers in x0-x15,
//! xmm registers in v0-v15. The arithmetic flags live in NZCV as N = SF, Z = ZF, C = !CF (the
//! polarity arm64's subtraction leaves, so `cmp` + a condition needs nothing between), V = OF;
//! PF and AF in x26 at their RFLAGS positions. Each instruction is translated knowing which
//! flags are live after it: flags it writes are computed only when live, and live flags it does
//! not write are kept even where the arm64 code would disturb them.
//!
//! Memory order: guest loads are `ldapr` and stores `stlr` (x86's order), except accesses
//! through `rsp`, which are the thread's own stack. Accesses with no ordered form (vectors,
//! x87 and others done by the interpreter) take barriers instead: `dmb ishst` before a store
//! (after the stores before it), `dmb ishld` after a load (before the accesses after it).

use crate::a64::{AtomicOp, Asm, Cond, Shift, Size, ZR};
use crate::state::{flag, host, off};
use iced_x86::{ConditionCode, EncodingKind, Instruction, Mnemonic, OpKind, Register, RflagsBits};

mod simd;
mod string;

#[derive(Debug, Clone)]
pub struct Unsupported(pub String);

type R<T> = Result<T, Unsupported>;

fn unsupported<T>(i: &Instruction, why: &str) -> R<T> {
    Err(Unsupported(format!("{:?} ({why})", i.code())))
}

/// iced's flag bits as RFLAGS positions.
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

pub fn x86_flags(iced: u32) -> u64 {
    let mut f = 0;
    for (b, x) in [(RflagsBits::CF, flag::CF), (RflagsBits::PF, flag::PF), (RflagsBits::AF, flag::AF), (RflagsBits::ZF, flag::ZF), (RflagsBits::SF, flag::SF), (RflagsBits::OF, flag::OF), (RflagsBits::DF, flag::DF)] {
        if iced & b != 0 {
            f |= x;
        }
    }
    f
}

// Scratch registers by role.
const T0: u32 = host::T[0];
const T1: u32 = host::T[1];
const T2: u32 = host::T[2];
const T3: u32 = host::T[3];
const T4: u32 = host::T[4];
const T5: u32 = host::T[5];
/// Addresses.
const TA: u32 = host::T[8];
/// An address with its offset applied, when `TA` must stay as it is.
const TB: u32 = host::T[7];
const PFAF: u32 = host::PFAF;
const CPU: u32 = host::CPU;

/// A guest general register as the host sees it.
#[derive(Clone, Copy, Debug)]
struct Gpr {
    host: u32,
    bits: u32,
    /// ah, ch, dh, bh.
    high: bool,
}

fn gpr(r: Register) -> Option<Gpr> {
    if !r.is_gpr() {
        return None;
    }
    let full = r.full_register();
    let host = full as u32 - Register::RAX as u32;
    let high = matches!(r, Register::AH | Register::CH | Register::DH | Register::BH);
    Some(Gpr { host: host::gpr(host), bits: r.size() as u32 * 8, high })
}

/// A guest memory operand's address: a host register plus an offset still to apply.
#[derive(Clone, Copy)]
struct Addr {
    reg: u32,
    off: i64,
    /// Through `rsp`: the thread's own stack, accessed without ordering.
    stack: bool,
}

pub struct Lifter<'a> {
    pub a: &'a mut Asm,
    /// Flags (RFLAGS bits) live after the instruction.
    live: u64,
    /// Whether VEX.128 writes clear the upper halves of ymm registers (always, for tests;
    /// translations of functions that never read an upper half leave them).
    pub track_upper: bool,
    /// Lifting a legacy SSE instruction rewritten as its VEX form: the upper halves are kept.
    legacy: bool,
    /// When translating a module: instructions' addresses are offsets in the module's image,
    /// and this code's word 0 sits at this offset from the image's start (guest addresses are
    /// made relative to the code, so the translation works wherever the module is loaded).
    /// None: addresses are absolute (the single-instruction tests).
    pub guest_pc: Option<u64>,
    /// The code's memory accesses need not keep x86's order (a title's patch says so of this
    /// code, `patches`): plain loads and stores, no barriers. Atomics stay what they are.
    pub relaxed: bool,
}

/// `brk` immediate of x86's divide error (#DE).
pub const BRK_DE: u16 = 0xde;

/// Guest address `g` into `d`: absolute, or (`blob` given: `g` an offset in the image whose
/// translation's word 0 sits at offset `blob`) relative to this point of the code.
pub fn guest_addr(a: &mut Asm, d: u32, g: u64, blob: Option<u64>) {
    let Some(blob) = blob else {
        a.mov_imm(true, d, g);
        return;
    };
    let here = blob + 4 * a.len() as u64;
    let delta = g as i64 - here as i64;
    if (-(1 << 20)..1 << 20).contains(&delta) {
        a.adr_off(d, delta);
    } else {
        a.adrp(d, (g >> 12) as i64 - (here >> 12) as i64);
        if g & 0xfff != 0 {
            a.add_imm(true, d, d, (g & 0xfff) as u32);
        }
    }
}

pub(crate) fn cond_of(cc: ConditionCode) -> Option<Cond> {
    Some(match cc {
        ConditionCode::o => Cond::Vs,
        ConditionCode::no => Cond::Vc,
        ConditionCode::b => Cond::Lo,
        ConditionCode::ae => Cond::Hs,
        ConditionCode::e => Cond::Eq,
        ConditionCode::ne => Cond::Ne,
        ConditionCode::be => Cond::Ls,
        ConditionCode::a => Cond::Hi,
        ConditionCode::s => Cond::Mi,
        ConditionCode::ns => Cond::Pl,
        ConditionCode::l => Cond::Lt,
        ConditionCode::ge => Cond::Ge,
        ConditionCode::le => Cond::Le,
        ConditionCode::g => Cond::Gt,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Alu {
    Add,
    Adc,
    Sub,
    Sbb,
    And,
    Or,
    Xor,
    Cmp,
    Test,
}

impl Alu {
    fn writes(self) -> bool {
        !matches!(self, Alu::Cmp | Alu::Test)
    }
    fn logic(self) -> bool {
        matches!(self, Alu::And | Alu::Or | Alu::Xor | Alu::Test)
    }
}

impl<'a> Lifter<'a> {
    pub fn new(a: &'a mut Asm, live: u64) -> Lifter<'a> {
        Lifter { a, live, track_upper: true, legacy: false, guest_pc: None, relaxed: false }
    }

    fn live(&self, f: u64) -> bool {
        self.live & f != 0
    }

    // --- Operands -----------------------------------------------------------------------

    fn op_bits(i: &Instruction, k: u32) -> u32 {
        match i.op_kind(k) {
            OpKind::Register => i.op_register(k).size() as u32 * 8,
            OpKind::Memory => i.memory_size().size() as u32 * 8,
            _ => 0,
        }
    }

    /// The address of `i`'s memory operand.
    fn addr(&mut self, i: &Instruction) -> R<Addr> {
        let a = &mut *self.a;
        if i.memory_base() == Register::RIP {
            guest_addr(a, TA, i.memory_displacement64(), self.guest_pc);
            return Ok(Addr { reg: TA, off: 0, stack: false });
        }
        if i.memory_base() == Register::EIP || (i.memory_base() != Register::None && !i.memory_base().is_gpr64()) {
            return unsupported(i, "32-bit addressing");
        }
        let seg = i.memory_segment();
        let fs = match seg {
            Register::FS => true,
            Register::GS => return unsupported(i, "gs"),
            _ => false,
        };
        let disp = i.memory_displacement64() as i64;
        let base = gpr(i.memory_base());
        let index = gpr(i.memory_index());
        let stack = i.memory_base() == Register::RSP && index.is_none() && !fs;
        let mut reg = match (base, index) {
            (Some(b), None) => b.host,
            (b, Some(x)) => {
                let sh = i.memory_index_scale().trailing_zeros();
                match b {
                    Some(b) => a.add_sh(true, TA, b.host, x.host, Shift::Lsl, sh),
                    None => a.lsl_imm(true, TA, x.host, sh),
                }
                TA
            }
            (None, None) => {
                a.mov_imm(true, TA, disp as u64);
                if fs {
                    a.ldr(Size::X, T4, CPU, off::FS_BASE as i64);
                    a.add(true, TA, TA, T4);
                }
                return Ok(Addr { reg: TA, off: 0, stack: false });
            }
        };
        if fs {
            a.ldr(Size::X, T4, CPU, off::FS_BASE as i64);
            a.add(true, TA, reg, T4);
            reg = TA;
        }
        Ok(Addr { reg, off: disp, stack })
    }

    /// `addr` with its offset applied: a register holding the address itself.
    fn addr_reg(&mut self, i: &Instruction) -> R<u32> {
        let ad = self.addr(i)?;
        Ok(self.apply_off(ad))
    }

    fn apply_off(&mut self, ad: Addr) -> u32 {
        if ad.off == 0 {
            return ad.reg;
        }
        // (The address may be used again: TA, holding part of it, is left alone.)
        let t = if ad.reg == TA { TB } else { TA };
        self.add_const(t, ad.reg, ad.off);
        t
    }

    /// `d = n + c` for any constant.
    fn add_const(&mut self, d: u32, n: u32, c: i64) {
        let a = &mut *self.a;
        if (0..4096).contains(&c) {
            a.add_imm(true, d, n, c as u32);
        } else if c < 0 && -c < 4096 {
            a.sub_imm(true, d, n, (-c) as u32);
        } else if (0..1 << 24).contains(&c) && c & 0xfff == 0 {
            a.add_imm(true, d, n, c as u32);
        } else {
            let t = if d == n { T4 } else { d };
            a.mov_imm(true, t, c as u64);
            a.add(true, d, n, t);
        }
    }

    /// Loads `bits` from the address into `t` (zero-extended).
    fn load(&mut self, ad: Addr, t: u32, bits: u32) {
        let size = Size::from_bytes(bits / 8);
        if ad.stack || self.relaxed {
            if Asm::fits_offset(size, ad.off) {
                self.a.ldr(size, t, ad.reg, ad.off);
            } else {
                let r = self.apply_off(ad);
                self.a.ldr(size, t, r, 0);
            }
        } else {
            if ad.off == 0 {
                self.a.ldapr(size, t, ad.reg);
            } else if (-256..256).contains(&ad.off) {
                self.a.ldapur(size, t, ad.reg, ad.off as i32);
            } else {
                let r = self.apply_off(ad);
                self.a.ldapr(size, t, r);
            }
            // Room for a barrier: where the access faults on alignment it becomes a plain one
            // and this `dmb ishld` (rt::fix_unaligned).
            self.a.nop();
        }
    }

    fn store(&mut self, ad: Addr, t: u32, bits: u32) {
        let size = Size::from_bytes(bits / 8);
        if ad.stack || self.relaxed {
            if Asm::fits_offset(size, ad.off) {
                self.a.str(size, t, ad.reg, ad.off);
            } else {
                let r = self.apply_off(ad);
                self.a.str(size, t, r, 0);
            }
        } else {
            let r = if ad.off == 0 || (-256..256).contains(&ad.off) { ad.reg } else { self.apply_off(ad) };
            // Room for a barrier: where the access faults on alignment this becomes
            // `dmb ishst` and the access a plain one (rt::fix_unaligned).
            self.a.nop();
            if r == ad.reg && ad.off != 0 {
                self.a.stlur(size, t, ad.reg, ad.off as i32);
            } else {
                self.a.stlr(size, t, r);
            }
        }
    }

    /// A register operand's value, zero-extended to 32 bits at least: the guest register
    /// itself for 32 and 64 bits (read it with the operation's width), else `t`.
    fn read_reg(&mut self, g: Gpr, t: u32) -> u32 {
        match (g.bits, g.high) {
            (8, true) => {
                self.a.ubfx(false, t, g.host, 8, 8);
                t
            }
            (8, false) => {
                self.a.uxtb(t, g.host);
                t
            }
            (16, _) => {
                self.a.uxth(t, g.host);
                t
            }
            _ => g.host,
        }
    }

    /// Writes the low bits of `v` to a guest register as x86 does (32-bit writes clear the
    /// upper half; 8- and 16-bit writes keep the rest).
    fn write_reg(&mut self, g: Gpr, v: u32) {
        match (g.bits, g.high) {
            (64, _) => {
                if v != g.host {
                    self.a.mov(true, g.host, v);
                }
            }
            (32, _) => self.a.mov(false, g.host, v),
            (16, _) => self.a.bfi(true, g.host, v, 0, 16),
            (8, true) => self.a.bfi(true, g.host, v, 8, 8),
            _ => self.a.bfi(true, g.host, v, 0, 8),
        }
    }

    /// Operand k's value in a register (zero-extended; for 32/64-bit registers the guest's own).
    /// Memory operands use `ad` (computed by the caller).
    fn read(&mut self, i: &Instruction, k: u32, ad: Option<Addr>, t: u32) -> R<u32> {
        match i.op_kind(k) {
            OpKind::Register => Ok(self.read_reg(gpr(i.op_register(k)).ok_or_else(|| Unsupported(format!("{:?}: operand {k} not a GPR", i.code())))?, t)),
            OpKind::Memory => {
                let bits = Self::op_bits(i, k);
                self.load(ad.expect("memory operand's address"), t, bits);
                Ok(t)
            }
            OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => {
                let bits = Self::op_bits(i, 0).max(8);
                let v = i.immediate(k) & mask(bits);
                self.a.mov_imm(true, t, v);
                Ok(t)
            }
            _ => unsupported(i, "operand kind"),
        }
    }

    fn write(&mut self, i: &Instruction, k: u32, ad: Option<Addr>, v: u32) -> R<()> {
        match i.op_kind(k) {
            OpKind::Register => {
                let g = gpr(i.op_register(k)).ok_or_else(|| Unsupported(format!("{:?}: operand {k} not a GPR", i.code())))?;
                self.write_reg(g, v);
                Ok(())
            }
            OpKind::Memory => {
                let bits = Self::op_bits(i, k);
                self.store(ad.expect("memory operand's address"), v, bits);
                Ok(())
            }
            _ => unsupported(i, "destination kind"),
        }
    }

    fn mem_addr_if_any(&mut self, i: &Instruction) -> R<Option<Addr>> {
        if (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory) { Ok(Some(self.addr(i)?)) } else { Ok(None) }
    }

    /// Operand 0 (a 64-bit register or memory: an indirect branch's target) into `t`.
    pub(crate) fn operand0_into(&mut self, i: &Instruction, t: u32) -> R<()> {
        let ad = self.mem_addr_if_any(i)?;
        let r = self.read(i, 0, ad, t)?;
        if r != t {
            self.a.mov(true, t, r);
        }
        Ok(())
    }

    // --- Flags --------------------------------------------------------------------------

    /// PF from the low byte of `r` (bits from `lsb`), into PFAF, if PF is live.
    fn set_pf(&mut self, r: u32, lsb: u32) {
        if !self.live(flag::PF) {
            return;
        }
        let a = &mut *self.a;
        a.ubfx(false, T3, r, lsb, 8);
        a.eor_sh(false, T3, T3, T3, Shift::Lsr, 4);
        a.eor_sh(false, T3, T3, T3, Shift::Lsr, 2);
        a.eor_sh(false, T3, T3, T3, Shift::Lsr, 1);
        a.eor_imm(false, T3, T3, 1);
        a.bfi(true, PFAF, T3, 2, 1);
    }

    /// AF = bit `4 + lsb` of `x ^ y ^ r`, if AF is live.
    fn set_af(&mut self, x: u32, y: u32, r: u32, lsb: u32) {
        if !self.live(flag::AF) {
            return;
        }
        let a = &mut *self.a;
        a.eor(true, T3, x, y);
        a.eor(true, T3, T3, r);
        a.ubfx(true, T3, T3, 4 + lsb, 1);
        a.bfi(true, PFAF, T3, 4, 1);
    }

    /// Sets C to `!cf` (cf a 0/1 register), keeping N, Z and V.
    fn set_cf_from(&mut self, cf: u32) {
        // rmif inserts bit 1 of (cf ^ 1) << 1 into C.
        self.a.eor_imm(false, T3, cf, 1);
        self.a.lsl_imm(false, T3, T3, 1);
        self.a.rmif(T3, 0, 2);
    }

    /// The live flags among `kept` saved before code that disturbs NZCV (restored by
    /// `restore_nzcv`).
    fn save_nzcv(&mut self, kept: u64) -> bool {
        if self.live & kept & (flag::CF | flag::ZF | flag::SF | flag::OF) != 0 {
            self.a.mrs_nzcv(T4);
            true
        } else {
            false
        }
    }

    /// Puts back the saved values of the live flags among `kept`.
    fn restore_nzcv(&mut self, saved: bool, kept: u64) {
        if !saved {
            return;
        }
        let mut mask = 0;
        for (f, m) in [(flag::SF, 8), (flag::ZF, 4), (flag::CF, 2), (flag::OF, 1)] {
            if self.live & kept & f != 0 {
                mask |= m;
            }
        }
        // NZCV sits at bits 31-28 of the saved word: rotate right 28 puts it at 3-0.
        self.a.rmif(T4, 28, mask);
    }

    /// Whether `i` has a vector register operand (`lift_vector`'s: its memory accesses are
    /// plain).
    fn is_vector(i: &Instruction) -> bool {
        (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Register && { let r = i.op_register(k); r.is_xmm() || r.is_ymm() || r.is_mm() })
    }

    /// Whether `i` reads and writes memory other than the stack's (`rsp`-based) in accesses
    /// that are not ordered themselves (`is_vector`'s, or the interpreter's).
    fn unordered_access(i: &Instruction) -> (bool, bool) {
        let mem = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory);
        if !mem || i.mnemonic() == Mnemonic::Lea || matches!(i.mnemonic(), Mnemonic::Prefetchnta | Mnemonic::Prefetcht0 | Mnemonic::Prefetcht1 | Mnemonic::Prefetcht2 | Mnemonic::Prefetchw) {
            return (false, false);
        }
        if i.memory_base() == Register::RSP && i.memory_index() == Register::None && i.segment_prefix() != Register::FS && i.segment_prefix() != Register::GS {
            return (false, false);
        }
        thread_local! {
            static INFO: std::cell::RefCell<iced_x86::InstructionInfoFactory> = std::cell::RefCell::new(iced_x86::InstructionInfoFactory::new());
        }
        INFO.with(|f| {
            let mut f = f.borrow_mut();
            let (mut r, mut w) = (false, false);
            for m in f.info(i).used_memory() {
                use iced_x86::OpAccess as A;
                match m.access() {
                    A::Read | A::CondRead => r = true,
                    A::Write | A::CondWrite => w = true,
                    A::ReadWrite | A::ReadCondWrite => {
                        r = true;
                        w = true;
                    }
                    _ => {}
                }
            }
            (r, w)
        })
    }

    // --- Instructions -------------------------------------------------------------------

    /// Translates one instruction (not a branch, call or return).
    pub fn lift(&mut self, i: &Instruction) -> R<()> {
        use Mnemonic as M;
        // AVX-512, which the console's Zen 2 has not (#UD): data taken for code, or a path the title
        // takes on other processors. What follows knows 16 vector registers of 32 bytes.
        if i.encoding() == EncodingKind::EVEX {
            return Err(Unsupported(format!("{:?}: AVX-512", i.code())));
        }
        if crate::interp::supports(i) {
            let (reads, writes) = Self::unordered_access(i);
            if writes && !self.relaxed {
                self.a.dmb_ishst();
            }
            let pc = self.guest_pc;
            crate::glue::call_host_with(self.a, off::INTERP, |a| guest_addr(a, 1, i.ip(), pc));
            if reads && !self.relaxed {
                self.a.dmb_ishld();
            }
            return Ok(());
        }
        if Self::is_string(i) {
            return self.string(i);
        }
        if i.mnemonic() == M::Cmpxchg16b {
            return self.cmpxchg16b(i);
        }
        if i.has_lock_prefix() || (i.mnemonic() == M::Xchg && i.op_kind(0) == OpKind::Memory) || (i.mnemonic() == M::Xchg && i.op_kind(1) == OpKind::Memory) {
            return self.atomic(i);
        }
        let (reads, writes) = if Self::is_vector(i) && !self.relaxed { Self::unordered_access(i) } else { (false, false) };
        if writes {
            self.a.dmb_ishst();
        }
        if let Some(r) = self.lift_vector(i) {
            if reads && r.is_ok() {
                self.a.dmb_ishld();
            }
            return r;
        }
        match i.mnemonic() {
            M::Nop | M::Endbr64 => Ok(()),
            // (Privileged: in user code, a fault.)
            M::Hlt => {
                self.a.brk(crate::translate::BRK_GP);
                Ok(())
            }
            // (monitorx/mwaitx: a timed wait for a store to a line, which may end at any time; the
            // title's loop around it looks again.)
            M::Monitorx => Ok(()),
            M::Pause | M::Mwaitx => {
                self.a.emit(0xd503_203f); // yield
                Ok(())
            }
            M::Lfence | M::Sfence | M::Mfence => {
                if i.mnemonic() == M::Mfence {
                    self.a.dmb_ish();
                }
                Ok(())
            }
            // (Cache line write-backs: memory is coherent here.)
            M::Clflush | M::Clflushopt | M::Clwb => Ok(()),
            // clzero: the 64-byte line rax points into, zeroed. (Weakly ordered on x86 too.)
            M::Clzero => {
                self.a.and_imm(true, TA, host::gpr(0), !63);
                for k in 0..4 {
                    self.a.stp(ZR, ZR, TA, k * 16);
                }
                Ok(())
            }
            // (movnti: a store without caching hints, a plain store here.)
            M::Mov | M::Movnti => self.mov(i),
            M::Movzx => self.movx(i, false),
            M::Movsx | M::Movsxd => self.movx(i, true),
            M::Lea => self.lea(i),
            M::Add => self.alu(i, Alu::Add),
            M::Adc => self.alu(i, Alu::Adc),
            M::Sub => self.alu(i, Alu::Sub),
            M::Sbb => self.alu(i, Alu::Sbb),
            M::Adcx => self.adcx(i),
            M::And => self.alu(i, Alu::And),
            M::Or => self.alu(i, Alu::Or),
            M::Xor => self.alu(i, Alu::Xor),
            M::Cmp => self.alu(i, Alu::Cmp),
            M::Test => self.alu(i, Alu::Test),
            M::Inc | M::Dec => self.incdec(i),
            M::Neg => self.neg(i),
            M::Not => self.not(i),
            M::Push => self.push(i),
            M::Pop => self.pop(i),
            M::Xchg => self.xchg(i),
            M::Cmove | M::Cmovne | M::Cmovb | M::Cmovae | M::Cmovbe | M::Cmova | M::Cmovs | M::Cmovns | M::Cmovl | M::Cmovge | M::Cmovle | M::Cmovg | M::Cmovo | M::Cmovno | M::Cmovp | M::Cmovnp => self.cmov(i),
            M::Sete | M::Setne | M::Setb | M::Setae | M::Setbe | M::Seta | M::Sets | M::Setns | M::Setl | M::Setge | M::Setle | M::Setg | M::Seto | M::Setno | M::Setp | M::Setnp => self.setcc(i),
            M::Shl | M::Sal | M::Shr | M::Sar => self.shift(i),
            M::Rol | M::Ror => self.rotate(i),
            M::Shld | M::Shrd => self.double_shift(i),
            M::Shlx | M::Shrx | M::Sarx => self.shiftx(i),
            M::Rorx => self.rorx(i),
            M::Pdep => self.pdep_pext(i, true),
            M::Pext => self.pdep_pext(i, false),
            M::Imul => self.imul(i),
            M::Mul => self.mul1(i, false),
            M::Div | M::Idiv => self.div(i),
            M::Cbw | M::Cwde | M::Cdqe => self.widen_acc(i),
            M::Cwd | M::Cdq | M::Cqo => self.widen_into_dx(i),
            M::Bt | M::Bts | M::Btr | M::Btc => self.bt(i),
            M::Bsf | M::Bsr => self.bsf_bsr(i),
            M::Tzcnt | M::Lzcnt => self.tzcnt_lzcnt(i),
            M::Bswap => self.bswap(i),
            M::Andn => self.andn(i),
            M::Popcnt => self.popcnt(i),
            M::Crc32 => self.crc32(i),
            M::Mulx => self.mulx(i),
            M::Bextr => self.bextr(i),
            M::Bzhi => self.bzhi(i),
            M::Cld | M::Std => {
                self.a.ldr(Size::X, T0, CPU, off::RFLAGS as i64);
                if i.mnemonic() == M::Std {
                    self.a.orr_imm(true, T0, T0, flag::DF);
                } else {
                    self.a.and_imm(true, T0, T0, !flag::DF);
                }
                self.a.str(Size::X, T0, CPU, off::RFLAGS as i64);
                Ok(())
            }
            M::Blsr | M::Blsi | M::Blsmsk => self.bls(i),
            M::Stc | M::Clc | M::Cmc => self.carry_op(i),
            M::Movbe => self.movbe(i),
            _ => unsupported(i, "not translated yet"),
        }
    }

    fn mov(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        if i.op_kind(0) == OpKind::Register && i.op_kind(1) == OpKind::Register {
            let (d, s) = (gpr(i.op_register(0)), gpr(i.op_register(1)));
            let (Some(d), Some(s)) = (d, s) else { return unsupported(i, "segment or other register") };
            if bits >= 32 {
                self.a.mov(bits == 64, d.host, s.host);
                return Ok(());
            }
            let v = self.read_reg(s, T0);
            self.write_reg(d, v);
            return Ok(());
        }
        let ad = self.mem_addr_if_any(i)?;
        if i.op_kind(0) == OpKind::Register && i.op_kind(1) != OpKind::Memory {
            // Immediate into a register.
            let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("mov to a non-GPR".into()))?;
            let v = i.immediate(1) & mask(bits);
            if bits >= 32 {
                self.a.mov_imm(bits == 64, d.host, v);
            } else {
                self.a.mov_imm(false, T0, v);
                self.write_reg(d, T0);
            }
            return Ok(());
        }
        if i.op_kind(0) == OpKind::Memory {
            let v = if matches!(i.op_kind(1), OpKind::Register) {
                self.read(i, 1, ad, T0)?
            } else {
                let imm = i.immediate(1) & mask(bits);
                if imm == 0 {
                    ZR
                } else {
                    self.a.mov_imm(true, T0, imm);
                    T0
                }
            };
            self.store(ad.unwrap(), v, bits);
            return Ok(());
        }
        // Memory into a register.
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("mov to a non-GPR".into()))?;
        if bits >= 32 {
            self.load(ad.unwrap(), d.host, bits);
        } else {
            self.load(ad.unwrap(), T0, bits);
            self.write_reg(d, T0);
        }
        Ok(())
    }

    fn movx(&mut self, i: &Instruction, signed: bool) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("movx".into()))?;
        let sbits = Self::op_bits(i, 1);
        let ad = self.mem_addr_if_any(i)?;
        let v = self.read(i, 1, ad, T0)?;
        let x64 = d.bits == 64;
        let t = if d.bits >= 32 { d.host } else { T0 };
        match (signed, sbits) {
            (false, 8) => self.a.uxtb(t, v),
            (false, 16) => self.a.uxth(t, v),
            (true, 8) => self.a.sxtb(x64 || d.bits < 32, t, v),
            (true, 16) => self.a.sxth(x64 || d.bits < 32, t, v),
            (true, 32) => {
                if x64 {
                    self.a.sxtw(t, v)
                } else {
                    self.a.mov(false, t, v)
                }
            }
            _ => return unsupported(i, "movx size"),
        }
        if d.bits < 32 {
            self.write_reg(d, T0);
        }
        Ok(())
    }

    fn lea(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("lea".into()))?;
        // (No segment applies to lea.)
        let disp = i.memory_displacement64() as i64;
        let a = &mut *self.a;
        let base = gpr(i.memory_base());
        let index = gpr(i.memory_index());
        let x64 = d.bits == 64;
        let t = if d.bits >= 32 { d.host } else { T0 };
        if i.memory_base() == Register::RIP {
            guest_addr(a, t, i.memory_displacement64(), self.guest_pc);
            if !x64 {
                a.mov(false, t, t);
            }
        } else {
            match (base, index) {
                (Some(b), Some(x)) => {
                    a.add_sh(true, t, b.host, x.host, Shift::Lsl, i.memory_index_scale().trailing_zeros());
                    self.add_const(t, t, disp);
                }
                (Some(b), None) => self.add_const(t, b.host, disp),
                (None, Some(x)) => {
                    a.lsl_imm(true, t, x.host, i.memory_index_scale().trailing_zeros());
                    self.add_const(t, t, disp);
                }
                (None, None) => a.mov_imm(true, t, disp as u64),
            }
            if !x64 && d.bits == 32 {
                self.a.mov(false, t, t);
            }
        }
        if d.bits < 32 {
            self.write_reg(d, T0);
        }
        Ok(())
    }

    /// The flag-setting ALU operations.
    fn alu(&mut self, i: &Instruction, op: Alu) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let fl = flag::ARITH;
        let want = self.live & fl;
        let x64 = bits == 64;
        // The operands, at their width (8- and 16-bit ones moved to the top of a 32-bit word,
        // so that arm64's flags are x86's).
        let narrow = bits < 32;
        let sh = if narrow { 32 - bits } else { 0 };
        let a_ = self.read(i, 0, ad, T0)?;
        let imm = !matches!(i.op_kind(1), OpKind::Register | OpKind::Memory);
        let b_ = if imm { None } else { Some(self.read(i, 1, ad, T1)?) };
        let immv = if imm { i.immediate(1) & mask(bits) } else { 0 };
        let dst_reg = if i.op_kind(0) == OpKind::Register { gpr(i.op_register(0)) } else { None };
        // Where the result goes: for wide register destinations with no AF to compute, the
        // guest register itself; else T2.
        let direct = !narrow && dst_reg.is_some() && !self.live(flag::AF) && op.writes();
        let r = if !op.writes() { ZR } else if direct { dst_reg.unwrap().host } else { T2 };
        let (xa, xb);
        if narrow {
            self.a.lsl_imm(false, T0, a_, sh);
            xa = T0;
            match b_ {
                Some(b) => self.a.lsl_imm(false, T1, b, sh),
                None => self.a.mov_imm(false, T1, immv << sh),
            }
            xb = T1;
            if op == Alu::Adc {
                // Ones below the operand let the carry in reach it.
                self.a.orr_imm(false, T1, T1, (1u64 << sh) - 1);
            }
        } else {
            xa = a_;
            xb = match b_ {
                Some(b) => b,
                None => {
                    // An immediate arm64 takes as it is (and no PF or AF to compute from it).
                    let plain = !self.live(flag::PF) && !self.live(flag::AF);
                    let flags = want != 0 || matches!(op, Alu::Cmp | Alu::Test);
                    let a = &mut *self.a;
                    let done = plain
                        && match op {
                            Alu::Add if immv < 0x1000 => {
                                if flags { a.adds_imm(x64, r, xa, immv as u32) } else { a.add_imm(x64, r, xa, immv as u32) }
                                true
                            }
                            Alu::Sub | Alu::Cmp if immv < 0x1000 => {
                                if flags { a.subs_imm(x64, r, xa, immv as u32) } else { a.sub_imm(x64, r, xa, immv as u32) }
                                true
                            }
                            Alu::And | Alu::Test if crate::a64::logical_imm(immv, x64).is_some() => {
                                if flags { a.ands_imm(x64, r, xa, immv) } else { a.and_imm(x64, r, xa, immv) }
                                true
                            }
                            Alu::Or | Alu::Xor if crate::a64::logical_imm(immv, x64).is_some() => {
                                if op == Alu::Or { a.orr_imm(x64, r, xa, immv) } else { a.eor_imm(x64, r, xa, immv) }
                                if flags {
                                    a.tst(x64, r, r);
                                }
                                true
                            }
                            _ => false,
                        };
                    if done {
                        if self.live(flag::CF) && (op == Alu::Add || op.logic()) {
                            self.a.cfinv();
                        }
                        if op.writes() && !direct {
                            self.write(i, 0, ad, T2)?;
                        }
                        return Ok(());
                    }
                    self.a.mov_imm(x64, T1, immv);
                    T1
                }
            };
        }
        let w = if narrow { false } else { x64 };
        let flags = want != 0 || matches!(op, Alu::Cmp | Alu::Test);
        let a = &mut *self.a;
        match op {
            Alu::Add => {
                if flags { a.adds(w, r, xa, xb) } else { a.add(w, r, xa, xb) }
            }
            Alu::Sub | Alu::Cmp => {
                if flags { a.subs(w, r, xa, xb) } else { a.sub(w, r, xa, xb) }
            }
            Alu::Adc => {
                a.cfinv();
                if flags { a.adcs(w, r, xa, xb) } else { a.adc(w, r, xa, xb) }
            }
            Alu::Sbb => {
                if flags { a.sbcs(w, r, xa, xb) } else { a.sbc(w, r, xa, xb) }
            }
            Alu::And | Alu::Test => {
                if flags { a.ands(w, r, xa, xb) } else { a.and(w, r, xa, xb) }
            }
            Alu::Or => {
                a.orr(w, r, xa, xb);
                if flags {
                    a.tst(w, r, r);
                }
            }
            Alu::Xor => {
                a.eor(w, r, xa, xb);
                if flags {
                    a.tst(w, r, r);
                }
            }
        }
        // Narrow adc/sbb: the bits below the operand (ones, or the borrow's) are not zero, so Z
        // comes from the operand's bits alone: clz of the top bits is 32 (bit 5) iff they are
        // zero, rotated into Z.
        if narrow && matches!(op, Alu::Adc | Alu::Sbb) && self.live(flag::ZF) {
            self.a.lsr_imm(false, T3, r, sh);
            self.a.clz(false, T3, T3);
            self.a.rmif(T3, 3, 4);
        }
        // Carry polarity: C must hold !CF.
        if self.live(flag::CF) && matches!(op, Alu::Add | Alu::Adc) || self.live(flag::CF) && op.logic() {
            self.a.cfinv();
        }
        let res = if op.writes() { r } else { ZR };
        if self.live(flag::PF) {
            let rr = if op.writes() {
                r
            } else {
                // (cmp and test: the result again, for PF.)
                match op {
                    Alu::Cmp => self.a.sub(w, T2, xa, xb),
                    _ => self.a.and(w, T2, xa, xb),
                }
                T2
            };
            self.set_pf(rr, sh);
        }
        if self.live(flag::AF) && !op.logic() {
            let rr = if op.writes() {
                res
            } else {
                self.a.sub(w, T2, xa, xb);
                T2
            };
            self.set_af(xa, xb, rr, sh);
        }
        if self.live(flag::AF) && op.logic() {
            // (Undefined; x86 processors clear it.)
            self.a.bfi(true, PFAF, ZR, 4, 1);
        }
        if op.writes() && !direct {
            let v = if narrow {
                self.a.lsr_imm(false, T2, T2, sh);
                T2
            } else {
                T2
            };
            self.write(i, 0, ad, v)?;
        }
        Ok(())
    }

    fn incdec(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let narrow = bits < 32;
        let sh = if narrow { 32 - bits } else { 0 };
        let w = bits == 64;
        let v = self.read(i, 0, ad, T0)?;
        let flags = self.live & (flag::ZF | flag::SF | flag::OF | flag::PF | flag::AF) != 0;
        let keep_cf = flags && self.live(flag::CF);
        if keep_cf {
            self.a.cset(false, T4, Cond::Hs);
        }
        let x = if narrow {
            self.a.lsl_imm(false, T0, v, sh);
            T0
        } else {
            v
        };
        let one = 1u32 << sh;
        let inc = i.mnemonic() == Mnemonic::Inc;
        // 1 << sh may not fit an add immediate (16-bit: 1 << 16): through a register then.
        let use_reg = one >= 4096;
        if use_reg {
            self.a.mov_imm(false, T1, one as u64);
        }
        // Nothing after reads the operand: straight into a wide register destination.
        if !flags && !narrow && i.op_kind(0) == OpKind::Register && !use_reg {
            let d = gpr(i.op_register(0)).unwrap().host;
            if inc { self.a.add_imm(w, d, x, one) } else { self.a.sub_imm(w, d, x, one) }
            return Ok(());
        }
        match (inc, flags, use_reg) {
            (true, true, false) => self.a.adds_imm(w, T2, x, one),
            (true, false, false) => self.a.add_imm(w, T2, x, one),
            (false, true, false) => self.a.subs_imm(w, T2, x, one),
            (false, false, false) => self.a.sub_imm(w, T2, x, one),
            (true, true, true) => self.a.adds(w, T2, x, T1),
            (true, false, true) => self.a.add(w, T2, x, T1),
            (false, true, true) => self.a.subs(w, T2, x, T1),
            (false, false, true) => self.a.sub(w, T2, x, T1),
        }
        if keep_cf {
            // C back (T4 holds C: !CF), at bit 1 for rmif.
            self.a.lsl_imm(false, T4, T4, 1);
            self.a.rmif(T4, 0, 2);
        }
        self.set_pf(T2, sh);
        if self.live(flag::AF) {
            if !use_reg {
                self.a.mov_imm(false, T1, one as u64);
            }
            self.set_af(x, T1, T2, sh);
        }
        if narrow {
            self.a.lsr_imm(false, T2, T2, sh);
        }
        self.write(i, 0, ad, T2)
    }

    fn neg(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let narrow = bits < 32;
        let sh = if narrow { 32 - bits } else { 0 };
        let w = bits == 64;
        let v = self.read(i, 0, ad, T0)?;
        let x = if narrow {
            self.a.lsl_imm(false, T0, v, sh);
            T0
        } else {
            v
        };
        // negs: C = (x == 0) = !CF.
        if self.live & flag::ARITH != 0 { self.a.negs(w, T2, x) } else { self.a.neg(w, T2, x) }
        self.set_pf(T2, sh);
        self.set_af(ZR, x, T2, sh);
        if narrow {
            self.a.lsr_imm(false, T2, T2, sh);
        }
        self.write(i, 0, ad, T2)
    }

    fn not(&mut self, i: &Instruction) -> R<()> {
        let ad = self.mem_addr_if_any(i)?;
        let v = self.read(i, 0, ad, T0)?;
        self.a.mvn(true, T2, v);
        self.write(i, 0, ad, T2)
    }

    fn push(&mut self, i: &Instruction) -> R<()> {
        let bits = if i.op_kind(0) == OpKind::Register { 64 } else { i.stack_pointer_increment().unsigned_abs() * 8 };
        if bits != 64 {
            return unsupported(i, "16-bit push");
        }
        let ad = self.mem_addr_if_any(i)?;
        let rsp = host::gpr(4);
        let v = match i.op_kind(0) {
            OpKind::Register => {
                let g = gpr(i.op_register(0)).ok_or_else(|| Unsupported("push".into()))?;
                g.host
            }
            OpKind::Memory => {
                self.load(ad.unwrap(), T0, 64);
                T0
            }
            _ => {
                self.a.mov_imm(true, T0, i.immediate(0));
                T0
            }
        };
        // (push rsp pushes rsp's value before the push.)
        self.a.str(Size::X, v, rsp, -8);
        self.a.sub_imm(true, rsp, rsp, 8);
        Ok(())
    }

    fn pop(&mut self, i: &Instruction) -> R<()> {
        let rsp = host::gpr(4);
        match i.op_kind(0) {
            OpKind::Register => {
                let g = gpr(i.op_register(0)).ok_or_else(|| Unsupported("pop".into()))?;
                if g.bits != 64 {
                    return unsupported(i, "16-bit pop");
                }
                if g.host == rsp {
                    self.a.ldr(Size::X, rsp, rsp, 0);
                } else {
                    self.a.ldr(Size::X, g.host, rsp, 0);
                    self.a.add_imm(true, rsp, rsp, 8);
                }
                Ok(())
            }
            OpKind::Memory => {
                // The address is computed with rsp already incremented.
                self.a.ldr(Size::X, T0, rsp, 0);
                self.a.add_imm(true, rsp, rsp, 8);
                let ad = self.addr(i)?;
                self.store(ad, T0, 64);
                Ok(())
            }
            _ => unsupported(i, "pop"),
        }
    }

    fn xchg(&mut self, i: &Instruction) -> R<()> {
        let (Some(a), Some(b)) = (gpr(i.op_register(0)), gpr(i.op_register(1))) else { return unsupported(i, "xchg") };
        let va = self.read_reg(a, T0);
        if va == a.host {
            self.a.mov(true, T0, a.host);
        }
        let vb = self.read_reg(b, T1);
        self.write_reg(a, vb);
        self.write_reg(b, T0);
        Ok(())
    }

    /// The host condition for x86 condition code `cc`, after preparing PF if needed (`p`/`np`
    /// test PFAF's PF bit through a compare that sets Z only).
    fn cond(&mut self, i: &Instruction) -> R<Cond> {
        match i.condition_code() {
            ConditionCode::p | ConditionCode::np => unsupported(i, "parity condition"),
            cc => cond_of(cc).ok_or_else(|| Unsupported("condition".into())),
        }
    }

    fn cmov(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("cmov".into()))?;
        let ad = self.mem_addr_if_any(i)?;
        if matches!(i.condition_code(), ConditionCode::p | ConditionCode::np) {
            let s = self.read(i, 1, ad, T0)?;
            // PF set: T1 = 1.
            self.a.ubfx(false, T1, PFAF, 2, 1);
            let saved = self.save_nzcv(flag::ARITH);
            self.a.cmp_imm(false, T1, 0);
            let c = if i.condition_code() == ConditionCode::p { Cond::Ne } else { Cond::Eq };
            if d.bits == 16 {
                // (Bits 16-63 kept, as the other conditions' 16-bit form does.)
                self.a.csel(false, T1, s, d.host, c);
                self.restore_nzcv(saved, flag::ARITH);
                self.write_reg(d, T1);
                return Ok(());
            }
            self.a.csel(d.bits == 64, d.host, s, d.host, c);
            self.restore_nzcv(saved, flag::ARITH);
            return Ok(());
        }
        let c = self.cond(i)?;
        let s = self.read(i, 1, ad, T0)?;
        if d.bits == 16 {
            self.a.csel(false, T1, s, d.host, c);
            self.write_reg(d, T1);
        } else {
            // (A 32-bit cmov clears the upper half whatever the condition.)
            self.a.csel(d.bits == 64, d.host, s, d.host, c);
        }
        Ok(())
    }

    fn setcc(&mut self, i: &Instruction) -> R<()> {
        let ad = self.mem_addr_if_any(i)?;
        match i.condition_code() {
            ConditionCode::p => self.a.ubfx(false, T0, PFAF, 2, 1),
            ConditionCode::np => {
                self.a.ubfx(false, T0, PFAF, 2, 1);
                self.a.eor_imm(false, T0, T0, 1);
            }
            _ => {
                let c = self.cond(i)?;
                self.a.cset(false, T0, c);
            }
        }
        self.write(i, 0, ad, T0)
    }

    /// shl/sal/shr/sar by an immediate, 1 or cl.
    fn shift(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let w = bits == 64;
        let cmask = if w { 63 } else { 31 };
        let left = matches!(i.mnemonic(), Mnemonic::Shl | Mnemonic::Sal);
        let arith = i.mnemonic() == Mnemonic::Sar;
        let v = self.read(i, 0, ad, T0)?;
        // Sign-extend the narrow operand of sar to 32 bits first.
        let v = if arith && bits < 32 {
            if bits == 8 { self.a.sxtb(false, T0, v) } else { self.a.sxth(false, T0, v) }
            T0
        } else {
            v
        };
        let x64 = bits == 64;
        let is_imm = i.op_kind(1) != OpKind::Register;
        // A count that is a constant and flags nobody reads: just the shift.
        if is_imm && self.live & flag::ARITH == 0 && (i.immediate(1) as u32) & cmask != 0 {
            let n = (i.immediate(1) as u32) & cmask;
            let direct = bits >= 32 && i.op_kind(0) == OpKind::Register;
            let d = if direct { gpr(i.op_register(0)).unwrap().host } else { T2 };
            // (A narrow operand is extended to 32 bits, so a count past its width still gives
            // its bits: zeros, or copies of the sign for sar.)
            let ww = x64;
            match (left, arith) {
                (true, _) => self.a.lsl_imm(ww, d, v, n),
                (false, false) => self.a.lsr_imm(ww, d, v, n),
                (false, true) => self.a.asr_imm(ww, d, v, n),
            }
            if !direct {
                self.write(i, 0, ad, T2)?;
            }
            return Ok(());
        }
        let skip = self.a.label();
        if is_imm {
            let n = (i.immediate(1) as u32) & cmask;
            if n == 0 {
                // No operation; a 32-bit register destination is still written (cleared top).
                if bits == 32 && i.op_kind(0) == OpKind::Register {
                    self.write(i, 0, ad, v)?;
                }
                return Ok(());
            }
            self.a.mov_imm(false, T1, n as u64);
        } else {
            self.a.and_imm(false, T1, host::gpr(1), cmask as u64);
            // A zero count changes nothing (not even the flags).
            if bits == 32 && i.op_kind(0) == OpKind::Register {
                // (but a 32-bit register destination is cleared above 32 bits regardless)
                self.write(i, 0, ad, v)?;
            }
            self.a.cbz(false, T1, skip);
        }
        // Result (count in T1, 1..=cmask; narrow counts can exceed the width).
        let ww = x64;
        match (left, arith) {
            (true, _) => self.a.lslv(ww, T2, v, T1),
            (false, false) => self.a.lsrv(ww, T2, v, T1),
            (false, true) => self.a.asrv(ww, T2, v, T1),
        }
        let flags = self.live & flag::ARITH != 0;
        if flags {
            // CF: the last bit out. Left: bit (bits - n) of v; right: bit (n - 1).
            let cf = self.live(flag::CF) || self.live(flag::OF);
            if cf {
                if left {
                    // (v << (n - 1)) >> (bits - 1), in 64 bits so that nothing falls off early.
                    self.a.sub_imm(false, T3, T1, 1);
                    self.a.lslv(true, T3, v, T3);
                    self.a.lsr_imm(true, T3, T3, bits - 1);
                    self.a.and_imm(false, T3, T3, 1);
                } else {
                    self.a.sub_imm(false, T3, T1, 1);
                    if arith {
                        let sv = if bits < 64 { self.sext64(v, bits) } else { v };
                        self.a.asrv(true, T3, sv, T3);
                    } else {
                        self.a.lsrv(true, T3, v, T3);
                    }
                    self.a.and_imm(false, T3, T3, 1);
                }
                self.a.mov(false, T4, T3);
            }
            // N, Z from the result at its width; C, V cleared by tst.
            let sh = 32_u32.saturating_sub(bits);
            if sh > 0 {
                self.a.lsl_imm(false, T3, T2, sh);
                self.a.tst(false, T3, T3);
            } else {
                self.a.tst(x64, T2, T2);
            }
            if cf {
                // C = !CF.
                self.a.eor_imm(false, T3, T4, 1);
                self.a.lsl_imm(false, T3, T3, 1);
                // V = OF: shl: MSB(result) ^ CF; shr: MSB(original); sar: 0 (count 1;
                // undefined otherwise).
                if left {
                    self.a.lsr_imm(x64, T0, T2, bits - 1);
                    self.a.and_imm(false, T0, T0, 1);
                    self.a.eor(false, T0, T0, T4);
                    self.a.orr(false, T3, T3, T0);
                } else if !arith {
                    self.a.lsr_imm(x64, T0, v, bits - 1);
                    self.a.and_imm(false, T0, T0, 1);
                    self.a.orr(false, T3, T3, T0);
                }
                self.a.rmif(T3, 0, 3);
            }
            self.set_pf(T2, 0);
            if self.live(flag::AF) {
                self.a.bfi(true, PFAF, ZR, 4, 1);
            }
        }
        self.write(i, 0, ad, T2)?;
        self.a.bind(skip);
        Ok(())
    }

    /// shld / shrd (32 and 64 bits): the destination shifted, the bits it lets in from the
    /// source register. The count (immediate or cl) is masked to the width; 0 changes nothing,
    /// not even the flags. CF is the last bit shifted out of the destination; OF (defined for
    /// a count of 1) whether the sign changed; SF, ZF, PF from the result; AF cleared.
    fn double_shift(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        if bits == 16 {
            return self.double_shift16(i);
        }
        let x64 = bits == 64;
        let left = i.mnemonic() == Mnemonic::Shld;
        let ad = self.mem_addr_if_any(i)?;
        let v = self.read(i, 0, ad, T0)?;
        let src = gpr(i.op_register(1)).ok_or_else(|| Unsupported("double shift source".into()))?;
        let s = self.read_reg(src, T5);
        let cmask = bits - 1;
        let skip = self.a.label();
        if i.op_kind(2) == OpKind::Immediate8 {
            let n = (i.immediate(2) as u32) & cmask;
            if n == 0 {
                if bits == 32 && i.op_kind(0) == OpKind::Register {
                    self.write(i, 0, ad, v)?;
                }
                return Ok(());
            }
            self.a.mov_imm(false, T1, n as u64);
        } else {
            self.a.and_imm(false, T1, host::gpr(1), cmask as u64);
            if bits == 32 && i.op_kind(0) == OpKind::Register {
                self.write(i, 0, ad, v)?;
            }
            self.a.cbz(false, T1, skip);
        }
        // T3 = bits - count (as a shift count: -count, taken modulo the width).
        self.a.neg(x64, T3, T1);
        if left {
            self.a.lslv(x64, T2, v, T1);
            self.a.lsrv(x64, T4, s, T3);
        } else {
            self.a.lsrv(x64, T2, v, T1);
            self.a.lslv(x64, T4, s, T3);
        }
        self.a.orr(x64, T2, T2, T4);
        if self.live & flag::ARITH != 0 {
            // T4 = CF: shld bit (bits - count) of the destination, shrd bit (count - 1).
            if left {
                self.a.lsrv(x64, T4, v, T3);
            } else {
                self.a.sub_imm(false, T4, T1, 1);
                self.a.lsrv(x64, T4, v, T4);
            }
            self.a.and_imm(false, T4, T4, 1);
            // OF: shld MSB(result) ^ CF; shrd MSB(result) ^ MSB(destination).
            if left {
                self.a.lsr_imm(x64, T3, T2, bits - 1);
                self.a.eor(false, T3, T3, T4);
            } else {
                self.a.eor(x64, T3, T2, v);
                self.a.lsr_imm(x64, T3, T3, bits - 1);
            }
            self.a.and_imm(false, T3, T3, 1);
            // N, Z from the result; then C = !CF and V = OF (`rmif`: C from bit 1, V bit 0).
            self.a.tst(x64, T2, T2);
            self.a.eor_imm(false, T4, T4, 1);
            self.a.orr_sh(false, T3, T3, T4, Shift::Lsl, 1);
            self.a.rmif(T3, 0, 3);
            self.set_pf(T2, 0);
            if self.live(flag::AF) {
                self.a.bfi(true, PFAF, ZR, 4, 1);
            }
        }
        self.write(i, 0, ad, T2)?;
        self.a.bind(skip);
        Ok(())
    }

    /// `double_shift` at 16 bits, by an immediate below 16 (past it x86 leaves the result undefined).
    fn double_shift16(&mut self, i: &Instruction) -> R<()> {
        if i.op_kind(2) != OpKind::Immediate8 {
            return unsupported(i, "16-bit double shift by cl");
        }
        let n = (i.immediate(2) as u32) & 31;
        if n == 0 {
            return Ok(());
        }
        if n >= 16 {
            return unsupported(i, "16-bit double shift past its width");
        }
        let left = i.mnemonic() == Mnemonic::Shld;
        let ad = self.mem_addr_if_any(i)?;
        let v = self.read(i, 0, ad, T0)?;
        self.a.uxth(T1, v);
        let src = gpr(i.op_register(1)).ok_or_else(|| Unsupported("double shift source".into()))?;
        let s = self.read_reg(src, T5);
        self.a.uxth(T3, s);
        // The two halves side by side, then the 16 bits the shift leaves in place.
        if left {
            self.a.orr_sh(false, T2, T3, T1, Shift::Lsl, 16);
            self.a.ubfx(false, T2, T2, 16 - n, 16);
        } else {
            self.a.orr_sh(false, T2, T1, T3, Shift::Lsl, 16);
            self.a.ubfx(false, T2, T2, n, 16);
        }
        if self.live & flag::ARITH != 0 {
            // T4 = CF, the last bit shifted out; T3 = OF, whether the sign changed.
            self.a.ubfx(false, T4, T1, if left { 16 - n } else { n - 1 }, 1);
            self.a.eor(false, T3, T2, T1);
            self.a.ubfx(false, T3, T3, 15, 1);
            // N, Z from the result at the top of a word; then C = !CF and V = OF.
            self.a.lsl_imm(false, T0, T2, 16);
            self.a.tst(false, T0, T0);
            self.a.eor_imm(false, T4, T4, 1);
            self.a.orr_sh(false, T3, T3, T4, Shift::Lsl, 1);
            self.a.rmif(T3, 0, 3);
            self.set_pf(T2, 0);
            if self.live(flag::AF) {
                self.a.bfi(true, PFAF, ZR, 4, 1);
            }
        }
        self.write(i, 0, ad, T2)
    }

    /// `v` (holding `bits` bits) sign-extended to 64 bits, in T0.
    fn sext64(&mut self, v: u32, bits: u32) -> u32 {
        match bits {
            8 => self.a.sxtb(true, T0, v),
            16 => self.a.sxth(true, T0, v),
            _ => self.a.sxtw(T0, v),
        }
        T0
    }

    fn rotate(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let left = i.mnemonic() == Mnemonic::Rol;
        let v = self.read(i, 0, ad, T0)?;
        let x64 = bits == 64;
        let cmask = if x64 { 63 } else { 31 };
        let skip = self.a.label();
        if i.op_kind(1) != OpKind::Register {
            let n = (i.immediate(1) as u32) & cmask;
            if n == 0 {
                if bits == 32 && i.op_kind(0) == OpKind::Register {
                    self.write(i, 0, ad, v)?;
                }
                return Ok(());
            }
            self.a.mov_imm(false, T1, n as u64);
        } else {
            self.a.and_imm(false, T1, host::gpr(1), cmask as u64);
            if bits == 32 && i.op_kind(0) == OpKind::Register {
                self.write(i, 0, ad, v)?;
            }
            self.a.cbz(false, T1, skip);
        }
        if bits >= 32 {
            if left {
                self.a.neg(false, T3, T1);
                self.a.rorv(x64, T2, v, T3);
            } else {
                self.a.rorv(x64, T2, v, T1);
            }
        } else {
            // Narrow: rotate the value replicated across 32 bits.
            let m = bits - 1;
            self.a.and_imm(false, T3, T1, m as u64);
            self.a.orr_sh(false, T2, v, v, Shift::Lsl, bits);
            if bits == 8 {
                self.a.orr_sh(false, T2, T2, T2, Shift::Lsl, 16);
            }
            if left {
                self.a.neg(false, T3, T3);
                self.a.and_imm(false, T3, T3, m as u64);
            }
            self.a.rorv(false, T2, T2, T3);
            self.a.and_imm(false, T2, T2, mask(bits));
        }
        if self.live & (flag::CF | flag::OF) != 0 {
            // CF: rol, the result's lowest bit; ror, its highest. OF (count 1): rol, MSB ^ CF;
            // ror, the two highest bits xored.
            if left {
                self.a.and_imm(false, T4, T2, 1);
                self.a.lsr_imm(x64, T3, T2, bits - 1);
                self.a.and_imm(false, T3, T3, 1);
                self.a.eor(false, T3, T3, T4);
            } else {
                self.a.lsr_imm(x64, T4, T2, bits - 1);
                self.a.and_imm(false, T4, T4, 1);
                self.a.lsr_imm(x64, T3, T2, bits - 2);
                self.a.and_imm(false, T3, T3, 1);
                self.a.eor(false, T3, T3, T4);
            }
            self.a.eor_imm(false, T4, T4, 1);
            self.a.orr_sh(false, T3, T3, T4, Shift::Lsl, 1);
            self.a.rmif(T3, 0, 3);
        }
        self.write(i, 0, ad, T2)?;
        self.a.bind(skip);
        Ok(())
    }

    fn shiftx(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("shiftx".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let c = gpr(i.op_register(2)).unwrap().host;
        match i.mnemonic() {
            Mnemonic::Shlx => self.a.lslv(x64, d.host, s, c),
            Mnemonic::Shrx => self.a.lsrv(x64, d.host, s, c),
            _ => self.a.asrv(x64, d.host, s, c),
        }
        Ok(())
    }

    /// pdep: the source's low bits to where the mask's bits are; pext: the source's bits there
    /// to the low bits. A turn for each bit set in the mask; no flags change on x86, and none
    /// here (they are live in NZCV).
    fn pdep_pext(&mut self, i: &Instruction, deposit: bool) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("pdep/pext".into()))?;
        let s = gpr(i.op_register(1)).ok_or_else(|| Unsupported("pdep/pext".into()))?.host;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let m = self.read(i, 2, ad, T0)?;
        let a = &mut *self.a;
        // T1 the mask's bits left, T2 the result, T3 the low position.
        a.mov(x64, T1, m);
        a.mov_imm(true, T2, 0);
        a.mov_imm(true, T3, 0);
        let done = a.label();
        let again = a.new_bound();
        a.cbz(x64, T1, done);
        a.rbit(x64, T4, T1);
        a.clz(x64, T4, T4);
        let (from, to) = if deposit { (T3, T4) } else { (T4, T3) };
        a.lsrv(x64, T5, s, from);
        a.and_imm(x64, T5, T5, 1);
        a.lslv(x64, T5, T5, to);
        a.orr(x64, T2, T2, T5);
        a.add_imm(true, T3, T3, 1);
        a.sub_imm(x64, T4, T1, 1);
        a.and(x64, T1, T1, T4);
        a.b(again);
        a.bind(done);
        a.mov(x64, d.host, T2);
        Ok(())
    }

    fn rorx(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("rorx".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let n = (i.immediate(2) as u32) & if x64 { 63 } else { 31 };
        self.a.ror_imm(x64, d.host, s, n);
        Ok(())
    }

    /// Sets C = !ovf and V = ovf from `ovf` (0/1); N and Z as they are.
    fn set_cv(&mut self, ovf: u32) {
        self.a.eor_imm(false, T3, ovf, 1);
        self.a.orr_sh(false, T3, ovf, T3, Shift::Lsl, 1);
        self.a.rmif(T3, 0, 3);
    }

    fn imul(&mut self, i: &Instruction) -> R<()> {
        if i.op_count() == 1 {
            return self.mul1(i, true);
        }
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("imul".into()))?;
        let bits = d.bits;
        let ad = self.mem_addr_if_any(i)?;
        let (x, y) = if i.op_count() == 2 {
            let x = self.read_reg(d, T0);
            let y = self.read(i, 1, ad, T1)?;
            (x, y)
        } else {
            let x = self.read(i, 1, ad, T0)?;
            self.a.mov_imm(true, T1, i.immediate(2) & mask(bits));
            (x, T1)
        };
        let flags = self.live & (flag::CF | flag::OF) != 0;
        if !flags && bits >= 32 {
            // (The other flags are undefined: left as they are.)
            self.a.mul(bits == 64, d.host, x, y);
            return Ok(());
        }
        match bits {
            64 => {
                if flags {
                    self.a.smulh(T3, x, y);
                }
                self.a.mul(true, T2, x, y);
                if flags {
                    self.a.subs_sh(true, ZR, T3, T2, Shift::Asr, 63);
                    self.a.cset(false, T3, Cond::Ne);
                }
            }
            32 => {
                self.a.smull(T2, x, y);
                if flags {
                    self.a.sxtw(T3, T2);
                    self.a.cmp(true, T3, T2);
                    self.a.cset(false, T3, Cond::Ne);
                }
            }
            _ => {
                self.a.sxth(false, T0, x);
                self.a.sxth(false, T1, y);
                self.a.mul(false, T2, T0, T1);
                if flags {
                    self.a.sxth(false, T3, T2);
                    self.a.cmp(false, T3, T2);
                    self.a.cset(false, T3, Cond::Ne);
                }
            }
        }
        if flags {
            self.a.mov(false, T4, T3);
            self.set_cv(T4);
        }
        self.write_reg(d, T2);
        Ok(())
    }

    /// One-operand mul/imul: rdx:rax (or ax for 8 bits) = rax * src.
    fn mul1(&mut self, i: &Instruction, signed: bool) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 0, ad, T1)?;
        let (rax, rdx) = (host::gpr(0), host::gpr(2));
        let flags = self.live & (flag::CF | flag::OF) != 0;
        match bits {
            64 => {
                if signed { self.a.smulh(T3, rax, s) } else { self.a.umulh(T3, rax, s) }
                self.a.mul(true, rax, rax, s);
                self.a.mov(true, rdx, T3);
                if flags {
                    if signed {
                        self.a.subs_sh(true, ZR, rdx, rax, Shift::Asr, 63);
                    } else {
                        self.a.cmp(true, rdx, ZR);
                    }
                    self.a.cset(false, T4, Cond::Ne);
                }
            }
            32 => {
                if signed { self.a.smull(T2, rax, s) } else { self.a.umull(T2, rax, s) }
                self.a.mov(false, rax, T2);
                self.a.lsr_imm(true, rdx, T2, 32);
                if flags {
                    if signed {
                        self.a.sxtw(T3, T2);
                        self.a.cmp(true, T3, T2);
                    } else {
                        self.a.cmp(true, rdx, ZR);
                    }
                    self.a.cset(false, T4, Cond::Ne);
                }
            }
            16 => {
                if signed {
                    self.a.sxth(false, T0, rax);
                    self.a.sxth(false, T1, s);
                } else {
                    self.a.uxth(T0, rax);
                }
                self.a.mul(false, T2, T0, T1);
                self.a.bfi(true, rax, T2, 0, 16);
                self.a.lsr_imm(false, T3, T2, 16);
                self.a.bfi(true, rdx, T3, 0, 16);
                if flags {
                    if signed {
                        self.a.sxth(false, T3, T2);
                        self.a.cmp(false, T3, T2);
                    } else {
                        self.a.cmp_imm(false, T3, 0);
                    }
                    self.a.cset(false, T4, Cond::Ne);
                }
            }
            _ => {
                if signed {
                    self.a.sxtb(false, T0, rax);
                    self.a.sxtb(false, T1, s);
                } else {
                    self.a.uxtb(T0, rax);
                }
                self.a.mul(false, T2, T0, T1);
                self.a.bfi(true, rax, T2, 0, 16);
                if flags {
                    if signed {
                        self.a.sxtb(false, T3, T2);
                        self.a.uxth(T2, T2);
                        self.a.uxth(T3, T3);
                        self.a.cmp(false, T3, T2);
                    } else {
                        self.a.lsr_imm(false, T3, T2, 8);
                        self.a.and_imm(false, T3, T3, 0xff);
                        self.a.cmp_imm(false, T3, 0);
                    }
                    self.a.cset(false, T4, Cond::Ne);
                }
            }
        }
        if flags {
            self.set_cv(T4);
        }
        Ok(())
    }

    /// div/idiv where the dividend fits the divisor's width (rdx the sign or zero extension of
    /// rax: what compilers emit); others trap.
    fn div(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let signed = i.mnemonic() == Mnemonic::Idiv;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 0, ad, T1)?;
        let (rax, rdx) = (host::gpr(0), host::gpr(2));
        let saved = self.save_nzcv(flag::ARITH);
        let trap = self.a.label();
        let done = self.a.label();
        // A zero divisor: #DE.
        self.a.cbz(bits == 64, s, trap);
        match bits {
            32 => {
                // edx:eax as one 64-bit dividend; the quotient must fit 32 bits.
                self.a.mov(false, T0, rax);
                self.a.bfi(true, T0, rdx, 32, 32);
                if signed {
                    self.a.sxtw(T1, s);
                    self.a.sdiv(true, T2, T0, T1);
                    self.a.msub(true, T3, T2, T1, T0);
                    self.a.sxtw(T4, T2);
                    self.a.cmp(true, T4, T2);
                    // (The one 64-bit overflow, INT64_MIN / -1, leaves T2 = INT64_MIN: caught.)
                } else {
                    self.a.mov(false, T1, s);
                    self.a.udiv(true, T2, T0, T1);
                    self.a.msub(true, T3, T2, T1, T0);
                    self.a.lsr_imm(true, T4, T2, 32);
                    self.a.cmp(true, T4, ZR);
                }
                self.a.b_cond(Cond::Ne, trap);
                self.a.mov(false, rax, T2);
                self.a.mov(false, rdx, T3);
            }
            64 => {
                // rdx:rax / s. When the dividend fits 64 bits, here; else (rare: 128-bit
                // arithmetic) in the interpreter.
                let wide = self.a.label();
                if signed {
                    self.a.subs_sh(true, ZR, rdx, rax, Shift::Asr, 63);
                    self.a.b_cond(Cond::Ne, wide);
                    // INT64_MIN / -1 overflows.
                    let ok = self.a.label();
                    self.a.adds_imm(true, ZR, s, 1);
                    self.a.b_cond(Cond::Ne, ok);
                    self.a.mov_imm(true, T0, 1 << 63);
                    self.a.cmp(true, rax, T0);
                    self.a.b_cond(Cond::Eq, trap);
                    self.a.bind(ok);
                    self.a.sdiv(true, T2, rax, s);
                } else {
                    self.a.cmp(true, rdx, s);
                    self.a.b_cond(Cond::Hs, trap);
                    self.a.cbnz(true, rdx, wide);
                    self.a.udiv(true, T2, rax, s);
                }
                self.a.msub(true, rdx, T2, s, rax);
                self.a.mov(true, rax, T2);
                self.a.b(done);
                self.a.bind(wide);
                let pc = self.guest_pc;
                crate::glue::call_host_full(self.a, off::INTERP, |a| guest_addr(a, 1, i.ip(), pc), Some(BRK_DE));
            }
            16 => {
                // dx:ax / s; the quotient must fit 16 bits.
                self.a.uxth(T0, rax);
                self.a.bfi(false, T0, rdx, 16, 16);
                if signed {
                    self.a.sxth(false, T1, s);
                    self.a.sdiv(false, T2, T0, T1);
                    self.a.sxth(false, T4, T2);
                } else {
                    self.a.udiv(false, T2, T0, s);
                    self.a.uxth(T4, T2);
                }
                self.a.cmp(false, T4, T2);
                self.a.b_cond(Cond::Ne, trap);
                self.a.msub(false, T3, T2, if signed { T1 } else { s }, T0);
                self.a.bfi(true, rax, T2, 0, 16);
                self.a.bfi(true, rdx, T3, 0, 16);
            }
            _ => {
                // ax / s: al = quotient, ah = remainder; the quotient must fit 8 bits.
                if signed {
                    self.a.sxth(false, T0, rax);
                    self.a.sxtb(false, T1, s);
                    self.a.sdiv(false, T2, T0, T1);
                    self.a.sxtb(false, T4, T2);
                } else {
                    self.a.uxth(T0, rax);
                    self.a.udiv(false, T2, T0, s);
                    self.a.uxtb(T4, T2);
                }
                self.a.cmp(false, T4, T2);
                self.a.b_cond(Cond::Ne, trap);
                self.a.msub(false, T3, T2, if signed { T1 } else { s }, T0);
                self.a.bfi(true, rax, T2, 0, 8);
                self.a.bfi(true, rax, T3, 8, 8);
            }
        }
        self.a.b(done);
        self.a.bind(trap);
        self.a.brk(BRK_DE);
        self.a.bind(done);
        self.restore_nzcv(saved, flag::ARITH);
        Ok(())
    }

    fn widen_acc(&mut self, i: &Instruction) -> R<()> {
        let rax = host::gpr(0);
        match i.mnemonic() {
            Mnemonic::Cbw => {
                self.a.sxtb(false, T0, rax);
                self.a.bfi(true, rax, T0, 0, 16);
            }
            Mnemonic::Cwde => {
                self.a.sxth(false, rax, rax);
            }
            _ => self.a.sxtw(rax, rax),
        }
        Ok(())
    }

    fn widen_into_dx(&mut self, i: &Instruction) -> R<()> {
        let (rax, rdx) = (host::gpr(0), host::gpr(2));
        match i.mnemonic() {
            Mnemonic::Cwd => {
                self.a.sxth(false, T0, rax);
                self.a.asr_imm(false, T0, T0, 16);
                self.a.bfi(true, rdx, T0, 0, 16);
            }
            Mnemonic::Cdq => self.a.asr_imm(false, rdx, rax, 31),
            _ => self.a.asr_imm(true, rdx, rax, 63),
        }
        Ok(())
    }

    fn bt(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        if i.op_kind(0) == OpKind::Memory && i.op_kind(1) == OpKind::Register {
            return unsupported(i, "bt on memory with a register index");
        }
        let v = self.read(i, 0, ad, T0)?;
        let x64 = bits == 64;
        match i.op_kind(1) {
            OpKind::Register => {
                let n = gpr(i.op_register(1)).unwrap();
                self.a.and_imm(false, T1, n.host, (bits - 1) as u64);
            }
            _ => self.a.mov_imm(false, T1, i.immediate(1) & (bits as u64 - 1)),
        }
        self.a.lsrv(x64, T3, v, T1);
        self.a.and_imm(false, T3, T3, 1);
        if self.live(flag::CF) {
            self.set_cf_from(T3);
        }
        if i.mnemonic() != Mnemonic::Bt {
            self.a.movz(false, T2, 1, 0);
            self.a.lslv(x64, T2, T2, T1);
            match i.mnemonic() {
                Mnemonic::Bts => self.a.orr(x64, T2, v, T2),
                Mnemonic::Btr => self.a.bic(x64, T2, v, T2),
                _ => self.a.eor(x64, T2, v, T2),
            }
            self.write(i, 0, ad, T2)?;
        }
        Ok(())
    }

    fn bsf_bsr(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("bsf".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        if i.mnemonic() == Mnemonic::Bsf {
            self.a.rbit(x64, T2, s);
            self.a.clz(x64, T2, T2);
        } else {
            self.a.clz(x64, T2, s);
            self.a.eor_imm(false, T2, T2, (d.bits - 1) as u64);
        }
        // A zero source leaves the destination; ZF = (source == 0).
        let saved = self.save_nzcv(flag::CF | flag::SF | flag::OF);
        self.a.cmp(x64, s, ZR);
        if d.bits == 16 {
            self.a.csel(false, T2, T2, d.host, Cond::Ne);
            self.write_reg(d, T2);
        } else {
            // (64-bit select for the 32-bit form too: a zero source leaves all 64 bits, as the
            // console's processor does; a result is zero-extended, T2's upper half being 0.)
            self.a.csel(true, d.host, T2, d.host, Cond::Ne);
        }
        self.restore_nzcv(saved, flag::CF | flag::SF | flag::OF);
        Ok(())
    }

    fn tzcnt_lzcnt(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("tzcnt".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let src = if d.bits == 16 {
            // 16 bits: count within the halfword (top ones for lzcnt's sake; tzcnt: a stop bit).
            if i.mnemonic() == Mnemonic::Tzcnt {
                self.a.orr_imm(false, T0, s, 0x1_0000);
            } else {
                self.a.lsl_imm(false, T0, s, 16);
                self.a.orr_imm(false, T0, T0, 0x8000);
            }
            T0
        } else {
            s
        };
        if i.mnemonic() == Mnemonic::Tzcnt {
            self.a.rbit(x64, T2, src);
            self.a.clz(x64, T2, T2);
        } else {
            self.a.clz(x64, T2, src);
        }
        if self.live & (flag::CF | flag::ZF) != 0 {
            // CF = (source == 0) = (count == width); ZF = (count == 0).
            let saved = self.save_nzcv(flag::SF | flag::OF);
            self.a.cmp_imm(false, T2, d.bits);
            self.a.cset(false, T3, Cond::Ne); // T3 = !CF
            self.a.cmp_imm(false, T2, 0);
            self.a.cset(false, T4, Cond::Eq); // ZF
            self.a.lsl_imm(false, T4, T4, 2);
            self.a.orr_sh(false, T4, T4, T3, Shift::Lsl, 1);
            self.a.rmif(T4, 0, 6);
            self.restore_nzcv(saved, flag::SF | flag::OF);
        }
        self.write_reg(d, T2);
        Ok(())
    }

    fn bswap(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("bswap".into()))?;
        self.a.rev(d.bits == 64, d.host, d.host);
        Ok(())
    }

    /// ZF from the zero test, CF = OF = SF = 0 (`r` a non-negative value: `cmp r, #0` gives
    /// N = 0, Z, C = 1 (CF = 0), V = 0); PF and AF cleared.
    fn flags_zero_test(&mut self, x64: bool, r: u32) {
        if self.live & flag::ARITH != 0 {
            self.a.cmp_imm(x64, r, 0);
            if self.live(flag::PF) || self.live(flag::AF) {
                self.a.bfi(true, PFAF, ZR, 2, 3);
            }
        }
    }

    fn popcnt(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("popcnt".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let v = host::VT[0];
        if d.bits == 16 {
            self.a.uxth(T1, s);
            self.a.fmov_to_v(false, v, T1);
        } else {
            self.a.fmov_to_v(x64, v, s);
        }
        self.a.cnt_v(false, v, v);
        self.a.addv(false, 0, v, v);
        self.a.fmov_from_v(false, T0, v);
        self.write_reg(d, T0);
        self.flags_zero_test(false, T0);
        Ok(())
    }

    /// crc32: op0's low 32 bits folded with op1 (8-64 bits) by CRC-32C, zero-extended; no flags.
    fn crc32(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("crc32".into()))?;
        let size = match Self::op_bits(i, 1) { 8 => 0, 16 => 1, 32 => 2, _ => 3 };
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let acc = self.read(i, 0, None, T2)?;
        self.a.crc32c(size, T1, acc, s);
        self.write_reg(d, T1);
        Ok(())
    }

    /// mulx: op0:op1 = rdx * op2 (unsigned), no flags; op0 (the high half) written last.
    fn mulx(&mut self, i: &Instruction) -> R<()> {
        let hi = gpr(i.op_register(0)).ok_or_else(|| Unsupported("mulx".into()))?;
        let lo = gpr(i.op_register(1)).unwrap();
        let x64 = hi.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 2, ad, T0)?;
        let rdx = gpr(Register::RDX).unwrap().host;
        if x64 {
            self.a.mul(true, T1, rdx, s);
            self.a.umulh(T2, rdx, s);
        } else {
            self.a.umull(T1, rdx, s);
            self.a.lsr_imm(true, T2, T1, 32);
        }
        self.write_reg(lo, T1);
        self.write_reg(hi, T2);
        Ok(())
    }

    /// adcx: add with carry that changes CF alone.
    fn adcx(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("adcx".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        self.a.mrs_nzcv(T4);
        self.a.cfinv();
        self.a.adcs(x64, T1, d.host, s);
        self.a.cset(false, T2, Cond::Hs);
        self.a.msr_nzcv(T4);
        self.set_cf_from(T2);
        self.write_reg(d, T1);
        Ok(())
    }

    /// bextr: bits [start, start + len) of op1, start = op2[7:0], len = op2[15:8]. ZF from
    /// the result, CF = OF = 0.
    fn bextr(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("bextr".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let ctl = gpr(i.op_register(2)).unwrap().host;
        if !x64 {
            self.a.mov(false, T0, s);
        }
        let s = if x64 { s } else { T0 };
        self.a.ubfx(false, T1, ctl, 0, 8);
        self.a.ubfx(false, T2, ctl, 8, 8);
        // (A 32-bit source is zero-extended: starts 32-63 give 0 by themselves.)
        self.a.lsrv(true, T5, s, T1);
        self.a.cmp_imm(false, T1, 64);
        self.a.csel(true, T5, T5, ZR, Cond::Lo);
        self.a.mov_imm(true, T1, 1);
        self.a.lslv(true, T1, T1, T2);
        self.a.sub_imm(true, T1, T1, 1);
        self.a.cmp_imm(false, T2, 64);
        self.a.movn(true, T3, 0, 0);
        self.a.csel(true, T1, T1, T3, Cond::Lo);
        self.a.and(x64, T5, T5, T1);
        self.write_reg(d, T5);
        if self.live & flag::ARITH != 0 {
            self.a.tst(x64, T5, T5);
            if self.live(flag::CF) {
                self.a.cfinv();
            }
        }
        Ok(())
    }

    /// bzhi: op1 with the bits from index op2[7:0] up cleared. CF = index > width - 1;
    /// ZF, SF from the result; OF = 0.
    fn bzhi(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("bzhi".into()))?;
        let x64 = d.bits == 64;
        let w = d.bits;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        let ctl = gpr(i.op_register(2)).unwrap().host;
        self.a.ubfx(false, T1, ctl, 0, 8);
        self.a.cmp_imm(false, T1, w);
        self.a.cset(false, T5, Cond::Hs);
        self.a.mov_imm(true, T2, 1);
        self.a.lslv(x64, T2, T2, T1);
        self.a.sub_imm(x64, T2, T2, 1);
        self.a.movn(true, T3, 0, 0);
        self.a.csel(x64, T2, T2, T3, Cond::Lo);
        self.a.and(x64, T2, s, T2);
        self.write_reg(d, T2);
        if self.live & flag::ARITH != 0 {
            self.a.tst(x64, T2, T2);
            self.set_cf_from(T5);
        }
        Ok(())
    }

    /// cmpxchg16b: rdx:rax against the 16 bytes; equal: rcx:rbx stored, ZF = 1; else ZF = 0,
    /// rdx:rax loaded. Always atomic on arm64 (caspal; the operand is 16-byte aligned on x86
    /// too). Only ZF changes.
    fn cmpxchg16b(&mut self, i: &Instruction) -> R<()> {
        let addr = self.addr_reg(i)?;
        let (rax, rcx, rdx, rbx) = (host::gpr(0), host::gpr(1), host::gpr(2), host::gpr(3));
        // Pairs: T0:T1 (x16:x17) expected, then the old value; T3:T4 (x20:x21) the new one.
        self.a.mov(true, T0, rax);
        self.a.mov(true, T1, rdx);
        self.a.mov(true, T3, rbx);
        self.a.mov(true, T4, rcx);
        self.a.caspal(T0, T3, addr);
        // ZF = (old == rdx:rax), without touching the other flags.
        self.a.eor(true, T5, T0, rax);
        self.a.eor(true, T2, T1, rdx);
        self.a.orr(true, T5, T5, T2);
        self.a.neg(true, T2, T5);
        self.a.orr(true, T2, T2, T5);
        self.a.lsr_imm(true, T2, T2, 63);
        self.a.eor_imm(false, T2, T2, 1);
        self.a.lsl_imm(false, T2, T2, 2);
        self.a.rmif(T2, 0, 4);
        self.a.mov(true, rax, T0);
        self.a.mov(true, rdx, T1);
        Ok(())
    }

    fn andn(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("andn".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s2 = self.read(i, 2, ad, T1)?;
        let s1 = gpr(i.op_register(1)).unwrap().host;
        // ZF, SF from the result; CF = OF = 0.
        if self.live & flag::ARITH != 0 {
            self.a.bic(x64, T2, s2, s1);
            self.a.tst(x64, T2, T2);
            if self.live(flag::CF) {
                self.a.cfinv();
            }
            self.a.mov(x64, d.host, T2);
        } else {
            self.a.bic(x64, d.host, s2, s1);
        }
        Ok(())
    }

    fn bls(&mut self, i: &Instruction) -> R<()> {
        let d = gpr(i.op_register(0)).ok_or_else(|| Unsupported("bls".into()))?;
        let x64 = d.bits == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 1, ad, T0)?;
        match i.mnemonic() {
            Mnemonic::Blsr => {
                self.a.sub_imm(x64, T1, s, 1);
                self.a.and(x64, T2, s, T1);
            }
            Mnemonic::Blsi => {
                self.a.neg(x64, T1, s);
                self.a.and(x64, T2, s, T1);
            }
            _ => {
                self.a.sub_imm(x64, T1, s, 1);
                self.a.eor(x64, T2, s, T1);
            }
        }
        if self.live & flag::ARITH != 0 {
            // SF, ZF from the result; OF = 0; CF: blsr/blsmsk (src == 0), blsi (src != 0).
            self.a.cmp(x64, s, ZR);
            self.a.cset(false, T3, if i.mnemonic() == Mnemonic::Blsi { Cond::Ne } else { Cond::Eq });
            self.a.tst(x64, T2, T2);
            self.set_cf_from(T3);
        }
        self.a.mov(x64, d.host, T2);
        Ok(())
    }

    fn carry_op(&mut self, i: &Instruction) -> R<()> {
        match i.mnemonic() {
            Mnemonic::Cmc => self.a.cfinv(),
            m => {
                // stc: CF = 1, C = 0; clc: C = 1.
                self.a.movz(false, T3, if m == Mnemonic::Stc { 0 } else { 2 }, 0);
                self.a.rmif(T3, 0, 2);
            }
        }
        Ok(())
    }

    fn movbe(&mut self, i: &Instruction) -> R<()> {
        let bits = Self::op_bits(i, 0);
        let ad = self.mem_addr_if_any(i)?;
        let v = self.read(i, 1, ad, T0)?;
        match bits {
            64 => self.a.rev(true, T2, v),
            32 => self.a.rev(false, T2, v),
            _ => self.a.rev16(false, T2, v),
        }
        self.write(i, 0, ad, T2)
    }

    // --- Atomic read-modify-writes -------------------------------------------------------

    fn atomic(&mut self, i: &Instruction) -> R<()> {
        use Mnemonic as M;
        let bits = Self::op_bits(i, 0).max(Self::op_bits(i, 1));
        let size = Size::from_bytes(bits / 8);
        let narrow = bits < 32;
        let sh = if narrow { 32 - bits } else { 0 };
        let w = bits == 64;
        let mi = if i.op_kind(0) == OpKind::Memory { 0 } else { 1 };
        let addr = self.addr_reg(i)?;
        let flags = self.live & flag::ARITH != 0;
        // The operand (register or immediate) in T1.
        let src = |s: &mut Self| -> R<u32> {
            let k = 1 - mi;
            if k >= i.op_count() {
                return Ok(ZR);
            }
            s.read(i, k, None, T1)
        };
        // Flags of `old op src`, as the non-atomic form computes them.
        let alu_flags = |s: &mut Self, op: Alu, old: u32, x: u32| {
            if !flags {
                return;
            }
            let (xa, xb) = if narrow {
                s.a.lsl_imm(false, T3, old, sh);
                s.a.lsl_imm(false, T4, x, sh);
                (T3, T4)
            } else {
                (old, x)
            };
            let ww = if narrow { false } else { w };
            match op {
                Alu::Add => s.a.adds(ww, T2, xa, xb),
                Alu::Sub => s.a.subs(ww, T2, xa, xb),
                Alu::And => s.a.ands(ww, T2, xa, xb),
                Alu::Or => {
                    s.a.orr(ww, T2, xa, xb);
                    s.a.tst(ww, T2, T2);
                }
                _ => {
                    s.a.eor(ww, T2, xa, xb);
                    s.a.tst(ww, T2, T2);
                }
            }
            if s.live(flag::CF) && matches!(op, Alu::Add | Alu::And | Alu::Or | Alu::Xor) {
                s.a.cfinv();
            }
            // (AF first: set_pf uses T3, which holds a narrow operand.)
            if !matches!(op, Alu::And | Alu::Or | Alu::Xor) {
                s.set_af(xa, xb, T2, sh);
            }
            s.set_pf(T2, sh);
        };
        match i.mnemonic() {
            M::Add | M::Sub | M::And | M::Or | M::Xor => {
                let x = src(self)?;
                let x = if x == T1 { T1 } else {
                    self.a.mov(true, T1, x);
                    T1
                };
                let (op, aop) = match i.mnemonic() {
                    M::Add => (Alu::Add, AtomicOp::Add),
                    M::Sub => (Alu::Sub, AtomicOp::Add),
                    M::And => (Alu::And, AtomicOp::Clr),
                    M::Or => (Alu::Or, AtomicOp::Set),
                    _ => (Alu::Xor, AtomicOp::Eor),
                };
                let operand = match i.mnemonic() {
                    M::Sub => {
                        self.a.neg(true, T0, x);
                        T0
                    }
                    M::And => {
                        self.a.mvn(true, T0, x);
                        T0
                    }
                    _ => x,
                };
                self.a.ldopal(aop, size, operand, T2, addr);
                self.a.mov(true, T0, T2);
                alu_flags(self, op, T0, x);
                Ok(())
            }
            M::Inc | M::Dec => {
                let keep_cf = flags && self.live(flag::CF);
                if keep_cf {
                    self.a.cset(false, T5, Cond::Hs);
                }
                self.a.movz(false, T1, 1, 0);
                if i.mnemonic() == M::Dec {
                    self.a.neg(true, T0, T1);
                    self.a.ldopal(AtomicOp::Add, size, T0, T2, addr);
                } else {
                    self.a.ldopal(AtomicOp::Add, size, T1, T2, addr);
                }
                self.a.mov(true, T0, T2);
                alu_flags(self, if i.mnemonic() == M::Inc { Alu::Add } else { Alu::Sub }, T0, T1);
                if keep_cf {
                    // The old C back (alu_flags' C was the add's or the subtraction's).
                    self.a.lsl_imm(false, T5, T5, 1);
                    self.a.rmif(T5, 0, 2);
                }
                Ok(())
            }
            M::Xchg => {
                let r = gpr(i.op_register(1 - mi)).unwrap();
                let v = self.read_reg(r, T1);
                self.a.swpal(size, v, T2, addr);
                self.write_reg(r, T2);
                Ok(())
            }
            M::Xadd => {
                let r = gpr(i.op_register(1)).unwrap();
                let v = self.read_reg(r, T1);
                if v != T1 {
                    self.a.mov(true, T1, v);
                }
                self.a.ldopal(AtomicOp::Add, size, T1, T2, addr);
                self.a.mov(true, T0, T2);
                alu_flags(self, Alu::Add, T0, T1);
                self.write_reg(r, T0);
                Ok(())
            }
            M::Cmpxchg => {
                let r = gpr(i.op_register(1)).unwrap();
                let rax = host::gpr(0);
                let v = self.read_reg(r, T1);
                // T0 = expected (rax at the width); casal leaves the old value in T0.
                match bits {
                    64 => self.a.mov(true, T0, rax),
                    32 => self.a.mov(false, T0, rax),
                    16 => self.a.uxth(T0, rax),
                    _ => self.a.uxtb(T0, rax),
                }
                self.a.mov(true, T2, T0);
                self.a.casal(size, T0, v, addr);
                // Flags of rax - old (always: ZF decides what follows).
                let (xa, xb) = if narrow {
                    self.a.lsl_imm(false, T3, T2, sh);
                    self.a.lsl_imm(false, T4, T0, sh);
                    (T3, T4)
                } else {
                    (T2, T0)
                };
                self.a.subs(if narrow { false } else { w }, ZR, xa, xb);
                if self.live(flag::PF) || self.live(flag::AF) {
                    self.a.sub(if narrow { false } else { w }, T1, xa, xb);
                    self.set_pf(T1, sh);
                    self.set_af(xa, xb, T1, sh);
                    // (sub doesn't disturb NZCV.)
                }
                // Not equal: rax = old.
                let eq = self.a.label();
                self.a.b_cond(Cond::Eq, eq);
                let g = gpr(match bits {
                    64 => Register::RAX,
                    32 => Register::EAX,
                    16 => Register::AX,
                    _ => Register::AL,
                })
                .unwrap();
                self.write_reg(g, T0);
                self.a.bind(eq);
                Ok(())
            }
            M::Cmpxchg16b => unsupported(i, "cmpxchg16b"),
            M::Bts | M::Btr | M::Btc => {
                let op = match i.mnemonic() {
                    M::Bts => AtomicOp::Set,
                    M::Btr => AtomicOp::Clr,
                    _ => AtomicOp::Eor,
                };
                if i.op_kind(1) != OpKind::Immediate8 {
                    // A register index: signed, it selects the operand-sized unit at
                    // addr + (index >> log2 bits) * bytes, and the bit index & (bits - 1) there.
                    let x = self.read(i, 1, None, T3)?;
                    if bits == 32 {
                        self.a.sxtw(T3, x);
                    } else if bits == 16 {
                        self.a.sbfx(true, T3, x, 0, 16);
                    } else if x != T3 {
                        self.a.mov(true, T3, x);
                    }
                    let lg = bits.trailing_zeros();
                    self.a.asr_imm(true, T4, T3, lg);
                    self.a.lsl_imm(true, T4, T4, lg - 3);
                    self.a.add(true, T4, addr, T4);
                    self.a.and_imm(true, T3, T3, (bits - 1) as u64);
                    self.a.mov_imm(true, T1, 1);
                    self.a.lslv(true, T1, T1, T3);
                    self.a.ldopal(op, size, T1, T2, T4);
                    if self.live(flag::CF) {
                        self.a.lsrv(true, T2, T2, T3);
                        self.a.and_imm(true, T2, T2, 1);
                        self.set_cf_from(T2);
                    }
                    return Ok(());
                }
                let n = i.immediate(1) as u32 & (bits - 1);
                self.a.mov_imm(true, T1, 1u64 << n);
                let op = match i.mnemonic() {
                    M::Bts => AtomicOp::Set,
                    M::Btr => AtomicOp::Clr,
                    _ => AtomicOp::Eor,
                };
                self.a.ldopal(op, size, T1, T2, addr);
                if self.live(flag::CF) {
                    self.a.ubfx(true, T3, T2, n, 1);
                    self.set_cf_from(T3);
                }
                Ok(())
            }
            M::Neg | M::Not => unsupported(i, "locked neg/not"),
            _ => unsupported(i, "locked instruction"),
        }
    }
}

pub fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

/// The flags (RFLAGS bits) `i` writes with defined values.
pub fn defined_writes(i: &Instruction) -> u64 {
    x86_flags(i.rflags_modified()) & !x86_flags(i.rflags_undefined())
}
