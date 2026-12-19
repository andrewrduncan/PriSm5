//! The string instructions: stos, movs, lods, cmps, scas, alone or with rep/repe/repne.
//!
//! The direction flag lives in the `Cpu` block (it changes rarely: cld/std), so each
//! instruction reads it for its step. A repeated instruction loops with rcx counting down;
//! its accesses are not ordered among themselves (x86's fast strings are not either), with
//! barriers around the loop: before it for the stores before it, after it for the accesses
//! after it.

use super::{Addr, Lifter, R, T0, T1, T2, T5, gpr, unsupported};
use crate::a64::{Cond, Size};
use crate::state::{flag, host, off};
use iced_x86::{Instruction, Mnemonic, OpKind, Register};

impl Lifter<'_> {
    pub fn is_string(i: &Instruction) -> bool {
        (0..i.op_count()).any(|k| matches!(i.op_kind(k), OpKind::MemorySegRSI | OpKind::MemoryESRDI | OpKind::MemorySegESI | OpKind::MemoryESEDI | OpKind::MemorySegSI | OpKind::MemoryESDI | OpKind::MemorySegDI | OpKind::MemorySegEDI | OpKind::MemorySegRDI))
    }

    pub(super) fn string(&mut self, i: &Instruction) -> R<()> {
        use Mnemonic as M;
        if (0..i.op_count()).any(|k| !matches!(i.op_kind(k), OpKind::MemorySegRSI | OpKind::MemoryESRDI | OpKind::Register)) {
            return unsupported(i, "string instruction with 16- or 32-bit addresses");
        }
        if i.segment_prefix() == Register::FS || i.segment_prefix() == Register::GS {
            return unsupported(i, "string instruction with a segment");
        }
        let bytes = i.memory_size().size() as u32;
        let size = Size::from_bytes(bytes);
        let bits = bytes * 8;
        let (rcx, rsi, rdi) = (host::gpr(1), host::gpr(6), host::gpr(7));
        let rep = i.has_rep_prefix() || i.has_repne_prefix();
        let m = i.mnemonic();
        let compare = matches!(m, M::Cmpsb | M::Cmpsw | M::Cmpsd | M::Cmpsq | M::Scasb | M::Scasw | M::Scasd | M::Scasq);
        // T5 = the step: bytes, or -bytes with DF set.
        self.a.ldr(Size::X, T5, host::CPU, off::RFLAGS as i64);
        self.a.ubfx(true, T5, T5, 10, 1);
        self.a.lsl_imm(true, T5, T5, bytes.trailing_zeros() + 1);
        self.a.mov_imm(true, T2, bytes as u64);
        self.a.sub(true, T5, T2, T5);
        let top = self.a.label();
        let done = self.a.label();
        let stores = !compare && !matches!(m, M::Lodsb | M::Lodsw | M::Lodsd | M::Lodsq);
        if rep && stores {
            self.a.dmb_ishst();
        }
        self.a.bind(top);
        if rep {
            self.a.cbz(true, rcx, done);
        }
        // (A single instruction's accesses ordered as any other's; a loop's plain.)
        let plain = rep;
        let ld = |s: &mut Self, t: u32, base: u32| {
            if plain { s.a.ldr(size, t, base, 0) } else { s.load(Addr { reg: base, off: 0, stack: false }, t, bits) }
        };
        let st = |s: &mut Self, t: u32, base: u32| {
            if plain { s.a.str(size, t, base, 0) } else { s.store(Addr { reg: base, off: 0, stack: false }, t, bits) }
        };
        let rax = gpr(match bits {
            8 => Register::AL,
            16 => Register::AX,
            32 => Register::EAX,
            _ => Register::RAX,
        })
        .unwrap();
        match m {
            M::Stosb | M::Stosw | M::Stosd | M::Stosq => {
                st(self, rax.host, rdi);
                self.a.add(true, rdi, rdi, T5);
            }
            M::Movsb | M::Movsw | M::Movsd | M::Movsq => {
                ld(self, T0, rsi);
                st(self, T0, rdi);
                self.a.add(true, rsi, rsi, T5);
                self.a.add(true, rdi, rdi, T5);
            }
            M::Lodsb | M::Lodsw | M::Lodsd | M::Lodsq => {
                ld(self, T0, rsi);
                self.write_reg(rax, T0);
                self.a.add(true, rsi, rsi, T5);
            }
            M::Cmpsb | M::Cmpsw | M::Cmpsd | M::Cmpsq => {
                // [rsi] - [rdi].
                ld(self, T0, rsi);
                ld(self, T1, rdi);
                self.sub_flags(T0, T1, bits);
                self.a.add(true, rsi, rsi, T5);
                self.a.add(true, rdi, rdi, T5);
            }
            M::Scasb | M::Scasw | M::Scasd | M::Scasq => {
                // rax - [rdi].
                ld(self, T1, rdi);
                let v = self.read_reg(rax, T0);
                self.sub_flags(v, T1, bits);
                self.a.add(true, rdi, rdi, T5);
            }
            _ => return unsupported(i, "string instruction"),
        }
        if rep {
            self.a.sub_imm(true, rcx, rcx, 1);
            if compare {
                // repe: on while equal; repne: while not equal.
                let c = if i.has_repe_prefix() { Cond::Ne } else { Cond::Eq };
                self.a.b_cond(c, done);
            }
            self.a.b(top);
            self.a.bind(done);
            // (Stos only stores: its stores before later ones. The others also load.)
            if matches!(m, M::Stosb | M::Stosw | M::Stosd | M::Stosq) {
                self.a.dmb_ishst();
            } else {
                self.a.dmb_ish();
            }
        } else {
            self.a.bind(done);
        }
        Ok(())
    }

    /// The flags of `x - y` at `bits` (x and y zero-extended values; T0-T3 used).
    fn sub_flags(&mut self, x: u32, y: u32, bits: u32) {
        let narrow = bits < 32;
        let sh = if narrow { 32 - bits } else { 0 };
        let (xa, xb) = if narrow {
            self.a.lsl_imm(false, T0, x, sh);
            self.a.lsl_imm(false, T1, y, sh);
            (T0, T1)
        } else {
            (x, y)
        };
        self.a.subs(bits == 64, T2, xa, xb);
        if self.live(flag::AF) {
            self.set_af(xa, xb, T2, sh);
        }
        self.set_pf(T2, sh);
    }
}
