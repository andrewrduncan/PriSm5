//! The vector instructions (VEX-encoded SSE and AVX).
//!
//! xmm<n> is host v<n>; the upper halves of ymm registers live in the `Cpu` (`ymm_hi`). A
//! 256-bit operation is done as two 128-bit ones: the low halves in registers, the high halves
//! loaded, operated on and stored back. VEX.128 operations clear the destination's upper half
//! (when `track_upper` is on).
//!
//! Guest code runs with FPCR.AH and FPCR.NEP (see `exec::guest_fpcr`): scalar operations keep
//! the destination's other elements as VEX scalar operations do, and min/max, NaNs and the
//! estimates behave as x86's.
//!
//! Vector memory accesses are not ordered (plain `ldr`/`str`): synchronisation in the code
//! seen so far goes through general registers.

use super::{Lifter, R, T0, T1, T2, T3, Unsupported, unsupported};
use crate::a64::{Cond, Size, ZR};
use crate::state::{flag, host, off};
use iced_x86::{Instruction, Mnemonic, OpKind, Register};

// Scratch vectors.
const V0: u32 = host::VT[0];
const V1: u32 = host::VT[1];
const V2: u32 = host::VT[2];
const V3: u32 = host::VT[3];
const V4: u32 = host::VT[4];
/// A consecutive pair for two-register table lookups.
const VP: u32 = 30;

fn vnum(r: Register) -> Option<u32> {
    if r.is_xmm() {
        Some(r as u32 - Register::XMM0 as u32)
    } else if r.is_ymm() {
        Some(r as u32 - Register::YMM0 as u32)
    } else {
        None
    }
}

/// Element shape of an operation.
#[derive(Clone, Copy)]
enum Fp {
    S,
    D,
}

impl Fp {
    fn dbl(self) -> bool {
        matches!(self, Fp::D)
    }
    fn bytes(self) -> u32 {
        if self.dbl() { 8 } else { 4 }
    }
}

impl Lifter<'_> {
    fn wide(i: &Instruction) -> bool {
        (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Register && i.op_register(k).is_ymm())
    }

    fn vreg(i: &Instruction, k: u32) -> R<u32> {
        vnum(i.op_register(k)).map(host::xmm).ok_or_else(|| Unsupported(format!("{:?}: operand {k} not a vector register", i.code())))
    }

    fn hi_off(n: u32) -> i64 {
        (off::YMM_HI + 16 * n) as i64
    }

    /// Operand k's half `h` (0 low, 1 high) as a 128-bit vector, `t` if it has to be loaded.
    /// Memory operands narrower than 16 bytes load just their size (the rest zero).
    fn vsrc(&mut self, i: &Instruction, k: u32, h: u32, t: u32) -> R<u32> {
        match i.op_kind(k) {
            OpKind::Register => {
                let r = i.op_register(k);
                let n = vnum(r).ok_or_else(|| Unsupported(format!("{:?}: operand {k}", i.code())))?;
                if h == 0 {
                    Ok(host::xmm(n))
                } else {
                    self.a.ldr_q(t, host::CPU, Self::hi_off(n) as u32);
                    Ok(t)
                }
            }
            OpKind::Memory => {
                let bytes = (i.memory_size().size() as u32).min(16);
                let ad = self.addr(i)?;
                self.vload(ad, t, bytes, 16 * h as i64);
                Ok(t)
            }
            _ => unsupported(i, "vector operand kind"),
        }
    }

    fn vload(&mut self, ad: super::Addr, t: u32, bytes: u32, extra: i64) {
        let off = ad.off + extra;
        if fits_v(bytes, off) {
            self.a.ldr_v(bytes, t, ad.reg, off);
        } else {
            let r = self.apply_off(super::Addr { off, ..ad });
            self.a.ldr_v(bytes, t, r, 0);
        }
    }

    fn vstore(&mut self, ad: super::Addr, t: u32, bytes: u32, extra: i64) {
        let off = ad.off + extra;
        if fits_v(bytes, off) {
            self.a.str_v(bytes, t, ad.reg, off);
        } else {
            let r = self.apply_off(super::Addr { off, ..ad });
            self.a.str_v(bytes, t, r, 0);
        }
    }

    /// Writes half `h` of the destination (operand 0) from `v`.
    fn vdst(&mut self, i: &Instruction, h: u32, v: u32) -> R<()> {
        match i.op_kind(0) {
            OpKind::Register => {
                let n = vnum(i.op_register(0)).ok_or_else(|| Unsupported("vector destination".into()))?;
                if h == 0 {
                    if v != host::xmm(n) {
                        self.a.mov_v(host::xmm(n), v);
                    }
                } else {
                    self.a.str_q(v, host::CPU, Self::hi_off(n) as u32);
                }
                Ok(())
            }
            OpKind::Memory => {
                let bytes = (i.memory_size().size() as u32).min(16);
                let ad = self.addr(i)?;
                self.vstore(ad, v, bytes, 16 * h as i64);
                Ok(())
            }
            _ => unsupported(i, "vector destination kind"),
        }
    }

    /// The destination's upper half cleared (a VEX.128 write to a register).
    fn clear_upper(&mut self, i: &Instruction) {
        if !self.track_upper || i.op_kind(0) != OpKind::Register || !i.op_register(0).is_xmm() {
            return;
        }
        if let Some(n) = vnum(i.op_register(0)) {
            let o = Self::hi_off(n);
            self.a.str(Size::X, ZR, host::CPU, o);
            self.a.str(Size::X, ZR, host::CPU, o + 8);
        }
    }

    /// The destination's host register for half 0 (operand 0 a register), else `t`.
    fn dreg(i: &Instruction, t: u32) -> u32 {
        if i.op_kind(0) == OpKind::Register { vnum(i.op_register(0)).map(host::xmm).unwrap_or(t) } else { t }
    }

    /// `dest = f(src1, src2)` for each 128-bit half (VEX's three-operand form; the legacy
    /// two-operand form reads the destination as the first source).
    fn binop(&mut self, i: &Instruction, f: impl Fn(&mut crate::a64::Asm, u32, u32, u32)) -> R<()> {
        let (k1, k2) = if i.op_count() >= 3 { (1, 2) } else { (0, 1) };
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let a = self.vsrc(i, k1, h, V0)?;
            let b = self.vsrc(i, k2, h, V1)?;
            let d = if h == 0 { Self::dreg(i, V2) } else { V2 };
            f(self.a, d, a, b);
            if h == 1 || i.op_kind(0) != OpKind::Register {
                self.vdst(i, h, d)?;
            }
        }
        self.clear_upper(i);
        Ok(())
    }

    /// `dest = f(src)` for each half (the source the last operand).
    fn unop(&mut self, i: &Instruction, f: impl Fn(&mut crate::a64::Asm, u32, u32)) -> R<()> {
        let k = i.op_count() - 1;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let a = self.vsrc(i, k, h, V0)?;
            let d = if h == 0 { Self::dreg(i, V2) } else { V2 };
            f(self.a, d, a);
            if h == 1 || i.op_kind(0) != OpKind::Register {
                self.vdst(i, h, d)?;
            }
        }
        self.clear_upper(i);
        Ok(())
    }

    /// A scalar operation `dest[0] = f(src1[0], src2[0])`, the rest of dest from src1 (NEP
    /// does that for two-input arm64 scalar operations: `f` gets the destination register).
    fn scalar2(&mut self, i: &Instruction, f: impl Fn(&mut crate::a64::Asm, u32, u32, u32)) -> R<()> {
        let a = self.vsrc(i, 1, 0, V0)?;
        let b = self.vsrc(i, 2, 0, V1)?;
        let d = Self::dreg(i, V2);
        f(self.a, d, a, b);
        self.clear_upper(i);
        Ok(())
    }

    /// A one-input scalar operation: `dest = src1` with element 0 = f(src2[0]) (NEP keeps the
    /// destination's other elements for one-input operations).
    fn scalar1(&mut self, i: &Instruction, f: impl Fn(&mut crate::a64::Asm, u32, u32)) -> R<()> {
        let a = self.vsrc(i, 1, 0, V0)?;
        let b = self.vsrc(i, 2, 0, V1)?;
        let d = Self::dreg(i, V2);
        // (b may be d: f reads it before the copy would clobber it.)
        if b == d && a != d {
            self.a.mov_v(V1, b);
            self.a.mov_v(d, a);
            f(self.a, d, V1);
        } else {
            if a != d {
                self.a.mov_v(d, a);
            }
            f(self.a, d, b);
        }
        self.clear_upper(i);
        Ok(())
    }

    pub(super) fn lift_vector(&mut self, i: &Instruction) -> Option<R<()>> {
        use Mnemonic as M;
        let r = match i.mnemonic() {
            // Moves.
            M::Vmovups | M::Vmovaps | M::Vmovdqu | M::Vmovdqa | M::Vmovupd | M::Vmovapd | M::Vlddqu | M::Movups | M::Movaps | M::Movdqu | M::Movdqa => self.vmov(i),
            M::Vmovss | M::Vmovsd => self.vmov_scalar(i, if i.mnemonic() == M::Vmovss { Fp::S } else { Fp::D }),
            M::Vmovd | M::Vmovq | M::Movd | M::Movq => self.vmovdq(i),
            // Packed floating point.
            M::Vaddps => self.binop(i, |a, d, x, y| a.fadd_v(true, false, d, x, y)),
            M::Vaddpd => self.binop(i, |a, d, x, y| a.fadd_v(true, true, d, x, y)),
            M::Vsubps => self.binop(i, |a, d, x, y| a.fsub_v(true, false, d, x, y)),
            M::Vsubpd => self.binop(i, |a, d, x, y| a.fsub_v(true, true, d, x, y)),
            M::Vmulps => self.binop(i, |a, d, x, y| a.fmul_v(true, false, d, x, y)),
            M::Vmulpd => self.binop(i, |a, d, x, y| a.fmul_v(true, true, d, x, y)),
            M::Vdivps => self.binop(i, |a, d, x, y| a.fdiv_v(true, false, d, x, y)),
            M::Vdivpd => self.binop(i, |a, d, x, y| a.fdiv_v(true, true, d, x, y)),
            M::Vmaxps => self.binop(i, |a, d, x, y| a.fmax_v(true, false, d, x, y)),
            M::Vmaxpd => self.binop(i, |a, d, x, y| a.fmax_v(true, true, d, x, y)),
            M::Vminps => self.binop(i, |a, d, x, y| a.fmin_v(true, false, d, x, y)),
            M::Vminpd => self.binop(i, |a, d, x, y| a.fmin_v(true, true, d, x, y)),
            M::Vhaddps => self.binop(i, |a, d, x, y| a.faddp_v(true, false, d, x, y)),
            M::Vhaddpd => self.binop(i, |a, d, x, y| a.faddp_v(true, true, d, x, y)),
            M::Vsqrtps => self.unop(i, |a, d, x| a.fsqrt_v(true, false, d, x)),
            M::Vsqrtpd => self.unop(i, |a, d, x| a.fsqrt_v(true, true, d, x)),
            M::Vrcpps => self.unop(i, |a, d, x| a.frecpe_v(true, false, d, x)),
            M::Vrsqrtps => self.unop(i, |a, d, x| a.frsqrte_v(true, false, d, x)),
            // Logic (any element type).
            M::Vandps | M::Vandpd | M::Vpand => self.binop(i, |a, d, x, y| a.and_v(true, d, x, y)),
            M::Vorps | M::Vorpd | M::Vpor => self.binop(i, |a, d, x, y| a.orr_v(true, d, x, y)),
            M::Vxorps | M::Vxorpd | M::Vpxor | M::Xorps | M::Pxor => self.binop(i, |a, d, x, y| a.eor_v(true, d, x, y)),
            M::Vandnps | M::Vandnpd | M::Vpandn => self.binop(i, |a, d, x, y| a.bic_v(true, d, y, x)),
            // Integer.
            M::Vpaddb => self.binop(i, |a, d, x, y| a.add_v(true, 0, d, x, y)),
            M::Vpaddw => self.binop(i, |a, d, x, y| a.add_v(true, 1, d, x, y)),
            M::Vpaddd => self.binop(i, |a, d, x, y| a.add_v(true, 2, d, x, y)),
            M::Vpaddq => self.binop(i, |a, d, x, y| a.add_v(true, 3, d, x, y)),
            M::Vpsubb => self.binop(i, |a, d, x, y| a.sub_v(true, 0, d, x, y)),
            M::Vpsubw => self.binop(i, |a, d, x, y| a.sub_v(true, 1, d, x, y)),
            M::Vpsubd => self.binop(i, |a, d, x, y| a.sub_v(true, 2, d, x, y)),
            M::Vpsubq => self.binop(i, |a, d, x, y| a.sub_v(true, 3, d, x, y)),
            M::Vpaddsw => self.binop(i, |a, d, x, y| a.sqadd_v(true, 1, d, x, y)),
            M::Vpaddusw => self.binop(i, |a, d, x, y| a.uqadd_v(true, 1, d, x, y)),
            M::Vpsubusw => self.binop(i, |a, d, x, y| a.uqsub_v(true, 1, d, x, y)),
            M::Vpmulld => self.binop(i, |a, d, x, y| a.mul_v(true, 2, d, x, y)),
            M::Vpmullw => self.binop(i, |a, d, x, y| a.mul_v(true, 1, d, x, y)),
            M::Vpcmpeqb => self.binop(i, |a, d, x, y| a.cmeq_v(true, 0, d, x, y)),
            M::Vpcmpeqw => self.binop(i, |a, d, x, y| a.cmeq_v(true, 1, d, x, y)),
            M::Vpcmpeqd => self.binop(i, |a, d, x, y| a.cmeq_v(true, 2, d, x, y)),
            M::Vpcmpeqq => self.binop(i, |a, d, x, y| a.cmeq_v(true, 3, d, x, y)),
            M::Vpcmpgtb => self.binop(i, |a, d, x, y| a.cmgt_v(true, 0, d, x, y)),
            M::Vpcmpgtw => self.binop(i, |a, d, x, y| a.cmgt_v(true, 1, d, x, y)),
            M::Vpcmpgtd => self.binop(i, |a, d, x, y| a.cmgt_v(true, 2, d, x, y)),
            M::Vpcmpgtq => self.binop(i, |a, d, x, y| a.cmgt_v(true, 3, d, x, y)),
            M::Vpminsw => self.binop(i, |a, d, x, y| a.smin_v(true, 1, d, x, y)),
            M::Vpminsd => self.binop(i, |a, d, x, y| a.smin_v(true, 2, d, x, y)),
            M::Vpmaxsw => self.binop(i, |a, d, x, y| a.smax_v(true, 1, d, x, y)),
            M::Vpmaxsd => self.binop(i, |a, d, x, y| a.smax_v(true, 2, d, x, y)),
            M::Vpminub => self.binop(i, |a, d, x, y| a.umin_v(true, 0, d, x, y)),
            M::Vpminuw => self.binop(i, |a, d, x, y| a.umin_v(true, 1, d, x, y)),
            M::Vpminud => self.binop(i, |a, d, x, y| a.umin_v(true, 2, d, x, y)),
            M::Vpmaxub => self.binop(i, |a, d, x, y| a.umax_v(true, 0, d, x, y)),
            M::Vpmaxuw => self.binop(i, |a, d, x, y| a.umax_v(true, 1, d, x, y)),
            M::Vpmaxud => self.binop(i, |a, d, x, y| a.umax_v(true, 2, d, x, y)),
            M::Vpabsd => self.unop(i, |a, d, x| a.abs_v(true, 2, d, x)),
            // Unpacks.
            M::Vunpcklps | M::Vpunpckldq => self.binop(i, |a, d, x, y| a.zip1(true, 2, d, x, y)),
            M::Vunpckhps | M::Vpunpckhdq => self.binop(i, |a, d, x, y| a.zip2(true, 2, d, x, y)),
            M::Vunpcklpd | M::Vpunpcklqdq => self.binop(i, |a, d, x, y| a.zip1(true, 3, d, x, y)),
            M::Vunpckhpd | M::Vpunpckhqdq => self.binop(i, |a, d, x, y| a.zip2(true, 3, d, x, y)),
            M::Vpunpcklbw => self.binop(i, |a, d, x, y| a.zip1(true, 0, d, x, y)),
            M::Vpunpckhbw => self.binop(i, |a, d, x, y| a.zip2(true, 0, d, x, y)),
            M::Vpunpcklwd => self.binop(i, |a, d, x, y| a.zip1(true, 1, d, x, y)),
            M::Vpunpckhwd => self.binop(i, |a, d, x, y| a.zip2(true, 1, d, x, y)),
            M::Vmovlhps => self.binop(i, |a, d, x, y| a.zip1(true, 3, d, x, y)),
            // Scalar floating point.
            M::Vaddss => self.scalar2(i, |a, d, x, y| a.fadd_s(false, d, x, y)),
            M::Vaddsd => self.scalar2(i, |a, d, x, y| a.fadd_s(true, d, x, y)),
            M::Vsubss => self.scalar2(i, |a, d, x, y| a.fsub_s(false, d, x, y)),
            M::Vsubsd => self.scalar2(i, |a, d, x, y| a.fsub_s(true, d, x, y)),
            M::Vmulss => self.scalar2(i, |a, d, x, y| a.fmul_s(false, d, x, y)),
            M::Vmulsd => self.scalar2(i, |a, d, x, y| a.fmul_s(true, d, x, y)),
            M::Vdivss => self.scalar2(i, |a, d, x, y| a.fdiv_s(false, d, x, y)),
            M::Vdivsd => self.scalar2(i, |a, d, x, y| a.fdiv_s(true, d, x, y)),
            M::Vmaxss => self.scalar2(i, |a, d, x, y| a.fmax_s(false, d, x, y)),
            M::Vmaxsd => self.scalar2(i, |a, d, x, y| a.fmax_s(true, d, x, y)),
            M::Vminss => self.scalar2(i, |a, d, x, y| a.fmin_s(false, d, x, y)),
            M::Vminsd => self.scalar2(i, |a, d, x, y| a.fmin_s(true, d, x, y)),
            M::Vsqrtss => self.scalar1(i, |a, d, x| a.fsqrt_s(false, d, x)),
            M::Vsqrtsd => self.scalar1(i, |a, d, x| a.fsqrt_s(true, d, x)),
            M::Vrcpss => self.scalar1(i, |a, d, x| a.frecpe_s(false, d, x)),
            M::Vrsqrtss => self.scalar1(i, |a, d, x| a.frsqrte_s(false, d, x)),
            M::Vcvtss2sd => self.scalar1(i, |a, d, x| a.fcvt_s(true, d, x)),
            M::Vcvtsd2ss => self.scalar1(i, |a, d, x| a.fcvt_s(false, d, x)),
            M::Vroundss | M::Vroundsd => self.vround_scalar(i),
            M::Vroundps | M::Vroundpd => self.vround_packed(i),
            M::Vucomiss | M::Vcomiss | M::Vucomisd | M::Vcomisd => self.vcomi(i),
            M::Vcmpps | M::Vcmppd => self.vcmp_packed(i),
            M::Vcmpss | M::Vcmpsd => self.vcmp_scalar(i),
            // Fused multiply-add.
            M::Vfmadd231ss | M::Vfmadd231sd | M::Vfmadd213ss | M::Vfmadd213sd | M::Vfmadd132ss | M::Vfmadd132sd | M::Vfmsub231ss | M::Vfmsub231sd | M::Vfmsub213ss | M::Vfmsub213sd | M::Vfmsub132ss | M::Vfnmadd231ss | M::Vfnmadd231sd | M::Vfnmadd213ss | M::Vfnmadd213sd | M::Vfnmadd132ss | M::Vfnmsub231ss | M::Vfnmsub213ss | M::Vfnmsub213sd => self.fma_scalar(i),
            M::Vfmadd231ps | M::Vfmadd213ps | M::Vfmadd132ps | M::Vfmadd231pd | M::Vfmadd213pd | M::Vfmadd132pd | M::Vfmsub231ps | M::Vfmsub213ps | M::Vfmsub132ps | M::Vfnmadd231ps | M::Vfnmadd213ps | M::Vfnmadd132ps | M::Vfnmsub231ps | M::Vfnmsub213ps => self.fma_packed(i),
            // Conversions.
            M::Vcvtdq2ps => self.unop(i, |a, d, x| a.scvtf_v(true, false, d, x)),
            M::Vcvttps2dq => self.vcvt_ps2dq(i, true),
            M::Vcvtps2dq => self.vcvt_ps2dq(i, false),
            M::Vcvtsi2ss | M::Vcvtsi2sd => self.vcvtsi2s(i),
            M::Vcvttss2si | M::Vcvttsd2si | M::Vcvtss2si | M::Vcvtsd2si => self.vcvts2si(i),
            M::Vcvtps2pd => self.vcvtps2pd(i),
            M::Vcvtpd2ps => self.vcvtpd2ps(i),
            // Shuffles, blends, inserts, extracts.
            M::Vbroadcastss | M::Vbroadcastsd | M::Vpbroadcastd | M::Vpbroadcastq | M::Vpbroadcastw | M::Vpbroadcastb => self.vbroadcast(i),
            M::Vpermilps | M::Vpshufd => self.vpermil_imm(i),
            M::Vshufps => self.vshufps(i),
            M::Vblendps | M::Vpblendd => self.vblend_imm(i, 2),
            M::Vblendpd => self.vblend_imm(i, 3),
            M::Vpblendw => self.vblend_imm(i, 1),
            M::Vblendvps | M::Vblendvpd | M::Vpblendvb => self.vblendv(i),
            M::Vinsertps => self.vinsertps(i),
            M::Vextractps => self.vextract(i, 2),
            M::Vpextrd => self.vextract(i, 2),
            M::Vpextrq => self.vextract(i, 3),
            M::Vpextrb => self.vextract(i, 0),
            M::Vpextrw => self.vextract(i, 1),
            M::Vpinsrd => self.vpinsr(i, 2),
            M::Vpinsrq => self.vpinsr(i, 3),
            M::Vpinsrb => self.vpinsr(i, 0),
            M::Vpinsrw => self.vpinsr(i, 1),
            M::Vpshufb => self.vpshufb(i),
            M::Vmovshdup => self.unop(i, |a, d, x| a.trn2(true, 2, d, x, x)),
            M::Vmovsldup => self.unop(i, |a, d, x| a.trn1(true, 2, d, x, x)),
            M::Vmovddup => self.vmovddup(i),
            M::Vmovlps | M::Vmovlpd => self.vmovlh(i, 0),
            M::Vmovhps | M::Vmovhpd => self.vmovlh(i, 1),
            M::Vmovmskps => self.vmovmsk(i, 2),
            M::Vmovmskpd => self.vmovmsk(i, 3),
            M::Vpmovmskb => self.vmovmsk(i, 0),
            M::Vdpps => self.vdpps(i),
            M::Vpslld | M::Vpsllq | M::Vpsllw | M::Vpsrld | M::Vpsrlq | M::Vpsrlw | M::Vpsrad | M::Vpsraw => self.vshift(i),
            M::Vpsrldq | M::Vpslldq => self.vbyteshift(i),
            M::Vpalignr => self.vpalignr(i),
            M::Vpmovzxbw | M::Vpmovzxbd | M::Vpmovzxbq | M::Vpmovzxwd | M::Vpmovzxwq | M::Vpmovzxdq | M::Vpmovsxbw | M::Vpmovsxbd | M::Vpmovsxbq | M::Vpmovsxwd | M::Vpmovsxwq | M::Vpmovsxdq => self.vpmovx(i),
            M::Vpackssdw => self.vpack(i, 2, 0),
            M::Vpackusdw => self.vpack(i, 2, 1),
            M::Vpacksswb => self.vpack(i, 1, 0),
            M::Vpackuswb => self.vpack(i, 1, 1),
            M::Vextractf128 | M::Vextracti128 => self.vextract128(i),
            M::Vinsertf128 | M::Vinserti128 => self.vinsert128(i),
            M::Vbroadcastf128 | M::Vbroadcasti128 => self.vbroadcast128(i),
            M::Vptest | M::Vtestps | M::Vtestpd => self.vptest(i),
            M::Vzeroupper => {
                if self.track_upper {
                    for n in 0..16 {
                        let o = Self::hi_off(n);
                        self.a.str(Size::X, ZR, host::CPU, o);
                        self.a.str(Size::X, ZR, host::CPU, o + 8);
                    }
                }
                Ok(())
            }
            M::Prefetchnta | M::Prefetcht0 | M::Prefetcht1 | M::Prefetcht2 | M::Prefetchw => Ok(()),
            _ => return None,
        };
        Some(r)
    }

    fn vmov(&mut self, i: &Instruction) -> R<()> {
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let s = self.vsrc(i, 1, h, V0)?;
            self.vdst(i, h, s)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vmov_scalar(&mut self, i: &Instruction, fp: Fp) -> R<()> {
        let sz = if fp.dbl() { 3 } else { 2 };
        match (i.op_kind(0), i.op_count()) {
            (OpKind::Memory, _) => {
                let s = self.vsrc(i, 1, 0, V0)?;
                let ad = self.addr(i)?;
                self.vstore(ad, s, fp.bytes(), 0);
                Ok(())
            }
            (_, 2) => {
                // From memory: the element, the rest cleared.
                let d = Self::vreg(i, 0)?;
                let ad = self.addr(i)?;
                self.vload(ad, d, fp.bytes(), 0);
                self.clear_upper(i);
                Ok(())
            }
            _ => {
                // dest = src1 with element 0 from src2.
                let a = self.vsrc(i, 1, 0, V0)?;
                let b = self.vsrc(i, 2, 0, V1)?;
                let d = Self::vreg(i, 0)?;
                if b == d {
                    self.a.mov_v(V1, b);
                }
                let b = if b == d { V1 } else { b };
                if a != d {
                    self.a.mov_v(d, a);
                }
                self.a.ins_elem(sz, d, 0, b, 0);
                self.clear_upper(i);
                Ok(())
            }
        }
    }

    /// vmovd/vmovq between general registers or memory and xmm.
    fn vmovdq(&mut self, i: &Instruction) -> R<()> {
        let x64 = i.mnemonic() == Mnemonic::Vmovq || i.mnemonic() == Mnemonic::Movq;
        let bytes = if x64 { 8 } else { 4 };
        match (i.op_kind(0), i.op_kind(1)) {
            (OpKind::Register, OpKind::Register) => {
                let (d, s) = (i.op_register(0), i.op_register(1));
                if d.is_xmm() && s.is_xmm() {
                    // vmovq xmm, xmm: the low 64 bits, the rest cleared.
                    let (dn, sn) = (vnum(d).unwrap(), vnum(s).unwrap());
                    self.a.fmov_s(true, host::xmm(dn), host::xmm(sn));
                } else if d.is_xmm() {
                    let g = super::gpr(s).unwrap();
                    self.a.fmov_to_v(x64, host::xmm(vnum(d).unwrap()), g.host);
                } else {
                    let g = super::gpr(d).unwrap();
                    self.a.fmov_from_v(x64, g.host, host::xmm(vnum(s).unwrap()));
                }
                self.clear_upper(i);
                Ok(())
            }
            (OpKind::Register, OpKind::Memory) => {
                let d = Self::vreg(i, 0)?;
                let ad = self.addr(i)?;
                self.vload(ad, d, bytes, 0);
                self.clear_upper(i);
                Ok(())
            }
            (OpKind::Memory, OpKind::Register) => {
                let s = Self::vreg(i, 1)?;
                let ad = self.addr(i)?;
                self.vstore(ad, s, bytes, 0);
                Ok(())
            }
            _ => unsupported(i, "vmovd form"),
        }
    }

    fn vround_scalar(&mut self, i: &Instruction) -> R<()> {
        let dbl = i.mnemonic() == Mnemonic::Vroundsd;
        let imm = i.immediate(3) as u32;
        let mode = if imm & 4 != 0 { 5 } else { imm & 3 };
        self.scalar1(i, move |a, d, x| a.frint_s(dbl, mode, d, x))
    }

    fn vround_packed(&mut self, i: &Instruction) -> R<()> {
        let dbl = i.mnemonic() == Mnemonic::Vroundpd;
        let imm = i.immediate(2) as u32;
        let mode = if imm & 4 != 0 { 5 } else { imm & 3 };
        self.unop(i, move |a, d, x| a.frint_v(true, dbl, mode, d, x))
    }

    /// vucomiss/vcomiss: ZF, PF, CF from the comparison; OF, SF, AF cleared.
    fn vcomi(&mut self, i: &Instruction) -> R<()> {
        let dbl = matches!(i.mnemonic(), Mnemonic::Vucomisd | Mnemonic::Vcomisd);
        let a = self.vsrc(i, 0, 0, V0)?;
        let b = self.vsrc(i, 1, 0, V1)?;
        self.a.fcmp_s(dbl, a, b);
        if self.live(flag::PF) {
            self.a.cset(false, T0, Cond::Vs);
            self.a.bfi(true, host::PFAF, T0, 2, 1);
        }
        if self.live(flag::AF) {
            self.a.bfi(true, host::PFAF, ZR, 4, 1);
        }
        // Unordered: Z = 1, C = 0 (CF = 1); N = V = 0.
        self.a.axflag();
        Ok(())
    }

    /// The mask of predicate `p` (vcmpps' immediate) of x and y into d (all four lanes).
    fn vcmp_mask(&mut self, p: u32, dbl: bool, d: u32, x: u32, y: u32) -> R<()> {
        let a = &mut *self.a;
        // Ordered/unordered from both operands equal to themselves.
        let ord = |a: &mut crate::a64::Asm, d: u32| {
            a.fcmeq_v(true, dbl, V3, x, x);
            a.fcmeq_v(true, dbl, V4, y, y);
            a.and_v(true, d, V3, V4);
        };
        match p & 0x1f {
            0 | 8 | 16 | 24 => {
                // EQ: ordered and equal (fcmeq is false for NaN); the _UQ forms also true when
                // unordered.
                a.fcmeq_v(true, dbl, d, x, y);
                if p & 8 != 0 {
                    ord(a, V4);
                    a.orn_v(true, d, d, V4);
                }
            }
            1 | 17 => a.fcmgt_v(true, dbl, d, y, x),
            2 | 18 => a.fcmge_v(true, dbl, d, y, x),
            3 | 19 => {
                ord(a, d);
                a.not_v(true, d, d);
            }
            4 | 12 | 20 | 28 => {
                // NEQ: not equal or unordered (_UQ), _OQ forms: ordered and not equal.
                a.fcmeq_v(true, dbl, d, x, y);
                a.not_v(true, d, d);
                if p & 8 != 0 {
                    ord(a, V4);
                    a.and_v(true, d, d, V4);
                }
            }
            5 | 21 => {
                a.fcmgt_v(true, dbl, d, y, x);
                a.not_v(true, d, d);
            }
            6 | 22 => {
                a.fcmge_v(true, dbl, d, y, x);
                a.not_v(true, d, d);
            }
            7 | 23 => ord(a, d),
            9 | 25 => {
                // NGE: not (x >= y).
                a.fcmge_v(true, dbl, d, x, y);
                a.not_v(true, d, d);
            }
            10 | 26 => {
                a.fcmgt_v(true, dbl, d, x, y);
                a.not_v(true, d, d);
            }
            11 | 27 => a.zero_v(d),
            13 | 29 => a.fcmge_v(true, dbl, d, x, y),
            14 | 30 => a.fcmgt_v(true, dbl, d, x, y),
            15 | 31 => a.ones_v(d),
            _ => return Err(Unsupported(format!("vcmp predicate {p}"))),
        }
        Ok(())
    }

    fn vcmp_packed(&mut self, i: &Instruction) -> R<()> {
        let dbl = i.mnemonic() == Mnemonic::Vcmppd;
        let p = i.immediate(3) as u32;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            self.vcmp_mask(p, dbl, V2, x, y)?;
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vcmp_scalar(&mut self, i: &Instruction) -> R<()> {
        let dbl = i.mnemonic() == Mnemonic::Vcmpsd;
        let p = i.immediate(3) as u32;
        let x = self.vsrc(i, 1, 0, V0)?;
        let y = self.vsrc(i, 2, 0, V1)?;
        self.vcmp_mask(p, dbl, V2, x, y)?;
        let d = Self::vreg(i, 0)?;
        if x != d {
            self.a.mov_v(d, x);
        }
        self.a.ins_elem(if dbl { 3 } else { 2 }, d, 0, V2, 0);
        self.clear_upper(i);
        Ok(())
    }

    /// The operand order of an FMA form: (multiplicand, multiplier, addend) as operand numbers
    /// (1 the destination).
    fn fma_order(m: Mnemonic) -> (u32, u32, u32) {
        let s = format!("{m:?}");
        if s.contains("132") {
            (0, 2, 1)
        } else if s.contains("213") {
            (1, 0, 2)
        } else {
            (1, 2, 0)
        }
    }

    fn fma_kind(m: Mnemonic) -> u32 {
        let s = format!("{m:?}");
        // 0 fmadd (a*b + c), 1 fmsub (a*b - c), 2 fnmadd (-(a*b) + c), 3 fnmsub (-(a*b) - c).
        if s.starts_with("Vfnmadd") {
            2
        } else if s.starts_with("Vfnmsub") {
            3
        } else if s.starts_with("Vfmsub") {
            1
        } else {
            0
        }
    }

    fn fma_scalar(&mut self, i: &Instruction) -> R<()> {
        let dbl = format!("{:?}", i.mnemonic()).ends_with("sd");
        let (ka, kb, kc) = Self::fma_order(i.mnemonic());
        let kind = Self::fma_kind(i.mnemonic());
        let d = Self::vreg(i, 0)?;
        let srcs = [self.vsrc(i, 0, 0, V0)?, self.vsrc(i, 1, 0, V1)?, self.vsrc(i, 2, 0, V2)?];
        let (x, y, z) = (srcs[ka as usize], srcs[kb as usize], srcs[kc as usize]);
        let a = &mut *self.a;
        // Into V3 (NEP: the rest from the addend), then element 0 into the destination.
        match kind {
            0 => a.fmadd_s(dbl, V3, x, y, z),
            1 => a.fnmsub_s(dbl, V3, x, y, z),
            2 => a.fmsub_s(dbl, V3, x, y, z),
            _ => a.fnmadd_s(dbl, V3, x, y, z),
        }
        a.ins_elem(if dbl { 3 } else { 2 }, d, 0, V3, 0);
        self.clear_upper(i);
        Ok(())
    }

    fn fma_packed(&mut self, i: &Instruction) -> R<()> {
        let dbl = format!("{:?}", i.mnemonic()).ends_with("pd");
        let (ka, kb, kc) = Self::fma_order(i.mnemonic());
        let kind = Self::fma_kind(i.mnemonic());
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let srcs = [self.vsrc(i, 0, h, V0)?, self.vsrc(i, 1, h, V1)?, self.vsrc(i, 2, h, V2)?];
            let (x, y, z) = (srcs[ka as usize], srcs[kb as usize], srcs[kc as usize]);
            let a = &mut *self.a;
            // (The subtracting forms negate the addend first, so that an exact zero comes out
            // +0 as x86's does: a*b - c = -c + a*b; -(a*b) - c = -c - a*b.)
            match kind {
                0 => {
                    a.mov_v(V3, z);
                    a.fmla_v(true, dbl, V3, x, y);
                }
                1 => {
                    a.fneg_v(true, dbl, V3, z);
                    a.fmla_v(true, dbl, V3, x, y);
                }
                2 => {
                    a.mov_v(V3, z);
                    a.fmls_v(true, dbl, V3, x, y);
                }
                _ => {
                    a.fneg_v(true, dbl, V3, z);
                    a.fmls_v(true, dbl, V3, x, y);
                }
            }
            self.vdst(i, h, V3)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    /// cvt(t)ps2dq: out-of-range and NaN lanes give 0x80000000 (x86's "integer indefinite");
    /// arm64 saturates instead and gives 0 for NaN.
    fn vcvt_ps2dq(&mut self, i: &Instruction, trunc: bool) -> R<()> {
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let a = &mut *self.a;
            if trunc { a.fcvtzs_v(true, false, V2, x) } else { a.frint_v(true, false, 5, V2, x) }
            if !trunc {
                a.fcvtzs_v(true, false, V2, V2);
            }
            // Bad lanes: |x| >= 2^31 or NaN: not (x < 2^31 and x >= -2^31).
            a.movz(false, T0, 0x4f00, 1);
            a.dup_gen(true, 2, V3, T0);
            a.fabs_v(true, false, V4, x);
            a.fcmgt_v(true, false, V4, V3, V4); // 2^31 > |x| (false for NaN)
            // (-2^31 itself is fine: |x| == 2^31 with x negative.)
            a.fcmeq_v(true, false, V1, x, V3);
            a.fneg_v(true, false, V3, V3);
            a.fcmeq_v(true, false, V3, x, V3);
            a.orr_v(true, V4, V4, V3);
            a.movz(false, T0, 0x8000, 1);
            a.dup_gen(true, 2, V3, T0);
            a.bif_v(true, V2, V3, V4);
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vcvtsi2s(&mut self, i: &Instruction) -> R<()> {
        let dbl = i.mnemonic() == Mnemonic::Vcvtsi2sd;
        let a = self.vsrc(i, 1, 0, V0)?;
        let d = Self::vreg(i, 0)?;
        let x64 = super::Lifter::op_bits(i, 2) == 64;
        let ad = self.mem_addr_if_any(i)?;
        let s = self.read(i, 2, ad, T0)?;
        if a != d {
            self.a.mov_v(d, a);
        }
        self.a.scvtf_s(dbl, x64, d, s);
        self.clear_upper(i);
        Ok(())
    }

    /// cvt(t)ss2si: out of range or NaN gives the integer indefinite (the sign bit alone).
    fn vcvts2si(&mut self, i: &Instruction) -> R<()> {
        let dbl = matches!(i.mnemonic(), Mnemonic::Vcvttsd2si | Mnemonic::Vcvtsd2si);
        let trunc = matches!(i.mnemonic(), Mnemonic::Vcvttss2si | Mnemonic::Vcvttsd2si);
        let g = super::gpr(i.op_register(0)).unwrap();
        let x64 = g.bits == 64;
        let x = self.vsrc(i, 1, 0, V0)?;
        let src = if trunc {
            x
        } else {
            self.a.frint_s(dbl, 5, V1, x);
            V1
        };
        self.a.fcvtzs_s(dbl, x64, T0, src);
        // In range: -2^(n-1) <= x < 2^(n-1), by the truncated value's round trip: converting
        // back gives the same value unless it saturated (or x was NaN).
        let saved = self.save_nzcv(flag::ARITH);
        self.a.frint_s(dbl, 3, V2, src);
        self.a.scvtf_s(dbl, x64, V3, T0);
        self.a.fcmp_s(dbl, V2, V3);
        self.a.mov_imm(x64, T1, if x64 { 1 << 63 } else { 1 << 31 });
        self.a.csel(x64, g.host, T0, T1, Cond::Eq);
        self.restore_nzcv(saved, flag::ARITH);
        Ok(())
    }

    fn vcvtps2pd(&mut self, i: &Instruction) -> R<()> {
        let x = self.vsrc(i, 1, 0, V0)?;
        if Self::wide(i) {
            self.a.fcvtl(true, V2, x);
            self.a.str_q(V2, host::CPU, Self::hi_off(vnum(i.op_register(0)).unwrap()) as u32);
        }
        let d = Self::vreg(i, 0)?;
        self.a.fcvtl(false, d, x);
        self.clear_upper(i);
        Ok(())
    }

    fn vcvtpd2ps(&mut self, i: &Instruction) -> R<()> {
        let wide_src = i.op_kind(1) == OpKind::Register && i.op_register(1).is_ymm() || i.memory_size().size() == 32;
        let x = self.vsrc(i, 1, 0, V0)?;
        self.a.fcvtn(false, V2, x);
        if wide_src {
            let y = self.vsrc(i, 1, 1, V1)?;
            self.a.fcvtn(true, V2, y);
        }
        let d = Self::vreg(i, 0)?;
        self.a.mov_v(d, V2);
        self.clear_upper(i);
        Ok(())
    }

    fn vbroadcast(&mut self, i: &Instruction) -> R<()> {
        let size = match i.mnemonic() {
            Mnemonic::Vbroadcastss | Mnemonic::Vpbroadcastd => 2,
            Mnemonic::Vbroadcastsd | Mnemonic::Vpbroadcastq => 3,
            Mnemonic::Vpbroadcastw => 1,
            _ => 0,
        };
        let d = Self::vreg(i, 0)?;
        match i.op_kind(1) {
            OpKind::Memory => {
                let r = self.addr_reg(i)?;
                self.a.ld1r(true, size, d, r);
            }
            _ => {
                let s = Self::vreg(i, 1)?;
                self.a.dup_elem(true, size, d, s, 0);
            }
        }
        if Self::wide(i) {
            self.a.str_q(d, host::CPU, Self::hi_off(vnum(i.op_register(0)).unwrap()) as u32);
        }
        self.clear_upper(i);
        Ok(())
    }

    /// Words of `x` by a 2-bit-per-lane selector into `d` (d != x).
    fn select4(&mut self, d: u32, x: u32, y: u32, imm: u32) {
        // Lanes 0, 1 from x; 2, 3 from y (vshufps; vpermilps passes x twice).
        for k in 0..4 {
            let src = if k < 2 { x } else { y };
            self.a.ins_elem(2, d, k, src, (imm >> (2 * k)) & 3);
        }
    }

    fn vpermil_imm(&mut self, i: &Instruction) -> R<()> {
        if i.op_kind(2) == OpKind::Register || i.op_kind(2) == OpKind::Memory {
            return unsupported(i, "vpermilps by vector");
        }
        let imm = i.immediate(2) as u32;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            if imm == 0 {
                self.a.dup_elem(true, 2, V2, x, 0);
            } else {
                self.select4(V2, x, x, imm);
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vshufps(&mut self, i: &Instruction) -> R<()> {
        let imm = i.immediate(3) as u32;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            self.select4(V2, x, y, imm);
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    /// Blend by immediate: element k from src2 where bit k is set (elements of `size`).
    fn vblend_imm(&mut self, i: &Instruction, size: u32) -> R<()> {
        let imm = i.immediate(3) as u32;
        let per = 16 >> size;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            self.a.mov_v(V2, x);
            // vpblendw's 8 bits apply to each half; the others' bits continue upward.
            let bits = if size == 1 { imm } else { imm >> (h * per) };
            for k in 0..per {
                if bits >> k & 1 != 0 {
                    self.a.ins_elem(size, V2, k, y, k);
                }
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    /// Blend by the sign bits of the fourth operand's elements.
    fn vblendv(&mut self, i: &Instruction) -> R<()> {
        let size = match i.mnemonic() {
            Mnemonic::Vblendvps => 2,
            Mnemonic::Vblendvpd => 3,
            _ => 0,
        };
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            let m = self.vsrc(i, 3, h, V2)?;
            self.a.cmlt0_v(true, size, V3, m);
            self.a.bsl_v(true, V3, y, x);
            self.vdst(i, h, V3)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vinsertps(&mut self, i: &Instruction) -> R<()> {
        let imm = i.immediate(3) as u32;
        let (cs, cd, zm) = ((imm >> 6) & 3, (imm >> 4) & 3, imm & 15);
        let x = self.vsrc(i, 1, 0, V0)?;
        self.a.mov_v(V2, x);
        match i.op_kind(2) {
            OpKind::Memory => {
                let r = self.addr_reg(i)?;
                self.a.ld1_lane(2, V2, cd, r);
            }
            _ => {
                let y = self.vsrc(i, 2, 0, V1)?;
                self.a.ins_elem(2, V2, cd, y, cs);
            }
        }
        for k in 0..4 {
            if zm >> k & 1 != 0 {
                self.a.ins_gen(2, V2, k, ZR);
            }
        }
        let d = Self::vreg(i, 0)?;
        self.a.mov_v(d, V2);
        self.clear_upper(i);
        Ok(())
    }

    /// Element `imm` of an xmm (elements of `size`) to a general register or memory.
    fn vextract(&mut self, i: &Instruction, size: u32) -> R<()> {
        let n = 16 >> size;
        let idx = (i.immediate(2) as u32) & (n - 1);
        let x = self.vsrc(i, 1, 0, V0)?;
        match i.op_kind(0) {
            OpKind::Memory => {
                let r = self.addr_reg(i)?;
                self.a.st1_lane(size, x, idx, r);
            }
            _ => {
                let g = super::gpr(i.op_register(0)).unwrap();
                // (umov zero-extends into the whole register, as x86 does.)
                self.a.umov(size, g.host, x, idx);
            }
        }
        Ok(())
    }

    fn vpinsr(&mut self, i: &Instruction, size: u32) -> R<()> {
        let n = 16 >> size;
        let idx = (i.immediate(3) as u32) & (n - 1);
        let x = self.vsrc(i, 1, 0, V0)?;
        self.a.mov_v(V2, x);
        match i.op_kind(2) {
            OpKind::Memory => {
                let r = self.addr_reg(i)?;
                self.a.ld1_lane(size, V2, idx, r);
            }
            _ => {
                let g = super::gpr(i.op_register(2)).unwrap();
                self.a.ins_gen(size, V2, idx, g.host);
            }
        }
        let d = Self::vreg(i, 0)?;
        self.a.mov_v(d, V2);
        self.clear_upper(i);
        Ok(())
    }

    fn vpshufb(&mut self, i: &Instruction) -> R<()> {
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let m = self.vsrc(i, 2, h, V1)?;
            // Index bit 7 zeroes the byte; bits 4-6 are ignored: keep 7 and 0-3, so that a set
            // bit 7 makes the index out of tbl's range.
            self.a.movz(false, T0, 0x8f, 0);
            self.a.dup_gen(true, 0, V3, T0);
            self.a.and_v(true, V3, m, V3);
            self.a.tbl(true, 1, V2, x, V3);
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vmovddup(&mut self, i: &Instruction) -> R<()> {
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            match i.op_kind(1) {
                OpKind::Memory if !Self::wide(i) => {
                    let r = self.addr_reg(i)?;
                    self.a.ld1r(true, 3, V2, r);
                }
                _ => {
                    let x = self.vsrc(i, 1, h, V0)?;
                    self.a.dup_elem(true, 3, V2, x, 0);
                }
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    /// vmovlps/vmovhps (and the pd forms): the low or high 64 bits to or from memory.
    fn vmovlh(&mut self, i: &Instruction, half: u32) -> R<()> {
        if i.op_kind(0) == OpKind::Memory {
            let x = self.vsrc(i, 1, 0, V0)?;
            let r = self.addr_reg(i)?;
            self.a.st1_lane(3, x, half, r);
            return Ok(());
        }
        // dest = src1 with element `half` loaded.
        let x = self.vsrc(i, 1, 0, V0)?;
        self.a.mov_v(V2, x);
        let r = self.addr_reg(i)?;
        self.a.ld1_lane(3, V2, half, r);
        let d = Self::vreg(i, 0)?;
        self.a.mov_v(d, V2);
        self.clear_upper(i);
        Ok(())
    }

    /// The sign bits of the elements into a general register.
    fn vmovmsk(&mut self, i: &Instruction, size: u32) -> R<()> {
        let g = super::gpr(i.op_register(0)).unwrap();
        let halves = if Self::wide(i) { 2 } else { 1 };
        let per = 16 >> size;
        self.a.movz(false, T2, 0, 0);
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            for k in 0..per {
                // (Element k's top bit.)
                self.a.umov(size, T0, x, k);
                self.a.lsr_imm(size == 3, T0, T0, (8 << size) - 1);
                self.a.orr_sh(false, T2, T2, T0, crate::a64::Shift::Lsl, k + h * per);
            }
        }
        self.a.mov(true, g.host, T2);
        Ok(())
    }

    /// vdpps: the products where imm's high nibble is set, summed as x86 does ((p0 + p1) +
    /// (p2 + p3)), into the lanes where the low nibble is set.
    fn vdpps(&mut self, i: &Instruction) -> R<()> {
        let imm = i.immediate(3) as u32;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            self.a.fmul_v(true, false, V2, x, y);
            for k in 0..4 {
                if imm >> (4 + k) & 1 == 0 {
                    self.a.ins_gen(2, V2, k, ZR);
                }
            }
            self.a.faddp_v(true, false, V2, V2, V2);
            self.a.faddp_v(true, false, V2, V2, V2);
            self.a.dup_elem(true, 2, V2, V2, 0);
            for k in 0..4 {
                if imm >> k & 1 == 0 {
                    self.a.ins_gen(2, V2, k, ZR);
                }
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    /// Shifts of every element by an immediate or by the count in an xmm's low 64 bits.
    fn vshift(&mut self, i: &Instruction) -> R<()> {
        let s = format!("{:?}", i.mnemonic());
        let size = match s.chars().last().unwrap() {
            'w' => 1,
            'd' => 2,
            _ => 3,
        };
        let esize = 8u32 << size;
        let left = s.starts_with("Vpsll");
        let arith = s.starts_with("Vpsra");
        let halves = if Self::wide(i) { 2 } else { 1 };
        let imm = !matches!(i.op_kind(2), OpKind::Register | OpKind::Memory);
        if !imm {
            // Count: the low 64 bits, saturated at esize (beyond, logical shifts give 0 and
            // arithmetic ones the sign), negated for right shifts, as each element's count.
            let c = self.vsrc(i, 2, 0, V1)?;
            self.a.fmov_from_v(true, T0, c);
            self.a.mov_imm(true, T1, esize as u64);
            let saved = self.save_nzcv(flag::ARITH);
            self.a.cmp(true, T0, T1);
            self.a.csel(true, T0, T0, T1, Cond::Lo);
            self.restore_nzcv(saved, flag::ARITH);
            if !left {
                self.a.neg(true, T0, T0);
            }
            self.a.dup_gen(true, size, V4, T0);
        }
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            if imm {
                let n = i.immediate(2) as u32;
                match (left, arith) {
                    _ if n >= esize && !arith => self.a.zero_v(V2),
                    (true, _) => self.a.shl_v(true, size, V2, x, n),
                    (false, false) => self.a.ushr_v(true, size, V2, x, n),
                    (false, true) => self.a.sshr_v(true, size, V2, x, n.min(esize - 1).max(1)),
                }
                if arith && n == 0 {
                    self.a.mov_v(V2, x);
                }
            } else if arith {
                self.a.sshl_v(true, size, V2, x, V4);
            } else {
                self.a.ushl_v(true, size, V2, x, V4);
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vbyteshift(&mut self, i: &Instruction) -> R<()> {
        let n = (i.immediate(2) as u32).min(16);
        let right = i.mnemonic() == Mnemonic::Vpsrldq;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            if n == 16 {
                self.a.zero_v(V2);
            } else if n == 0 {
                self.a.mov_v(V2, x);
            } else {
                self.a.zero_v(V3);
                if right {
                    self.a.ext(true, V2, x, V3, n);
                } else {
                    self.a.ext(true, V2, V3, x, 16 - n);
                }
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vpalignr(&mut self, i: &Instruction) -> R<()> {
        let n = i.immediate(3) as u32;
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            // (x:y) >> n bytes.
            if n >= 32 {
                self.a.zero_v(V2);
            } else if n >= 16 {
                self.a.zero_v(V3);
                self.a.ext(true, V2, x, V3, n - 16);
            } else {
                self.a.ext(true, V2, y, x, n);
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vpmovx(&mut self, i: &Instruction) -> R<()> {
        let s = format!("{:?}", i.mnemonic());
        let signed = s.starts_with("Vpmovsx");
        let from = match &s[7..8] {
            "b" => 0,
            "w" => 1,
            _ => 2,
        };
        let to = match &s[8..9] {
            "w" => 1,
            "d" => 2,
            _ => 3,
        };
        let steps = to - from;
        let wide = Self::wide(i);
        // The source: the low 16 >> steps bytes (or twice that for ymm).
        let x = self.vsrc(i, 1, 0, V0)?;
        let widen = |a: &mut crate::a64::Asm, hi: bool, d: u32, n: u32, size: u32| {
            if signed { a.sshll(hi, size, d, n, 0) } else { a.ushll(hi, size, d, n, 0) }
        };
        // Low result: widen the low part `steps` times.
        self.a.mov_v(V2, x);
        for k in 0..steps {
            widen(self.a, false, V2, V2, from + k);
        }
        if wide {
            // High result: the next 16 >> steps bytes of the source, widened.
            let shift = 16 >> steps;
            self.a.ext(true, V3, x, x, shift);
            for k in 0..steps {
                widen(self.a, false, V3, V3, from + k);
            }
            self.a.str_q(V3, host::CPU, Self::hi_off(vnum(i.op_register(0)).unwrap()) as u32);
        }
        let d = Self::vreg(i, 0)?;
        self.a.mov_v(d, V2);
        self.clear_upper(i);
        Ok(())
    }

    /// Packs with saturation: elements of `size` (2 dwords, 1 words) of src1 then src2,
    /// narrowed signed (`unsigned_` 0) or to unsigned (1).
    fn vpack(&mut self, i: &Instruction, size: u32, unsigned_: u32) -> R<()> {
        let halves = if Self::wide(i) { 2 } else { 1 };
        for h in 0..halves {
            let x = self.vsrc(i, 1, h, V0)?;
            let y = self.vsrc(i, 2, h, V1)?;
            if unsigned_ == 1 {
                self.a.sqxtun(false, size, V2, x);
                self.a.sqxtun(true, size, V2, y);
            } else {
                self.a.sqxtn(false, size, V2, x);
                self.a.sqxtn(true, size, V2, y);
            }
            self.vdst(i, h, V2)?;
        }
        self.clear_upper(i);
        Ok(())
    }

    fn vextract128(&mut self, i: &Instruction) -> R<()> {
        let half = (i.immediate(2) & 1) as u32;
        let x = self.vsrc(i, 1, half, V0)?;
        match i.op_kind(0) {
            OpKind::Memory => {
                let ad = self.addr(i)?;
                self.vstore(ad, x, 16, 0);
            }
            _ => {
                let d = Self::vreg(i, 0)?;
                self.a.mov_v(d, x);
                self.clear_upper(i);
            }
        }
        Ok(())
    }

    fn vinsert128(&mut self, i: &Instruction) -> R<()> {
        let half = (i.immediate(3) & 1) as u32;
        let dn = vnum(i.op_register(0)).unwrap();
        // dest = src1, then half `half` from src2.
        let lo = self.vsrc(i, 1, 0, V0)?;
        let hi = self.vsrc(i, 1, 1, V1)?;
        let y = self.vsrc(i, 2, 0, V2)?;
        let (lo, hi) = if half == 0 { (y, hi) } else { (lo, y) };
        self.a.str_q(hi, host::CPU, Self::hi_off(dn) as u32);
        self.a.mov_v(host::xmm(dn), lo);
        Ok(())
    }

    fn vbroadcast128(&mut self, i: &Instruction) -> R<()> {
        let x = self.vsrc(i, 1, 0, V0)?;
        let dn = vnum(i.op_register(0)).unwrap();
        self.a.str_q(x, host::CPU, Self::hi_off(dn) as u32);
        self.a.mov_v(host::xmm(dn), x);
        Ok(())
    }

    /// vptest/vtestps/vtestpd: ZF = (a & b) == 0, CF = (!a & b) == 0 (over the whole register,
    /// or the elements' sign bits for vtest); the other flags cleared.
    fn vptest(&mut self, i: &Instruction) -> R<()> {
        let size = match i.mnemonic() {
            Mnemonic::Vtestps => Some(2),
            Mnemonic::Vtestpd => Some(3),
            _ => None,
        };
        let halves = if Self::wide(i) { 2 } else { 1 };
        self.a.zero_v(V3);
        self.a.zero_v(V4);
        for h in 0..halves {
            let x = self.vsrc(i, 0, h, V0)?;
            let y = self.vsrc(i, 1, h, V1)?;
            self.a.and_v(true, V2, x, y);
            self.a.orr_v(true, V3, V3, V2);
            self.a.bic_v(true, V2, y, x);
            self.a.orr_v(true, V4, V4, V2);
        }
        if let Some(sz) = size {
            // Only the sign bits count.
            self.a.cmlt0_v(true, sz, V3, V3);
            self.a.cmlt0_v(true, sz, V4, V4);
        }
        // T0 = any bit of a & b; T1 = any of !a & b.
        self.a.umaxv(true, 0, V3, V3);
        self.a.umov(0, T0, V3, 0);
        self.a.umaxv(true, 0, V4, V4);
        self.a.umov(0, T1, V4, 0);
        // NZCV: Z = (T0 == 0), C = !CF = (T1 != 0), N = V = 0.
        self.a.cmp(false, T0, ZR);
        self.a.cset(false, T2, Cond::Eq);
        self.a.cmp(false, T1, ZR);
        self.a.cset(false, T3, Cond::Ne);
        self.a.lsl_imm(false, T2, T2, 2);
        self.a.orr_sh(false, T2, T2, T3, crate::a64::Shift::Lsl, 1);
        self.a.rmif(T2, 0, 15);
        if self.live(flag::PF) || self.live(flag::AF) {
            self.a.bfi(true, host::PFAF, ZR, 2, 3);
        }
        Ok(())
    }
}

fn fits_v(bytes: u32, off: i64) -> bool {
    let scale = bytes.trailing_zeros();
    (off >= 0 && off % bytes as i64 == 0 && (off >> scale) < 4096) || (-256..256).contains(&off)
}

#[allow(dead_code)]
const _UNUSED: (u32, u32) = (VP, T3);
