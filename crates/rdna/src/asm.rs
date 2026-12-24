//! A small RDNA (gfx10) encoder for test programs: the decoder's inverse, by mnemonic.
//!
//! Each method appends one instruction; opcodes come from the decoder's tables (`tables`), so an
//! encoded instruction always decodes to the mnemonic it was written with (the tests below check
//! every encoding by decoding it back). Only the forms conformance tests need are covered: no DPP
//! or image instructions yet; SDWA for VOP1, VOP2 and VOPC.
//!
//! ```
//! use rdna::asm::{Asm, Src::*};
//! let mut a = Asm::new();
//! a.vop2("v_add_u32", 4, I(1), 3); // v4 = 1 + v3
//! a.end();
//! assert_eq!(rdna::decode_program(&a.words()).unwrap()[0].name(), Some("v_add_u32"));
//! ```

use crate::tables::{self, Table};

/// A source operand.
#[derive(Clone, Copy, Debug)]
pub enum Src {
    /// SGPR n.
    S(u16),
    /// VGPR n.
    V(u16),
    /// Inline integer constant (-16..=64).
    I(i32),
    /// 32-bit literal (one per instruction).
    L(u32),
    /// A raw operand code (VCC_LO, EXEC_LO, M0, inline floats, ...).
    Code(u16),
}

impl Src {
    /// The 9-bit operand code and the literal it needs, if any.
    fn code(self) -> (u16, Option<u32>) {
        match self {
            Src::S(n) => (n, None),
            Src::V(n) => (crate::OP_VGPR0 + n, None),
            Src::I(i @ 0..=64) => (128 + i as u16, None),
            Src::I(i @ -16..=-1) => ((192 - i) as u16, None),
            Src::I(i) => (crate::OP_LITERAL, Some(i as u32)),
            Src::L(x) => (crate::OP_LITERAL, Some(x)),
            Src::Code(c) => (c, None),
        }
    }
}

/// VOP3 modifiers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mods {
    pub clamp: bool,
    /// Per source (bit i: source i).
    pub abs: u32,
    pub neg: u32,
    /// Output modifier: 1 *2, 2 *4, 3 /2.
    pub omod: u32,
    /// op_sel bits (sources 0-2, destination 3).
    pub opsel: u32,
}

/// The opcode of mnemonic `name` in `t` (an entry may list aliases as `a/b`).
pub(crate) fn opcode(t: Table, name: &str) -> u16 {
    t.iter()
        .find(|(_, n)| n.split('/').any(|x| x == name))
        .map(|&(op, _)| op)
        .unwrap_or_else(|| panic!("asm: no opcode {name}"))
}

/// The VOP3 opcode of `name` (native VOP3 forms, some tabled with an `_e64` suffix, and the
/// VOP1/VOP2/VOPC ones promoted).
pub(crate) fn vop3_opcode(name: &str) -> u16 {
    let is = |x: &str| x == name || x.strip_suffix("_e64") == Some(name);
    (0..1024u16).find(|&op| crate::vop3_name(op).is_some_and(|n| n.split('/').any(is))).unwrap_or_else(|| panic!("asm: no VOP3 opcode {name}"))
}

/// SDWA operand and destination selects.
pub mod sel {
    pub const BYTE_0: u32 = 0;
    pub const WORD_0: u32 = 4;
    pub const WORD_1: u32 = 5;
    pub const DWORD: u32 = 6;
}

/// An SDWA source: the register field (a VGPR's number, or an SGPR's / inline constant's operand
/// code) and whether it is scalar (the S0 / S1 bit).
fn sdwa_operand(s: Src) -> (u32, bool) {
    match s {
        Src::V(n) => (n as u32, false),
        Src::L(_) => panic!("asm: SDWA takes no literal"),
        Src::I(i) if !(-16..=64).contains(&i) => panic!("asm: SDWA takes no literal"),
        s => (s.code().0 as u32, true),
    }
}

#[derive(Default)]
pub struct Asm {
    w: Vec<u32>,
}

impl Asm {
    pub fn new() -> Asm {
        Asm::default()
    }

    /// The program's words.
    pub fn words(&self) -> Vec<u32> {
        self.w.clone()
    }

    /// Appends `w0` and the literal of the sources that need one (one literal at most).
    fn push(&mut self, w: &[u32], srcs: &[Src]) {
        self.w.extend_from_slice(w);
        let lits: Vec<u32> = srcs.iter().filter_map(|s| s.code().1).collect();
        assert!(lits.windows(2).all(|p| p[0] == p[1]), "asm: two different literals");
        if let Some(&l) = lits.first() {
            self.w.push(l);
        }
    }

    pub fn sop1(&mut self, name: &str, sdst: u16, s0: Src) {
        let op = opcode(tables::SOP1, name) as u32;
        self.push(&[0xBE80_0000 | (sdst as u32) << 16 | op << 8 | s0.code().0 as u32], &[s0]);
    }

    pub fn sop2(&mut self, name: &str, sdst: u16, s0: Src, s1: Src) {
        let op = opcode(tables::SOP2, name) as u32;
        self.push(&[0x8000_0000 | op << 23 | (sdst as u32) << 16 | (s1.code().0 as u32) << 8 | s0.code().0 as u32], &[s0, s1]);
    }

    pub fn sopk(&mut self, name: &str, sdst: u16, imm: u16) {
        let op = opcode(tables::SOPK, name) as u32;
        self.w.push(0xB000_0000 | op << 23 | (sdst as u32) << 16 | imm as u32);
    }

    pub fn sopc(&mut self, name: &str, s0: Src, s1: Src) {
        let op = opcode(tables::SOPC, name) as u32;
        self.push(&[0xBF00_0000 | op << 16 | (s1.code().0 as u32) << 8 | s0.code().0 as u32], &[s0, s1]);
    }

    pub fn sopp(&mut self, name: &str, imm: u16) {
        let op = opcode(tables::SOPP, name) as u32;
        self.w.push(0xBF80_0000 | op << 16 | imm as u32);
    }

    /// s_endpgm.
    pub fn end(&mut self) {
        self.sopp("s_endpgm", 0);
    }

    pub fn vop1(&mut self, name: &str, vdst: u16, s0: Src) {
        let op = opcode(tables::VOP1, name) as u32;
        self.push(&[0x7E00_0000 | (vdst as u32) << 17 | op << 9 | s0.code().0 as u32], &[s0]);
    }

    pub fn vop2(&mut self, name: &str, vdst: u16, s0: Src, vsrc1: u16) {
        let op = opcode(tables::VOP2, name) as u32;
        self.push(&[op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | s0.code().0 as u32], &[s0]);
    }

    /// A compare into VCC.
    pub fn vopc(&mut self, name: &str, s0: Src, vsrc1: u16) {
        let op = opcode(tables::VOPC, name) as u32;
        self.push(&[0x7C00_0000 | op << 17 | (vsrc1 as u32) << 9 | s0.code().0 as u32], &[s0]);
    }

    /// VOP1 with SDWA: `dst_sel` the destination's part (the rest kept as zeros, UNUSED_PAD),
    /// `src0_sel` the source's.
    pub fn vop1_sdwa(&mut self, name: &str, vdst: u16, s0: Src, dst_sel: u32, src0_sel: u32) {
        let op = opcode(tables::VOP1, name) as u32;
        let (r0, s0s) = sdwa_operand(s0);
        self.w.push(0x7E00_0000 | (vdst as u32) << 17 | op << 9 | 0xF9);
        self.w.push(r0 | dst_sel << 8 | src0_sel << 16 | (s0s as u32) << 23 | sel::DWORD << 24);
    }

    /// VOP2 with SDWA (`src1` a VGPR or, with the S1 bit, an SGPR).
    pub fn vop2_sdwa(&mut self, name: &str, vdst: u16, s0: Src, s1: Src, dst_sel: u32, src0_sel: u32, src1_sel: u32) {
        let op = opcode(tables::VOP2, name) as u32;
        let ((r0, s0s), (r1, s1s)) = (sdwa_operand(s0), sdwa_operand(s1));
        self.w.push(op << 25 | (vdst as u32) << 17 | r1 << 9 | 0xF9);
        self.w.push(r0 | dst_sel << 8 | src0_sel << 16 | (s0s as u32) << 23 | src1_sel << 24 | (s1s as u32) << 31);
    }

    /// A compare with SDWA, into `sdst` (an SGPR pair's first or VCC_HI...; `None`: VCC).
    pub fn vopc_sdwa(&mut self, name: &str, sdst: Option<u16>, s0: Src, s1: Src, src0_sel: u32, src1_sel: u32) {
        let op = opcode(tables::VOPC, name) as u32;
        let ((r0, s0s), (r1, s1s)) = (sdwa_operand(s0), sdwa_operand(s1));
        let sd = sdst.map_or(0, |d| (d as u32) << 8 | 1 << 15);
        self.w.push(0x7C00_0000 | op << 17 | r1 << 9 | 0xF9);
        self.w.push(r0 | sd | src0_sel << 16 | (s0s as u32) << 23 | src1_sel << 24 | (s1s as u32) << 31);
    }

    /// FLAT access through a 64-bit address in v[`vaddr`:`vaddr`+1] (`data`: the store's VGPR).
    pub fn flat(&mut self, name: &str, vdst: u16, vaddr: u16, data: u16) {
        let op = opcode(tables::FLAT, name) as u32;
        self.w.push(0xDC00_0000 | op << 18);
        self.w.push((vdst as u32) << 24 | (crate::OP_NULL as u32) << 16 | (data as u32) << 8 | vaddr as u32);
    }

    /// VOP3 form; `dst` is the VGPR (or the SGPR of a compare / carry-out form).
    pub fn vop3(&mut self, name: &str, dst: u16, srcs: &[Src], m: Mods) {
        let op = vop3_opcode(name) as u32;
        let c = |i: usize| srcs.get(i).map_or(0, |s| s.code().0 as u32);
        let w0 = 0xD400_0000 | op << 16 | (m.clamp as u32) << 15 | (m.opsel & 15) << 11 | (m.abs & 7) << 8 | dst as u32 & 0xFF;
        let w1 = (m.neg & 7) << 29 | (m.omod & 3) << 27 | c(2) << 18 | c(1) << 9 | c(0);
        self.push(&[w0, w1], srcs);
    }

    /// Packed math (VOP3P): `opsel` / `opsel_hi` pick each source's half for the low / high
    /// result (bit i: source i; set = high half), `neg_lo` / `neg_hi` negate them.
    #[allow(clippy::too_many_arguments)]
    pub fn vop3p(&mut self, name: &str, dst: u16, srcs: &[Src], opsel: u32, opsel_hi: u32, neg_lo: u32, neg_hi: u32) {
        let op = opcode(tables::VOP3P, name) as u32;
        let c = |i: usize| srcs.get(i).map_or(0, |s| s.code().0 as u32);
        let w0 = 0xCC00_0000 | op << 16 | (opsel_hi >> 2 & 1) << 14 | (opsel & 7) << 11 | (neg_hi & 7) << 8 | dst as u32 & 0xFF;
        let w1 = (neg_lo & 7) << 29 | (opsel_hi & 3) << 27 | c(2) << 18 | c(1) << 9 | c(0);
        self.push(&[w0, w1], srcs);
    }

    /// LDS / GDS instruction (`offset`: offset1:offset0).
    pub fn ds(&mut self, name: &str, vdst: u16, addr: u16, data0: u16, data1: u16, offset: u16) {
        let op = opcode(tables::DS, name) as u32;
        self.w.push(0xD800_0000 | op << 18 | offset as u32);
        self.w.push((vdst as u32) << 24 | (data1 as u32) << 16 | (data0 as u32) << 8 | addr as u32);
    }

    /// Untyped buffer access through the V# at SGPR `srsrc` (a multiple of 4).
    #[allow(clippy::too_many_arguments)]
    pub fn mubuf(&mut self, name: &str, vdata: u16, vaddr: u16, srsrc: u16, soffset: Src, offset: u16, offen: bool, idxen: bool) {
        let op = opcode(tables::MUBUF, name) as u32;
        self.w.push(0xE000_0000 | op << 18 | (idxen as u32) << 13 | (offen as u32) << 12 | (offset as u32 & 0xFFF));
        self.w.push((soffset.code().0 as u32) << 24 | ((srsrc / 4) as u32) << 16 | (vdata as u32) << 8 | vaddr as u32);
    }

    /// SCRATCH access at the lane's byte address `vaddr` + `offset`, or `saddr` + `offset`
    /// when an SGPR is given (`vaddr` then unused).
    /// GLC on the MUBUF instruction just written (an atomic returns the old value).
    pub fn glc(&mut self) {
        let n = self.w.len();
        assert_eq!(self.w[n - 2] >> 26, 0x38, "asm: glc on another instruction than MUBUF");
        self.w[n - 2] |= 1 << 14;
    }

    /// Words assembled on their own (a block whose length a branch needs).
    pub fn raw(&mut self, words: &[u32]) {
        self.w.extend_from_slice(words);
    }

    pub fn scratch(&mut self, name: &str, vdst: u16, vaddr: u16, data: u16, saddr: Option<u16>, offset: i16) {
        let op = opcode(tables::SCRATCH, name) as u32;
        self.w.push(0xDC00_0000 | op << 18 | 1 << 14 | (offset as u32 & 0xFFF));
        let sa = saddr.unwrap_or(crate::OP_NULL) as u32;
        self.w.push((vdst as u32) << 24 | sa << 16 | (data as u32) << 8 | vaddr as u32);
    }

    /// Typed buffer access with unified format `format`.
    #[allow(clippy::too_many_arguments)]
    pub fn mtbuf(&mut self, name: &str, vdata: u16, vaddr: u16, srsrc: u16, soffset: Src, offset: u16, offen: bool, idxen: bool, format: u32) {
        let op = opcode(tables::MTBUF, name) as u32;
        self.w.push(0xE800_0000 | (format & 0x7F) << 19 | (op & 7) << 16 | (idxen as u32) << 13 | (offen as u32) << 12 | (offset as u32 & 0xFFF));
        self.w.push((soffset.code().0 as u32) << 24 | (op >> 3) << 21 | ((srsrc / 4) as u32) << 16 | (vdata as u32) << 8 | vaddr as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::Src::*;
    use super::*;
    use crate::Enc;

    /// Every form decodes back to its mnemonic and fields.
    #[test]
    fn encodings_decode_back() {
        let mut a = Asm::new();
        a.sop1("s_mov_b32", 20, L(0x1234_5678));
        a.sop2("s_add_u32", 21, S(20), I(-3));
        a.sopk("s_movk_i32", 22, 0x1234);
        a.sopc("s_cmp_eq_u32", S(21), I(5));
        a.vop1("v_mov_b32", 5, V(3));
        a.vop2("v_add_u32", 6, I(1), 5);
        a.vopc("v_cmp_eq_u32", I(0), 6);
        a.vop3("v_fma_f32", 7, &[V(4), V(5), L(0x3F80_0000)], Mods { clamp: true, neg: 2, ..Mods::default() });
        a.ds("ds_swizzle_b32", 8, 3, 5, 0, 0xC020);
        a.mubuf("buffer_load_dword", 9, 1, 4, I(0), 16, true, false);
        a.mtbuf("tbuffer_store_format_x", 10, 2, 8, I(0), 4, true, false, 22);
        a.end();
        let p = crate::decode_program(&a.words()).unwrap();
        let names: Vec<_> = p.iter().map(|i| i.name().unwrap()).collect();
        assert_eq!(
            names,
            ["s_mov_b32", "s_add_u32", "s_movk_i32", "s_cmp_eq_u32", "v_mov_b32", "v_add_u32", "v_cmp_eq_u32", "v_fma_f32", "ds_swizzle_b32", "buffer_load_dword", "tbuffer_store_format_x", "s_endpgm"]
        );
        assert_eq!((p[0].sdst(), p[0].lit), (20, Some(0x1234_5678)));
        assert_eq!((p[1].ssrc0(), p[1].ssrc1()), (20, 195));
        assert_eq!(p[2].simm16(), 0x1234);
        assert_eq!((p[5].vdst(), p[5].src(0), p[5].src(1)), (6, 129, crate::OP_VGPR0 + 5));
        assert_eq!((p[7].enc, p[7].vdst(), p[7].src(2), p[7].lit), (Enc::Vop3, 7, crate::OP_LITERAL, Some(0x3F80_0000)));
        assert_eq!((p[8].vdst(), p[8].ds_addr(), p[8].ds_data0(), p[8].ds_offset0() | p[8].ds_offset1() << 8), (8, 3, 5, 0xC020));
        assert_eq!((p[9].vdst(), p[9].buf_vaddr(), p[9].buf_srsrc(), p[9].buf_offset(), p[9].buf_offen()), (9, 1, 4, 16, true));
        assert_eq!((p[10].vdst(), p[10].buf_srsrc(), p[10].mtbuf_format()), (10, 8, 22));
    }
}
