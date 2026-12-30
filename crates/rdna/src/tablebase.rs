//! What the offsets into a table of T#s count from (`Plan::table_bases`).
//!
//! An engine that writes each frame's descriptors into a ring reads them at `base + k`: the base
//! is a word of the draw's constants, `k` a small number only the running program knows. The
//! offsets a program was seen to read then name nothing a frame later, unless they are kept as
//! what follows the base (the runtime's `tablelearn`). Assassin's Creed Black Flag's sea: the
//! pass that picks its triangles found its map of water in one frame of six.
//!
//! A hint only: a base left out, or a wrong one, costs entries learned again, never a texture
//! read in another's place (the shader compares whole offsets).

use crate::analysis::{BinOp, Expr, Plan, Prov, ResKind, Shared};
use crate::{Enc, Ext, Inst, OP_LITERAL, OP_VGPR0};

/// Instructions looked at for one table: sums are a few long.
const STEPS: u32 = 32;

/// By s_buffer_load pc of an image table: the part of its offset, in bytes, known when the draw is
/// prepared, where there is one and it is no constant.
pub fn table_bases(plan: &Plan, code: &[Inst]) -> crate::HashMap<u32, Prov> {
    let tables = plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable && !r.written && r.dwords.len() == 4 && r.layout.count.is_none()).filter_map(|r| r.table);
    tables
        .filter_map(|pc| {
            let at = code.iter().position(|i| i.pc == pc && i.base_name().is_some_and(|n| n.starts_with("s_buffer_load")))?;
            let mut walk = Walk { plan, code, terms: Vec::new(), steps: STEPS };
            walk.of(code[at].smem_soffset(), at, 0);
            walk.sum().map(|p| (pc, p))
        })
        .collect()
}

struct Walk<'a> {
    plan: &'a Plan,
    code: &'a [Inst],
    /// Known values that the offset is a sum of, each with the bits it is shifted up by.
    terms: Vec<(Prov, u32)>,
    steps: u32,
}

impl Walk<'_> {
    /// Adds what is known of operand `r` as the instruction at `at` reads it, shifted by `by`:
    /// from the nearest instruction before it that writes the register.
    fn of(&mut self, r: u16, at: usize, by: u32) {
        let vector = r >= OP_VGPR0;
        if self.steps == 0 || by > 31 || !vector && r >= crate::OP_EXEC_LO {
            return;
        }
        self.steps -= 1;
        let writes = |i: &Inst| if vector { crate::analysis::written_vgprs(i).contains(&(r - OP_VGPR0)) } else { crate::pcflow::writes_sgpr(i, r) };
        let Some(d) = self.code[..at].iter().rposition(writes) else { return };
        let ins = &self.code[d];
        let name = ins.base_name().unwrap_or("");
        // (A register the compiler kept in a lane of a VGPR for want of SGPRs: Black Flag's ground
        // shading, a pass that reads its maps at one base.)
        if name.starts_with("v_readlane_b32") {
            let (from, lane) = (ins.src(0), ins.src(1));
            let kept = |i: &Inst| i.base_name().is_some_and(|n| n.starts_with("v_writelane_b32")) && i.vdst() + OP_VGPR0 == from && i.src(1) == lane;
            if let Some(w) = self.code[..d].iter().rposition(kept).filter(|_| from >= OP_VGPR0 && (128..=191).contains(&lane)) {
                self.of(self.code[w].src(0), w, by);
            }
            return;
        }
        if vector || name == "v_readfirstlane_b32" {
            if ins.ext != Ext::None || !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) {
                return;
            }
            let s = |k| ins.src(k);
            match name {
                "v_readfirstlane_b32" | "v_mov_b32" => self.of(s(0), d, by),
                "v_add_u32" | "v_add_nc_u32" => self.all(&[s(0), s(1)], d, by),
                "v_add3_u32" => self.all(&[s(0), s(1), s(2)], d, by),
                "v_lshlrev_b32" => self.shifted(s(1), s(0), d, by),
                "v_lshl_add_u32" => {
                    self.shifted(s(0), s(1), d, by);
                    self.of(s(2), d, by);
                }
                "v_add_lshl_u32" => {
                    self.shifted(s(0), s(2), d, by);
                    self.shifted(s(1), s(2), d, by);
                }
                _ => {}
            }
            return;
        }
        let (a, b) = (ins.ssrc0(), ins.ssrc1());
        match (ins.enc, name) {
            (Enc::Sop1, "s_mov_b32") => self.of(a, d, by),
            (Enc::Sop2, "s_add_u32" | "s_add_i32") => self.all(&[a, b], d, by),
            (Enc::Sopk, "s_addk_i32") => self.of(r, d, by),
            (Enc::Sop2, "s_lshl_b32") => self.shifted(a, b, d, by),
            (Enc::Sop2, "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32") => {
                self.of(a, d, by + (name.as_bytes()[6] - b'0') as u32);
                self.of(b, d, by);
            }
            (Enc::Smem, _) => {
                let word = self.plan.buffer_words.get(&ins.pc).and_then(|w| w.get((r - ins.sdst()) as usize));
                if let Some(p @ Prov::Mem(..)) = word {
                    self.terms.push((p.clone(), by));
                }
            }
            _ => {}
        }
    }

    fn all(&mut self, of: &[u16], at: usize, by: u32) {
        of.iter().for_each(|&r| self.of(r, at, by));
    }

    /// `r` shifted up by the constant operand `k`.
    fn shifted(&mut self, r: u16, k: u16, at: usize, by: u32) {
        let k = match k {
            128..=159 => k as u32 - 128,
            OP_LITERAL => self.code[at].lit.unwrap_or(32),
            _ => return,
        };
        self.of(r, at, by.saturating_add(k));
    }

    fn sum(self) -> Option<Prov> {
        let one = |(p, by): (Prov, u32)| match by {
            0 => Expr::Leaf(p),
            by => Expr::Bin(BinOp::Shl, Shared::new(Expr::Leaf(p)), Shared::new(Expr::Leaf(Prov::Const(by)))),
        };
        let e = self.terms.into_iter().map(one).reduce(|a, b| Expr::Bin(BinOp::Add, Shared::new(a), Shared::new(b)))?;
        Some(Prov::Expr(Shared::new(e)))
    }
}

#[cfg(test)]
mod tests {
    use crate::analysis::{BinOp, Expr, Prov, Ptr};

    /// The way Black Flag's sea reads its map: the base from the constants, 8, and two numbers
    /// only the lanes know, scaled to T#s after v_readfirstlane_b32.
    #[test]
    fn a_ring_of_descriptors_has_its_base() {
        // s_buffer_load_dword s48, s[0:1], 0x10; v_add3_u32 v14, s48, 8, v13; v_lshl_add_u32 v26, v15, 1, v14;
        // v_readfirstlane_b32 vcc_lo, v26; s_lshl_b32 vcc_lo, vcc_lo, 5; s_buffer_load_dwordx8 s[24:31], s[4:7], vcc_lo;
        // image_load v8, [v38], s[24:31] dmask:0x7; s_endpgm
        let words = |own: u32| [0xf420_0c00, 0xfa00_0010, 0xd76d_000e, own, 0xd746_001a, 0x0439_030f, 0x7ed4_051a, 0x8f6a_856a, 0xf42c_0602, 0xd400_0000, 0xf000_0708, 0x0006_0826, 0xbf81_0000];
        let of = |w: &[u32]| crate::analysis::analyze(&crate::decode_program(w).unwrap(), 8, 0);
        let plan = of(&words(0x0435_1030));
        let table = plan.resources.iter().find_map(|r| r.table).expect("a table");
        let Some(Prov::Expr(e)) = plan.table_bases.get(&table) else { panic!("{:?}", plan.table_bases) };
        let Expr::Bin(BinOp::Shl, word, by) = &**e else { panic!("{e:?}") };
        assert!(matches!(&**word, Expr::Leaf(Prov::Mem(Ptr::Pair(0, 1, _), 0x10))), "{word:?}");
        assert!(matches!(&**by, Expr::Leaf(Prov::Const(5))));
        // (With v12 in the constant's place nothing is known.)
        assert!(of(&words(0x0435_110c)).table_bases.is_empty());
    }

    /// The way Black Flag's ground shading reads its maps: the base kept in a lane of a VGPR
    /// between its load and its use.
    #[test]
    fn a_base_kept_in_a_lane_is_found() {
        // s_buffer_load_dword s48, s[0:1], 0x10; v_writelane_b32 v33, s48, LANE; s_mov_b32 s48, 0;
        // v_readlane_b32 s9, v33, 2; v_add3_u32 v14, s9, 8, v13; v_readfirstlane_b32 vcc_lo, v14;
        // s_lshl_b32 vcc_lo, vcc_lo, 5; s_buffer_load_dwordx8 s[24:31], s[4:7], vcc_lo; image_load v8, [v38], s[24:31]; s_endpgm
        let words = |lane: u32| [0xf420_0c00, 0xfa00_0010, 0xd761_0021, (128 + lane) << 9 | 48, 0xbeb0_0380, 0xd760_0009, 130 << 9 | 0x121, 0xd76d_000e, 0x0435_1009, 0x7ed4_050e, 0x8f6a_856a, 0xf42c_0602, 0xd400_0000, 0xf000_0708, 0x0006_0826, 0xbf81_0000];
        let of = |w: &[u32]| {
            let code = crate::decode_program(w).unwrap();
            assert_eq!((code[1].base_name(), code[3].base_name()), (Some("v_writelane_b32"), Some("v_readlane_b32")));
            crate::analysis::analyze(&code, 8, 0)
        };
        let plan = of(&words(2));
        assert_eq!(plan.table_bases.len(), 1);
        assert!(format!("{:?}", plan.table_bases).contains("Mem(Pair(0, 1, 0), 16)"), "{:?}", plan.table_bases);
        assert!(of(&words(3)).table_bases.is_empty(), "another lane");
    }
}
