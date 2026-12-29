//! Finite relative destinations with conservative relative sources.
use super::*;

pub(crate) fn analyze(_code: &[Inst]) -> Option<(HashMap<u32, Vec<u32>>, Reads)> { None }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Src::*};

    fn bounded() -> Vec<Inst> {
        let mut a = Asm::new();
        a.sop2("s_min_u32", 10, S(0), I(3));
        a.sop1("s_mov_b32", 11, I(0));
        let head = a.words().len();
        a.sopc("s_cmp_lt_i32", S(11), S(10));
        let skip = a.words().len();
        a.sopp("s_cbranch_scc0", 0);
        a.sop1("s_mov_b32", 124, S(11));
        a.vop1("v_movreld_b32", 250, V(0));
        a.sop2("s_add_i32", 11, S(11), I(1));
        a.sopp("s_branch", (head as i32 - a.words().len() as i32 - 1) as i16 as u16);
        let done = a.words().len();
        a.sop1("s_mov_b32", 124, S(1));
        a.vop1("v_movrels_b32", 40, V(249));
        a.end();
        let mut words = a.words();
        words[skip] |= (done - skip - 1) as u32;
        crate::decode_program(&words).unwrap()
    }

    #[test]
    fn bounded_relative_writes_with_conservative_reads() {
        let code = bounded();
        assert!(super::super::m0_sets(&code).is_none());
        assert!(super::super::read_candidates(&code).is_none());
        let (sets, reads) = analyze(&code).expect("head-tested bounded writes keep their register variables");
        let site = code.iter().find(|i| i.name() == Some("v_movreld_b32")).unwrap().pc;
        assert_eq!(sets[&site], [0, 1, 2]);
        assert!(reads.regs.contains(&252));
    }
}
