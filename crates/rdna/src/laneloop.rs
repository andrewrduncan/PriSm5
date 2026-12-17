//! Waterfall loops around one relative VGPR read, as a compare and a select.
//!
//! The hardware has one M0 for the whole wave, so `array[i]` with the array in VGPRs and an `i` of
//! each lane's own is compiled as a loop that takes one lane's index at a time:
//!
//! ```text
//!     s_mov_b32 rem, exec_lo
//!     v_cndmask_b32 y, 1, 0, vcc          ; the index: one of two constants
//! L:  v_readfirstlane_b32 d, y
//!     v_cmpx_eq_u32 d, y                  ; the lanes that hold it
//!     s_mov_b32 m0, d
//!     v_movrels_b32 x, v0
//!     s_andn2_b32 rem, rem, exec_lo
//!     s_mov_b32 exec_lo, rem              ; the lanes left
//!     s_cbranch_scc1 L
//! ```
//!
//! Translated as written, the read's index is unknown, so it selects among every register the
//! program writes (`translate::relative::read_candidates`: about 110 selects), once a round, in a
//! loop. An invocation here is one lane and knows its own index: the loop is
//! `x = (y == a) ? v[a] : v[b]`, which takes fewer dwords than the loop does. (Galactic Racer's
//! ray and distance field programs have three each, a box's near side by the direction's sign.)
//!
//! Only where the loop has exactly this form, the index's two values are known, `rem` starts as
//! EXEC, and neither `d` nor M0 is read after it: anything else is left as it is. The words are
//! replaced in place, so every pc stays what it was.

use crate::{Enc, Ext, Inst, OP_EXEC_LO, OP_M0, OP_VGPR0, bits};

const S_NOP: u32 = 0xBF80_0000;

/// `DS_LANE_LOOPS=0`: the loops stay, for A/B runs.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LANE_LOOPS").ok().as_deref() != Some("0"))
}

/// The program's words with such loops replaced; None: it has none.
pub(crate) fn fold(words: &[u32], code: &[Inst]) -> Option<Vec<u32>> {
    if !on() || !code.iter().any(|i| i.name() == Some("v_movrels_b32")) {
        return None;
    }
    rewrite(words, code)
}

fn rewrite(words: &[u32], code: &[Inst]) -> Option<Vec<u32>> {
    let found: Vec<Loop> = (0..code.len()).filter_map(|k| find(code, k)).collect();
    if found.is_empty() || !m0_set_where_read(code) {
        return None;
    }
    // (A mask read is one or two SGPRs wide by the wave size, not known here: dead under both.)
    let after: Vec<u32> = found.iter().map(|l| l.after).collect();
    let live = [false, true].map(|wave64| crate::wavemask::live_before(code, wave64, &after));
    let dead = |pc: u32, r: u16| live.iter().all(|m| m.get(&pc).is_some_and(|l| !l[r as usize]));
    let mut out: Option<Vec<u32>> = None;
    for l in found.iter().filter(|l| dead(l.after, l.d)) {
        let w = out.get_or_insert_with(|| words.to_vec());
        let (from, to) = (l.head as usize / 4, l.body_end as usize / 4);
        w[from..to].fill(S_NOP);
        w[l.back as usize / 4] = S_NOP;
        // v_cmp_eq_u32 d, a, y ; v_cndmask_b32 x, v[b], v[a], d
        let (a, b) = l.values;
        w[from] = vop3("v_cmp_eq_u32", l.d);
        w[from + 1] = u32::from(128 + a) | u32::from(l.y) << 9;
        w[from + 2] = vop3("v_cndmask_b32", l.x);
        w[from + 3] = u32::from(l.base + b) | u32::from(l.base + a) << 9 | u32::from(l.d) << 18;
    }
    out
}

fn vop3(name: &str, dst: u16) -> u32 {
    0xD400_0000 | u32::from(crate::asm::vop3_opcode(name)) << 16 | u32::from(dst)
}

struct Loop {
    /// The v_readfirstlane's pc, the pc after the relative move, the back branch's and the
    /// instruction's after that.
    head: u32,
    body_end: u32,
    back: u32,
    after: u32,
    /// The index's SGPR and VGPR (as operands), the move's destination VGPR and source operand.
    d: u16,
    y: u16,
    x: u16,
    base: u16,
    /// The two values `y` can have.
    values: (u16, u16),
}

/// The loop whose v_readfirstlane_b32 is `code[k]`.
fn find(code: &[Inst], k: usize) -> Option<Loop> {
    let head = &code[k];
    if head.name() != Some("v_readfirstlane_b32") || head.enc != Enc::Vop1 || head.ext != Ext::None {
        return None;
    }
    let (d, y) = (head.vdst(), head.src(0));
    if d > 105 || y < OP_VGPR0 {
        return None;
    }
    // The body, without its waits.
    let mut rest = (k + 1..code.len()).filter(|&j| !matches!(code[j].name(), Some("s_waitcnt" | "s_nop")));
    let cmp = &code[rest.next()?];
    if cmp.name() != Some("v_cmpx_eq_u32") || cmp.enc != Enc::Vopc || cmp.ext != Ext::None || (cmp.src(0), cmp.src(1)) != (d, y) {
        return None;
    }
    let mov = &code[rest.next()?];
    if mov.name() != Some("s_mov_b32") || (mov.sdst(), mov.ssrc0()) != (OP_M0, d) {
        return None;
    }
    let read = &code[rest.next()?];
    if read.name() != Some("v_movrels_b32") || read.enc != Enc::Vop1 || read.ext != Ext::None || read.src(0) < OP_VGPR0 {
        return None;
    }
    let left = &code[rest.next()?];
    let rem = left.sdst();
    if left.name() != Some("s_andn2_b32") || rem > 107 || rem == d || (left.ssrc0(), left.ssrc1()) != (rem, OP_EXEC_LO) {
        return None;
    }
    let exec = &code[rest.next()?];
    if exec.name() != Some("s_mov_b32") || (exec.sdst(), exec.ssrc0()) != (OP_EXEC_LO, rem) {
        return None;
    }
    let b = rest.next()?;
    if code[b].name() != Some("s_cbranch_scc1") || code[b].branch_target() != Some(head.pc) {
        return None;
    }
    let (start, values) = before(code, k, y, rem)?;
    // No way in but through the lines before it.
    let inside = |pc: u32| pc > code[start].pc && pc <= code[b].pc;
    if code.iter().enumerate().any(|(j, i)| j != b && i.branch_target().is_some_and(inside)) || jumps_unknown(code) {
        return None;
    }
    let base = read.src(0);
    let body_end = read.pc + 4 * u32::from(read.len);
    if u32::from(base - OP_VGPR0 + values.0.max(values.1)) > 255 || body_end - head.pc < 16 {
        return None;
    }
    Some(Loop { head: head.pc, body_end, back: code[b].pc, after: code.get(b + 1)?.pc, d, y, x: read.vdst(), base, values })
}

/// Going back from the loop's head: `rem` copied from EXEC and `y` made one of two constants, both
/// under the EXEC the loop starts with. The first of them and the constants.
fn before(code: &[Inst], k: usize, y: u16, rem: u16) -> Option<(usize, (u16, u16))> {
    let (mut copied, mut values) = (false, None);
    for j in (0..k).rev() {
        let i = &code[j];
        let name = i.base_name()?;
        if !copied && name == "s_mov_b32" && (i.sdst(), i.ssrc0()) == (rem, OP_EXEC_LO) {
            copied = true;
        } else if values.is_none() && crate::translate::may_write_vgpr(i, y - OP_VGPR0) {
            values = Some(two_constants(i, y)?);
        } else if crate::translate::may_write_sgpr(i, OP_EXEC_LO) || name.starts_with("v_cmpx") || !copied && crate::translate::may_write_sgpr(i, rem) || i.branch_target().is_some() {
            return None;
        }
        if let (true, Some(v)) = (copied, values) {
            return Some((j, v));
        }
    }
    None
}

/// The inline constants (0..=64) a `v_cndmask_b32` into exactly `y` picks from.
fn two_constants(i: &Inst, y: u16) -> Option<(u16, u16)> {
    if i.base_name() != Some("v_cndmask_b32") || i.vdst() != y - OP_VGPR0 {
        return None;
    }
    let (a, b) = match (i.enc, i.ext) {
        (Enc::Vop3, Ext::None) if bits(i.w0, 8, 8) == 0 && bits(i.w1, 27, 5) == 0 => (i.src(0), i.src(1)),
        // Whole dwords, no modifiers, both operands scalar.
        (Enc::Vop2, Ext::Sdwa(x)) if bits(x, 8, 8) == 6 && bits(x, 16, 8) == 0x86 && bits(x, 24, 8) == 0x86 => (bits(x, 0, 8) as u16, bits(i.w0, 9, 8) as u16),
        _ => return None,
    };
    let value = |s: u16| (128..=192).contains(&s).then(|| s - 128);
    Some((value(a)?, value(b)?))
}

/// Whether each instruction that reads M0 has it written earlier in its own block (so that none
/// reads what a loop left there).
fn m0_set_where_read(code: &[Inst]) -> bool {
    let targets: crate::HashSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    code.iter().enumerate().filter(|(_, i)| reads_m0(i)).all(|(k, _)| {
        let mut j = k;
        while j > 0 && !targets.contains(&code[j].pc) {
            j -= 1;
            if code[j].branch_target().is_some() {
                return false;
            }
            if matches!(code[j].enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk) && code[j].sdst() == OP_M0 {
                return true;
            }
        }
        false
    })
}

/// Whether `i` may read M0, as an operand or as what its instruction always reads.
fn reads_m0(i: &Inst) -> bool {
    const IMPLICIT: [&str; 10] = ["movrel", "interp", "sendmsg", "gws", "ttrace", "append", "consume", "ordered", "param_load", "direct_load"];
    if i.name().is_none_or(|n| IMPLICIT.iter().any(|p| n.contains(p))) {
        return true;
    }
    match i.enc {
        Enc::Sop1 => i.ssrc0() == OP_M0,
        Enc::Sop2 | Enc::Sopc => i.ssrc0() == OP_M0 || i.ssrc1() == OP_M0,
        Enc::Sopk => i.sdst() == OP_M0 && i.name() != Some("s_movk_i32"),
        Enc::Sopp => false,
        Enc::Smem => i.smem_soffset() == OP_M0 || i.sdst() == OP_M0 && i.name().is_some_and(|n| n.contains("store")),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => i.src(0) == OP_M0 || matches!(i.ext, Ext::Sdwa(x) if bits(x, 0, 8) == u32::from(OP_M0) && bits(x, 23, 1) != 0 || bits(i.w0, 9, 8) == u32::from(OP_M0) && bits(x, 31, 1) != 0),
        Enc::Vop3 | Enc::Vop3p => (0..3).any(|n| i.src(n) == OP_M0),
        Enc::Mubuf | Enc::Mtbuf => bits(i.w1, 24, 8) == u32::from(OP_M0),
        // (GDS forms take their offset from it.)
        Enc::Ds => bits(i.w0, 17, 1) != 0,
        _ => false,
    }
}

/// Jumps to computed addresses could enter anywhere.
fn jumps_unknown(code: &[Inst]) -> bool {
    code.iter().any(|i| i.name().is_none_or(|n| ["s_setpc", "s_swappc", "s_call", "s_rfe", "s_cbranch_join", "s_cbranch_g_fork", "s_cbranch_i_fork", "s_subvector"].iter().any(|p| n.starts_with(p))))
}

/// v_cmp_gt_f32 vcc, 0, v26 ; s_mov_b32 s17, exec_lo ; v_cndmask_b32 v9, 1, 0 (SDWA) ;
/// the loop (0x10..0x2c) reading v[0 + y] into v31 ; s_mov_b32 exec_lo, s24 ; s_endpgm
#[cfg(test)]
pub(crate) fn example() -> Vec<u32> {
    vec![
        0x7C08_3480, 0xBE91_037E, 0x0213_00F9, 0x8686_0681, // 0x00: setup
        0x7E24_0509, 0x7DA4_1212, 0xBEFC_0312, 0xBF8C_3F70, 0x7E3E_8700, // 0x10: read, compare, m0, wait, movrels
        0x8A11_7E11, 0xBEFE_0311, 0xBF85_FFF8, // 0x24: the lanes left, back
        0xBEFE_0318, 0xBF81_0000,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(words: &[u32]) -> Vec<&'static str> {
        raw(words).iter().map(|i| i.base_name().unwrap_or("?")).collect()
    }

    fn raw(words: &[u32]) -> Vec<Inst> {
        crate::decode_words(words).unwrap()
    }

    #[test]
    fn the_loop_becomes_a_select_of_its_two_registers() {
        let w = example();
        assert_eq!(names(&w)[3..11], ["v_readfirstlane_b32", "v_cmpx_eq_u32", "s_mov_b32", "s_waitcnt", "v_movrels_b32", "s_andn2_b32", "s_mov_b32", "s_cbranch_scc1"]);
        let out = rewrite(&w, &raw(&w)).expect("folds");
        assert_eq!(out.len(), w.len());
        let code = raw(&out);
        assert_eq!(names(&out)[3..9], ["v_cmp_eq_u32", "v_cndmask_b32", "s_nop", "s_andn2_b32", "s_mov_b32", "s_nop"]);
        let (cmp, sel) = (&code[3], &code[4]);
        assert_eq!((cmp.pc, cmp.vdst(), cmp.src(0), cmp.src(1)), (0x10, 18, 129, OP_VGPR0 + 9));
        // y == 1: v1, else v0.
        assert_eq!((sel.vdst(), sel.src(0), sel.src(1), sel.src(2)), (31, OP_VGPR0, OP_VGPR0 + 1, 18));
        assert!(code.iter().all(|i| i.branch_target().is_none()));
    }

    #[test]
    fn other_loops_stay() {
        let keeps = |change: &dyn Fn(&mut Vec<u32>)| {
            let mut w = example();
            change(&mut w);
            assert!(rewrite(&w, &raw(&w)).is_none(), "{:?}", names(&w));
        };
        // The index is no pair of constants (v_mov_b32 v9, v3 ; s_nop).
        keeps(&|w| (w[2], w[3]) = (0x7E12_0303, S_NOP));
        // EXEC changes between the copy and the loop: lanes of the copy are missing from it.
        keeps(&|w| (w[0], w[1], w[2], w[3]) = (0xBE91_037E, 0x0213_00F9, 0x8686_0681, 0xBEFE_0318));
        // The last lane's index is read after the loop (s_mov_b32 exec_lo, s18).
        keeps(&|w| w[12] = 0xBEFE_0312);
        // M0 is (s_mov_b32 exec_lo, m0), or a relative read uses it.
        keeps(&|w| w[12] = 0xBEFE_037C);
        keeps(&|w| w[12] = 0x7E3E_8700);
        // (Written anew before that read: folds.)
        let mut w = example();
        w.splice(12..13, [0xBEFC_0318, 0x7E3E_8700]);
        assert!(rewrite(&w, &raw(&w)).is_some());
        // The loop compares another register than it read.
        keeps(&|w| w[5] = 0x7DA4_1412);
    }
}
