//! How a vertex program uses the user-data word an indirect draw's base vertex is written to.

use crate::{Enc, Ext, Inst};

/// The vertex index at a vertex program's start.
const VERTEX_INDEX: u16 = 5;
/// The operand for the inline constant 0, and the first VGPR's.
const ZERO: u16 = 128;
const VGPR0: u16 = 256;

/// Whether the vertex program `code` does nothing with its base-vertex word, SGPR `s`, but add it to
/// the vertex index before anything reads the index: then a draw whose vertex indices hold the base
/// already, with 0 in the word, is the same draw. (The compiler begins such programs with
/// `v_sad_u32 v5, s, 0, v5`.) False for every other use, and wherever this does not see it: a
/// program may pack two things into the word, taking its low bits for the first vertex and its high
/// ones for an entry of a table.
pub fn added_only(code: &[Inst], s: u16) -> bool {
    let Some(at) = code.iter().position(|i| is_add(i, s)) else { return false };
    // (Before it: straight on, neither the word nor the index named.)
    if code[..at].iter().any(|i| i.branch_target().is_some() || crate::pcflow::is_pc_op(i) || reads(i, s) || crate::translate::may_write_sgpr(i, s) || touches_index(i)) {
        return false;
    }
    // After it the word is dead: on every way on, overwritten before any read.
    let mut seen = vec![false; code.len()];
    let mut ways = vec![at + 1];
    while let Some(mut k) = ways.pop() {
        loop {
            // (Past the last instruction, or into the middle of one: not a program this knows.)
            let Some(i) = code.get(k) else { return false };
            if std::mem::replace(&mut seen[k], true) || i.is_endpgm() {
                break;
            }
            if reads(i, s) || crate::pcflow::is_pc_op(i) {
                return false;
            }
            if overwrites(i, s) {
                break;
            }
            if let Some(to) = i.branch_target() {
                let Ok(to) = code.binary_search_by_key(&to, |x| x.pc) else { return false };
                ways.push(to);
                if i.base_name() == Some("s_branch") {
                    break;
                }
            }
            k += 1;
        }
    }
    true
}

/// `v_sad_u32 v5, s, 0, v5` or `v_add_u32 v5, s, v5`, plain.
fn is_add(i: &Inst, s: u16) -> bool {
    let index = VGPR0 + VERTEX_INDEX;
    if i.ext != Ext::None || i.vdst() != VERTEX_INDEX {
        return false;
    }
    match i.base_name() {
        // (No clamp, no operand negated or made absolute.)
        Some("v_sad_u32") => i.enc == Enc::Vop3 && i.w0 >> 8 & 0xFF == 0 && i.w1 >> 27 == 0 && [i.src(0), i.src(1), i.src(2)] == [s, ZERO, index],
        Some("v_add_u32" | "v_add_nc_u32") => i.enc == Enc::Vop2 && [i.src(0), i.src(1)] == [s, index],
        _ => false,
    }
}

/// Conservative: whether `i` may name the vertex index.
fn touches_index(i: &Inst) -> bool {
    !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem) && crate::wavered::touches_vgpr(i, VERTEX_INDEX)
}

/// Conservative: whether `i` may read `s`, a scalar buffer load's whole descriptor included.
fn reads(i: &Inst, s: u16) -> bool {
    // (A plain scalar load reads the pair `reads_sgpr` knows of; the word often follows it directly.)
    crate::wavered::reads_sgpr(i, s) || i.enc == Enc::Smem && !i.base_name().is_some_and(|n| n.starts_with("s_load_")) && i.smem_sbase() <= s && s < i.smem_sbase() + 4
}

/// Whether `i` surely writes all of `s`, whatever EXEC and SCC are.
fn overwrites(i: &Inst, s: u16) -> bool {
    let Some(name) = i.base_name() else { return false };
    let wide = if name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") { 2 } else { 1 };
    let n = match i.enc {
        Enc::Smem if name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword") => match name.rsplit_once("dword").unwrap().1 {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return false,
        },
        Enc::Sop2 => wide,
        Enc::Sop1 if matches!(name, "s_mov_b32" | "s_mov_b64") => wide,
        Enc::Sopk if name == "s_movk_i32" => 1,
        _ => return false,
    };
    i.sdst() <= s && s < i.sdst() + n
}

#[cfg(test)]
mod tests {
    use super::added_only;

    /// Words of: `v_sad_u32 v5, s24, 0, v5`; `s_load_dwordx4 s[24:27], s[8:9], 0`; `s_endpgm`;
    /// `s_and_b32 s0, s24, s1`; `v_mov_b32 v1, v5`; `s_cbranch_scc0 +1`; `s_mov_b32 s24, s0`.
    const ADD: [u32; 2] = [0xD55D_0005, 24 | 128 << 9 | (256 + 5) << 18];
    const LOAD: [u32; 2] = [0xF408_0000 | 24 << 6 | 4, 0xFA00_0000];
    const END: [u32; 1] = [0xBF81_0000];
    const MASK: [u32; 1] = [0x8700_0000 | 1 << 8 | 24];
    const COPY: [u32; 1] = [0x7E00_0200 | 1 << 17 | (256 + 5)];
    const SKIP: [u32; 1] = [0xBF84_0001];
    const SET: [u32; 1] = [0xBE98_0300];
    /// `s_cbranch_scc0 -2`: to the instruction before it.
    const BACK: [u32; 1] = [0xBF84_FFFE];

    /// `s_load_dword s6, s[22:23], 0`; `s_buffer_load_dword s6, s[24:27], 0` and `.., s[20:23], 0`.
    const POINTER: [u32; 2] = [0xF400_0000 | 6 << 6 | 11, 0xFA00_0000];
    const BUFFER: [u32; 2] = [0xF420_0000 | 6 << 6 | 12, 0xFA00_0000];
    const BUFFER_BEFORE: [u32; 2] = [0xF420_0000 | 6 << 6 | 10, 0xFA00_0000];

    fn plain(parts: &[&[u32]]) -> bool {
        added_only(&crate::decode_program(&parts.concat()).unwrap(), 24)
    }

    #[test]
    fn a_word_only_added_to_the_index_is_told_from_one_used_otherwise() {
        let names: Vec<_> = crate::decode_program(&[&ADD[..], &LOAD, &MASK, &COPY, &SKIP, &SET, &END].concat()).unwrap().iter().map(|i| i.base_name().unwrap()).collect();
        assert_eq!(names, ["v_sad_u32", "s_load_dwordx4", "s_and_b32", "v_mov_b32", "s_cbranch_scc0", "s_mov_b32", "s_endpgm"]);
        assert!(plain(&[&ADD, &END]));
        assert!(plain(&[&ADD, &COPY, &END]), "the index read after the add");
        assert!(plain(&[&ADD, &LOAD, &MASK, &END]), "the register used again for something else");
        assert!(!plain(&[&MASK, &END]), "never added");
        assert!(!plain(&[&END]), "declared, not used");
        assert!(!plain(&[&MASK, &ADD, &END]), "read before");
        assert!(!plain(&[&ADD, &MASK, &END]), "read after");
        assert!(!plain(&[&COPY, &ADD, &END]), "the index without the word read as well");
        assert!(!plain(&[&SKIP, &ADD, &END]), "the add passed over");
        assert!(!plain(&[&ADD, &SKIP, &SET, &MASK, &END]), "overwritten on one way only");
        assert!(plain(&[&ADD, &SKIP, &END, &SET, &MASK, &END]), "one way ends, the other overwrites it");
        assert!(plain(&[&ADD, &SKIP, &SET, &SET, &MASK, &END]), "overwritten on both ways");
        assert!(!plain(&[&ADD, &SKIP, &END, &MASK, &END]), "read on the way the branch takes");
        assert!(!plain(&[&ADD, &SKIP]), "a way out of the program");
        assert!(plain(&[&ADD, &COPY, &BACK, &END]) && !plain(&[&ADD, &COPY, &MASK, &BACK, &END]), "a loop");
        assert!(!plain(&[&LOAD, &ADD, &END]), "another value added");
        let names: Vec<_> = crate::decode_program(&[&POINTER[..], &BUFFER, &BUFFER_BEFORE, &END].concat()).unwrap().iter().map(|i| (i.base_name().unwrap(), i.smem_sbase())).collect();
        assert_eq!(names[..3], [("s_load_dword", 22), ("s_buffer_load_dword", 24), ("s_buffer_load_dword", 20)]);
        assert!(plain(&[&ADD, &POINTER, &END]), "the pointer in the two registers before it");
        assert!(!plain(&[&ADD, &BUFFER, &END]), "part of a buffer's descriptor");
        assert!(plain(&[&ADD, &BUFFER_BEFORE, &END]), "a descriptor that ends before it");
    }

    /// `RDNA_PROGRAMS=<directory>,...`: of the saved programs (`*.bin`) that add an SGPR to the
    /// vertex index at all, how many do only that with it.
    #[test]
    #[ignore = "reads saved programs"]
    fn saved_programs_by_their_base_vertex_word() {
        for dir in std::env::var("RDNA_PROGRAMS").unwrap().split(',') {
            let (mut plain, mut other) = (0, Vec::new());
            for f in std::fs::read_dir(dir).unwrap().flatten().map(|f| f.path()).filter(|f| f.extension().is_some_and(|e| e == "bin")) {
                let words: Vec<u32> = std::fs::read(&f).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let Ok(code) = crate::decode_program(&words) else { continue };
                let Some(s) = (8..40).find(|&s| code.iter().any(|i| super::is_add(i, s) && i.base_name() == Some("v_sad_u32"))) else { continue };
                if added_only(&code, s) { plain += 1 } else { other.push(format!("{} s{s}", f.file_name().unwrap().to_string_lossy())) }
            }
            println!("{dir}: added only {plain}, otherwise too {}: {:?}", other.len(), &other[..other.len().min(12)]);
        }
    }
}
