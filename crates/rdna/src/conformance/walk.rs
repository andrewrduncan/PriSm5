//! The leaf-list walk's end test of Ratchet & Clank: Rift Apart's ray program 0x94985bc4bd7494db (#23), cut
//! out with its own instructions and run over lists of different lengths.
//!
//! In the game, rays in the carpet room walk past the end marks of their leaf lists (`DS_BVH_SIZE`: "leaf list
//! read past its end", pc 0x13f0) until the loop watchdog stops them at 0xc9c. Per pass the program saves the
//! leaf lanes' EXEC and keeps it in lane 19 of v83 (0xdb4 `s_and_saveexec_b32 s8, vcc_lo`, 0xdb8
//! `v_writelane_b32 v83, s8, 19`), turns lanes off while it tests the leaf (0xdc4-0x1330), then takes the mask
//! back (0x1350 `v_readlane_b32 s8, v83, 19`, `s_mov_b32 exec_lo, s8`) for the end test (0x135c `v_lshlrev_b32
//! v16, 3, v39`, 0x1360 `v_cmpx_gt_i32 0, v17`: a negative second dword marks the list's last entry, 0x1364
//! `v_mov_b32 v16, -1`) and goes back to the walk's own mask (0x1368 `s_mov_b32 exec_lo, s45`). A lane whose
//! v16 is -1 has ended its list.
//!
//! Here each lane walks its own list (input: its length, then 16 entries per lane, the last one marked);
//! per pass some lanes are box lanes (not in the saved mask) and the middle turns more lanes off, as the leaf
//! tests do. Lanes 19 and 51 end first, so from then on lane 19 of v83 is written while lane 19 itself is
//! off. Out: per lane the pass its list ended in, the entries it read, and v16. The rule: a lane ends in the
//! pass it reads its marked entry, never later.

use super::{Case, UNWRITTEN};
use crate::asm::{Asm, Mods, Src::*};

/// Entries per lane's list.
const ENTRIES: u32 = 16;
/// Passes at most (a lane still walking then shows as a pass count past its length).
const PASSES: u32 = 48;

/// The list length of thread `t`: 0 to 12, lanes 19 and 51 one entry.
fn length(t: u32) -> u32 {
    if t % 32 == 19 { 1 } else { (t * 7 + 3) % 13 }
}

/// Whether thread `t` is a leaf lane in pass `p` (counted from 1): the others test boxes that pass.
fn leaf(t: u32, p: u32) -> bool {
    (p + t) & 3 != 0
}

/// The end test in `waves` waves of 32 (the game's programs are wave32 here).
fn walk(waves: u32) -> Case {
    let threads = 32 * waves;
    let (exec, vcc) = (crate::OP_EXEC_LO, crate::OP_VCC_LO);
    let list0 = threads * 4; // the lists' byte offset in the input
    let mut a = Asm::new();
    // v1 = thread * 4, v2 = its list's length; v50 = its list's byte offset (thread * 64).
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 0, true, false);
    a.sopp("s_waitcnt", 0);
    a.vop2("v_lshlrev_b32", 50, I(4), 1);
    a.vop1("v_mov_b32", 39, I(0)); // entries read
    a.vop1("v_mov_b32", 40, I(0)); // passes
    a.vop1("v_mov_b32", 16, I(0));
    a.vop1("v_mov_b32", 83, I(0));
    a.sop1("s_mov_b32", 61, I(0));
    // Lanes with a list walk.
    a.vopc("v_cmpx_lt_u32", I(0), 2);
    a.sopp("s_cbranch_execz", 0); // patched: to the end
    let skip = a.words().len();
    let top = a.words().len();
    // v17 = the second dword of the entry at v39 (0x13f0's load).
    a.vop2("v_lshlrev_b32", 51, I(2), 39);
    a.vop2("v_add_u32", 51, V(50), 51);
    a.mubuf("buffer_load_dword", 17, 51, 0, I(0), list0 as u16, true, false);
    a.sopp("s_waitcnt", 0);
    a.sop1("s_mov_b32", 45, S(exec)); // 0xcb8 s_mov_b32 s45, exec_lo
    a.vop2("v_add_u32", 40, I(1), 40);
    // The leaf lanes: (pass + thread) & 3 != 0 (0xd7c s_andn2_b32 exec_lo, s45, exec_lo: the box lanes off).
    a.vop2("v_add_u32", 52, V(40), 0);
    a.vop2("v_and_b32", 52, I(3), 52);
    a.vopc("v_cmpx_lg_u32", I(0), 52);
    // Of them, the lanes whose hit passes the first tests (0xd90-0xdb0): thread & 7 != 5. The saveexec
    // keeps the leaf lanes in s8, as the game's.
    a.vop2("v_and_b32", 55, I(7), 0);
    a.vopc("v_cmp_lg_u32", I(5), 55);
    a.sop1("s_and_saveexec_b32", 8, Code(vcc)); // 0xdb4
    a.vop3("v_writelane_b32", 83, &[S(8), I(19)], Mods::default()); // 0xdb8
    // The leaf's tests turn lanes off (0xdcc v_cmpx_le_f32, 0xe04 s_and_saveexec_b32 s46, 0x132c v_cmpx_ne_u32).
    let mut mid = Asm::new();
    mid.vop2("v_xor_b32", 53, V(40), 0);
    mid.vop2("v_and_b32", 53, I(5), 53);
    mid.vopc("v_cmpx_lg_u32", I(5), 53);
    mid.sop1("s_mov_b32", 46, S(exec));
    mid.vop2("v_and_b32", 54, I(6), 0);
    mid.vopc("v_cmpx_lg_u32", I(2), 54);
    mid.sop1("s_mov_b32", exec, S(46));
    mid.vop2("v_and_b32", 54, I(9), 40);
    mid.vopc("v_cmpx_lg_u32", I(9), 54);
    let mid = mid.words();
    a.sopp("s_cbranch_execz", mid.len() as u16); // 0xdc0, to 0x1350
    a.raw(&mid);
    a.vop3("v_readlane_b32", 8, &[V(83), I(19)], Mods::default()); // 0x1350
    a.sop1("s_mov_b32", exec, S(8)); // 0x1358
    a.vop2("v_lshlrev_b32", 16, I(3), 39); // 0x135c
    a.vopc("v_cmpx_gt_i32", I(0), 17); // 0x1360
    a.vop1("v_mov_b32", 16, I(-1)); // 0x1364
    a.sop1("s_mov_b32", exec, S(45)); // 0x1368
    // The leaf lanes go on to their next entry; the lanes whose v16 is -1 stop walking.
    a.sop2("s_and_b32", exec, S(8), S(45));
    a.vop2("v_add_u32", 39, I(1), 39);
    a.sop1("s_mov_b32", exec, S(45));
    a.vopc("v_cmpx_lg_u32", I(-1), 16);
    a.sop2("s_add_u32", 61, I(1), S(61));
    a.sopc("s_cmp_lt_u32", S(61), I(PASSES as i32));
    a.sopp("s_cbranch_scc0", 1);
    let back = top as i32 - (a.words().len() as i32 + 1);
    a.sopp("s_cbranch_execnz", back as i16 as u16);
    let end = a.words().len();
    let mut w = a.words();
    w[skip - 1] |= (end - skip) as u32;
    let mut a = Asm::new();
    a.raw(&w);
    a.sop1("s_mov_b32", exec, I(-1));
    for (slot, v) in [40u16, 39, 16].into_iter().enumerate() {
        a.mubuf("buffer_store_dword", v, 1, 4, I(0), (slot as u32 * threads * 4) as u16, true, false);
    }
    a.end();

    let mut input: Vec<u32> = (0..threads).map(length).collect();
    for t in 0..threads {
        let n = length(t);
        input.extend((0..ENTRIES).map(|i| if n > 0 && i == n - 1 { 0x8000_0000 | (t << 8) | i } else { (t << 8) | i }));
    }
    let mut expect = vec![UNWRITTEN; 3 * threads as usize];
    for t in 0..threads {
        let n = length(t);
        let (mut p, mut i) = (0, 0);
        if n > 0 {
            loop {
                p += 1;
                if leaf(t, p) {
                    i += 1;
                    if i == n {
                        break;
                    }
                }
            }
        }
        let at = |slot: u32| (slot * threads + t) as usize;
        expect[at(0)] = p;
        expect[at(1)] = i;
        expect[at(2)] = if n > 0 { u32::MAX } else { 0 };
    }
    Case { name: format!("leaf walk ends at its mark (#23), wave32 x{waves}"), wave64: false, waves, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

pub fn cases() -> Vec<Case> {
    vec![walk(1), walk(2)]
}
