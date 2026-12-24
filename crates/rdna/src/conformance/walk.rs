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

/// Forward branches of a program written in order: a branch's offset is patched where its label is
/// bound.
struct Labels {
    pending: Vec<(usize, usize)>,
    at: Vec<Option<usize>>,
}

impl Labels {
    fn new() -> Labels {
        Labels { pending: vec![], at: vec![] }
    }
    fn label(&mut self) -> usize {
        self.at.push(None);
        self.at.len() - 1
    }
    /// A SOPP branch `name` to `label`.
    fn branch(&mut self, a: &mut Asm, name: &str, label: usize) {
        a.sopp(name, 0);
        self.pending.push((a.words().len() - 1, label));
    }
    fn bind(&mut self, a: &Asm, label: usize) {
        self.at[label] = Some(a.words().len());
    }
    fn patch(&self, mut w: Vec<u32>) -> Vec<u32> {
        for &(at, l) in &self.pending {
            let to = self.at[l].expect("label bound") as i32;
            w[at] |= (to - (at as i32 + 1)) as i16 as u16 as u32;
        }
        w
    }
}

/// s[24:27]: a V# of stride 8 over `records` records at dword `at` of the input (from the input's V# in
/// s[0:1], so the card's buffer address carries over).
fn lists_vsharp(a: &mut Asm, at: u32, records: u32, word3: u32) {
    a.sop2("s_add_u32", 24, S(0), L(at * 4));
    a.sop2("s_addc_u32", 25, S(1), I(0));
    a.sop2("s_and_b32", 25, S(25), L(0xffff));
    a.sop2("s_or_b32", 25, S(25), L(8 << 16));
    a.sop1("s_mov_b32", 26, L(records));
    a.sop1("s_mov_b32", 27, L(word3));
}

/// Box nodes per lane's tree.
const NODES: u32 = 8;
/// A box node's pointer (type 5), a leaf list's start (type 0: its first entry's index), a miss.
fn boxp(n: u32) -> u32 {
    n << 3 | 5
}
fn listp(i: u32) -> u32 {
    i << 3
}
const MISS: u32 = u32::MAX;

/// Each lane's tree: its box nodes' four sorted ray-test results (children, misses last) and the leaf
/// lists (entries: a triangle's pointer (type 1) and a word whose sign bit marks the list's last).
struct Trees {
    nodes: Vec<[u32; 4]>,
    lists: Vec<[u32; 2]>,
}

fn trees(threads: u32) -> Trees {
    let mut seed = 0x2545_f491u32;
    let mut rnd = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % n
    };
    let (mut nodes, mut lists) = (vec![], vec![]);
    for t in 0..threads {
        for n in 0..NODES {
            let mut c = [MISS; 4];
            // Lanes 19 and 51: one list of one entry. Others: up to four children, the next box
            // node or a new list of 1 to 6 entries.
            let k = if t % 32 == 19 { (n == 0) as u32 } else { rnd(5) };
            let mut chained = false;
            for slot in c.iter_mut().take(k as usize) {
                // (At most one box child, the next node: every node is walked once.)
                if n + 1 < NODES && t % 32 != 19 && !chained && rnd(3) == 0 {
                    chained = true;
                    *slot = boxp(n + 1);
                } else {
                    let len = if t % 32 == 19 { 1 } else { 1 + rnd(6) };
                    let first = lists.len() as u32;
                    for e in 0..len {
                        let mark = if e + 1 == len { 0x8000_0000 } else { 0x4000_0000 };
                        lists.push([(first + e) << 3 | 1, mark | t << 8 | e]);
                    }
                    *slot = listp(first);
                }
            }
            nodes.push(c);
        }
    }
    Trees { nodes, lists }
}

/// The reference: per lane, (passes, leaf entries visited) of the walk as the program means it.
fn reference(t: u32, tr: &Trees) -> (u32, u32) {
    let node = |p: u32| tr.nodes[(t * NODES + ((p >> 3) & (NODES - 1))) as usize];
    // (`v39`: the index after the entry last loaded, as 0x13f8 keeps it.)
    let (mut v16, mut v17, mut v39, mut stack, mut passes, mut visited) = (boxp(0), 0u32, 0u32, vec![], 0, 0);
    loop {
        passes += 1;
        if v16 & 7 > 3 {
            let c = node(v16);
            v16 = c[0];
            if c[1] != MISS {
                if c[2] != MISS {
                    if c[3] != MISS {
                        stack.push(c[3]);
                    }
                    stack.push(c[2]);
                }
                stack.push(c[1]);
            }
        } else {
            visited += 1;
            v16 = if (v17 as i32) < 0 { MISS } else { listp(v39) };
        }
        if v16 == MISS {
            match stack.pop() {
                Some(p) => v16 = p,
                None => return (passes, visited),
            }
        }
        if v16 & 7 <= 3 {
            let i = v16 >> 3;
            let [p, f] = tr.lists.get(i as usize).copied().unwrap_or([0, 0]);
            (v16, v17, v39) = (p, f, i + 1);
        }
        // (The program's guard: every lane leaves after PASSES_STACK passes.)
        if passes >= PASSES_STACK {
            return (passes, visited);
        }
    }
}

/// The walk from the ray test to the back edge (0xc9c-0x1400) in the game's own instructions: the box lanes
/// push their children onto the LDS stack (0xcb4-0xd78: v_cmpx_lt_i16 SDWA on the stack's depth, the address
/// from v_min_u32 SDWA and v_med3_u32 through the LDS aperture, v_pk_add_i16, flat_store_dword), the leaf
/// lanes run the end test (0xd7c-0x1364), the lanes at -1 pop (0x1368-0x13c8: the empty test by
/// v_cmp_eq_u32 SDWA, s39 the walking lanes, v_pk_sub_i16, ds_read_b32), the lanes at a list's start load
/// its entry (0x13d4-0x13f8) and the walking lanes go round (0x13fc). Stand-ins: the ray test (a box's four
/// sorted results from a table), the leaf's hit tests (lanes off by pass and thread).
fn walk_stack(waves: u32, word3: u32) -> Case {
    walk_stack_with(waves, word3, 0)
}

/// Bits of `plain`: the game's instruction replaced by a plain equivalent (bisecting a card's fault):
/// 1 0xcd4's SDWA compare, 2 the pushes' v_min_u32 SDWA, 4 v_pk_add/sub_i16, 8 0x1378's SDWA compare,
/// 16 0x13a0's SDWA compare, 32 0x13a8's SDWA move, 64 0x13d8's SDWA compare, 128 the FLAT store (ds_write),
/// 256 the strided list load (offen).
fn walk_stack_with(waves: u32, word3: u32, plain: u32) -> Case {
    walk_stack_on(waves, word3, plain, trees(32 * waves), "")
}

/// Trees of real leaf lists: `DS_CONF_WALK_LISTS` names a text file of windows of a game's lists (kept out
/// of the repository: game data), one per line: the index in the window where a box node's child says the list
/// starts, then the records as `first:second` in hex. Lane t's root node has that one child, in window t % n.
fn real_trees(path: &str, threads: u32) -> Result<Trees, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (mut lists, mut starts) = (vec![], vec![]);
    for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let mut it = line.split_whitespace();
        let start: u32 = it.next().unwrap().parse().map_err(|e| format!("{path}: {e}"))?;
        starts.push(lists.len() as u32 + start);
        for r in it {
            let (a, b) = r.split_once(':').ok_or(format!("{path}: record {r}"))?;
            let h = |x: &str| u32::from_str_radix(x.trim_start_matches("0x"), 16).map_err(|e| format!("{path}: {e}"));
            lists.push([h(a)?, h(b)?]);
        }
    }
    if starts.is_empty() {
        return Err(format!("{path}: no windows"));
    }
    let mut nodes = vec![];
    for t in 0..threads {
        for n in 0..NODES {
            nodes.push(if n == 0 { [listp(starts[t as usize % starts.len()]), MISS, MISS, MISS] } else { [MISS; 4] });
        }
    }
    Ok(Trees { nodes, lists })
}

fn walk_stack_on(waves: u32, word3: u32, plain: u32, tr: Trees, label: &str) -> Case {
    use crate::asm::sel::*;
    let threads = 32 * waves;
    let (exec, vcc, vcc_hi) = (crate::OP_EXEC_LO, crate::OP_VCC_LO, crate::OP_VCC_LO + 1);
    // Input: the roots' pointers, the nodes (4 dwords each), the lists (2 dwords each).
    let nodes_at = threads;
    let lists_at = nodes_at + 4 * threads * NODES;
    let mut a = Asm::new();
    let mut lb = Labels::new();
    let (top, d20, d4c, d78, d7c, l1350, l1368, l13c8, l13fc, end) =
        (lb.label(), lb.label(), lb.label(), lb.label(), lb.label(), lb.label(), lb.label(), lb.label(), lb.label(), lb.label());
    a.vop1("v_mov_b32", 84, V(0)); // the thread
    a.vop2("v_lshlrev_b32", 89, I(2), 0); // its byte offset (v1 is the ray test's)
    a.mubuf("buffer_load_dword", 16, 89, 0, I(0), 0, true, false);
    a.vop1("v_mov_b32", 17, I(0));
    a.vop1("v_mov_b32", 39, I(0));
    a.vop1("v_mov_b32", 40, I(0));
    a.vop1("v_mov_b32", 85, I(0));
    a.vop1("v_mov_b32", 83, I(0));
    a.vop2("v_lshlrev_b32", 87, I(3), 84); // thread * NODES
    // The stack (0xb5c-0xc50): s37 0, s38 0xb4:0xff84 (full at depth 0xb4, empty at 0xff84), s40 the LDS
    // aperture's high word; v38 = depth 0xff84 : the lane's LDS address (waves 0x1000 apart, lanes 4).
    a.sopk("s_movk_i32", 37, 0);
    a.sop1("s_mov_b32", 38, L(0x00b4_ff84));
    a.sop1("s_brev_b32", 40, I(1));
    a.vop2("v_and_b32", 82, I(31), 84);
    a.vop2("v_lshlrev_b32", 82, I(2), 82);
    a.vop2("v_lshrrev_b32", 88, I(5), 84);
    a.vop2("v_lshlrev_b32", 88, I(12), 88);
    a.vop2("v_add_u32", 82, V(88), 82);
    a.vop2("v_or_b32", 38, L(0xff84_0000), 82);
    // s[24:27]: the lists' V# (stride 8, index-checked).
    lists_vsharp(&mut a, lists_at, tr.lists.len() as u32, word3);
    a.sop1("s_mov_b32", 61, I(0));
    a.sop1("s_mov_b32", 39, S(exec)); // 0xc38
    a.sopp("s_waitcnt", 0);
    lb.bind(&a, top);
    // The ray test's stand-in: v[0:3] = the box's results.
    a.sopp("s_waitcnt", 0); // 0xc9c
    a.vop2("v_lshrrev_b32", 86, I(3), 16);
    a.vop2("v_and_b32", 86, I(NODES as i32 - 1), 86);
    a.vop2("v_add_u32", 86, V(87), 86);
    a.vop2("v_lshlrev_b32", 86, I(4), 86);
    a.vop2("v_add_u32", 86, L(nodes_at * 4), 86);
    a.mubuf("buffer_load_dwordx4", 0, 86, 0, I(0), 0, true, false);
    a.sopp("s_waitcnt", 0);
    a.vop2("v_add_u32", 40, I(1), 40);
    a.sop2("s_add_u32", 61, I(1), S(61));
    a.vop2("v_and_b32", 18, I(7), 16); // 0xcb4
    a.sop1("s_mov_b32", 45, S(exec)); // 0xcb8
    a.vopc("v_cmpx_lt_u32", I(3), 18); // 0xcbc
    lb.branch(&mut a, "s_cbranch_execz", d7c); // 0xcc0
    a.vop1("v_mov_b32", 16, V(0)); // 0xcc8
    a.sop1("s_mov_b32", 8, S(exec)); // 0xccc
    a.vopc("v_cmpx_lg_u32", I(-1), 1); // 0xcd0
    if plain & 1 == 0 {
        a.vopc_sdwa("v_cmpx_lt_i16", None, V(38), S(38), WORD_1, WORD_1); // 0xcd4
    }
    lb.branch(&mut a, "s_cbranch_execz", d78);
    a.sop1("s_mov_b32", 9, S(exec)); // 0xce0
    a.vopc("v_cmpx_lg_u32", I(-1), 2);
    lb.branch(&mut a, "s_cbranch_execz", d4c);
    a.sop1("s_mov_b32", 10, S(exec)); // 0xcec
    a.vopc("v_cmpx_lg_u32", I(-1), 3);
    lb.branch(&mut a, "s_cbranch_execz", d20);
    let push = |a: &mut Asm, lo: u16, data: u16| {
        if plain & 2 == 0 {
            a.vop2_sdwa("v_min_u32", lo, V(38), V(38), DWORD, WORD_0, WORD_1);
        } else {
            a.vop2("v_and_b32", lo, L(0xffff), 38);
        }
        a.vop3("v_med3_u32", lo + 1, &[S(40), L(0x7000_0000), V(38)], Mods::default());
        if plain & 4 == 0 {
            a.vop3p("v_pk_add_i16", 38, &[L(0x0004_0080), V(38)], 0, 3, 0, 0);
        } else {
            a.vop2("v_add_u32", 38, L(0x0004_0080), 38);
        }
        if plain & 128 == 0 {
            a.flat("flat_store_dword", 0, lo, data);
        } else {
            a.ds("ds_write_b32", 0, lo, data, 0, 0);
        }
    };
    push(&mut a, 18, 3); // 0xcf8
    lb.bind(&a, d20);
    a.sop1("s_mov_b32", exec, S(10)); // 0xd20
    push(&mut a, 18, 2);
    lb.bind(&a, d4c);
    a.sop1("s_mov_b32", exec, S(9)); // 0xd4c
    push(&mut a, 2, 1);
    lb.bind(&a, d78);
    a.sop1("s_mov_b32", exec, S(8)); // 0xd78
    lb.bind(&a, d7c);
    a.sop2("s_andn2_b32", exec, S(45), S(exec)); // 0xd7c
    lb.branch(&mut a, "s_cbranch_execz", l1368); // 0xd80
    // The leaf's hit test's stand-in: (thread + pass) & 3 != 1.
    a.vop2("v_add_u32", 88, S(61), 84);
    a.vop2("v_and_b32", 88, I(3), 88);
    a.vopc("v_cmp_lg_u32", I(1), 88);
    a.sop1("s_and_saveexec_b32", 8, Code(vcc)); // 0xdb4
    a.vop3("v_writelane_b32", 83, &[S(8), I(19)], Mods::default()); // 0xdb8
    lb.branch(&mut a, "s_cbranch_execz", l1350); // 0xdc0
    // More lanes off in the leaf's tests (0xdcc, 0xe04 s_and_saveexec_b32 s46, 0x1328, 0x132c).
    a.vop2("v_xor_b32", 53, S(61), 84);
    a.vop2("v_and_b32", 53, I(5), 53);
    a.vopc("v_cmpx_lg_u32", I(5), 53);
    lb.branch(&mut a, "s_cbranch_execz", l1350);
    a.sop1("s_mov_b32", 46, S(exec));
    a.vop2("v_and_b32", 54, I(6), 84);
    a.vopc("v_cmpx_lg_u32", I(2), 54);
    a.sop1("s_mov_b32", exec, S(46));
    a.vop2("v_and_b32", 54, I(9), 40);
    a.vopc("v_cmpx_lg_u32", I(9), 54);
    lb.bind(&a, l1350);
    a.vop3("v_readlane_b32", 8, &[V(83), I(19)], Mods::default()); // 0x1350
    a.sop1("s_mov_b32", exec, S(8)); // 0x1358
    a.vop2("v_add_u32", 85, I(1), 85); // (counted: an entry visited)
    a.vop2("v_lshlrev_b32", 16, I(3), 39); // 0x135c
    a.vopc("v_cmpx_gt_i32", I(0), 17); // 0x1360
    a.vop1("v_mov_b32", 16, I(-1)); // 0x1364
    lb.bind(&a, l1368);
    a.sop1("s_mov_b32", exec, S(45)); // 0x1368
    a.sop1("s_mov_b32", vcc_hi, S(45)); // 0x136c
    a.vopc("v_cmpx_eq_u32", I(-1), 16); // 0x1370
    lb.branch(&mut a, "s_cbranch_execz", l13c8); // 0x1374
    if plain & 8 == 0 {
        a.vopc_sdwa("v_cmp_eq_u32", None, V(38), S(38), WORD_1, WORD_0); // 0x1378
    } else {
        a.vop2("v_lshrrev_b32", 90, I(16), 38);
        a.vopc("v_cmp_eq_u32", L(0xff84), 90);
    }
    a.sop2("s_andn2_b32", 39, S(39), Code(vcc)); // 0x1380
    a.sop2("s_and_b32", exec, S(39), S(exec)); // 0x1384
    lb.branch(&mut a, "s_cbranch_execz", l13c8); // 0x1388
    if plain & 4 == 0 {
        a.vop3p("v_pk_sub_i16", 38, &[V(38), L(0x0004_0080)], 0, 3, 0, 0); // 0x138c
    } else {
        a.vop2("v_subrev_u32", 38, L(0x0004_0080), 38);
    }
    a.sop1("s_mov_b32", vcc, S(exec)); // 0x1398
    a.vop2("v_lshrrev_b32", 0, I(16), 38); // 0x139c
    if plain & 16 == 0 {
        a.vopc_sdwa("v_cmpx_lt_i16", None, V(38), S(37), WORD_1, DWORD); // 0x13a0
    }
    if plain & 32 == 0 {
        a.vop1_sdwa("v_mov_b32", 0, V(38), DWORD, WORD_0); // 0x13a8
    } else {
        a.vop2("v_and_b32", 0, L(0xffff), 38);
    }
    a.ds("ds_read_b32", 16, 0, 0, 0, 0); // 0x13b0
    a.sop2("s_andn2_b32", exec, Code(vcc), S(exec)); // 0x13b8
    lb.branch(&mut a, "s_cbranch_execz", l13c8); // 0x13bc (the stack's scratch part: never reached here)
    a.scratch("scratch_load_dword", 16, 0, 0, None, 0); // 0x13c0
    lb.bind(&a, l13c8);
    a.sop1("s_mov_b32", exec, Code(vcc_hi)); // 0x13c8
    a.sop1("s_not_b32", vcc, S(39)); // 0x13cc
    a.sopp("s_waitcnt", 0); // 0x13d0
    a.vop2("v_and_b32", 0, I(7), 16); // 0x13d4
    if plain & 64 == 0 {
        a.vopc_sdwa("v_cmp_lt_u32", Some(vcc_hi), I(3), V(0), DWORD, DWORD); // 0x13d8
    } else {
        a.vop3("v_cmp_lt_u32", vcc_hi, &[I(3), V(0)], Mods::default());
    }
    a.sop2("s_nor_b32", vcc, Code(vcc_hi), Code(vcc)); // 0x13e0
    a.sop1("s_and_saveexec_b32", vcc, Code(vcc)); // 0x13e4
    lb.branch(&mut a, "s_cbranch_execz", l13fc); // 0x13e8
    a.vop2("v_lshrrev_b32", 0, I(3), 16); // 0x13ec
    if plain & 256 == 0 {
        a.mubuf("buffer_load_dwordx2", 16, 0, 24, I(0), 0, false, true); // 0x13f0
    } else {
        a.vop2("v_lshlrev_b32", 90, I(3), 0);
        a.vop2("v_add_u32", 90, L(lists_at * 4), 90);
        a.mubuf("buffer_load_dwordx2", 16, 90, 0, I(0), 0, true, false);
    }
    a.vop2("v_add_u32", 39, I(1), 0); // 0x13f8
    lb.bind(&a, l13fc);
    a.sop2("s_and_b32", exec, Code(vcc), S(39)); // 0x13fc
    a.sopc("s_cmp_lt_u32", S(61), L(PASSES_STACK));
    lb.branch(&mut a, "s_cbranch_scc0", end);
    let back = {
        a.sopp("s_cbranch_execnz", 0); // 0x1400
        a.words().len() - 1
    };
    lb.bind(&a, end);
    a.sopp("s_waitcnt", 0);
    a.sop1("s_mov_b32", exec, I(-1));
    for (slot, v) in [40u16, 85].into_iter().enumerate() {
        a.mubuf("buffer_store_dword", v, 89, 4, I(0), (slot as u32 * threads * 4) as u16, true, false);
    }
    a.end();
    let mut w = lb.patch(a.words());
    let to = lb.at[top].unwrap() as i32;
    w[back] |= (to - (back as i32 + 1)) as i16 as u16 as u32;

    let mut input: Vec<u32> = (0..threads).map(|_| boxp(0)).collect();
    input.extend(tr.nodes.iter().flatten());
    input.extend(tr.lists.iter().flatten());
    let mut expect = vec![UNWRITTEN; 2 * threads as usize];
    for t in 0..threads {
        let (passes, visited) = reference(t, &tr);
        expect[t as usize] = passes;
        expect[(threads + t) as usize] = visited;
    }
    let plain_name = if plain == 0 { String::new() } else { format!(", plain {plain:#x}") };
    Case { name: format!("leaf walk with its stack (#23), lists' V# word 3 {word3:#x}{plain_name}{label}, wave32 x{waves}"), wave64: false, waves, lds: 0x1000 * waves, code: w, input, expect, slots: vec![] }
}

/// 0x13f0 alone: `buffer_load_dwordx2 v[16:17], v0, s[24:27] idxen` through a V# of stride 8 (the lists'),
/// each lane its index; both dwords stored. The game's V# word 3 is 0x16204.
fn strided_load(word3: u32) -> Case {
    let threads = 32;
    let records = 40u32;
    let at = threads; // the records' first dword in the input
    let mut a = Asm::new();
    a.vop2("v_lshlrev_b32", 89, I(2), 0);
    // Lane l reads record l + 5 (the last ones past the lanes' own count).
    a.vop2("v_add_u32", 0, I(5), 0);
    lists_vsharp(&mut a, at, records, word3);
    a.mubuf("buffer_load_dwordx2", 16, 0, 24, I(0), 0, false, true);
    a.sopp("s_waitcnt", 0);
    a.mubuf("buffer_store_dword", 16, 89, 4, I(0), 0, true, false);
    a.mubuf("buffer_store_dword", 17, 89, 4, I(0), (threads * 4) as u16, true, false);
    a.end();
    let mut input: Vec<u32> = vec![0; threads as usize];
    for r in 0..records {
        input.push(0x1000 + r);
        input.push(0x8000_0000 | 0x2000 + r);
    }
    let mut expect = vec![UNWRITTEN; 2 * threads as usize];
    for l in 0..threads {
        let r = l + 5;
        expect[l as usize] = 0x1000 + r;
        expect[(threads + l) as usize] = 0x8000_0000 | 0x2000 + r;
    }
    Case { name: format!("buffer_load_dwordx2 idxen through a V# of stride 8, word 3 {word3:#x}"), wave64: false, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// Passes at most of the walk with its stack.
const PASSES_STACK: u32 = 1024;

pub fn cases() -> Vec<Case> {
    // (The lists' V# word 3: the game's 0x16204 (DST_SEL_X 4, DST_SEL_Y 0, FORMAT 32_FLOAT) and one with
    // DST_SEL XYZW: an untyped load ignores the selects.)
    let xyzw = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12;
    let mut v = vec![strided_load(0x16204), strided_load(xyzw), walk(1), walk(2), walk_stack(1, 0x16204), walk_stack(2, 0x16204), walk_stack(1, xyzw), walk_stack(2, xyzw)];
    if let Ok(path) = std::env::var("DS_CONF_WALK_LISTS") {
        for w in [1, 2] {
            match real_trees(&path, 32 * w) {
                Ok(tr) => v.push(walk_stack_on(w, 0x16204, 0, tr, ", a game's lists")),
                Err(e) => eprintln!("DS_CONF_WALK_LISTS: {e}"),
            }
        }
    }
    // (`DS_CONF_WALK_BISECT=1`: each replaceable instruction plain once, and all of them.)
    if std::env::var("DS_CONF_WALK_BISECT").is_ok_and(|v| v == "1") {
        v.extend((0..9).map(|b| walk_stack_with(1, 0x16204, 1 << b)));
        v.push(walk_stack_with(1, 0x16204, 0x1ff));
    }
    v
}

#[cfg(test)]
mod tests {
    /// The forms the walk with its stack takes: one wave of 32 with native waves runs on the device's EXEC
    /// (as the game's walk does: 'not in lockstep'), without them in lockstep. (The end test alone needs
    /// neither: it translates as plain per-lane code.)
    #[test]
    fn forms() {
        for native in [true, false] {
            crate::translate::NATIVE_WAVES_HERE.with(|c| c.set(Some(native)));
            let c = super::walk_stack(1, 0x16204);
            let code = crate::decode_program(&c.code).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = crate::translate::tests::cs_spec([c.threads(), 1, 1]);
            spec.wave_sg64 = true;
            spec.user_sgprs = 8;
            spec.wave64 = false;
            spec.cs_rsrc2 = c.rsrc2();
            let out = crate::translate::translate(&code, &plan, &spec).unwrap();
            println!("native {native}: sg_waves {} warnings {:?} census {}", out.sg_waves, out.warnings, crate::translate::lockstep_census(&spec, &code));
            let own = out.warnings.iter().any(|w| w.contains("not in lockstep"));
            assert!(out.lockstep || own, "native {native}: neither lockstep nor on the device's EXEC: {:?}", out.warnings);
            assert_eq!(own, native, "native {native}: {:?}", out.warnings);
        }
    }
}
