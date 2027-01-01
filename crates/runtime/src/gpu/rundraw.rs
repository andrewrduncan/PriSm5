//! Draws of `--conformance`: a front half and a geometry half joined and run as a mesh stage
//! (`shaders::draws_fused`), through the whole GPU path as `rundispatch`'s dispatches are.
//!
//! The front half leaves each vertex's number in LDS. The geometry half draws a triangle over the
//! whole target for each input primitive, into the layer in the low three bits of the primitive's
//! first vertex, and passes on the three numbers. The pixel stage stores, per layer and pixel, the
//! three numbers and the layer it reads from its ancillary input. What is stored follows from the
//! draw alone ([`expected`]); layers no primitive chose stay unwritten.

use super::rundispatch::{guest, wait_label};
use crate::mem;
use rdna::asm::{Asm, Mods, Src, Src::*};

/// The target's side in pixels, its layers.
const SIDE: usize = 16;
const LAYERS: usize = 8;
const UNWRITTEN: u32 = 0xDEAD_BEEF;
/// VGT_INDX_OFFSET of every draw (added to its vertex numbers).
const FIRST: u32 = 8;

/// SPI_PS_INPUT_ADDR: PERSP_CENTER (v0, v1), POS_X (v2), POS_Y (v3), ANCILLARY (v4).
const PS_INPUTS: u32 = 1 << 1 | 1 << 8 | 1 << 9 | 1 << 13;

const EXEC: u16 = 126;
const M0: u16 = 124;
const MINUS_ONE_F: Src = Code(243);
const ONE_F: Src = Code(242);

enum Vertices {
    Count(u32),
    /// Indices and their size in bytes; the first lies one index past the buffer's start.
    Indexed(Vec<u32>, u32),
}

/// What the pixel stage does.
#[derive(Clone, Copy, PartialEq)]
enum Pix {
    /// Stores the primitive's numbers and its layer.
    Store,
    /// Makes a word as visibility passes do (a flag constant chosen by an SDWA select of two
    /// inline constants, ORed with the XOR of the three vertices' flat values), stores it, and
    /// exports it to a 32-bit integer target; `mask`: with a sample-mask export before it.
    Word { mask: bool },
}

struct Case {
    name: &'static str,
    /// VGT_PRIMITIVE_TYPE: 2 line list (both halves one program, `shaders::merged_lines`), 4
    /// triangle list, 6 strip.
    prim: u32,
    vertices: Vertices,
    pix: Pix,
}

fn cases() -> Vec<Case> {
    // Seven triangles in subgroups of four; the layers of the first vertices (low three bits) all differ, one is left out.
    let indices: Vec<u32> = [5u32, 0, 3, 7, 2, 6, 1].iter().enumerate().flat_map(|(p, l)| [(11 * p as u32 + 3) * 8 + l, 1000 - 7 * p as u32, 40 + p as u32]).collect();
    vec![
        Case { name: "geometry stage: triangle list", prim: 4, vertices: Vertices::Count(21), pix: Pix::Store },
        Case { name: "geometry stage: triangle strip", prim: 6, vertices: Vertices::Count(9), pix: Pix::Store },
        Case { name: "geometry stage in one program: line list", prim: 2, vertices: Vertices::Count(8), pix: Pix::Store },
        Case { name: "geometry stage: 16-bit indices", prim: 4, vertices: Vertices::Indexed(indices.clone(), 2), pix: Pix::Store },
        Case { name: "geometry stage: 32-bit indices", prim: 4, vertices: Vertices::Indexed(indices.iter().map(|i| i + 0x2_0000).collect(), 4), pix: Pix::Store },
        Case { name: "pixel stage: a select of two inline constants ORed into an exported integer word", prim: 4, vertices: Vertices::Count(21), pix: Pix::Word { mask: false } },
        Case { name: "pixel stage: the same word after a sample-mask export", prim: 4, vertices: Vertices::Count(21), pix: Pix::Word { mask: true } },
    ]
}

/// The vertex numbers of each input primitive.
fn primitives(case: &Case) -> Vec<[u32; 3]> {
    let raw: Vec<[u32; 3]> = match &case.vertices {
        Vertices::Count(n) if case.prim == 6 => (0..n - 2).map(|p| if p % 2 == 0 { [p, p + 1, p + 2] } else { [p, p + 2, p + 1] }).collect(),
        Vertices::Count(n) if case.prim == 2 => (0..n / 2).map(|p| [2 * p, 2 * p + 1, 2 * p + 1]).collect(),
        Vertices::Count(n) => (0..n / 3).map(|p| [3 * p, 3 * p + 1, 3 * p + 2]).collect(),
        Vertices::Indexed(i, _) => i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
    };
    raw.into_iter().map(|t| t.map(|v| v + FIRST)).collect()
}

fn expected(case: &Case) -> Vec<u32> {
    let mut out = vec![UNWRITTEN; LAYERS * SIDE * SIDE * 4];
    for t in primitives(case) {
        let layer = (t[0] & 7) as usize;
        let px_want = match case.pix {
            Pix::Store => [t[0], t[1], t[2], layer as u32],
            Pix::Word { .. } => [word_of(t), t[0], t[0], layer as u32],
        };
        for px in out[layer * SIDE * SIDE * 4..][..SIDE * SIDE * 4].chunks_exact_mut(4) {
            px.copy_from_slice(&px_want);
        }
    }
    out
}

/// The word `Pix::Word` makes for primitive `t`: 48 or 32 by the low bit of its first number, ORed
/// with the XOR of its vertices' flat values (all three are its first number).
fn word_of(t: [u32; 3]) -> u32 {
    (if t[0] & 1 != 0 { 48 } else { 32 }) | (t[0] ^ t[0] ^ t[0])
}

/// EXP of v[`v`] to `target`.
fn exp(a: &mut Asm, target: u32, en: u32, done: bool, v: [u32; 4]) {
    a.raw(&[0xF800_0000 | en | target << 4 | (done as u32) << 11, v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24]);
}

/// The lane's number in `v`.
fn lane(a: &mut Asm, v: u16) {
    a.vop3("v_mbcnt_lo_u32_b32", v, &[I(-1), I(0)], Mods::default());
    a.vop3("v_mbcnt_hi_u32_b32", v, &[I(-1), V(v)], Mods::default());
}

/// EXEC = the lanes below s3's count at bit `at` (merged wave info: vertices at 0, primitives at 8).
fn exec_below(a: &mut Asm, at: u32) {
    a.sop2("s_bfe_u32", 20, S(3), L(8 << 16 | at));
    a.sop2("s_lshl_b32", 20, S(20), I(16));
    a.sop2("s_bfe_u64", EXEC, I(-1), S(20));
}

fn front() -> Vec<u32> {
    let mut a = Asm::new();
    vertex_part(&mut a);
    a.sop1("s_setpc_b64", 0, S(6));
    a.words()
}

fn vertex_part(a: &mut Asm) {
    exec_below(a, 0);
    lane(a, 9);
    a.vop2("v_lshlrev_b32", 9, I(2), 9);
    a.ds("ds_write_b32", 0, 9, 5, 0, 0);
    a.sop1("s_mov_b64", EXEC, I(-1));
}

fn back() -> Vec<u32> {
    let mut a = Asm::new();
    geometry_part(&mut a, false);
    a.words()
}

/// Both halves as one program, a triangle of each line.
fn merged() -> Vec<u32> {
    let mut a = Asm::new();
    vertex_part(&mut a);
    geometry_part(&mut a, true);
    a.words()
}

fn geometry_part(a: &mut Asm, lines: bool) {
    let m = Mods::default();
    a.sop1("s_mov_b64", EXEC, I(-1));
    a.sopp("s_barrier", 0);
    lane(a, 11);
    // GS_ALLOC_REQ: as many vertices and primitives as came in (three vertices a line).
    a.sop2("s_bfe_u32", 22, S(2), L(9 << 16 | 12));
    a.sop2("s_bfe_u32", 23, S(2), L(9 << 16 | 22));
    if lines {
        a.sop2("s_mul_i32", 22, S(23), I(3));
    }
    a.sop2("s_lshl_b32", 23, S(23), I(12));
    a.sop2("s_or_b32", M0, S(22), S(23));
    a.sopp("s_sendmsg", 9);
    // Primitives: the vertices v0 and v1 name (offsets of 4 per vertex); of a line, the lane's three.
    exec_below(a, 8);
    a.vop3("v_bfe_u32", 12, &[V(0), I(2), I(14)], m);
    a.vop2("v_lshrrev_b32", 13, I(18), 0);
    a.vop2("v_lshlrev_b32", 13, I(10), 13);
    a.vop2("v_lshrrev_b32", 14, I(2), 1);
    a.vop2("v_lshlrev_b32", 14, I(20), 14);
    if lines {
        // (The line's own ends are at the offsets: a wrong one draws a wrong triangle.)
        a.vop3("v_mul_lo_u32", 12, &[V(12), I(3)], m);
        a.vop2("v_lshrrev_b32", 12, I(1), 12);
        a.vop3("v_add3_u32", 13, &[V(12), I(1), I(0)], m);
        a.vop3("v_add3_u32", 14, &[V(12), I(2), I(0)], m);
        a.vop2("v_lshlrev_b32", 13, I(10), 13);
        a.vop2("v_lshlrev_b32", 14, I(20), 14);
    }
    a.vop3("v_or3_b32", 12, &[V(12), V(13), V(14)], m);
    exp(a, 20, 1, true, [12, 0, 0, 0]);
    // Vertices: corner v17 of primitive v15.
    if lines {
        a.sop2("s_lshl_b32", 20, S(22), I(16));
        a.sop2("s_bfe_u64", EXEC, I(-1), S(20));
    } else {
        exec_below(a, 0);
    }
    a.vop2("v_mul_u32_u24", 15, L(0x5556), 11);
    a.vop2("v_lshrrev_b32", 15, I(16), 15);
    a.vop2("v_mul_u32_u24", 16, I(3), 15);
    a.vop2("v_sub_u32", 17, V(11), 16);
    if lines {
        a.vop2("v_lshlrev_b32", 16, I(1), 15);
    }
    a.vop2("v_lshlrev_b32", 16, I(2), 16);
    for k in 0..if lines { 2 } else { 3 } {
        a.ds("ds_read_b32", 20 + k, 16, 0, 0, 4 * k);
    }
    a.sopp("s_waitcnt", 0);
    if lines {
        a.vop1("v_mov_b32", 22, V(21));
    }
    a.vop3("v_bfe_u32", 23, &[V(20), I(0), I(3)], m);
    a.vop1("v_mov_b32", 26, L(3.0f32.to_bits()));
    a.vop1("v_mov_b32", 27, I(0));
    a.vop1("v_mov_b32", 28, ONE_F);
    for (corner, v) in [(1, 24), (2, 25)] {
        a.vopc("v_cmp_eq_u32", I(corner), 17);
        a.vop2("v_cndmask_b32", v, MINUS_ONE_F, 26);
    }
    exp(a, 12, 0xF, false, [24, 25, 27, 28]);
    exp(a, 13, 0x4, true, [27, 27, 23, 27]);
    exp(a, 32, 0xF, false, [20, 21, 22, 20]);
    a.end();
}

/// v0, v1 barycentrics, v2, v3 the pixel, v4 ancillary; s[0:3] the output's V#, s4 the primitive mask.
fn pixel() -> Vec<u32> {
    let mut a = Asm::new();
    let m = Mods::default();
    a.sop1("s_mov_b32", M0, S(4));
    for k in 0..3 {
        // v_interp_mov_f32 v[8 + k], p0, attr0.k
        a.raw(&[0xC800_0000 | (8 + k) << 18 | 2 << 16 | k << 8 | 2]);
    }
    a.vop3("v_bfe_u32", 11, &[V(4), I(16), I(11)], m);
    a.vop1("v_cvt_u32_f32", 6, V(2));
    a.vop1("v_cvt_u32_f32", 7, V(3));
    a.vop3("v_lshl_add_u32", 7, &[V(7), I(4), V(6)], m);
    a.vop3("v_lshl_add_u32", 7, &[V(11), I(8), V(7)], m);
    a.vop2("v_lshlrev_b32", 7, I(4), 7);
    a.mubuf("buffer_store_dwordx4", 8, 7, 0, I(0), 0, true, false);
    a.vop1("v_mov_b32", 0, I(0));
    a.raw(&[0xF800_180F, 0]);
    a.end();
    a.words()
}

/// `pixel`'s address and layer, then the word of `Pix::Word` (v12), stored with the XOR (v13), the
/// first number and the layer, and exported to MRT0 (with `mask`, a sample-mask export first).
fn pixel_word(mask: bool) -> Vec<u32> {
    let mut a = Asm::new();
    let m = Mods::default();
    a.sop1("s_mov_b32", M0, S(4));
    // v_interp_mov_f32 v8 / v9 / v10, p0 / p10 / p20, attr0.x
    for (k, param) in [(0u32, 2u32), (1, 0), (2, 1)] {
        a.raw(&[0xC800_0000 | (8 + k) << 18 | 2 << 16 | param]);
    }
    a.vop3("v_bfe_u32", 11, &[V(4), I(16), I(11)], m);
    a.vop1("v_cvt_u32_f32", 6, V(2));
    a.vop1("v_cvt_u32_f32", 7, V(3));
    a.vop3("v_lshl_add_u32", 7, &[V(7), I(4), V(6)], m);
    a.vop3("v_lshl_add_u32", 7, &[V(11), I(8), V(7)], m);
    a.vop2("v_lshlrev_b32", 7, I(4), 7);
    a.vop3("v_xor3_b32", 13, &[V(8), V(9), V(10)], m);
    a.vop2("v_and_b32", 14, I(1), 8);
    a.vopc("v_cmp_lg_u32", I(0), 14);
    // v_cndmask_b32 v0, 32, 48 (SDWA, both sources inline constants), as the title has it.
    a.raw(&[0x0201_60F9, 0x8686_06A0]);
    a.vop2("v_or_b32", 12, V(0), 13);
    a.vop1("v_mov_b32", 14, V(8));
    a.vop1("v_mov_b32", 15, V(11));
    a.mubuf("buffer_store_dwordx4", 12, 7, 0, I(0), 0, true, false);
    if mask {
        // exp mrtz, off, off, v16 (all four samples), off
        a.vop1("v_mov_b32", 16, I(15));
        a.raw(&[0xF800_0084, 16 << 16]);
    }
    // exp mrt0, v12 done vm
    a.raw(&[0xF800_1801, 12]);
    a.end();
    a.words()
}

/// A PM4 type-3 packet.
fn packet(cb: &mut Vec<u32>, op: u32, body: &[u32]) {
    cb.push(3 << 30 | (body.len() as u32 - 1) << 16 | op << 8);
    cb.extend_from_slice(body);
}

/// A pixel program exporting the constant colour `rgba` (each 0 or 1) to colour target 0.
fn constant_pixel(rgba: [bool; 4]) -> Vec<u32> {
    let mut a = Asm::new();
    for (k, &one) in rgba.iter().enumerate() {
        a.vop1("v_mov_b32", k as u16, if one { ONE_F } else { I(0) });
    }
    // exp mrt0 v0, v1, v2, v3 done vm
    a.raw(&[0xF800_180F, 0x0302_0100]);
    a.end();
    a.words()
}

fn run(case: &Case) -> Result<Vec<u32>, String> {
    run_with(case, None)
}

/// `run`, or with `multi` two DRAW_INDIRECT_MULTI packets of the case's first primitive, each
/// with its own pixel program (32-bit colour exports) in place of the case's draw.
fn run_with(case: &Case, multi: Option<[u64; 2]>) -> Result<Vec<u32>, String> {
    let copy = |w: &[u32], name: &str| -> Result<u64, String> {
        let at = guest(w.len() as u64 * 4, name)?;
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), ::platform::guestspace::host(at) as *mut u32, w.len()) };
        Ok(at)
    };
    // (Both halves in one piece of memory, as a title links them.)
    let mut pair = front();
    pair.resize(pair.len().next_multiple_of(64), 0xBF80_0000);
    let back_at = pair.len() as u64 * 4;
    pair.extend(back());
    let one = case.prim == 2;
    let source = if one { merged() } else { pair };
    #[cfg(test)]
    let test_source = NGG_TEST_SOURCE.with(|p| p.borrow().clone());
    #[cfg(test)]
    let source = test_source.clone().unwrap_or(source);
    let es = copy(&source, "run-draw program")?;
    let gs = if one { es } else { es + back_at };
    #[cfg(test)]
    let gs = if test_source.is_some() { es } else { gs };
    let ps = copy(&match case.pix { Pix::Store => pixel(), Pix::Word { mask } => pixel_word(mask) }, "run-draw pixel program")?;
    let word = matches!(case.pix, Pix::Word { .. });
    let size = LAYERS * SIDE * SIDE * 4;
    let out = copy(&vec![UNWRITTEN; size], "run-draw output")?;
    // (Room for any pitch and layer alignment.)
    let target = guest(1 << 20, "run-draw target")?;
    let label = guest(mem::PAGE, "run-draw label")?;
    unsafe { std::ptr::write_volatile(::platform::guestspace::host(label) as *mut u32, 0) };

    let mut cb = Vec::new();
    let half = (SIDE / 2) as f32;
    let whole = (SIDE as u32) << 16 | SIDE as u32;
    let context: &[(u32, u32)] = &[
        (0x28C60, (target >> 8) as u32),
        (0x28E40, (target >> 40) as u32),
        (0x28C6C, (LAYERS as u32 - 1) << 13),
        // 8_8_8_8 UNORM, or 32 UINT for `Pix::Word`; linear, 2D.
        (0x28C70, if word { 4 << 2 | 4 << 8 } else { 10 << 2 }),
        (0x28C74, 0),
        (0x28EC0, (SIDE as u32 - 1) << 14 | (SIDE as u32 - 1)),
        (0x28EE0, (LAYERS as u32 - 1) | 1 << 24),
        (0x28238, 0xF),
        (0x2823C, 0xF),
        (0x28808, 0xCC_0010),
        (0x28780, 0),
        (0x28800, 0),
        // (`Pix::Word { mask }`: MASK_EXPORT_ENABLE and KILL_ENABLE, as the title's pass has them.)
        (0x2880C, if matches!(case.pix, Pix::Word { mask: true }) { 0x950 } else { 0 }),
        (0x28040, 0),
        (0x28044, 0),
        // SPI_SHADER_COL_FORMAT: 32_R for the word.
        (0x28714, if word { 1 } else { 4 }),
        (0x286CC, PS_INPUTS),
        (0x286D0, PS_INPUTS),
        (0x286D8, 1),
        (0x28644, 1 << 10),
        (0x28B54, 0x2030),
        (0x28B90, 0),
        // USE_VTX_RENDER_TARGET_INDX, VS_OUT_MISC_VEC_ENA.
        (0x2881C, 1 << 18 | 1 << 21),
        (0x28818, 0x43F),
        (0x28810, 1 << 19),
        (0x28814, 0),
        (0x28408, FIRST),
        (0x2843C, half.to_bits()),
        (0x28440, half.to_bits()),
        (0x28444, half.to_bits()),
        (0x28448, half.to_bits()),
        (0x2844C, 1f32.to_bits()),
        (0x28450, 0),
        (0x28030, 0),
        (0x28034, whole),
        (0x28204, 1 << 31),
        (0x28208, whole),
        (0x28240, 1 << 31),
        (0x28244, whole),
        (0x28250, 1 << 31),
        (0x28254, whole),
        (0x282D0, 0),
        (0x282D4, 1f32.to_bits()),
    ];
    for &(at, v) in context {
        packet(&mut cb, 0x69, &[(at - 0x28000) / 4, v]);
    }
    #[cfg(test)]
    if test_source.is_some() {
        // NGG enabled, no fused geometry stage or passthrough: byte offsets of four.
        packet(&mut cb, 0x69, &[(0x28B54 - 0x28000) / 4, 0x2000]);
        packet(&mut cb, 0x69, &[(0x28AAC - 0x28000) / 4, 4]);
    }
    if multi.is_some() {
        // SPI_SHADER_COL_FORMAT 32_ABGR.
        packet(&mut cb, 0x69, &[(0x28714 - 0x28000) / 4, 9]);
    }
    let v = rdna::conformance::raw_buffer(out, size as u32 * 4);
    let shader: &[(u32, u32)] = &[
        (0xC8, (es >> 8) as u32),
        (0xC9, (es >> 40) as u32),
        (0x88, (gs >> 8) as u32),
        (0x89, (gs >> 40) as u32),
        (0x8A, super::rundispatch::RSRC1_TITLE),
        // No user data; LDS_SIZE 1 (128 dwords).
        (0x8B, 1 << 19),
        (0x08, (ps >> 8) as u32),
        (0x09, (ps >> 40) as u32),
        (0x0A, super::rundispatch::RSRC1_TITLE),
        (0x0B, 4 << 1),
        (0x0C, v[0]),
        (0x0D, v[1]),
        (0x0E, v[2]),
        (0x0F, v[3]),
    ];
    for &(at, v) in shader {
        packet(&mut cb, 0x76, &[at, v]);
    }
    // (Subgroups of 4 primitives, 64 vertices; 4 vertices, two lines.)
    for (at, v) in [(0x242, case.prim), (0x24A, 0), (0x25B, 4 | if one { 4 } else { 64 } << 9)] {
        packet(&mut cb, 0x79, &[at, v]);
    }
    packet(&mut cb, 0x2F, &[1]);
    if let Some(programs) = multi {
        // One record: three vertices (one primitive), one instance.
        let args = copy(&[3, 1, 0, 0], "run-draw indirect arguments")?;
        packet(&mut cb, 0x11, &[1, args as u32, (args >> 32) as u32]);
        for at in programs {
            packet(&mut cb, 0x76, &[0x08, (at >> 8) as u32]);
            packet(&mut cb, 0x76, &[0x09, (at >> 40) as u32]);
            packet(&mut cb, 0x2C, &[0, 0, 0, 0, 1, 0, 0, 16, 2]);
        }
    } else {
    match &case.vertices {
        Vertices::Count(n) => packet(&mut cb, 0x2D, &[*n, 2]),
        Vertices::Indexed(indices, bytes) => {
            let mut data = vec![0xFFu8; *bytes as usize];
            for i in indices {
                data.extend_from_slice(&i.to_le_bytes()[..*bytes as usize]);
            }
            data.resize(data.len().next_multiple_of(4), 0xFF);
            let words: Vec<u32> = data.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let at = copy(&words, "run-draw indices")? + *bytes as u64;
            packet(&mut cb, 0x2A, &[(*bytes == 4) as u32]);
            packet(&mut cb, 0x27, &[indices.len() as u32, at as u32, (at >> 32) as u32, indices.len() as u32, 0]);
        }
    }
    }
    let used = cb.len();
    // The end-of-pipe label, by the library's writer (its cursor as in `Dispatch::run`).
    let cb_len = 64 * 1024u64;
    let cb_mem = guest(cb_len, "run-draw command buffer")?;
    unsafe { std::ptr::copy_nonoverlapping(cb.as_ptr(), ::platform::guestspace::host(cb_mem) as *mut u32, used) };
    let mut st = [cb_mem, cb_mem + cb_len, cb_mem + used as u64 * 4, cb_mem + cb_len, 0, 0, 0u64, 0];
    let stp = st.as_mut_ptr() as u64;
    if unsafe { crate::hle::libs::agc_cmd::sceAgcCbReleaseMem(stp, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) } == 0 {
        return Err("command buffer writers failed".into());
    }
    let dwords = ((unsafe { std::ptr::read_volatile((stp + 16) as *const u64) } - cb_mem) / 4) as u32;
    super::submit(super::GFX, vec![(cb_mem, dwords)]);
    super::enqueue(super::GFX, Vec::new(), Some(super::Ctl::Finish));
    wait_label(label, cb_mem, dwords)?;
    let stored = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(out) as *const u32, size) }.to_vec();
    if word {
        // The target's layer 0 as the GPU holds it, against the word layer 0's primitive stored.
        let t = super::desc::Tsharp::decode(&[
            (target >> 8) as u32,
            (target >> 40) as u32 | 20 << 20 | ((SIDE as u32 - 1) & 3) << 30,
            (SIDE as u32 - 1) >> 2 | (SIDE as u32 - 1) << 14,
            0x204 | 13 << 28,
            LAYERS as u32 - 1,
            0,
            0,
            0,
        ]);
        let (raw, w, h, texel) = super::images::with(|im| im.snapshot_raw(&t)).map_err(|e| format!("target: {e}"))?;
        let want = stored[0];
        let got: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if texel != 4 || w as usize != SIDE || h as usize != SIDE {
            return Err(format!("target: {w}x{h}, {texel} bytes a texel"));
        }
        if let Some(p) = got.iter().position(|&g| g != want) {
            return Err(format!("target: {} of {} pixels differ from the stored word; at ({}, {}) want {want:#x} got {:#x}", got.iter().filter(|&&g| g != want).count(), got.len(), p % SIDE, p / SIDE, got[p]));
        }
    }
    Ok(stored)
}

/// Per layer, what differs (`x, y`: the first pixel that does).
fn differences(want: &[u32], got: &[u32]) -> Vec<String> {
    let n = SIDE * SIDE * 4;
    let mut out = Vec::new();
    for (l, (w, g)) in want.chunks_exact(n).zip(got.chunks_exact(n)).enumerate() {
        let bad: Vec<usize> = (0..SIDE * SIDE).filter(|p| w[4 * p..][..4] != g[4 * p..][..4]).collect();
        if let Some(&p) = bad.first() {
            out.push(format!("layer {l}: {} of {} pixels; at ({}, {}) want {:x?} got {:x?}", bad.len(), SIDE * SIDE, p % SIDE, p / SIDE, &w[4 * p..][..4], &g[4 * p..][..4]));
        }
    }
    out
}

/// Runs the cases; (failed, all). Without the mesh route (`DS_GS_MESH=1`): none, and says so.
pub fn conformance() -> (usize, usize) {
    if !super::shaders::gs_mesh_on() {
        println!("SKIP geometry stage draws (DS_GS_MESH=1 and mesh shaders needed)");
        return (0, 0);
    }
    let all = cases();
    let mut failed = 0;
    for case in &all {
        let bad = run(case).map_or_else(|e| vec![e], |got| differences(&expected(case), &got));
        println!("{} {}", if bad.is_empty() { "PASS" } else { "FAIL" }, case.name);
        failed += !bad.is_empty() as usize;
        for b in bad {
            println!("  {b}");
        }
    }
    let bad = capture_reads_own_draw();
    println!("{} {CAPTURE_CASE}", if bad.is_empty() { "PASS" } else { "FAIL" });
    for b in &bad {
        println!("  {b}");
    }
    (failed + !bad.is_empty() as usize, all.len() + 1)
}

const CAPTURE_CASE: &str = "capture: each per-draw read of a watched pixel shows its own multi-draw";

/// Two multi-draws into the same pixel, red then green, in one captured frame with that pixel
/// watched: the read after each must show that draw's colour (a draw recorded inside a
/// multi-draw packet completes before the capture reads its target).
fn capture_reads_own_draw() -> Vec<String> {
    let copy = |w: &[u32], name: &str| -> Result<u64, String> {
        let at = guest(w.len() as u64 * 4, name)?;
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), ::platform::guestspace::host(at) as *mut u32, w.len()) };
        Ok(at)
    };
    let programs = match (copy(&constant_pixel([true, false, false, true]), "run-draw red"), copy(&constant_pixel([false, true, false, true]), "run-draw green")) {
        (Ok(r), Ok(g)) => [r, g],
        (Err(e), _) | (_, Err(e)) => return vec![e],
    };
    let at = (SIDE / 2) as u32;
    super::capture::test_begin(at, at);
    let ran = run_with(&cases()[0], Some(programs));
    let text = super::capture::test_end();
    if let Err(e) = ran {
        return vec![e];
    }
    let reads: Vec<String> = text.lines().filter(|l| l.contains("target after draw:")).map(|l| l.trim().to_string()).collect();
    let words: Vec<Option<String>> = reads.iter().map(|l| l.split(&format!("px({at},{at}) ")).nth(1).map(|r| r.split(['(', ';']).next().unwrap_or("").trim().to_string())).collect();
    let mut bad = check_own_reads(&words);
    if !bad.is_empty() {
        bad.extend(reads.into_iter().map(|r| format!("read: {r}")));
    }
    bad
}

/// What `capture_reads_own_draw` read after each draw (`<now>` or `<before> -> <now>`; None: no
/// change printed): red (ff0000ff as the capture prints RGBA8 words) then green (ff00ff00).
fn check_own_reads(words: &[Option<String>]) -> Vec<String> {
    let now = |w: &Option<String>| w.as_ref().map(|s| s.rsplit(" -> ").next().unwrap_or("").to_string());
    match words {
        [a, b] if now(a).as_deref() == Some("ff0000ff") && now(b).as_deref() == Some("ff00ff00") => Vec::new(),
        [a, b] => vec![format!("after the red draw {:?}, after the green draw {:?} (want ff0000ff, then ff00ff00)", now(a), now(b))],
        _ => vec![format!("{} reads of the target, want 2", words.len())],
    }
}

#[cfg(test)]
thread_local! {
    static NGG_TEST_SOURCE: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(all(test, gpu_vulkan))]
#[path = "ngg_triangle_test.rs"]
mod ngg_triangle_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_decode_and_layers_differ() {
        for (words, last) in [(front(), "s_setpc_b64"), (back(), "s_endpgm"), (merged(), "s_endpgm"), (pixel(), "s_endpgm"), (pixel_word(false), "s_endpgm"), (pixel_word(true), "s_endpgm")] {
            let code = rdna::decode_program(&words).unwrap();
            assert!(code.iter().all(|i| i.name().is_some()));
            assert_eq!(code.last().unwrap().name(), Some(last));
        }
        assert_eq!((super::word_of([8, 9, 10]), super::word_of([11, 12, 13])), (0x28, 0x3B));
        for case in cases() {
            // (Lines start at every second vertex: four of them reach every layer they can.)
            let count = if case.prim == 2 { 4 } else { 7 };
            let mut layers: Vec<u32> = primitives(&case).iter().map(|t| t[0] & 7).collect();
            assert_eq!(layers.len(), count, "{}", case.name);
            layers.sort();
            layers.dedup();
            assert_eq!(layers.len(), count, "{}", case.name);
        }
    }

    #[test]
    fn a_read_of_the_draw_before_is_told() {
        let w = |s: &str| Some(s.to_string());
        assert!(check_own_reads(&[w("ff0000ff"), w("ff0000ff -> ff00ff00")]).is_empty());
        // One draw late: the first read still holds the target before, the second the red draw.
        assert_eq!(check_own_reads(&[w("00000000"), w("00000000 -> ff0000ff")]).len(), 1);
        assert_eq!(check_own_reads(&[w("ff0000ff")]).len(), 1);
    }

    #[test]
    fn a_wrong_layer_is_told() {
        let want = expected(&cases()[0]);
        assert!(differences(&want, &want).is_empty());
        let mut got = want.clone();
        got[3] ^= 1;
        assert_eq!(differences(&want, &got).len(), 1);
    }
}
