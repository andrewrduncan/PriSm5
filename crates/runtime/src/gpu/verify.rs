//! Self-checks of two simple title kernels (`DS_GPU_VERIFY=1`): after the GPU
//! has run them, their outputs are compared with the expected guest memory
//! contents. Kernels are recognized by their exact instruction sequence (from
//! the captured front-end frame):
//! - fill: `dst[i] = (s4, s5, s6, s7)` for i = group * 64 + thread, V# in s[0:3];
//! - copy: `dst[i] = src[i % n]` for i < count, src V# s[0:3], dst V# s[4:7],
//!   {count, n} read from the constant buffer V# s[8:11].
//!
//! Also (`DS_SHADOW_SHARE_CHECK=<n>`): every n-th copy in of a written-buffer
//! shadow from a shared copy (`tune shadow_share`) is compared with guest
//! memory at that point of the GPU's work (both copied to a readback buffer
//! there; any difference is a stale shared copy, or a CPU write racing it).
//!
//! A copy's expected values are the source as the command processor found
//! it (`snapshot_source`), when no GPU work or deferred CP write still wrote
//! it: read at completion, sources the title updates every frame (animation
//! data) made the check fail spuriously. Others are unverifiable, and so
//! are checks whose destination later work writes again (later in the
//! batch, or a later batch: the title copies into one staging range from
//! many sources).

use super::desc::Vsharp;
use super::shaders::Prepared;
use std::sync::atomic::{AtomicU64, Ordering};

static PASSED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static UNCHECKED: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_VERIFY").ok().as_deref() == Some("1"))
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Fill,
    Copy,
    Shared,
    /// An indirect draw's arguments as the command processor read them (`DS_ARGS_CHECK=1`):
    /// compared with guest memory once the draw's batch completed (its write-backs and every
    /// earlier batch's landed), so a read made before a write it should have waited for shows.
    Args,
}

/// `DS_ARGS_CHECK=1` (diagnosis): indirect draws' arguments checked after their batch.
pub fn args_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_ARGS_CHECK").ok().as_deref() == Some("1"))
}

/// [checked, differed, unverifiable (written again by later work)].
pub static ARGS_CHECKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A check of the `words` an indirect draw read at `addr` (vertex program `vs`, flip `flip`,
/// recorded on `thread`).
pub fn args_check(addr: u64, words: &[u32], vs: u64, flip: u64) -> Check {
    Check { kind: Kind::Args, addr, threads: vs, user: words.to_vec(), expected: Some((flip, 0, Vec::new())), writes_mark: 0, overwritten: false, staging: None }
}

fn args(name: &str, c: &Check) {
    ARGS_CHECKS[0].fetch_add(1, Ordering::Relaxed);
    if c.overwritten {
        ARGS_CHECKS[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let n = c.user.len();
    if !super::cp::guest_readable(c.addr, 4 * n as u64) {
        return;
    }
    let now: Vec<u32> = (0..n).map(|i| unsafe { std::ptr::read_volatile((c.addr + 4 * i as u64) as *const u32) }).collect();
    if now != c.user {
        let k = ARGS_CHECKS[1].fetch_add(1, Ordering::Relaxed);
        if k < 200 {
            let flip = c.expected.as_ref().map_or(0, |e| e.0);
            crate::warn!("gpu[{name}] args check: draw arguments at {:#x} (vs {:#x}, flip {flip}) read {:?}, after its batch {:?}", c.addr, c.threads, c.user, now);
        }
    }
}

/// The status line of the arguments checks ("" when off).
pub fn args_line() -> String {
    if !args_check_on() {
        return String::new();
    }
    let v: Vec<u64> = ARGS_CHECKS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("    indirect draw arguments checked after their batches (`DS_ARGS_CHECK`): {} checked, {} differed, {} written again by later work\n", v[0], v[1], v[2])
}

/// A readback buffer holding guest memory and the shared copy of a window
/// (`Kind::Shared`), each `len` bytes; freed with the check.
pub struct Staging {
    buf: crate::gpu::hal::Buffer,
    mem: crate::gpu::hal::Memory,
    ptr: usize,
    len: u64,
    window: (u64, u64),
}

impl Drop for Staging {
    fn drop(&mut self) {
        crate::gpu::hal::free_buffer(self.buf, self.mem);
    }
}

/// `DS_SHADOW_SHARE_CHECK=<n>`: check every n-th copy in from a shared copy
/// (0: none).
pub fn share_check_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_SHADOW_SHARE_CHECK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// A check of a shared copy of `window` (`len` bytes): the caller records
/// copies of guest memory to `buf` [0, len) and of the shared copy to [len,
/// 2 len), then a barrier for the host's reads. None: no readback memory.
pub fn shared_check(window: (u64, u64), len: u64) -> Option<(Check, crate::gpu::hal::Buffer)> {
    let (buf, mem, ptr) = crate::gpu::hal::host_buffer(2 * len, crate::gpu::hal::BufUsage::TRANSFER_DST).ok()?;
    let staging = Staging { buf, mem, ptr: ptr as usize, len, window };
    Some((Check { kind: Kind::Shared, addr: window.0, threads: 0, user: Vec::new(), expected: None, writes_mark: 0, overwritten: false, staging: Some(staging) }, buf))
}

pub struct Check {
    kind: Kind,
    addr: u64,
    threads: u64,
    user: Vec<u32>,
    /// Copy: (count, modulus, sampled destination indices with the source
    /// values expected there), taken when the dispatch was recorded.
    expected: Option<(u64, u64, Vec<(u64, u32)>)>,
    /// Number of the batch's guest writes recorded up to and including this
    /// dispatch (later ones may overwrite the destination).
    pub writes_mark: usize,
    /// The destination was written again later in the batch.
    pub overwritten: bool,
    /// `Kind::Shared`: the readback buffer.
    staging: Option<Staging>,
}

const FILL: &[&str] = &["v_lshl_add_u32", "v_mov_b32", "v_mov_b32", "v_mov_b32", "v_mov_b32", "buffer_store_format_xyzw", "s_endpgm"];
const COPY: &[&str] = &[
    "s_inst_prefetch",
    "v_lshl_add_u32",
    "s_buffer_load_dword",
    "s_waitcnt",
    "v_cmpx_gt_u32",
    "s_cbranch_execz",
    "s_buffer_load_dword",
    "s_waitcnt",
    "v_cvt_f32_u32",
    "s_sub_i32",
    "v_rcp_iflag_f32",
    "v_mul_f32",
    "v_cvt_u32_f32",
    "v_readfirstlane_b32",
    "s_mul_i32",
    "s_mul_hi_u32",
    "v_add_u32",
    "v_mul_hi_u32",
    "v_mul_lo_u32",
    "v_sub_u32",
    "v_cmp_le_u32",
    "v_subrev_u32",
    "v_cndmask_b32",
    "v_cmp_le_u32",
    "v_subrev_u32",
    "v_cndmask_b32",
    "buffer_load_format_x",
    "s_waitcnt",
    "buffer_store_format_x",
    "s_endpgm",
];

fn matches(insts: &[rdna::Inst], want: &[&str]) -> bool {
    insts.len() == want.len() && insts.iter().zip(want).all(|(i, w)| i.name() == Some(*w))
}

/// Whether a program is the fill kernel: v_mov_b32 v0..v3 from s4..s7, then
/// store v0..v3 at index v4 through the V# in s[0:3].
fn is_fill(p: &Prepared) -> bool {
    if !matches(&p.insts, FILL) {
        return false;
    }
    let movs_ok = (0..4).all(|k| p.insts[1 + k].src(0) == 4 + k as u16 && p.insts[1 + k].vdst() == k as u16);
    let st = &p.insts[5];
    movs_ok && st.buf_srsrc() == 0 && st.vdst() == 0 && st.buf_vaddr() == 4 && st.buf_idxen()
}

/// The constant fill kernel: the element index (`v_lshl_add_u32`, as the fill kernel's), a
/// `v_mov_b32` of an inline 0 or -1 and one `buffer_store_format_x` of it at that index through
/// the V# in s[0:3]. Star Wars Galactic Racer clears its display buffers' CMASK so every frame
/// (cs 0x107f04fb00, 2026-12-15): not known, each clear was read back after a GPU drain.
///
/// The same kernel takes its word from the user SGPR after the V#, s4 (Madden 27's cs 0x1120003100,
/// 38 dispatches a frame: it clears depth by HTILE 0xfffc000f, "nothing cleared", and zeros over
/// the depth itself. Not known, the zeros never reached the depth image: every pose the players had
/// been in stayed in it, and whatever moved away from the camera failed the depth test).
const CONST_FILL: &[&str] = &["v_lshl_add_u32", "v_mov_b32", "buffer_store_format_x", "s_endpgm"];

/// Constant fills whose word came from a user register, as judged at their dispatches.
pub static REGISTER_FILLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The fill kernel (`FILL`) storing an inline 0 or -1 in all four components instead of s[4:7]
/// (Wolverine's cs 0x11d0288a00, ~15 dispatches a frame, ~1.1 ms of GPU time on the evo): its
/// word and destination, as `fill_value`'s.
fn inline_fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if p.user.len() < 4 {
        return None;
    }
    let word = inline_fill_word(&p.insts)?;
    let d = Vsharp::decode(&p.user[0..4]);
    Some(((d.base, d.num_records as u64 * d.stride.max(1) as u64), word))
}

/// The word `inline_fill_value`'s kernel stores (0 or -1), when its code is that kernel: the four
/// components the same inline constant, stored through s[0:3] at the index it computed.
fn inline_fill_word(i: &[rdna::Inst]) -> Option<u32> {
    if !matches(i, FILL) {
        return None;
    }
    let (ix, st) = (&i[0], &i[5]);
    // (The index must survive the four moves: computed into one of v0..v3, it is overwritten by
    // the constant before the store uses it.)
    if ix.vdst() <= 3 {
        return None;
    }
    let src = i[1].src(0);
    if !matches!(src, 128 | 193) || !(0..4).all(|k| i[1 + k].src(0) == src && i[1 + k].vdst() == k as u16) {
        return None;
    }
    if st.buf_srsrc() != 0 || st.vdst() != 0 || st.buf_vaddr() != ix.vdst() || !st.buf_idxen() {
        return None;
    }
    Some(if src == 128 { 0 } else { u32::MAX })
}

/// The constant fill kernel's word and destination (`CONST_FILL`), through a V# of one 32-bit
/// component a 4-byte element that stores X unswizzled: every word of the range is the
/// constant.
fn const_fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if p.user.len() < 4 {
        return None;
    }
    let v = const_fill_word(&p.insts, &p.user, (p.tr.spec.cs_rsrc2 >> 1) & 0x1F)?;
    if (4..=31).contains(&p.insts[1].src(0)) {
        REGISTER_FILLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let d = Vsharp::decode(&p.user[0..4]);
    (dword_components(d.format) == Some(1) && d.stride == 4 && d.dst_sel & 7 == 4).then_some(((d.base, d.num_records as u64 * 4), v))
}

/// The word `const_fill_value`'s kernel stores, when its code is that kernel: an inline 0 or -1, or
/// the user SGPR of `user` it moves (past the V# in s[0:3], of the `declared` ones: the hardware puts
/// the workgroup id after them, whatever `user` holds there), stored through s[0:3] at the index it computed.
fn const_fill_word(insts: &[rdna::Inst], user: &[u32], declared: u32) -> Option<u32> {
    if !matches(insts, CONST_FILL) {
        return None;
    }
    let (ix, mov, st) = (&insts[0], &insts[1], &insts[2]);
    // (The index must survive the move: computed into the register the word goes to, it would be
    // overwritten before the store uses it.)
    if st.vdst() != mov.vdst() || st.buf_vaddr() != ix.vdst() || mov.vdst() == ix.vdst() || st.buf_srsrc() != 0 || !st.buf_idxen() {
        return None;
    }
    match mov.src(0) {
        128 => Some(0),
        193 => Some(u32::MAX),
        s @ 4..=31 if (s as u32) < declared => user.get(s as usize).copied(),
        _ => None,
    }
}

/// The constant-buffer fill kernel: the element index (`v_lshl_add_u32`, as the fill kernel's),
/// the word loaded from the start of the constant buffer s[4:7], and one `buffer_store_format_x`
/// of it at that index through the V# in s[0:3]. Unreal Engine 5 clears a buffer of one 32-bit
/// component so, and through it the DCC of its transient targets: their clears were unknown
/// until read back, and lost for a target first bound after its clear (`Images::unclaimed_fill`:
/// STAR WARS Galactic Racer's separate translucency kept transparency 0, so the scene behind it
/// went black for a frame each time the render size changed, 2026-12-16).
const CB_FILL: &[&str] = &["v_lshl_add_u32", "s_buffer_load_dword", "s_waitcnt", "v_mov_b32", "buffer_store_format_x", "s_endpgm"];

/// Whether a program is the constant-buffer fill kernel (`CB_FILL`), its operands included.
fn is_cb_fill(insts: &[rdna::Inst]) -> bool {
    if !matches(insts, CB_FILL) {
        return false;
    }
    let (ix, load, mov, st) = (&insts[0], &insts[1], &insts[3], &insts[4]);
    let no_soffset = matches!(load.smem_soffset(), 128 | rdna::OP_NULL);
    load.smem_sbase() == 4
        && load.smem_offset() == 0
        && no_soffset
        && mov.src(0) == load.sdst()
        && st.vdst() == mov.vdst()
        && st.buf_vaddr() == ix.vdst()
        && mov.vdst() != ix.vdst()
        && st.buf_srsrc() == 0
        && st.buf_idxen()
}

/// The constant-buffer fill kernel's word and destination (`CB_FILL`), through a V# as
/// `const_fill_value`'s. The word is read from guest memory when the dispatch is recorded, as
/// `pattern_fill`'s are (a constant the title wrote with its commands).
fn cb_fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if p.user.len() < 8 || !is_cb_fill(&p.insts) {
        return None;
    }
    let (d, cb) = (Vsharp::decode(&p.user[0..4]), Vsharp::decode(&p.user[4..8]));
    if dword_components(d.format) != Some(1) || d.stride != 4 || d.dst_sel & 7 != 4 {
        return None;
    }
    if (cb.num_records as u64) * (cb.stride.max(1) as u64) < 4 || !super::cp::guest_readable(cb.base, 4) {
        return None;
    }
    let v = unsafe { std::ptr::read_volatile(cb.base as *const u32) };
    Some(((d.base, d.num_records as u64 * 4), v))
}

/// A dispatch of the fill kernel storing one value in every component
/// (s4..s7 equal; 0 or all ones, the same 32-bit words in any format, or any
/// word through a format that stores it unchanged): its
/// destination range and that word. The title clears DCC and HTILE metadata
/// this way (cs 0x80271be00 in the executable), so the value a fast clear
/// reads back is known when the dispatch is recorded.
pub fn fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if let Some(f) = const_fill_value(p).or_else(|| cb_fill_value(p)) {
        return Some(f);
    }
    if p.user.len() < 8 || !is_fill(p) {
        return None;
    }
    let v = p.user[4];
    if p.user[5..8].iter().any(|&w| w != v) {
        return None;
    }
    let d = Vsharp::decode(&p.user[0..4]);
    // Another word lands unchanged only through a format of 32-bit components that fill the
    // stride, unswizzled (Astro Bot clears HTILE to 0xfffffff0 and DCC to 0x20202020 or
    // 0x40404040 so: read back after a GPU drain, ~6 ms a frame, while not known).
    if !(v == 0 || v == u32::MAX) && !(d.dst_sel == 0xFAC && dword_components(d.format).is_some_and(|n| d.stride == 4 * n)) {
        return None;
    }
    Some(((d.base, d.num_records as u64 * d.stride.max(1) as u64), v))
}

/// `fill_value` of a dispatch that stays one, when its threads reach every record: its range is
/// the whole V#, and what a shorter dispatch leaves out keeps what it held (ordinary writes then:
/// their value unknown). `plain`: the dispatch is direct, has no start and no partial groups, so
/// `threads_x` is all of it.
pub fn whole_fill_value(p: &Prepared, plain: bool, threads_x: u64) -> Option<((u64, u64), u32)> {
    fill_value(p).filter(|_| reaches_all(plain, threads_x, Vsharp::decode(&p.user[0..4]).num_records))
}

fn reaches_all(plain: bool, threads_x: u64, records: u32) -> bool {
    plain && threads_x >= records as u64
}

/// A dispatch of the fill kernel that stores one 32-bit word over all of
/// [base, base + len): `fill_value`'s word in every component of a 32-bit
/// format whose components fill the stride (identity swizzle, no thread-id
/// addressing or swizzling, indices checked against the records), the
/// element index the flattened thread id (`v_lshl_add_u32 v4, s[tgid_x],
/// log2(local x), v0`; a one-dimensional dispatch, no store offsets): a
/// buffer fill of n = min(`threads_x`, records) elements
/// (`Exec::fill_in_place`). The caller checks the dispatch has no base and
/// no partial groups.
pub fn full_fill(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64) -> Option<(u64, u64, u32)> {
    // (The inline-word variant here only: `full_fill_range` trims the range to the threads
    // dispatched, while `fill_value`'s range is the whole V#, which Wolverine's dispatches of it
    // cover a quarter of: 3,000-4,000 groups of 64 against 983,040 records.)
    let (_, v) = fill_value(p).or_else(|| inline_fill_value(p))?;
    match full_fill_range(p, groups, local, threads_x, v) {
        Ok(r) => Some(r),
        Err(why) => {
            // Once per reason: a fill that stays a kernel dispatch.
            static SEEN: parking_lot::Mutex<Vec<&'static str>> = parking_lot::Mutex::new(Vec::new());
            let mut g = SEEN.lock();
            if !g.contains(&why) {
                g.push(why);
                crate::info!("verify: fill kernel cs {:#x} stays a dispatch: {why} (V# {:08x?}, groups {groups:?}, local {local:?}, rsrc2 {:#x})", p.addr, &p.user[0..4], p.tr.spec.cs_rsrc2);
            }
            None
        }
    }
}

/// The pattern fill kernel: element i of the destination (s[4:7]) takes element (i & mask) of the
/// pattern (s[0:3]), for i below a count; count and mask are the first two dwords of the
/// constant buffer s[8:11]; i is (workgroup id X << 6) + thread id X.
const PATTERN_FILL: &[&str] = &[
    "s_inst_prefetch",
    "v_lshl_add_u32",
    "s_buffer_load_dword",
    "s_waitcnt",
    "v_cmpx_gt_u32",
    "s_cbranch_execz",
    "s_buffer_load_dword",
    "s_waitcnt",
    "v_and_b32",
    "buffer_load_format_x",
    "s_waitcnt",
    "buffer_store_format_x",
    "s_endpgm",
];

/// A dispatch of the pattern fill kernel whose pattern repeats one 32-bit word, over a whole
/// range as `full_fill`'s (32-bit components filling the stride, identity swizzle, no thread-id
/// addressing, indices checked against the records; a one-dimensional dispatch of 64-thread
/// groups): (base, bytes, word). The count, mask and pattern are read from guest memory when
/// the dispatch is recorded (constants the title wrote with its commands). Ratchet & Clank:
/// Rift Apart clears its render targets' memory this way every frame (each one then reloaded
/// after a GPU drain: ~6 ms each, ~13 a frame, while not known).
/// Whether a program is the pattern fill kernel (`pattern_fill`).
pub fn is_pattern_fill(p: &Prepared) -> bool {
    p.user.len() >= 12 && matches(&p.insts, PATTERN_FILL)
}

pub fn pattern_fill(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64) -> Option<(u64, u64, u32)> {
    if p.user.len() < 12 || !matches(&p.insts, PATTERN_FILL) {
        return None;
    }
    match pattern_fill_range(p, groups, local, threads_x) {
        Ok(r) => Some(r),
        Err(why) => {
            // Once per reason: a pattern fill that stays a kernel dispatch.
            static SEEN: parking_lot::Mutex<Vec<&'static str>> = parking_lot::Mutex::new(Vec::new());
            let mut g = SEEN.lock();
            if !g.contains(&why) {
                g.push(why);
                crate::info!("verify: pattern fill cs {:#x} stays a dispatch: {why} (user {:08x?}, groups {groups:?}, local {local:?})", p.addr, &p.user[0..12]);
            }
            None
        }
    }
}

/// Where the pattern fill kernel reads its count and mask in s[8:11]: (count, mask) offsets. The
/// first load is the count the thread index is compared with, the second the mask it is ANDed
/// with: count at +0 and mask at +4 in Ratchet & Clank's build, the other way round in Wolverine's
/// (cs 0x11d0288800, ~20 dispatches and ~4.6 ms of GPU time a frame on the evo while missed).
fn count_mask_offsets(i: &[rdna::Inst]) -> Option<(i32, i32)> {
    let (co, mo) = (i[2].smem_offset(), i[6].smem_offset());
    (i[2].smem_sbase() == 8 && i[6].smem_sbase() == 8 && matches!((co, mo), (0, 4) | (4, 0))).then_some((co, mo))
}

fn pattern_fill_range(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64) -> Result<(u64, u64, u32), &'static str> {
    let i = &p.insts;
    // Operands: the counts from s[8:11] at offsets 0 and 4, the pattern load and the store.
    let (ld, st) = (&i[9], &i[11]);
    let Some((co, mo)) = count_mask_offsets(i) else {
        return Err("counts not s[8:11] at offsets 0 and 4");
    };
    if ld.buf_srsrc() != 0 || !ld.buf_idxen() || ld.buf_offen() || ld.buf_offset() != 0 || st.buf_srsrc() != 4 || st.buf_vaddr() != 0 || !st.buf_idxen() || st.buf_offen() || st.buf_offset() != 0 {
        return Err("pattern load or store operands");
    }
    if !matches!(st.buf_soffset(), 128 | rdna::OP_NULL) || !matches!(ld.buf_soffset(), 128 | rdna::OP_NULL) {
        return Err("load or store offset register");
    }
    if local[0].max(1) != 64 || groups[1] > 1 || groups[2] > 1 || local[1] > 1 || local[2] > 1 {
        return Err("not a one-dimensional dispatch of 64-thread groups");
    }
    let rsrc2 = p.tr.spec.cs_rsrc2;
    if rsrc2 & (1 << 7) == 0 {
        return Err("no workgroup id X");
    }
    let ix = &i[1];
    if ix.vdst() != 0 || ix.src(0) != ((rsrc2 >> 1) & 0x1F) as u16 || ix.src(1) != 128 + 6 || ix.src(2) != rdna::OP_VGPR0 {
        return Err("index not (workgroup id X << 6) + thread id X");
    }
    let (src, dst, cb) = (Vsharp::decode(&p.user[0..4]), Vsharp::decode(&p.user[4..8]), Vsharp::decode(&p.user[8..12]));
    if dword_components(dst.format) != Some(1) || dst.dst_sel & 7 != 4 || dst.add_tid || dst.raw[1] >> 30 != 0 || dst.oob_select > 1 || dst.stride != 4 {
        // (One component stored, `format_x`: its X select alone matters.)
        return Err("destination not unswizzled 32-bit records");
    }
    if dword_components(src.format) != Some(1) || src.stride != 4 || src.add_tid || src.raw[1] >> 30 != 0 || src.dst_sel & 7 != 4 {
        return Err("pattern not unswizzled 32-bit words");
    }
    if (cb.num_records as u64) * (cb.stride.max(1) as u64) < 8 || !super::cp::guest_readable(cb.base, 8) {
        return Err("counts unreadable");
    }
    let rd = |a: u64| unsafe { std::ptr::read_volatile(a as *const u32) };
    let (count, mask) = (rd(cb.base + co as u64) as u64, rd(cb.base + mo as u64) as u64);
    let n = threads_x.min(count).min(dst.num_records as u64);
    if n == 0 {
        return Err("nothing to fill");
    }
    // The pattern words the fill reads: every one of the first min(mask, n - 1) + 1 may be (out
    // of the records: 0); a longer pattern (a copy) is not looked at.
    let used = mask.min(n - 1) + 1;
    if used > 4096 {
        return Err("pattern longer than 4096 words");
    }
    if !super::cp::guest_readable(src.base, 4 * used.min(src.num_records as u64).max(1)) {
        return Err("pattern unreadable");
    }
    let word = |j: u64| if j < src.num_records as u64 { rd(src.base + 4 * j) } else { 0 };
    let v = word(0);
    if (1..used).any(|j| word(j) != v) {
        return Err("pattern of several words");
    }
    Ok((dst.base, n * 4, v))
}

fn full_fill_range(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64, v: u32) -> Result<(u64, u64, u32), &'static str> {
    let d = Vsharp::decode(&p.user[0..4]);
    let comps = dword_components(d.format).ok_or("format not of 32-bit components")?;
    // (One component stored, X: only its select matters.)
    if d.dst_sel != 0xFAC && !(comps == 1 && d.dst_sel & 7 == 4) {
        return Err("swizzled components");
    }
    if d.add_tid || d.raw[1] >> 30 != 0 {
        return Err("thread-id or swizzled addressing");
    }
    if d.oob_select > 1 {
        return Err("indices not checked against the records");
    }
    if d.stride != 4 * comps {
        return Err("components do not fill the stride");
    }
    let lx = local[0].max(1);
    if groups[1] > 1 || groups[2] > 1 || local[1] > 1 || local[2] > 1 || !lx.is_power_of_two() {
        return Err("not a one-dimensional dispatch of a power-of-two group size");
    }
    // The workgroup id X follows the user SGPRs (COMPUTE_PGM_RSRC2.TGID_X_EN).
    let rsrc2 = p.tr.spec.cs_rsrc2;
    if rsrc2 & (1 << 7) == 0 {
        return Err("no workgroup id X");
    }
    let tgid_x = ((rsrc2 >> 1) & 0x1F) as u16;
    // (The fill kernel indexes through v4 and stores last but one; the constant and the
    // constant-buffer fill kernels index through the register their store reads.)
    let (ix, st) = (&p.insts[0], &p.insts[p.insts.len() - 2]);
    if ix.vdst() != st.buf_vaddr() || ix.src(0) != tgid_x || ix.src(1) != 128 + lx.trailing_zeros() as u16 || ix.src(2) != rdna::OP_VGPR0 {
        return Err("index not (workgroup id X << log2(group size)) + thread id X");
    }
    if ix.vop3_abs() != 0 || ix.vop3_neg() != 0 || ix.vop3_clamp() || ix.vop3_omod() != 0 || ix.vop3_opsel() != 0 {
        return Err("index instruction modifiers");
    }
    if st.buf_offset() != 0 || st.buf_offen() || !matches!(st.buf_soffset(), 128 | rdna::OP_NULL) {
        return Err("store offsets");
    }
    let n = threads_x.min(d.num_records as u64);
    Ok((d.base, n * d.stride as u64, v))
}

/// A check for a dispatch of a recognized kernel.
pub fn check_for(p: &Prepared, groups: [u32; 3], local: [u32; 3]) -> Option<Check> {
    if !enabled() {
        return None;
    }
    let kind = if is_fill(p) {
        Kind::Fill
    } else if matches(&p.insts, COPY) {
        Kind::Copy
    } else {
        return None;
    };
    let threads = groups.iter().map(|&g| g as u64).product::<u64>() * local.iter().map(|&l| l.max(1) as u64).product::<u64>();
    Some(Check { kind, addr: p.addr, threads, user: p.user.to_vec(), expected: None, writes_mark: 0, overwritten: false, staging: None })
}

/// The guest range a check compares (the kernel's destination).
pub fn dest_range(c: &Check) -> (u64, u64) {
    let v = match c.kind {
        Kind::Fill => Vsharp::decode(&c.user[0..4]),
        Kind::Copy => Vsharp::decode(&c.user[4..8]),
        // Compared where the GPU copied both: later writes do not matter.
        Kind::Shared => return (0, 0),
        Kind::Args => return (c.addr, 4 * c.user.len() as u64),
    };
    (v.base, v.num_records as u64 * v.stride.max(1) as u64)
}

/// Guest ranges a check's expected values come from (copy: source and
/// constant buffer).
pub fn source_ranges(c: &Check) -> Vec<(u64, u64)> {
    match c.kind {
        Kind::Fill | Kind::Shared | Kind::Args => Vec::new(),
        Kind::Copy => {
            let src = Vsharp::decode(&c.user[0..4]);
            let cb = Vsharp::decode(&c.user[8..12]);
            vec![(src.base, src.num_records as u64 * src.stride.max(1) as u64), (cb.base, 8)]
        }
    }
}

/// Records a copy's expected values now (see the module documentation).
pub fn snapshot_source(c: &mut Check) {
    if !matches!(c.kind, Kind::Copy) {
        return;
    }
    let src = Vsharp::decode(&c.user[0..4]);
    let dst = Vsharp::decode(&c.user[4..8]);
    let cb = Vsharp::decode(&c.user[8..12]);
    let (Some(count), Some(modn)) = (rd(cb.base), rd(cb.base + 4)) else { return };
    let (count, modn) = (count as u64, modn as u64);
    if modn == 0 || src.stride == 0 {
        return;
    }
    let n = count.min(c.threads).min(dst.num_records as u64);
    let mut want = Vec::new();
    for i in samples(n) {
        let s = i % modn;
        let v = if s < src.num_records as u64 {
            match rd(src.base + s * src.stride as u64) {
                Some(v) => v,
                None => return,
            }
        } else {
            0
        };
        want.push((i, v));
    }
    c.expected = Some((count, modn, want));
}

fn rd(a: u64) -> Option<u32> {
    super::cp::guest_readable(a, 4).then(|| unsafe { std::ptr::read_volatile(a as *const u32) })
}

/// Element indices to compare: all of them, or 4096 spread out plus the last.
fn samples(n: u64) -> Vec<u64> {
    if n <= 4096 {
        return (0..n).collect();
    }
    let mut v: Vec<u64> = (0..4096).map(|k| k * n / 4096).collect();
    v.push(n - 1);
    v
}

/// Dword components of a format whose components are all 32-bit.
fn dword_components(format: u8) -> Option<u32> {
    let f = rdna::format::gfx10(format as u16)?;
    let n = f.components() as u32;
    (n > 0 && f.bits.iter().take(n as usize).all(|&b| b == 32)).then_some(n)
}

fn outcome(name: &str, c: &Check, r: Result<String, String>) {
    let first = LOGGED.fetch_add(1, Ordering::Relaxed) < 12;
    match r {
        Ok(msg) => {
            PASSED.fetch_add(1, Ordering::Relaxed);
            if first {
                crate::info!("gpu[{name}] verify: {:?} kernel cs {:#x}: {msg}", c.kind, c.addr);
            }
        }
        Err(msg) if msg.starts_with("unverifiable") => {
            UNCHECKED.fetch_add(1, Ordering::Relaxed);
            if first {
                crate::info!("gpu[{name}] verify: {:?} kernel cs {:#x}: {msg}", c.kind, c.addr);
            }
        }
        Err(msg) => {
            FAILED.fetch_add(1, Ordering::Relaxed);
            crate::warn!("gpu[{name}] verify FAILED: {:?} kernel cs {:#x}: {msg}", c.kind, c.addr);
        }
    }
}

/// Runs a check after the dispatch completed.
pub fn run(name: &str, c: &Check) {
    if c.overwritten {
        outcome(name, c, Err("unverifiable: destination written again by later work".into()));
        return;
    }
    if matches!(c.kind, Kind::Args) {
        args(name, c);
        return;
    }
    let r = match c.kind {
        Kind::Fill => fill(c),
        Kind::Copy => copy(c),
        Kind::Shared => shared(c),
        Kind::Args => unreachable!(),
    };
    outcome(name, c, r);
}

fn shared(c: &Check) -> Result<String, String> {
    let s = c.staging.as_ref().ok_or("unverifiable: no readback buffer")?;
    let n = (s.len / 4) as usize;
    let (guest, kept) = unsafe { (std::slice::from_raw_parts(s.ptr as *const u32, n), std::slice::from_raw_parts((s.ptr + s.len as usize) as *const u32, n)) };
    let diff: Vec<usize> = (0..n).filter(|&i| guest[i] != kept[i]).collect();
    if diff.is_empty() {
        return Ok(format!("shared copy of {:#x}+{:#x} equals guest memory", s.window.0, s.window.1));
    }
    let i = diff[0];
    Err(format!(
        "shared copy of {:#x}+{:#x} differs from guest memory in {} of {n} dwords (first at +{:#x}: guest {:#x}, copy {:#x})",
        s.window.0,
        s.window.1,
        diff.len(),
        4 * i,
        guest[i],
        kept[i]
    ))
}

fn fill(c: &Check) -> Result<String, String> {
    let v = Vsharp::decode(&c.user[0..4]);
    let comps = dword_components(v.format).ok_or_else(|| format!("unverifiable: format {}", v.format))?;
    if v.stride == 0 || v.dst_sel != 0xFAC {
        return Err(format!("unverifiable: stride {} dst_sel {:#x}", v.stride, v.dst_sel));
    }
    let n = c.threads.min(v.num_records as u64);
    let want = &c.user[4..8];
    let mut bad = 0u64;
    let idx = samples(n);
    for &i in &idx {
        for k in 0..comps as u64 {
            let got = rd(v.base + i * v.stride as u64 + 4 * k).ok_or("unverifiable: unmapped")?;
            if got != want[k as usize] {
                if bad == 0 {
                    crate::warn!("verify: fill element {i} component {k} at {:#x} is {got:#x}, expected {:#x}", v.base + i * v.stride as u64 + 4 * k, want[k as usize]);
                }
                bad += 1;
            }
        }
    }
    if bad > 0 {
        return Err(format!("{bad} of {} sampled components differ ({n} elements, format {})", idx.len() as u64 * comps as u64, v.format));
    }
    Ok(format!("{} of {n} elements checked, all equal the fill value {:x?} (format {}, base {:#x})", idx.len(), &want[..comps as usize], v.format, v.base))
}

fn copy(c: &Check) -> Result<String, String> {
    let src = Vsharp::decode(&c.user[0..4]);
    let dst = Vsharp::decode(&c.user[4..8]);
    let Some((count, modn, want)) = &c.expected else {
        return Err("unverifiable: source still written by GPU work when the copy was recorded".into());
    };
    let (count, modn) = (*count, *modn);
    if dword_components(src.format) != Some(1) || src.format != dst.format || src.stride == 0 || dst.stride == 0 || src.dst_sel & 7 != 4 || dst.dst_sel & 7 != 4 {
        return Err(format!("unverifiable: formats {}/{} strides {}/{}", src.format, dst.format, src.stride, dst.stride));
    }
    let n = count.min(c.threads).min(dst.num_records as u64);
    let mut bad = 0u64;
    for &(i, want) in want {
        let got = rd(dst.base + i * dst.stride as u64).ok_or("unverifiable: destination unmapped")?;
        if got != want {
            if bad == 0 {
                let s = i % modn;
                let now = if s < src.num_records as u64 { rd(src.base + s * src.stride as u64) } else { Some(0) };
                crate::warn!(
                    "verify: copy element {i} is {got:#x}, expected {want:#x} (source element {s} when recorded, {now:#x?} now; source {:#x} stride {}, destination {:#x} stride {})",
                    src.base, src.stride, dst.base, dst.stride
                );
            }
            bad += 1;
        }
    }
    if bad > 0 {
        return Err(format!("{bad} of {} sampled elements differ (count {count}, modulus {modn})", want.len()));
    }
    Ok(format!("{} of {n} elements checked, dst[i] == src[i % {modn}] as recorded (count {count}, format {})", want.len(), src.format))
}

pub fn status() -> String {
    format!("verify {} passed, {} failed, {} unverifiable", PASSED.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed), UNCHECKED.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// v0 = (s8 << 6) + v0; vcc_lo = s[4:7][0]; v1 = vcc_lo; s[0:3][v0] = v1.
    const CB_FILL_CODE: [u32; 9] = [0xd746_0000, 0x0401_0c08, 0xf420_1a82, 0xfa00_0000, 0xbf8c_c07f, 0x7e02_026a, 0xe010_2000, 0x8000_0100, 0xbf81_0000];

    fn decode(code: &[u32]) -> Vec<rdna::Inst> {
        rdna::decode_program(code).expect("decodes")
    }

    /// v1 = (s5 << 6) + v0; v2 = s4; s[0:3][v1] = v2 (assembled here).
    const REG_FILL_CODE: [u32; 6] = [0xd746_0001, 0x0401_0c05, 0x7e04_0204, 0xe010_2000, 0x8000_0201, 0xbf81_0000];

    #[test]
    fn the_fill_with_its_word_in_a_user_register_is_known() {
        let word = |code: &[u32], user: &[u32]| const_fill_word(&decode(code), user, 5);
        let user = [0, 0, 0, 0, 0xfffc_000f];
        assert_eq!(word(&REG_FILL_CODE, &user), Some(0xfffc_000f));
        // A register the dispatch does not set, and one of the V#'s own.
        assert_eq!(word(&REG_FILL_CODE, &user[..4]), None);
        // Four registers declared, 16 words kept: s4 is the workgroup id.
        assert_eq!(const_fill_word(&decode(&REG_FILL_CODE), &[7; 16], 4), None);
        let mut code = REG_FILL_CODE;
        code[2] = 0x7e04_0203;
        assert_eq!(word(&code, &user), None);
        // The inline words as before.
        code[2] = 0x7e04_0280;
        assert_eq!(word(&code, &user), Some(0));
        code[2] = 0x7e04_02c1;
        assert_eq!(word(&code, &user), Some(u32::MAX));
        // The word moved over the index, and another resource stored through.
        let mut code = REG_FILL_CODE;
        (code[2], code[4]) = (0x7e02_0204, 0x8000_0101);
        assert_eq!(word(&code, &user), None);
        let mut code = REG_FILL_CODE;
        code[4] |= 1 << 16;
        assert_eq!(word(&code, &user), None);
    }

    /// The pattern fill kernel (assembled here, not a title's code) with its count at `count` and
    /// its mask at `mask` in s[8:11].
    fn pattern_fill_code(count: u32, mask: u32) -> [u32; 20] {
        [
            0xbfa0_0001, 0xd746_0000, 0x0401_0c0c, 0xf420_1a84, 0xfa00_0000 | count, 0xbf8c_c07f, 0x7da8_006a, 0xbf88_0009, 0xf420_1a84, 0xfa00_0000 | mask,
            0xbf8c_c07f, 0x3602_006a, 0xe000_2000, 0x8000_0101, 0xbf8c_3f70, 0xe010_2000, 0x8001_0100, 0xbf81_0000, 0, 0,
        ]
    }

    #[test]
    fn the_pattern_fill_reads_count_and_mask_in_either_order() {
        let code = |c, m| decode(&pattern_fill_code(c, m)[..18]);
        assert!(matches(&code(0, 4), PATTERN_FILL));
        assert_eq!(count_mask_offsets(&code(0, 4)), Some((0, 4)));
        assert_eq!(count_mask_offsets(&code(4, 0)), Some((4, 0)));
        // Other places are not the kernel's.
        assert_eq!(count_mask_offsets(&code(0, 8)), None);
        assert_eq!(count_mask_offsets(&code(4, 4)), None);
    }

    /// v4 = (s2 << 6) + v0; v0..v3 = 0; s[0:3][v4] = v[0:3] (assembled here).
    const INLINE_FILL_CODE: [u32; 11] = [0xd746_0004, 0x0401_0c02, 0x7e00_0280, 0x7e02_0280, 0x7e04_0280, 0x7e06_0280, 0xe01c_2000, 0x8000_0004, 0xbf81_0000, 0, 0];

    #[test]
    fn the_fill_with_an_inline_word_is_known() {
        let code = |c: &[u32]| decode(&c[..9]);
        assert_eq!(inline_fill_word(&code(&INLINE_FILL_CODE)), Some(0));
        // -1 in all four (inline 193).
        let mut m1 = INLINE_FILL_CODE;
        for k in 2..6 {
            m1[k] = m1[k] & !0x1ff | 193;
        }
        assert_eq!(inline_fill_word(&code(&m1)), Some(u32::MAX));
        // One component another constant (1), or stored through another resource.
        let mut one = INLINE_FILL_CODE;
        one[4] = one[4] & !0x1ff | 129;
        assert_eq!(inline_fill_word(&code(&one)), None);
        let mut other = INLINE_FILL_CODE;
        other[7] |= 1 << 16;
        assert_eq!(inline_fill_word(&code(&other)), None);
        // The index computed into v1 (one of the four the constant then goes to) and stored at.
        let mut low = INLINE_FILL_CODE;
        low[0] = low[0] & !0xff | 1;
        low[7] = low[7] & !0xff | 1;
        assert_eq!(inline_fill_word(&code(&low)), None);
    }

    #[test]
    fn a_fill_is_of_its_whole_buffer_only_when_its_threads_reach_every_record() {
        assert!(reaches_all(true, 64 * 16, 1024));
        assert!(reaches_all(true, 64 * 16, 1000));
        assert!(!reaches_all(true, 64 * 16, 1025));
        // Wolverine's: 4,000 groups of 64 against 983,040 records.
        assert!(!reaches_all(true, 4000 * 64, 983_040));
        // Indirect, started elsewhere or with partial groups: how far it reaches is not known here.
        assert!(!reaches_all(false, 64 * 16, 1024));
    }

    #[test]
    fn the_constant_buffer_fill_is_known_by_its_operands() {
        assert!(is_cb_fill(&decode(&CB_FILL_CODE)));
        // The word at another offset, from another buffer, and another register stored.
        for (at, word) in [(3, 0xfa00_0004), (2, 0xf420_1a80), (5, 0x7e02_026b)] {
            let mut code = CB_FILL_CODE;
            code[at] = word;
            assert!(!is_cb_fill(&decode(&code)), "word {at} = {word:#x}");
        }
    }
}
