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

/// Whether the executors log their batches' writes for the checks (`Check::overwritten`): the
/// self-checks, or `tune fill_formats` 2's checks of converted fills.
pub fn logs_writes() -> bool {
    enabled() || super::tune::fill_formats() == 2
}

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
    let now: Vec<u32> = (0..n).map(|i| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((c.addr + 4 * i as u64)) as u64) as *const u32) }).collect();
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

/// Why `fill_value` takes no word from a dispatch of the fill kernel (`FILL`, its operands
/// included): None for another program or one it takes. Diagnosis (`Exec`'s dispatch logs it once
/// per program and reason, with the V# and s4..s7).
pub fn fill_refused(p: &Prepared) -> Option<&'static str> {
    if p.user.len() < 8 || !is_fill(p) || fill_value(p).is_some() {
        return None;
    }
    Some(fill_refusal(&p.user[4..8]))
}

/// The reason for `fill_refused` from the value s4..s7 of a fill `fill_value` did not take.
fn fill_refusal(value: &[u32]) -> &'static str {
    if value.iter().any(|&w| w != value[0]) {
        "s4..s7 differ"
    } else {
        "one word, neither 0 nor all ones, through a format that does not store it unchanged"
    }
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

/// Constant fills recognized with their word in a user register.
pub static REGISTER_FILLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The fill kernel (`FILL`) storing an inline 0 or -1 in all four components instead of s[4:7]
/// (`tune fill_kin`): its word and destination, as `fill_value`'s. Only through a format of 32-bit
/// components that fill the stride, unswizzled: there the constant lands unchanged and nothing
/// between the elements keeps what it held.
fn inline_fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if p.user.len() < 4 {
        return None;
    }
    let word = inline_fill_word(&p.insts)?;
    let d = Vsharp::decode(&p.user[0..4]);
    let whole = d.dst_sel == 0xFAC && dword_components(d.format).is_some_and(|n| d.stride == 4 * n);
    // (Asked here as well as in `full_fill_range`: `whole_fill_value` notes the range as the
    // constant on this answer alone, and a store past an offset leaves its first bytes as they were.)
    let plain = !d.add_tid && d.raw[1] >> 30 == 0 && d.oob_select <= 1 && flat_store(p, p.tr.spec.cs_local_size[0].max(1)).is_ok();
    (whole && plain).then(|| ((d.base, d.num_records as u64 * d.stride as u64), word))
}

/// The word `inline_fill_value`'s kernel stores (0 or -1), when its code is that kernel: the four
/// components the same inline constant, stored through s[0:3] at the index it computed, which lies
/// in none of the four registers the constant then goes to.
fn inline_fill_word(i: &[rdna::Inst]) -> Option<u32> {
    if !matches(i, FILL) {
        return None;
    }
    let (ix, st) = (&i[0], &i[5]);
    let src = i[1].src(0);
    if !matches!(src, 128 | 193) || !(0..4).all(|k| i[1 + k].src(0) == src && i[1 + k].vdst() == k as u16) {
        return None;
    }
    if ix.vdst() < 4 || st.buf_srsrc() != 0 || st.vdst() != 0 || st.buf_vaddr() != ix.vdst() || !st.buf_idxen() {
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
    let v = unsafe { std::ptr::read_volatile(::platform::guestspace::host(cb.base as u64) as *const u32) };
    Some(((d.base, d.num_records as u64 * 4), v))
}

/// The split fill kernel: each thread stores the word at two elements, i = (workgroup id X <<
/// log2(2 * group size)) + thread id X and i + group size. The V# is loaded through the pointer
/// in s[2:3], the word through that in s[0:1] (to a constant buffer's V#, whose base holds it).
/// The RE Engine clears its transient targets' memory and metadata so. Not known, the zeros over
/// Resident Evil Requiem's hair depth (a target without HTILE) never reached the depth image:
/// the hair of an earlier camera stayed in it, a black mass over the first-person view
/// (cs 0x2107c00c00, 2026-12-26).
///
/// Known by what it computes, not by its text: each game's compiler orders and allocates it anew
/// (Street Fighter 6's cs 0x20638bf200 loads the V# first, over the workgroup id. Not known, its
/// stencil kept the last frame's figure, cut out of whatever was drawn before it, 2027-01-01).
///
/// Whether a program is the split fill kernel for groups of `lx` threads whose workgroup id X is
/// in s`tgid_x`: every instruction gives one of the values below, and the word is stored at both
/// elements.
fn is_split_fill(insts: &[rdna::Inst], tgid_x: u16, lx: u32) -> bool {
    /// What a register holds.
    #[derive(Clone, Copy, PartialEq)]
    enum Is {
        /// s0..s3: the two pointers.
        User(u16),
        Group,
        GroupStart,
        /// The pointer to the word, by dword.
        At(u16),
        Word,
        /// The V#, by dword.
        V(u16),
        Thread,
        /// The thread's element of the first half, and of the second.
        First,
        Second,
    }
    if insts.len() > SPLIT_FILL_MOST || !lx.is_power_of_two() || tgid_x < 4 {
        return false;
    }
    // (Few registers: the last write of each, scalar ones by number, vector ones from OP_VGPR0.)
    let mut regs: Vec<(u16, Is)> = (0..4).map(|n| (n, Is::User(n))).chain([(tgid_x, Is::Group), (rdna::OP_VGPR0, Is::Thread)]).collect();
    let shift = 128 + lx.trailing_zeros() as u16 + 1;
    let plain = |i: &rdna::Inst| i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0;
    let zero = |o: u16| matches!(o, 128 | rdna::OP_NULL);
    let (mut first, mut second) = (0, 0);
    for (n, i) in insts.iter().enumerate() {
        let holds = |r: u16, v: Is| regs.iter().rev().find(|e| e.0 == r).is_some_and(|e| e.1 == v);
        let load = |of: fn(u16) -> Is, from: u16| i.smem_offset() == 0 && zero(i.smem_soffset()) && (0..2).all(|k| holds(i.smem_sbase() + k, of(from + k)));
        let vgpr = |r: u16| rdna::OP_VGPR0 + r;
        let (to, gives): (u16, &[Is]) = match i.name() {
            Some("s_inst_prefetch" | "s_waitcnt") => continue,
            Some("s_endpgm") => return n + 1 == insts.len() && (first, second) == (1, 1),
            Some("s_lshl_b32") if holds(i.ssrc0(), Is::Group) && i.ssrc1() == shift => (i.sdst(), &[Is::GroupStart]),
            Some("s_load_dwordx2") if load(Is::User, 0) => (i.sdst(), &[Is::At(0), Is::At(1)]),
            Some("s_load_dword") if load(Is::At, 0) => (i.sdst(), &[Is::Word]),
            Some("s_load_dwordx4") if load(Is::User, 2) => (i.sdst(), &[Is::V(0), Is::V(1), Is::V(2), Is::V(3)]),
            Some("v_mov_b32") if holds(i.src(0), Is::Word) => (vgpr(i.vdst()), &[Is::Word]),
            Some("v_lshl_add_u32") if plain(i) && holds(i.src(0), Is::Group) && i.src(1) == shift && holds(i.src(2), Is::Thread) => (vgpr(i.vdst()), &[Is::First]),
            Some("v_add3_u32") if plain(i) && holds(i.src(0), Is::GroupStart) && i.src(1) == rdna::OP_LITERAL && i.lit == Some(lx) && holds(i.src(2), Is::Thread) => (vgpr(i.vdst()), &[Is::Second]),
            Some("buffer_store_dword") => {
                let whole = i.buf_idxen() && !i.buf_offen() && i.buf_offset() == 0 && zero(i.buf_soffset());
                if !whole || !holds(vgpr(i.vdst()), Is::Word) || !(0..4).all(|k| holds(i.buf_srsrc() + k, Is::V(k))) {
                    return false;
                }
                if holds(vgpr(i.buf_vaddr()), Is::First) {
                    first += 1;
                } else if holds(vgpr(i.buf_vaddr()), Is::Second) {
                    second += 1;
                } else {
                    return false;
                }
                continue;
            }
            _ => return false,
        };
        regs.extend(gives.iter().enumerate().map(|(k, &v)| (to + k as u16, v)));
    }
    false
}

/// More instructions than any split fill kernel seen has (13 and 14).
const SPLIT_FILL_MOST: usize = 20;

/// The split fill kernel's V# and word (`is_split_fill`), of groups of `lx` threads, read from guest
/// memory when the dispatch is recorded, as `cb_fill_value`'s.
fn split_fill(p: &Prepared, lx: u32) -> Option<(Vsharp, u32)> {
    let rsrc2 = p.tr.spec.cs_rsrc2;
    if p.user.len() < 4 || rsrc2 & (1 << 7) == 0 || !is_split_fill(&p.insts, ((rsrc2 >> 1) & 0x1F) as u16, lx) {
        return None;
    }
    let ptr = |lo: u32, hi: u32| lo as u64 | ((hi & 0xFFFF) as u64) << 32;
    let (cb, vs) = (ptr(p.user[0], p.user[1]), ptr(p.user[2], p.user[3]));
    let v = rd(ptr(rd(cb)?, rd(cb + 4)?))?;
    let raw = [rd(vs)?, rd(vs + 4)?, rd(vs + 8)?, rd(vs + 12)?];
    let d = Vsharp::decode(&raw);
    (d.stride == 4 && !d.add_tid && d.raw[1] >> 30 == 0 && d.oob_select <= 1).then_some((d, v))
}

/// The threads a group of the split fill kernel has, from the shift of its index; None: another
/// program.
fn split_fill_group(p: &Prepared) -> Option<u32> {
    if p.insts.len() > SPLIT_FILL_MOST {
        return None;
    }
    let shift = p.insts.iter().find(|i| i.name() == Some("v_lshl_add_u32"))?.src(1);
    let lx = (129..=138).contains(&shift).then(|| 1 << (shift - 129))?;
    is_split_fill(&p.insts, ((p.tr.spec.cs_rsrc2 >> 1) & 0x1F) as u16, lx).then_some(lx)
}

/// The counted fill kernel, word for word: element i = (workgroup id X << 6) + thread id X takes
/// word s[4 + (i & 3)] through the V# in s[0:3], for i below the count in s8 (the word picked with
/// v_movrels in a loop over the lanes' first values). An engine clears its transient targets'
/// memory and metadata with it (HTILE, DCC, CMASK, depth, stencil and colour, 23 dispatches a
/// frame). Not known, the zeros over a stencil plane without HTILE never reached the stencil
/// image: draws that pass where the stencil is not yet 1, and set it, drew in the first frame only.
const COUNTED_FILL: [u32; 23] = [
    0xbfa0_0001, 0xd746_0004, 0x0401_0c09, 0x7e00_0204, 0x7e02_0205, 0x7e04_0206, 0x7e06_0207, 0x7da8_0808, 0xbf88_000d, 0x360a_0883, 0xbe84_047e, 0xbe86_047e, 0x7e10_0505,
    0x7da4_0a08, 0xbefc_0308, 0x7e0c_8700, 0x8a86_7e06, 0xbefe_0406, 0xbf85_fff9, 0xbefe_0404, 0xe010_2000, 0x8000_0604, 0xbf81_0000,
];

/// Whether a program is the counted fill kernel (`COUNTED_FILL`).
fn is_counted_fill(insts: &[rdna::Inst]) -> bool {
    // (21 instructions, the index and the store of two dwords each.)
    insts.len() == 21 && insts.iter().flat_map(|i| [i.w0, i.w1].into_iter().take(i.len as usize)).eq(COUNTED_FILL)
}

/// The counted fill kernel's V#, its count of elements within the V#'s records, and the word, when
/// s4..s7 are one word stored unchanged (one 32-bit component a 4-byte element, unswizzled).
fn counted_fill(p: &Prepared) -> Option<(Vsharp, u64, u32)> {
    // (The workgroup id X in s9: nine user SGPRs, TGID_X_EN.)
    let rsrc2 = p.tr.spec.cs_rsrc2;
    if p.user.len() < 9 || (rsrc2 >> 1) & 0x1F != 9 || rsrc2 & (1 << 7) == 0 || !is_counted_fill(&p.insts) {
        return None;
    }
    let v = p.user[4];
    let d = Vsharp::decode(&p.user[0..4]);
    let whole = dword_components(d.format) == Some(1) && d.stride == 4 && d.dst_sel & 7 == 4 && !d.add_tid && d.raw[1] >> 30 == 0 && d.oob_select <= 1;
    (whole && p.user[5..8].iter().all(|&w| w == v)).then(|| {
        let n = (d.num_records as u64).min(p.user[8] as u64);
        (d, n, v)
    })
}

/// The word copy kernel, word for word, of groups of 256 threads that copy 512 words each: elements
/// (s2 << 9) + v0 and 256 past it, from the first V# at s[0:1] to the second, unformatted. An
/// engine moves the bytes of anything with it, rendered images among them (`word_copy`).
const WORD_COPY: [u32; 19] = [
    0xbfa0_0001, 0xd746_0001, 0x0401_1202, 0x8f6a_8902, 0xf40c_0100, 0xfa00_0000, 0xd76d_0000, 0x0401_fe6a, 0x0000_0100, 0xbf8c_c07f, 0xe030_2000, 0x8001_0201, 0xe030_2000, 0x8001_0300,
    0xbf8c_3f71, 0xe070_2000, 0x8042_0201, 0xbf8c_3f70, 0xe070_2000,
];
/// Its last words: the second store's operands and the end.
const WORD_COPY_END: [u32; 2] = [0x8042_0300, 0xbf81_0000];

/// Whether a program is the word copy kernel (`WORD_COPY`).
fn is_word_copy(insts: &[rdna::Inst]) -> bool {
    insts.len() == 13 && insts.iter().flat_map(|i| [i.w0, i.w1].into_iter().take(i.len.min(2) as usize).chain((i.len > 2).then_some(i.lit).flatten())).eq(WORD_COPY.into_iter().chain(WORD_COPY_END))
}

/// A dispatch of the word copy kernel over whole groups, as the bytes it moves: (source,
/// destination, length). The caller checks that it starts at group 0.
pub fn word_copy(p: &Prepared, groups: [u32; 3], local: [u32; 3]) -> Option<(u64, u64, u64)> {
    // (The workgroup id X in s2: two user SGPRs, TGID_X_EN.)
    let rsrc2 = p.tr.spec.cs_rsrc2;
    if (rsrc2 >> 1) & 0x1F != 2 || rsrc2 & (1 << 7) == 0 || !is_word_copy(&p.insts) {
        return None;
    }
    if local[0] != 256 || local[1] > 1 || local[2] > 1 || groups[1] != 1 || groups[2] != 1 {
        return None;
    }
    let mut v = p.found.resources.iter().zip(&p.tr.plan.resources).filter_map(|(r, plan)| match r {
        super::shaders::Resolved::Buffer(d) => Some((plan.written, d)),
        _ => None,
    });
    let (a, b) = (v.next()?, v.next()?);
    let (src, dst) = match (a.0, b.0) {
        (false, true) => (a.1, b.1),
        (true, false) => (b.1, a.1),
        _ => return None,
    };
    let plain = |d: &Vsharp| d.stride == 4 && !d.add_tid && d.raw[1] >> 30 == 0 && d.oob_select <= 1;
    let words = (groups[0] as u64 * 512).min(src.num_records as u64).min(dst.num_records as u64);
    (v.next().is_none() && plain(src) && plain(dst) && words > 0).then_some((src.base, dst.base, words * 4))
}

/// A dispatch of the fill kernel storing one value in every component
/// (s4..s7 equal; 0 or all ones, the same 32-bit words in any format, or any
/// word through a format that stores it unchanged): its
/// destination range and that word. The title clears DCC and HTILE metadata
/// this way (cs 0x80271be00 in the executable), so the value a fast clear
/// reads back is known when the dispatch is recorded.
pub fn fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if let Some(f) = const_fill_value(p).or_else(|| cb_fill_value(p)).or_else(|| super::tune::fill_kin().then(|| inline_fill_value(p)).flatten()) {
        return Some(f);
    }
    if let Some((d, v)) = split_fill_group(p).and_then(|lx| split_fill(p, lx)) {
        return Some(((d.base, d.num_records as u64 * 4), v));
    }
    if let Some((d, n, v)) = counted_fill(p) {
        return Some(((d.base, n * 4), v));
    }
    if p.user.len() < 8 || !is_fill(p) {
        return None;
    }
    let converted = || (super::tune::fill_formats() == 1).then(|| converted_fill(p)).flatten().map(|(d, w)| ((d.base, d.num_records as u64 * d.stride as u64), w));
    let v = p.user[4];
    if p.user[5..8].iter().any(|&w| w != v) {
        return converted();
    }
    let d = Vsharp::decode(&p.user[0..4]);
    // Another word lands unchanged only through a format of 32-bit components that fill the
    // stride, unswizzled (Astro Bot clears HTILE to 0xfffffff0 and DCC to 0x20202020 or
    // 0x40404040 so: read back after a GPU drain, ~6 ms a frame, while not known).
    if !(v == 0 || v == u32::MAX) && !(d.dst_sel == 0xFAC && dword_components(d.format).is_some_and(|n| d.stride == 4 * n)) {
        return converted();
    }
    Some(((d.base, d.num_records as u64 * d.stride.max(1) as u64), v))
}

/// A whole-buffer constant is known only if a direct, unstarted dispatch reaches every record.
/// A shorter dispatch leaves some records unchanged, so its metadata must remain ordinary writes.
pub fn whole_fill_value(p: &Prepared, plain: bool, threads_x: u64) -> Option<((u64, u64), u32)> {
    let f = fill_value(p)?;
    // (`tune fill_kin` 0: as until 2027-01-01, whatever the store adds to its index.)
    let records = if super::tune::fill_kin() { whole_fill_records(p, f.0.1)? } else { Vsharp::decode(&p.user[0..4]).num_records };
    reaches_all(plain, threads_x, records).then_some(f)
}

/// The elements the threads of a known fill (`fill_value`, `len` bytes) must reach for its range to
/// be that constant throughout; None when its code or its V# leaves bytes as they were however many
/// threads it has: the index not the flattened thread id, an offset in the store (the first bytes
/// keep what they held), swizzled addressing, elements smaller than the stride. `full_fill` asks the
/// same of a dispatch it replaces; here the range is noted as the constant with the kernel run.
fn whole_fill_records(p: &Prepared, len: u64) -> Option<u32> {
    let local = p.tr.spec.cs_local_size[0].max(1);
    // (These two are known with their operands, offsets and V#; the group size is in their index.)
    let elements = u32::try_from(len / 4).ok()?;
    if let Some(group) = split_fill_group(p) {
        // (Two elements a thread: until 2027-01-01 a thread was asked for each, which refused
        // every one.)
        return (group == local).then_some(elements.div_ceil(2));
    }
    if is_counted_fill(&p.insts) {
        return (local == 64).then_some(elements);
    }
    let d = Vsharp::decode(p.user.get(0..4)?);
    if d.add_tid || d.raw[1] >> 30 != 0 || d.oob_select > 1 || flat_store(p, local).is_err() {
        return None;
    }
    // (A format whose stored size isn't known is taken as before.)
    let gaps = is_fill(p) && p.user.len() >= 8 && stored_element(d.format as u16, [p.user[4], p.user[5], p.user[6], p.user[7]]).is_some_and(|e| e.len() != d.stride as usize);
    (!gaps).then_some(d.num_records)
}

fn reaches_all(plain: bool, threads_x: u64, records: u32) -> bool {
    plain && threads_x >= records as u64
}

/// The bytes `buffer_store_format_xyzw` writes for one element of the unified format `fmt` from the
/// register values `vals`: the emulator runs that one store, and what it wrote is the answer (each
/// pair once). None: a format the emulator does not store.
fn stored_element(fmt: u16, vals: [u32; 4]) -> Option<Vec<u8>> {
    struct Caught(Vec<u8>);
    impl rdna::emu::Env for Caught {
        fn read(&mut self, _: u64, out: &mut [u8]) -> bool {
            out.fill(0);
            false
        }
        fn write(&mut self, addr: u64, data: &[u8]) {
            let at = (addr - AT) as usize;
            self.0.resize(self.0.len().max(at + data.len()), 0);
            self.0[at..at + data.len()].copy_from_slice(data);
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }
    const AT: u64 = 0x1000;
    // v_mov_b32 v0..v3, s4..s7; buffer_store_format_xyzw v0, off, s[0:3], 0; s_endpgm
    const STORE: [u32; 7] = [0x7E00_0204, 0x7E02_0205, 0x7E04_0206, 0x7E06_0207, 0xE01C_0000, 0x8000_0000, 0xBF81_0000];
    type Known = std::collections::HashMap<(u16, [u32; 4]), Option<Vec<u8>>>;
    static KNOWN: parking_lot::Mutex<Option<Known>> = parking_lot::Mutex::new(None);
    let mut known = KNOWN.lock();
    let known = known.get_or_insert_with(Default::default);
    if let Some(e) = known.get(&(fmt, vals)) {
        return e.clone();
    }
    let insts = rdna::decode_program(&STORE).ok()?;
    let mut to = Caught(Vec::new());
    // (No stride, bounds by "no records" only: the element itself is all that is asked.)
    let mut user = vec![AT as u32, 0, 1, 0xFAC | (fmt as u32 & 0x7F) << 12 | 2 << 28];
    user.extend(vals);
    let launch = rdna::emu::Launch { wave64: false, local_size: [1; 3], rsrc2: 8 << 1, user, group: [0; 3], threads: [0; 3], lds_bytes: 0, code_base: 0, float_mode: 0xC0, probe: None };
    let ran = rdna::emu::Group::new(&insts, &mut to, launch).run(100).is_ok();
    let e = (ran && !to.0.is_empty()).then_some(to.0);
    if known.len() >= 1 << 12 {
        known.clear();
    }
    known.insert((fmt, vals), e.clone());
    e
}

/// The element the fill kernel (`FILL`) stores through its V#: s4..s7 packed by the V#'s format
/// as the formatted store packs them (`stored_element`); None when its V# swizzles
/// (components, thread ids, addresses), when the element does not fill the stride (the bytes
/// between would keep what they held), or for a format the store does not convert.
fn fill_element(p: &Prepared) -> Option<(Vsharp, Vec<u8>)> {
    if p.user.len() < 8 || !is_fill(p) {
        return None;
    }
    let d = Vsharp::decode(&p.user[0..4]);
    if d.dst_sel != 0xFAC || d.add_tid || d.raw[1] >> 30 != 0 || d.oob_select > 1 {
        return None;
    }
    let e = stored_element(d.format as u16, [p.user[4], p.user[5], p.user[6], p.user[7]])?;
    (!e.is_empty() && e.len() == d.stride as usize).then_some((d, e))
}

/// The 32-bit word that repeats over memory filled with `element` side by side: the element
/// itself repeated to 4 bytes (1 or 2 bytes), or its one word (4, 8, 12, 16 bytes of one word).
fn repeated_word(element: &[u8]) -> Option<u32> {
    let w = match element.len() {
        1 | 2 => u32::from_le_bytes(std::array::from_fn(|i| element[i % element.len()])),
        n if n % 4 == 0 => u32::from_le_bytes(element[..4].try_into().ok()?),
        _ => return None,
    };
    let bytes = w.to_le_bytes();
    element.iter().enumerate().all(|(i, &b)| b == bytes[i % 4]).then_some(w)
}

/// A fill kernel dispatch whose converted element (`fill_element`) repeats one word: its V# and
/// that word (`tune fill_formats`).
fn converted_fill(p: &Prepared) -> Option<(Vsharp, u32)> {
    let (d, e) = fill_element(p)?;
    Some((d, repeated_word(&e)?))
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
    if let Some(lx) = split_fill_group(p) {
        let (d, v) = split_fill(p, lx)?;
        // (Two elements a thread.)
        let whole = local[0].max(1) == lx && groups[1] <= 1 && groups[2] <= 1 && local[1] <= 1 && local[2] <= 1;
        return whole.then(|| (d.base, (2 * threads_x).min(d.num_records as u64) * 4, v));
    }
    if let Some((d, n, v)) = counted_fill(p) {
        // (Groups of 64 threads: the index's shift.)
        let whole = local[0].max(1) == 64 && groups[1] <= 1 && groups[2] <= 1 && local[1] <= 1 && local[2] <= 1;
        return whole.then(|| (d.base, threads_x.min(n) * 4, v));
    }
    let (_, v) = fill_value(p)?;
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

/// The count and mask themselves, `rd` reading the constant buffer's word at an offset.
fn count_and_mask((co, mo): (i32, i32), rd: impl Fn(u64) -> u32) -> (u64, u64) {
    (rd(co as u64) as u64, rd(mo as u64) as u64)
}

/// Where the pattern fill kernel reads its count and mask in s[8:11]: (count, mask) offsets. The
/// first load is the count the thread index is compared with, the second the mask it is ANDed
/// with: count at +0 and mask at +4 in one build of the kernel, the other way round in another
/// (taken with `kin`, `tune fill_kin`).
fn count_mask_offsets(i: &[rdna::Inst], kin: bool) -> Option<(i32, i32)> {
    let at = (i[2].smem_offset(), i[6].smem_offset());
    (i[2].smem_sbase() == 8 && i[6].smem_sbase() == 8 && (at == (0, 4) || kin && at == (4, 0))).then_some(at)
}

fn pattern_fill_range(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64) -> Result<(u64, u64, u32), &'static str> {
    let i = &p.insts;
    // Operands: count and mask from s[8:11] (either order), the pattern load and the store.
    let (ld, st) = (&i[9], &i[11]);
    let Some((co, mo)) = count_mask_offsets(i, super::tune::fill_kin()) else {
        return Err("count and mask not s[8:11] at offsets 0 and 4");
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
    let rd = |a: u64| unsafe { std::ptr::read_volatile(::platform::guestspace::host(a) as *const u32) };
    let (count, mask) = count_and_mask((co, mo), |o| rd(cb.base + o));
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
    // (A converted element, `tune fill_formats` 1: `fill_element` checked the V#'s swizzles and
    // that it fills the stride.)
    let converted = super::tune::fill_formats() == 1 && is_fill(p) && converted_fill(p).is_some_and(|(_, w)| w == v);
    let comps = if converted { d.stride / 4 } else { dword_components(d.format).ok_or("format not of 32-bit components")? };
    // (One component stored, X: only its select matters.)
    if !converted && d.dst_sel != 0xFAC && !(comps == 1 && d.dst_sel & 7 == 4) {
        return Err("swizzled components");
    }
    if d.add_tid || d.raw[1] >> 30 != 0 {
        return Err("thread-id or swizzled addressing");
    }
    if d.oob_select > 1 {
        return Err("indices not checked against the records");
    }
    if !converted && d.stride != 4 * comps {
        return Err("components do not fill the stride");
    }
    flat_index(p, groups, local)?;
    let n = threads_x.min(d.num_records as u64);
    // (The buffer fill stores whole words: an element of 1 or 2 bytes fills whole words only.)
    if converted && (n * d.stride as u64) % 4 != 0 {
        return Err("a converted fill not of whole words");
    }
    Ok((d.base, n * d.stride as u64, v))
}

/// The fill kernels' element index: the flattened thread id of a one-dimensional dispatch
/// (`v_lshl_add_u32 v, s[tgid_x], log2(local x), v0`, no modifiers), stored at with no offsets.
fn flat_index(p: &Prepared, groups: [u32; 3], local: [u32; 3]) -> Result<(), &'static str> {
    let lx = local[0].max(1);
    if groups[1] > 1 || groups[2] > 1 || local[1] > 1 || local[2] > 1 || !lx.is_power_of_two() {
        return Err("not a one-dimensional dispatch of a power-of-two group size");
    }
    flat_store(p, lx)
}

/// The code's half of `flat_index`, for groups of `lx` threads: the index is the flattened thread
/// id, and the store adds no offset to it.
fn flat_store(p: &Prepared, lx: u32) -> Result<(), &'static str> {
    if !lx.is_power_of_two() {
        return Err("not a power-of-two group size");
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
    Ok(())
}

/// The bytes of a DCC block a single-colour fast clear keeps its colour in the first texel of
/// (GFX9-10.3 DCC key 0x10, Mesa's GFX9_DCC_CLEAR_SINGLE: `radv_clear_dcc_comp_to_single`).
pub const DCC_BLOCK_BYTES: u32 = 256;

/// The fill kernel (`FILL`) storing one element at the start of every DCC block of a range (its
/// stride `DCC_BLOCK_BYTES`): the pass of a single-colour fast clear, which writes the clear
/// colour into each block's first texel. (base, bytes the dispatch reaches, the element as the
/// formatted store packs s4..s7 through the V#'s format, `stored_element`).
pub fn block_origin_fill(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64) -> Option<(u64, u64, Vec<u8>)> {
    // (The stride first: every dispatch comes by here, and next to none has it.)
    if p.user.len() < 8 || p.user[1] >> 16 & 0x3FFF != DCC_BLOCK_BYTES || !is_fill(p) {
        return None;
    }
    let d = Vsharp::decode(&p.user[0..4]);
    if d.stride != DCC_BLOCK_BYTES || d.add_tid || d.raw[1] >> 30 != 0 || d.oob_select > 1 {
        return None;
    }
    let e = stored_element(d.format as u16, [p.user[4], p.user[5], p.user[6], p.user[7]])?;
    if e.is_empty() || e.len() > d.stride as usize || flat_index(p, groups, local).is_err() {
        return None;
    }
    let n = threads_x.min(d.num_records as u64);
    Some((d.base, n * d.stride as u64, e))
}

/// A check for a dispatch of a recognized kernel.
pub fn check_for(p: &Prepared, groups: [u32; 3], local: [u32; 3]) -> Option<Check> {
    // (`tune fill_formats` 2: the fill kernel's converted element checked against what it stored.)
    if !enabled() && !(super::tune::fill_formats() == 2 && fill_element(p).is_some()) {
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
    super::cp::guest_readable(a, 4).then(|| unsafe { std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const u32) })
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
    let (guest, kept) = unsafe { (std::slice::from_raw_parts(::platform::guestspace::host(s.ptr as u64) as *const u32, n), std::slice::from_raw_parts(::platform::guestspace::host(((s.ptr + s.len as usize)) as u64) as *const u32, n)) };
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
    let Some(comps) = dword_components(v.format) else { return converted_fill_check(c, &v) };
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

/// `fill`'s check of a fill through a converting format (`tune fill_formats` 2): sampled elements
/// against the element `stored_element` packs from s4..s7, which is the value a
/// converted fill takes (`fill_element`).
fn converted_fill_check(c: &Check, v: &Vsharp) -> Result<String, String> {
    let e = stored_element(v.format as u16, [c.user[4], c.user[5], c.user[6], c.user[7]]).ok_or_else(|| format!("unverifiable: format {}", v.format))?;
    if v.stride as usize != e.len() || v.dst_sel != 0xFAC {
        return Err(format!("unverifiable: stride {} dst_sel {:#x} for a {}-byte element", v.stride, v.dst_sel, e.len()));
    }
    let n = c.threads.min(v.num_records as u64);
    let idx = samples(n);
    let mut bad = 0u64;
    for &i in &idx {
        let a = v.base + i * v.stride as u64;
        if !super::cp::guest_readable(a, e.len() as u64) {
            return Err("unverifiable: unmapped".into());
        }
        let got = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a) as *const u8, e.len()) };
        if got != &e[..] {
            if bad == 0 {
                crate::warn!("verify: converted fill element {i} at {a:#x} is {got:02x?}, expected {e:02x?} (format {}, s4..s7 {:08x?})", v.format, &c.user[4..8]);
            }
            bad += 1;
        }
    }
    if bad > 0 {
        return Err(format!("{bad} of {} sampled elements differ from the converted element ({n} elements, format {})", idx.len(), v.format));
    }
    Ok(format!("{} of {n} elements checked, all equal the converted element {e:02x?} (format {}, s4..s7 {:08x?}, base {:#x})", idx.len(), v.format, &c.user[4..8], v.base))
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

    /// A compute program of ours as the recorder prepares it: groups of 64 threads, the workgroup
    /// id X behind the user registers.
    fn prepared(code: &[u32], user: &[u32], resources: Vec<rdna::translate::ResSpec>) -> Prepared {
        use crate::gpu::shaders::{self, Found, Local, UserData};
        use std::sync::Arc;
        let hash = shaders::hash_words(code);
        let mut spec = rdna::translate::Spec::compute([64, 1, 1]);
        spec.user_sgprs = user.len() as u16;
        spec.cs_rsrc2 = ((user.len() as u32) << 1) | (1 << 7);
        spec.resources = resources;
        let tr = shaders::translate_code_unkept(code, hash, spec).unwrap();
        Prepared {
            stage: rdna::translate::Stage::Compute, addr: 0, code_hash: hash,
            found: Arc::new(Found {
                insts: Arc::new(Local(Arc::new(decode(code)))), tr: Arc::new(Local(Arc::new(tr))),
                resources: Vec::new(), res_addrs: Vec::new(), reads: Vec::new(), words: Vec::new(),
                unread: Vec::new(), data_loads: Vec::new(), dim_checks: Vec::new(),
            }),
            sgpr_data: Vec::new(), user: UserData::new(user),
            map_gen: 0, images_gen: 0, cmp_images: 0, cmp_depth: 0, ahead: 0,
        }
    }

    #[test]
    fn dispatch_bounds_regression_short_fill_leaves_metadata_unknown() {
        let prepared = prepared(&REG_FILL_CODE, &[0x1000, 4 << 16, 1024, 4 | (20 << 12), 0x1234_5678], vec![rdna::translate::ResSpec::Buffer { format: 20, dst_sel: 4 }]);
        let value = fill_value(&prepared).expect("the synthetic constant-fill program is recognized");
        assert_eq!(value, ((0x1000, 4096), 0x1234_5678));
        assert_eq!(whole_fill_value(&prepared, true, 1024), Some(value));
        assert_eq!(whole_fill_value(&prepared, true, 1023), None, "the untouched last record is not a constant");
        assert_eq!(whole_fill_value(&prepared, false, 1024), None, "indirect, started or partial groups have no whole-dispatch proof");
    }

    /// A dispatch of `code` in groups of `local` threads (the translation is the register fill's:
    /// what is asked here is the code and the specs alone).
    fn recorded(code: &[u32], user: &[u32], local: u32) -> Prepared {
        use crate::gpu::shaders::{self, Found, Local};
        use std::sync::Arc;
        let mut p = prepared(&REG_FILL_CODE, &[0x1000, 4 << 16, 1024, 4 | (20 << 12), 0], vec![rdna::translate::ResSpec::Buffer { format: 20, dst_sel: 4 }]);
        let mut spec = rdna::translate::Spec::compute([64, 1, 1]);
        spec.user_sgprs = 5;
        spec.cs_rsrc2 = (5 << 1) | (1 << 7);
        spec.resources = vec![rdna::translate::ResSpec::Buffer { format: 20, dst_sel: 4 }];
        let mut tr = shaders::translate_code_unkept(&REG_FILL_CODE, p.code_hash, spec).unwrap();
        tr.spec.cs_rsrc2 = ((user.len() as u32) << 1) | (1 << 7);
        tr.spec.cs_local_size = [local, 1, 1];
        p.found = Arc::new(Found {
            insts: Arc::new(Local(Arc::new(decode(code)))), tr: Arc::new(Local(Arc::new(tr))),
            resources: Vec::new(), res_addrs: Vec::new(), reads: Vec::new(), words: Vec::new(),
            unread: Vec::new(), data_loads: Vec::new(), dim_checks: Vec::new(),
        });
        p.user = shaders::UserData::new(user);
        p
    }

    #[test]
    fn a_split_fill_covers_two_elements_a_thread() {
        // Street Fighter 6's stencil clear: 2,211,840 words in 4,320 groups of 256 threads.
        let of = |code: &[u32], local| whole_fill_records(&recorded(code, &[0x3540_81d8, 0x20, 0x3540_81e0, 0x20], local), 2_211_840 * 4);
        for code in [&SPLIT_FILL_SF6[..], &SPLIT_FILL_CODE[..]] {
            assert_eq!(of(code, 256), Some(4_320 * 256));
            assert_eq!(of(code, 128), None, "another group size than its index's leaves gaps");
        }
        assert!(reaches_all(true, 4_320 * 256, 4_320 * 256) && !reaches_all(true, 4_319 * 256, 4_320 * 256));
    }

    #[test]
    fn a_counted_fill_covers_its_count() {
        // 4,096 records in the V#, 1,000 counted in s8.
        let of = |local| whole_fill_records(&recorded(&COUNTED_FILL, &[0x1000, 4 << 16, 4096, 4 | (20 << 12), 0, 0, 0, 0, 1000], local), 4000);
        assert_eq!((of(64), of(32)), (Some(1000), None));
    }

    #[test]
    fn only_a_proven_whole_dispatch_has_a_constant_buffer_value() {
        assert!(reaches_all(true, 64 * 16, 1024));
        assert!(reaches_all(true, 64 * 16, 1000));
        assert!(!reaches_all(true, 64 * 16, 1025));
        assert!(!reaches_all(true, 4000 * 64, 983_040));
        assert!(!reaches_all(false, 64 * 16, 1024));
    }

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
        assert_eq!(count_mask_offsets(&code(0, 4), true), Some((0, 4)));
        assert_eq!(count_mask_offsets(&code(4, 0), true), Some((4, 0)));
        // (`tune fill_kin` 0: the first order alone.)
        assert_eq!(count_mask_offsets(&code(0, 4), false), Some((0, 4)));
        assert_eq!(count_mask_offsets(&code(4, 0), false), None);
        // The words follow the order: 1000 elements of a 16-word pattern both times.
        let words = |c, m, cb: [u32; 2]| count_and_mask(count_mask_offsets(&code(c, m), true).unwrap(), |o| cb[o as usize / 4]);
        assert_eq!(words(0, 4, [1000, 15]), (1000, 15));
        assert_eq!(words(4, 0, [15, 1000]), (1000, 15));
        // Other places are not the kernel's.
        assert_eq!(count_mask_offsets(&code(0, 8), true), None);
        assert_eq!(count_mask_offsets(&code(4, 4), true), None);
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
        // Its index in v2, where the constant lands before the store.
        let mut lost = INLINE_FILL_CODE;
        lost[0] = lost[0] & !0xff | 2;
        lost[7] = lost[7] & !0xff | 2;
        assert_eq!(inline_fill_word(&code(&lost)), None);
        // One component another constant (1), or stored through another resource.
        let mut one = INLINE_FILL_CODE;
        one[4] = one[4] & !0x1ff | 129;
        assert_eq!(inline_fill_word(&code(&one)), None);
        let mut other = INLINE_FILL_CODE;
        other[7] |= 1 << 16;
        assert_eq!(inline_fill_word(&code(&other)), None);
    }

    #[test]
    fn a_converted_fill_element_is_one_word_only_when_it_repeats_one() {
        let f = |x: f32| x.to_bits();
        // RGBA8 UNORM (unified format 56): opaque red packs to ff 00 00 ff, one word.
        let red = stored_element(56, [f(1.0), f(0.0), f(0.0), f(1.0)]).unwrap();
        assert_eq!(red, [0xff, 0, 0, 0xff]);
        // (Asked again: the answer kept. No format: nothing stored.)
        assert_eq!(stored_element(56, [f(1.0), f(0.0), f(0.0), f(1.0)]).as_ref(), Some(&red));
        assert_eq!(stored_element(0, [0; 4]), None);
        assert_eq!(repeated_word(&red), Some(0xff00_00ff));
        // Four equal 32-bit floats (32_32_32_32_FLOAT, 77): one word; different ones: none.
        assert_eq!(repeated_word(&stored_element(77, [f(0.5); 4]).unwrap()), Some(f(0.5)));
        assert_eq!(repeated_word(&stored_element(77, [f(0.5), f(0.5), f(0.5), f(1.0)]).unwrap()), None);
        // Elements of 1 or 2 bytes repeat themselves; 3 or 6 bytes never make one word.
        assert_eq!(repeated_word(&[0x12, 0x34]), Some(0x3412_3412));
        assert_eq!(repeated_word(&[7]), Some(0x0707_0707));
        assert_eq!(repeated_word(&[1, 2, 3]), None);
    }

    #[test]
    fn a_refused_fill_says_whether_its_components_differ() {
        assert_eq!(fill_refusal(&[0, 0, 0, 0x3f80_0000]), "s4..s7 differ");
        assert!(fill_refusal(&[0x3f80_0000; 4]).starts_with("one word"));
    }

    /// The dispatch as `Exec` asks for it: the threads' part of a longer buffer, and nothing
    /// through a format that would convert the word or leave bytes between the elements.
    #[test]
    fn the_fill_with_an_inline_word_covers_its_threads() {
        // (32_32_32_32_UINT 75, stride 16, 4096 records, unswizzled.)
        let user = |format: u32, stride: u32| [0x10000, stride << 16, 4096, 0xFAC | format << 12];
        let fill_with = |change: fn(&mut [u32; 11]), u: [u32; 4], threads| {
            // (Four user registers: the workgroup id X comes in s4.)
            let mut code = INLINE_FILL_CODE;
            code[1] = code[1] & !0x1ff | 4;
            change(&mut code);
            let p = prepared(&code[..9], &u, vec![rdna::translate::ResSpec::Buffer { format: (u[3] >> 12 & 0x7F) as u8, dst_sel: 0xFAC }]);
            (full_fill(&p, [16, 1, 1], [64, 1, 1], threads), whole_fill_value(&p, true, threads))
        };
        let fill = |u, threads| fill_with(|_| {}, u, threads);
        let (part, whole) = fill(user(75, 16), 1024);
        assert_eq!(part, Some((0x10000, 1024 * 16, 0)));
        assert_eq!(whole, None, "three quarters of the buffer are not written");
        assert_eq!(fill(user(75, 32), 1024).0, None, "16 of 32 bytes an element keep what they held");
        assert_eq!(fill(user(56, 4), 1024).0, None, "a converting format");
        // Every record reached: the whole range is the constant.
        let all = ((0x10000, 4096 * 16), 0);
        assert_eq!(fill(user(75, 16), 4096), (Some((0x10000, 4096 * 16, 0)), Some(all)));
        // What leaves bytes as they were, or puts the elements elsewhere, is a fill to neither
        // question (CODEX-MW4's review of db9a08232: the second took them all).
        let refused = |change, u, why: &str| assert_eq!(fill_with(change, u, 4096), (None, None), "{why}");
        refused(|c| c[6] |= 4, user(75, 16), "a byte offset in the store");
        refused(|c| c[6] |= 1 << 12, user(75, 16), "an offset register beside the index");
        refused(|c| c[7] = c[7] & !(0xff << 24) | 5 << 24, user(75, 16), "a scalar offset register");
        refused(|c| c[1] = c[1] & !0x1ff | 5, user(75, 16), "an index not from the workgroup id");
        refused(|c| c[1] = c[1] & !(0x1ff << 9) | (128 + 5) << 9, user(75, 16), "groups of 32 in the index, of 64 in the dispatch");
        let with = |k: usize, bits: u32| {
            let mut u = user(75, 16);
            u[k] |= bits;
            u
        };
        refused(|_| {}, with(1, 1 << 31), "swizzled addressing");
        refused(|_| {}, with(3, 1 << 23), "the thread id added to the index");
        refused(|_| {}, with(3, 2 << 28), "indices not checked against the records");
    }

    /// The older fill kernels' ranges are noted as the constant only when nothing of them keeps its
    /// bytes: the same proof as the inline fill's.
    #[test]
    fn a_whole_fill_needs_the_whole_proof_of_its_store() {
        use rdna::translate::ResSpec;
        let buffer = |format: u8, dst_sel: u16| ResSpec::Buffer { format, dst_sel };
        // s4..s7 through s[0:3] (the group id in s8), 32_32_32_32_UINT; one register's word
        // (`REG_FILL_CODE`, the group id in s5), 32_UINT.
        let four = |change: fn(&mut [u32; 11]), u: [u32; 8]| {
            let mut c = INLINE_FILL_CODE;
            c[1] = c[1] & !0x1ff | 8;
            for k in 0..4 {
                c[2 + k] = c[2 + k] & !0x1ff | (4 + k as u32);
            }
            change(&mut c);
            whole_fill_value(&prepared(&c[..9], &u, vec![buffer((u[3] >> 12 & 0x7F) as u8, 0xFAC)]), true, 4096)
        };
        let v4 = |word: u32, format: u32, stride: u32| [0x10000, stride << 16, 4096, 0xFAC | format << 12, word, word, word, word];
        assert_eq!(four(|_| {}, v4(7, 75, 16)), Some(((0x10000, 4096 * 16), 7)));
        assert_eq!(four(|_| {}, v4(0, 75, 16)), Some(((0x10000, 4096 * 16), 0)));
        assert_eq!(four(|c| c[6] |= 4, v4(0, 75, 16)), None, "a byte offset in the store");
        assert_eq!(four(|c| c[7] = c[7] & !(0xff << 24) | 5 << 24, v4(0, 75, 16)), None, "a scalar offset register");
        assert_eq!(four(|c| c[1] = c[1] & !0x1ff | 5, v4(0, 75, 16)), None, "an index not from the workgroup id");
        assert_eq!(four(|_| {}, v4(0, 75, 32)), None, "16 of 32 bytes an element keep what they held");
        let mut swizzled = v4(0, 75, 16);
        swizzled[1] |= 1 << 31;
        assert_eq!(four(|_| {}, swizzled), None, "swizzled addressing");

        let one = |change: fn(&mut [u32; 6])| {
            let mut c = REG_FILL_CODE;
            change(&mut c);
            whole_fill_value(&prepared(&c, &[0x1000, 4 << 16, 1024, 4 | (20 << 12), 0x1234_5678], vec![buffer(20, 4)]), true, 1024)
        };
        assert_eq!(one(|_| {}), Some(((0x1000, 4096), 0x1234_5678)));
        assert_eq!(one(|c| c[3] |= 4), None, "a byte offset in the store");
        assert_eq!(one(|c| c[1] = c[1] & !0x1ff | 6), None, "an index not from the workgroup id");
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

    /// 256-thread groups, the workgroup id in s4, assembled as the engine's compiler does.
    const SPLIT_FILL_CODE: [u32; 22] = [
        0xbfa0_0001, 0xd746_0002, 0x0401_1204, 0xf404_0180, 0xfa00_0000, 0x8f6b_8904, 0xbf8c_c07f, 0xf400_1a83, 0xfa00_0000, 0xbf8c_c07f, 0x7e02_026a, 0xd76d_0000, 0x0401_fe6b, 0x0000_0100,
        0xf408_0201, 0xfa00_0000, 0xbf8c_c07f, 0xe070_2000, 0x8042_0102, 0xe070_2000, 0x8042_0100, 0xbf81_0000,
    ];

    /// Street Fighter 6's: the V# loaded first, over the workgroup id, the word's pointer in VCC.
    const SPLIT_FILL_SF6: [u32; 21] = [
        0xbfa0_0001, 0xd746_0001, 0x0401_1204, 0xf404_1a80, 0xfa00_0000, 0x8f00_8904, 0xf408_0101, 0xfa00_0000, 0xd76d_0000, 0x0401_fe00, 0x0000_0100, 0xbf8c_c07f, 0xf400_0035, 0xfa00_0000,
        0xbf8c_c07f, 0x7e04_0200, 0xe070_2000, 0x8041_0201, 0xe070_2000, 0x8041_0200, 0xbf81_0000,
    ];

    #[test]
    fn the_counted_fill_is_known_word_for_word() {
        let insts = decode(&COUNTED_FILL);
        assert_eq!(insts.len(), 21);
        assert_eq!((insts[14].name(), insts[19].name()), (Some("v_movrels_b32"), Some("buffer_store_format_x")));
        assert!(is_counted_fill(&insts));
        // Another workgroup id, group size, count, V#, a store at an offset, the word not picked.
        for (at, word) in [(2, 0x0401_0c08), (2, 0x0401_0e09), (7, 0x7da8_0809), (21, 0x8001_0604), (20, 0xe010_2004), (15, 0x7e0c_0300)] {
            let mut code = COUNTED_FILL;
            code[at] = word;
            assert!(!is_counted_fill(&decode(&code)), "word {at} = {word:#x}");
        }
    }

    #[test]
    fn the_word_copy_is_known_word_for_word() {
        let code: Vec<u32> = WORD_COPY.into_iter().chain(WORD_COPY_END).collect();
        assert!(is_word_copy(&decode(&code)));
        // Another group shift, half-group distance, source V#, a store at an offset, both stores
        // of the same element.
        for (at, word) in [(3, 0x8f6a_8802), (8, 0x80), (11, 0x8002_0201), (15, 0xe070_2004), (19, 0x8042_0301)] {
            let mut c = code.clone();
            c[at] = word;
            assert!(!is_word_copy(&decode(&c)), "word {at} = {word:#x}");
        }
    }

    #[test]
    fn the_split_fill_is_known_in_another_order() {
        assert!(is_split_fill(&decode(&SPLIT_FILL_SF6), 4, 256));
        assert!(!is_split_fill(&decode(&SPLIT_FILL_SF6), 4, 128));
        // The second index computed after the V# took the workgroup id's register.
        let mut code = SPLIT_FILL_SF6.to_vec();
        let shifted = code.remove(5);
        code.insert(7, shifted);
        assert!(!is_split_fill(&decode(&code), 4, 256));
    }

    #[test]
    fn the_split_fill_is_known_by_its_operands() {
        assert!(is_split_fill(&decode(&SPLIT_FILL_CODE), 4, 256));
        assert!(!is_split_fill(&decode(&SPLIT_FILL_CODE), 5, 256));
        assert!(!is_split_fill(&decode(&SPLIT_FILL_CODE), 4, 128));
        // The second half elsewhere, the word at an offset, another V#, a store at an offset, the
        // same element stored twice.
        for (at, word) in [(13, 0x80), (8, 0xfa00_0004), (14, 0xf408_0200), (17, 0xe070_2004), (20, 0x8042_0102)] {
            let mut code = SPLIT_FILL_CODE;
            code[at] = word;
            assert!(!is_split_fill(&decode(&code), 4, 256), "word {at} = {word:#x}");
        }
    }
}
