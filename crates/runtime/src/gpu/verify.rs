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
    /// A buffer copied whole into another (`DS_SOURCE_CHECK=1`, `source_check`).
    Source,
    /// A copy of an image for `filmimg`, to be written out (its `staging`).
    Film,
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

/// The flip an arguments check was made in.
pub fn check_flip_of(c: &Check) -> u64 {
    c.expected.as_ref().map_or(0, |e| e.0)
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
        if k < 4000 {
            let flip = c.expected.as_ref().map_or(0, |e| e.0);
            crate::warn!("gpu[{name}] args check: draw arguments at {:#x} (vs {:#x}, flip {flip}) read {:?}, after its batch {:?}", c.addr, c.threads, c.user, now);
        }
    }
}

/// `DS_SOURCE_CHECK=1` (diagnosis): programs that copy one buffer of words whole into another
/// (what a title copies out of its own memory every frame): the source's hash when the submission
/// arrived, when the dispatch was recorded and when its batch completed, and the destination's then.
pub fn source_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SOURCE_CHECK").ok().as_deref() == Some("1"))
}

/// The sources met so far (the newest first: address, words), and by submission their hashes when
/// it arrived.
static SOURCES: parking_lot::Mutex<Vec<(u64, u32)>> = parking_lot::Mutex::new(Vec::new());
static ARRIVED: parking_lot::Mutex<std::collections::VecDeque<(u64, Vec<(u64, u32, u64)>)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());

/// A hash of `n` words at `a` (0: not readable).
fn words_hash(a: u64, n: u32) -> u64 {
    if !super::cp::guest_readable(a, 4 * n as u64) {
        return 0;
    }
    let p = ::platform::guestspace::host(a) as *const u32;
    (0..n as usize).fold(0xcbf2_9ce4_8422_2325, |h: u64, i| (h ^ unsafe { std::ptr::read_volatile(p.add(i)) } as u64).wrapping_mul(0x100_0000_01b3)) | 1
}

/// The title handed over submission `index` of the graphics queue: what the known sources hold.
pub fn sources_at_submission(index: u64) {
    let known = SOURCES.lock().clone();
    let v = known.into_iter().map(|(a, n)| (a, n, words_hash(a, n))).collect();
    let mut g = ARRIVED.lock();
    g.push_back((index, v));
    if g.len() > 64 {
        g.pop_front();
    }
}

/// The check of a dispatch that copies: exactly two buffers of 4-byte records, as many in both,
/// one read and one written, of 32 words or more.
pub fn source_check(p: &Prepared, queue: &str) -> Option<Check> {
    use super::shaders::Resolved;
    let [Resolved::Buffer(a), Resolved::Buffer(b)] = &p.resources[..] else { return None };
    let w = |i: usize| p.tr.plan.resources[i].written;
    if a.stride != 4 || b.stride != 4 || a.num_records != b.num_records || a.num_records < 32 || w(0) || !w(1) {
        return None;
    }
    let n = a.num_records;
    {
        let mut g = SOURCES.lock();
        g.retain(|s| *s != (a.base, n));
        g.insert(0, (a.base, n));
        g.truncate(512);
    }
    let running = super::gfx_running();
    let arrived = ARRIVED.lock().iter().find(|s| s.0 == running).and_then(|s| s.1.iter().find(|x| (x.0, x.1) == (a.base, n)).map(|x| x.2)).unwrap_or(0);
    let bytes = 4 * n as u64;
    let path = (super::resident::holds_range(a.base, bytes) as u32) | (super::resident::placed_live(a.base, bytes) as u32) << 1 | (super::resident::chunk_slot(a.base).is_some() as u32) << 2;
    let now = words_hash(a.base, n);
    let flip = check_flip();
    let _ = queue;
    let user = vec![n, path, arrived as u32, (arrived >> 32) as u32, now as u32, (now >> 32) as u32, running as u32];
    Some(Check { kind: Kind::Source, addr: a.base, threads: b.base, user, expected: Some((flip, 0, Vec::new())), writes_mark: 0, overwritten: false, staging: None })
}

fn source(name: &str, c: &Check) {
    let n = c.user[0];
    let (arrived, taken) = (c.user[2] as u64 | (c.user[3] as u64) << 32, c.user[4] as u64 | (c.user[5] as u64) << 32);
    let (done, dest) = (words_hash(c.addr, n), words_hash(c.threads, n));
    let known = |h: u64| if h == 0 { "unknown".to_string() } else { format!("{:08x}", h >> 32 ^ h & 0xFFFF_FFFF) };
    let odd = (arrived != 0 && arrived != taken) || taken != done || (!c.overwritten && dest != taken);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 200_000 {
        let flip = c.expected.as_ref().map_or(0, |e| e.0);
        let path = ["import", "mirror", "slot", "mirror", "slot out", "mirror", "slot", "mirror"][c.user[1] as usize & 7];
        crate::info!("source check{}: flip {flip} submission {} [{name}] {:#x}+{:#x} -> {:#x} ({path}): arrived {}, recorded {}, batch done {}, destination {}{}", if odd { " ODD" } else { "" }, c.user[6], c.addr, 4 * n as u64, c.threads, known(arrived), known(taken), known(done), known(dest), if c.overwritten { " (written again)" } else { "" });
    }
}

/// The flip being recorded; in a frame replay with its iteration as the last three digits.
pub fn check_flip() -> u64 {
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1;
    match super::replay::iteration() {
        0 => flip,
        i => flip * 1000 + i,
    }
}

/// Which work was still to write a word when a multi-draw came to read it (`Exec::args_writer`):
/// none (finished, or no write seen), this queue's batch not yet submitted, one of its batches in
/// flight, another queue's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Writer {
    Done,
    Open,
    Own(u64),
    Other(u64),
}

/// The multi-draws of the flip being recorded: [counts read, of them zero, records read, of them
/// without instances], and the words that changed between drawing and not drawing.
#[derive(Default)]
struct Multi {
    flip: u64,
    n: [u32; 4],
    changed: Vec<String>,
    more: u32,
    /// By address: the flip it was read in last, whether it drew nothing then, and the last flip
    /// in which unfinished work was still to write it (0: never seen).
    seen: std::collections::HashMap<u64, (u64, bool, u64)>,
}

static MULTI: parking_lot::Mutex<Option<Multi>> = parking_lot::Mutex::new(None);

/// `DS_ARGS_CHECK=1`: a multi-draw's count (`kind` 0) or record (1) was read; one line a flip.
/// A word that changed names the flip it was read in before, the work the read waited for and the
/// last flip in which any was seen: a word nothing was to write shows that flip's result.
pub fn note_multi(addr: u64, zero: bool, kind: usize, writer: Writer) {
    let flip = check_flip();
    let mut g = MULTI.lock();
    let m = g.get_or_insert_with(Multi::default);
    if m.flip != flip {
        if m.n != [0; 4] {
            crate::info!("multi-draws of flip {}: counts {} zero {}, records {} empty {}; changed {} more {}: {}", m.flip, m.n[0], m.n[1], m.n[2], m.n[3], m.changed.len(), m.more, m.changed.join("; "));
        }
        (m.flip, m.n, m.more) = (flip, [0; 4], 0);
        m.changed.clear();
        if m.seen.len() > 1 << 16 {
            m.seen.clear();
        }
    }
    m.n[2 * kind] += 1;
    m.n[2 * kind + 1] += zero as u32;
    let old = m.seen.get(&addr).copied();
    let wrote = if writer != Writer::Done { flip } else { old.map_or(0, |o| o.2) };
    m.seen.insert(addr, (flip, zero, wrote));
    if let Some((before, was, _)) = old.filter(|o| o.1 != zero) {
        if m.changed.len() < 96 {
            m.changed.push(format!("{addr:#x} {}->{} (read before in {before}, writer {writer:?}, last seen {wrote})", !was as u8, !zero as u8));
        } else {
            m.more += 1;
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
    film: Option<super::filmimg::Film>,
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

/// The read-back buffer of a `filmimg` copy and the check that writes it out once its batch is done.
pub fn film_check(bytes: u64, film: super::filmimg::Film) -> Option<(Check, crate::gpu::hal::Buffer)> {
    let (buf, mem, ptr) = crate::gpu::hal::host_buffer(bytes, crate::gpu::hal::BufUsage::TRANSFER_DST).ok()?;
    let staging = Staging { buf, mem, ptr: ptr as usize, len: bytes, window: (0, 0), film: Some(film) };
    Some((Check { kind: Kind::Film, addr: 0, threads: 0, user: Vec::new(), expected: None, writes_mark: 0, overwritten: false, staging: Some(staging) }, buf))
}

/// A check of a shared copy of `window` (`len` bytes): the caller records
/// copies of guest memory to `buf` [0, len) and of the shared copy to [len,
/// 2 len), then a barrier for the host's reads. None: no readback memory.
pub fn shared_check(window: (u64, u64), len: u64) -> Option<(Check, crate::gpu::hal::Buffer)> {
    let (buf, mem, ptr) = crate::gpu::hal::host_buffer(2 * len, crate::gpu::hal::BufUsage::TRANSFER_DST).ok()?;
    let staging = Staging { buf, mem, ptr: ptr as usize, len, window, film: None };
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

/// The constant fill kernel's word and destination (`CONST_FILL`), through a V# of one 32-bit
/// component a 4-byte element that stores X unswizzled: every word of the range is the
/// constant.
fn const_fill_value(p: &Prepared) -> Option<((u64, u64), u32)> {
    if p.user.len() < 4 {
        return None;
    }
    let v = const_fill_word(&p.insts, &p.user, (p.tr.spec.cs_rsrc2 >> 1) & 0x1F)?;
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
const SPLIT_FILL: &[&str] = &[
    "s_inst_prefetch",
    "v_lshl_add_u32",
    "s_load_dwordx2",
    "s_lshl_b32",
    "s_waitcnt",
    "s_load_dword",
    "s_waitcnt",
    "v_mov_b32",
    "v_add3_u32",
    "s_load_dwordx4",
    "s_waitcnt",
    "buffer_store_dword",
    "buffer_store_dword",
    "s_endpgm",
];

/// Whether a program is the split fill kernel (`SPLIT_FILL`) for groups of `lx` threads whose
/// workgroup id X is in s`tgid_x`, its operands included.
fn is_split_fill(insts: &[rdna::Inst], tgid_x: u16, lx: u32) -> bool {
    if !matches(insts, SPLIT_FILL) || !lx.is_power_of_two() || tgid_x < 4 {
        return false;
    }
    let (ix, cb, hi, word, mov, ix2, vs) = (&insts[1], &insts[2], &insts[3], &insts[5], &insts[7], &insts[8], &insts[9]);
    let shift = 128 + lx.trailing_zeros() as u16 + 1;
    let plain = |i: &rdna::Inst| i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0;
    let load = |i: &rdna::Inst, base: u16| i.smem_sbase() == base && i.smem_offset() == 0 && matches!(i.smem_soffset(), 128 | rdna::OP_NULL);
    let store = |i: &rdna::Inst, at: u16| {
        i.buf_srsrc() == vs.sdst() && i.vdst() == mov.vdst() && i.buf_vaddr() == at && i.buf_idxen() && !i.buf_offen() && i.buf_offset() == 0 && matches!(i.buf_soffset(), 128 | rdna::OP_NULL)
    };
    // (Registers written before a later read of them: the pointers and the workgroup id stay.)
    let kept = |i: &rdna::Inst, n: u16| i.sdst() > tgid_x && !(i.sdst()..i.sdst() + n).contains(&hi.sdst());
    plain(ix)
        && plain(ix2)
        && (ix.src(0), ix.src(1), ix.src(2)) == (tgid_x, shift, rdna::OP_VGPR0)
        && (hi.ssrc0(), hi.ssrc1()) == (tgid_x, shift)
        && (ix2.src(0), ix2.src(1), ix2.src(2)) == (hi.sdst(), rdna::OP_LITERAL, rdna::OP_VGPR0)
        && ix2.lit == Some(lx)
        && hi.sdst() > tgid_x
        && load(cb, 0)
        && load(word, cb.sdst())
        && load(vs, 2)
        && kept(cb, 2)
        && kept(word, 1)
        && kept(vs, 4)
        && mov.src(0) == word.sdst()
        // (v0, the thread id, is read by the second index: only that may replace it.)
        && ix.vdst() != 0
        && mov.vdst() != 0
        && mov.vdst() != ix.vdst()
        && mov.vdst() != ix2.vdst()
        && ix.vdst() != ix2.vdst()
        && store(&insts[11], ix.vdst())
        && store(&insts[12], ix2.vdst())
}

/// The split fill kernel's V# and word (`SPLIT_FILL`), of groups of `lx` threads, read from guest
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

/// The threads a group of the split fill kernel has, from the shift of its index.
fn split_fill_group(p: &Prepared) -> Option<u32> {
    let shift = p.insts.get(1).filter(|_| matches(&p.insts, SPLIT_FILL))?.src(1);
    (129..=138).contains(&shift).then(|| 1 << (shift - 129))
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
    if let Some(f) = const_fill_value(p).or_else(|| cb_fill_value(p)) {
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

fn pattern_fill_range(p: &Prepared, groups: [u32; 3], local: [u32; 3], threads_x: u64) -> Result<(u64, u64, u32), &'static str> {
    let i = &p.insts;
    // Operands: the counts from s[8:11] at offsets 0 and 4, the pattern load and the store.
    let (ld, st) = (&i[9], &i[11]);
    if i[2].smem_sbase() != 8 || i[6].smem_sbase() != 8 || i[2].smem_offset() != 0 || i[6].smem_offset() != 4 {
        return Err("counts not s[8:11] at offsets 0 and 4");
    }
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
    let rd = |a: u64| unsafe { std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const u32) };
    let (count, mask) = (rd(cb.base) as u64, rd(cb.base + 4) as u64);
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
        Kind::Shared | Kind::Film => return (0, 0),
        Kind::Args => return (c.addr, 4 * c.user.len() as u64),
        Kind::Source => return (c.threads, 4 * c.user[0] as u64),
    };
    (v.base, v.num_records as u64 * v.stride.max(1) as u64)
}

/// Guest ranges a check's expected values come from (copy: source and
/// constant buffer).
pub fn source_ranges(c: &Check) -> Vec<(u64, u64)> {
    match c.kind {
        Kind::Fill | Kind::Shared | Kind::Args | Kind::Source | Kind::Film => Vec::new(),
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
    if matches!(c.kind, Kind::Source) {
        source(name, c);
        return;
    }
    if let (Kind::Film, Some(s)) = (c.kind, c.staging.as_ref()) {
        if let Some(f) = &s.film {
            super::filmimg::written(f, ::platform::guestspace::host(s.ptr as u64) as *const u8, s.len);
        }
        return;
    }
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
        Kind::Args | Kind::Source | Kind::Film => unreachable!(),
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
