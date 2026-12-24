//! libSceAgc: PS5 graphics command-buffer construction (HLE).
//!
//! The title builds gfx10 PM4 command buffers through `sceAgcDcb*`/`Acb*`/`Cb*`
//! writers into title-owned memory, sizes them with `*GetSize`, and edits
//! written packets with `*Patch*` functions. This module emits genuine gfx10
//! PM4 packets so that the title's own inline packet code, these writers and
//! the command processor (`crate::gpu`) all agree on one format.
//!
//! Register-default tables (`sceAgcGetRegisterDefaults2*`) normally come from
//! the firmware library, which is not supplied; see `agc_defaults.rs` for the
//! entries served and their provenance. The title looks up register types by
//! 32-bit IDs and caches the `{register, value}` it finds (-1 when absent).

use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::sync::atomic::Ordering;

/// AGC CommandBuffer (title-owned): {bottom, top, cursor_up, cursor_down,
/// grow_callback, user_data, reserved_dw}.
pub mod cb {
    pub const BOTTOM: u64 = 0x00;
    pub const TOP: u64 = 0x08;
    pub const CURSOR_UP: u64 = 0x10;
    pub const CURSOR_DOWN: u64 = 0x18;
    pub const CALLBACK: u64 = 0x20;
    pub const USER_DATA: u64 = 0x28;
    pub const RESERVED_DW: u64 = 0x30;
}

/// Eight bytes at a dword boundary: one access where the host allows it, valid for a buffer that
/// is not aligned to 8.
#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct Qword(u64);

unsafe fn rd64(a: u64) -> u64 {
    unsafe { std::ptr::read_volatile(a as *const Qword).0 }
}
unsafe fn rd32(a: u64) -> u32 {
    unsafe { std::ptr::read_volatile(a as *const u32) }
}
unsafe fn wr64(a: u64, v: u64) {
    unsafe { std::ptr::write_volatile(a as *mut Qword, Qword(v)) }
}

/// Reserves `n` dwords at the command buffer's upward cursor (calling the
/// title's grow callback when needed) and returns their address, or 0.
/// The cursor moves in one atomic step: threads that append to one buffer at a time get places
/// of their own (Ghost of Yōtei's main thread and a worker do). No lock, since the callback is
/// the title's code and may append to the buffer or wait for a thread that does.
pub fn alloc_dw(buf: u64, n: u32) -> u64 {
    if buf == 0 || n == 0 {
        return 0;
    }
    unsafe {
        // (An atomic access needs 8-byte alignment on every host. A CommandBuffer holds pointers and
        // has it; one that does not is moved in two steps, as one thread at a time needs no more.)
        let at = buf + cb::CURSOR_UP;
        let cursor = (at % 8 == 0).then(|| std::sync::atomic::AtomicU64::from_ptr(at as *mut u64));
        let avail = |b: u64| -> u64 {
            let up = rd64(b + cb::CURSOR_UP) as i64;
            let down = rd64(b + cb::CURSOR_DOWN) as i64;
            let a = ((down - up) >> 2) as u64;
            a.saturating_sub(rd32(b + cb::RESERVED_DW) as u64)
        };
        // (Asked again when another thread took the room it made.)
        let mut asked = 0;
        loop {
            // (Read before the room is: a cursor moved since fails the exchange.)
            let p = cursor.map_or_else(|| rd64(at), |c| c.load(Ordering::Acquire));
            if (n as u64) <= avail(buf) {
                let next = p + n as u64 * 4;
                let moved = match cursor {
                    Some(c) => c.compare_exchange(p, next, Ordering::AcqRel, Ordering::Relaxed).is_ok(),
                    None => {
                        wr64(at, next);
                        true
                    }
                };
                if moved {
                    cycle_census(buf, p);
                    nearly_full(buf);
                    return p;
                }
                continue;
            }
            if asked == 4 {
                crate::error!("agc: command buffer {buf:#x} grow callback failed for {n} dwords");
                return 0;
            }
            let callback = rd64(buf + cb::CALLBACK);
            if callback == 0 {
                crate::error!("agc: command buffer {buf:#x} full ({} dwords requested) and no grow callback", n);
                return 0;
            }
            let reserved = rd32(buf + cb::RESERVED_DW) as u64;
            out_of_space_census(buf, n, &format!("out of space for {n} dwords"));
            let ok = crate::hle::call_guest(callback, &[buf, n as u64 + reserved, rd64(buf + cb::USER_DATA)]) & 0xFF != 0;
            if !ok {
                crate::error!("agc: command buffer {buf:#x} grow callback failed for {n} dwords");
                return 0;
            }
            asked += 1;
        }
    }
}

/// One cycle of a large command buffer on this thread: from the title starting it over (its
/// upward cursor back at the bottom) to the next time. A title fills such a buffer each frame
/// and starts it over once the GPU is done with it, so one cycle is normally one frame.
#[derive(Default, Clone, Copy)]
struct Cycle {
    buf: u64,
    /// When this thread first wrote to the buffer through us.
    first: Option<std::time::Instant>,
    start: Option<std::time::Instant>,
    last_up: u64,
    cycles: u64,
    /// Most dwords taken from the top, and written up, in any one finished cycle.
    peak_top: u64,
    peak_up: u64,
    /// The longest finished cycle.
    peak_ms: u64,
    /// Most dwords taken from the top so far in this cycle.
    cur_top: u64,
    /// When this buffer's summary line was last written, and the peaks since then.
    report: Option<std::time::Instant>,
    win_cycles: u64,
    win_top: u64,
    win_ms: u64,
    /// Dwords taken from the top in each of the last finished cycles, the newest at `hist_at - 1`.
    hist: [u32; 8],
    hist_at: usize,
}

/// Large buffers followed per thread: a thread may take turns between buffers (one being
/// filled while the GPU reads the other), and each keeps its own cycles.
const CYCLE_SLOTS: usize = 4;

thread_local! {
    static CYCLES: std::cell::RefCell<[Cycle; CYCLE_SLOTS]> = std::cell::RefCell::new([Cycle::default(); CYCLE_SLOTS]);
}

/// Buffers this large get the cycle census (Astro's Draw Shadow buffer is 4 MiB).
const CYCLE_MIN_BYTES: u64 = 1 << 20;

/// Follows the large command buffers this thread writes through us, one cycle at a time,
/// so that a buffer near full says whether one frame asked for that much or frames piled up
/// without it being started over. Astro (eboot+0x4a0c3e) asserted "too many objects/batches"
/// in Draw Shadow with 831k of 1M dwords taken from the top by 24 KiB blocks.
fn cycle_census(buf: u64, up_before: u64) {
    let (bottom, top) = unsafe { (rd64(buf + cb::BOTTOM), rd64(buf + cb::TOP)) };
    let size = top.wrapping_sub(bottom);
    if !(CYCLE_MIN_BYTES..=1 << 32).contains(&size) {
        return;
    }
    let now = std::time::Instant::now();
    CYCLES.with_borrow_mut(|slots| {
        let k = match slots.iter().position(|c| c.buf == buf) {
            Some(k) => k,
            None => {
                // A buffer new to this thread takes the slot used longest ago.
                let k = (0..CYCLE_SLOTS).min_by_key(|&k| slots[k].start).unwrap_or(0);
                slots[k] = Cycle { buf, first: Some(now), ..Default::default() };
                static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                    crate::info!("agc: large command buffer {buf:#x} first written here: {} dw at {bottom:#x}", size / 4);
                }
                k
            }
        };
        let c = &mut slots[k];
        // Started over: the cursor went back (normally to the bottom) since our last allocation.
        if c.start.is_none() || up_before < c.last_up {
            if let Some(st) = c.start {
                let ms = now.duration_since(st).as_millis() as u64;
                c.cycles += 1;
                c.hist[c.hist_at % 8] = c.cur_top.min(u32::MAX as u64) as u32;
                c.hist_at += 1;
                c.peak_ms = c.peak_ms.max(ms);
                c.peak_up = c.peak_up.max(c.last_up.wrapping_sub(bottom) / 4);
                c.peak_top = c.peak_top.max(c.cur_top);
                c.win_cycles += 1;
                c.win_top = c.win_top.max(c.cur_top);
                c.win_ms = c.win_ms.max(ms);
                // Every 10 s: how full the fullest cycle got, so runs without a crash show the margin.
                let rep = *c.report.get_or_insert(now);
                if now.duration_since(rep).as_secs() >= 10 {
                    crate::info!(
                        "agc: cycles of command buffer {buf:#x}: {} in {} s, longest {} ms, most taken from the top {} of {} dw",
                        c.win_cycles,
                        now.duration_since(rep).as_secs(),
                        c.win_ms,
                        c.win_top,
                        size / 4
                    );
                    c.report = Some(now);
                    (c.win_cycles, c.win_top, c.win_ms) = (0, 0, 0);
                }
            }
            c.cur_top = 0;
            c.start = Some(now);
        }
        c.last_up = up_before;
        // Dwords taken from the top so far in this cycle (the title only lowers the downward cursor).
        let taken = top.wrapping_sub(unsafe { rd64(buf + cb::CURSOR_DOWN) }) / 4;
        c.cur_top = c.cur_top.max(taken);
    });
}

/// What the cycle census knows of `buf` on this thread, for the near-full line.
fn cycle_note(buf: u64) -> String {
    CYCLES.with_borrow(|slots| {
        let Some(c) = slots.iter().find(|c| c.buf == buf) else { return String::new() };
        let ms = |t: Option<std::time::Instant>| t.map(|t| t.elapsed().as_millis()).unwrap_or(0);
        // (The last cycles' takes from the top, oldest first: a jump in one frame shows apart from a climb.)
        let n = c.hist_at.min(8);
        let last: Vec<String> = (c.hist_at - n..c.hist_at).map(|i| c.hist[i % 8].to_string()).collect();
        format!(
            "; first written here {} ms ago; this cycle {} ms old, {} cycles before it (longest {} ms, most written up {} dw, most taken from the top {} dw; the last {n} cycles took {} dw from the top, oldest first)",
            ms(c.first), ms(c.start), c.cycles, c.peak_ms, c.peak_up, c.peak_top, last.join(", ")
        )
    })
}

/// A command buffer past 80% of its space for the first time (the first 8 buffers): the
/// same census as out of space, so what fills a title's fixed-size buffers shows before a
/// grow callback that cannot grow them runs.
fn nearly_full(buf: u64) {
    let (bottom, top, up, down) = unsafe { (rd64(buf + cb::BOTTOM), rd64(buf + cb::TOP), rd64(buf + cb::CURSOR_UP), rd64(buf + cb::CURSOR_DOWN)) };
    let size = top.wrapping_sub(bottom);
    let used = up.wrapping_sub(bottom).saturating_add(top.wrapping_sub(down));
    if size < CENSUS_MIN_BYTES || size > 1 << 32 || used * 5 < size * 4 {
        return;
    }
    static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    {
        let mut s = SEEN.lock().unwrap();
        if s.len() >= 8 || s.contains(&buf) {
            return;
        }
        s.push(buf);
    }
    out_of_space_census(buf, 0, "past 80% full");
}

/// Buffers smaller than this are left out of both censuses: Ratchet, Wolverine and Spider-Man 2
/// build many 16-dword buffers on the stack (one packet each) and give empty buffers their
/// first space through the grow callback. Both are normal, and they used up the eight
/// census slots before a buffer that could really run out was seen.
const CENSUS_MIN_BYTES: u64 = 64 * 4;

/// What filled a command buffer whose grow callback is about to run (the first 8 times): its
/// size, the dwords below the upward cursor by packet opcode (and by private operation for
/// this runtime's own NOP packets), and the dwords the title took from the top.
fn out_of_space_census(buf: u64, n: u32, why: &str) {
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let (bottom, top, up, down) = unsafe { (rd64(buf + cb::BOTTOM), rd64(buf + cb::TOP), rd64(buf + cb::CURSOR_UP), rd64(buf + cb::CURSOR_DOWN)) };
    if n > 0 && (top.wrapping_sub(bottom) < CENSUS_MIN_BYTES || SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 8) {
        return;
    }
    let mut by: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
    let mut a = bottom;
    let mut bad = 0u64;
    while a + 4 <= up && crate::gpu::cp::guest_readable(a, 4) {
        let h = unsafe { rd32(a) };
        let size = if h >> 30 == 3 { ((h >> 16) & 0x3FFF) as u64 + 2 } else { 1 };
        let key = if h >> 30 != 3 {
            bad += 1;
            "type-2/0".to_string()
        } else {
            let op = (h >> 8) & 0xFF;
            if op == 0x10 && size >= 3 && unsafe { rd32(a + 4) } == crate::hle::libs::agc_cmd::DS_MAGIC {
                format!("NOP private {:#x}", unsafe { rd32(a + 8) })
            } else if op == 0x10 {
                format!("NOP custom {:#x}", (h >> 2) & 0x3F)
            } else {
                format!("op {op:#04x}")
            }
        };
        let e = by.entry(key).or_default();
        e.0 += 1;
        e.1 += size;
        a += size * 4;
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by(|x, y| y.1.1.cmp(&x.1.1));
    let list: Vec<String> = v.iter().take(24).map(|(k, (c, d))| format!("{k}: {c} packets {d} dw")).collect();
    crate::error!(
        "agc: command buffer {buf:#x} {why}: {} dw total, {} dw written up, {} dw taken from the top, {} unparsed words{}; by packet: {}; by {}",
        (top.wrapping_sub(bottom)) / 4,
        (up.wrapping_sub(bottom)) / 4,
        (top.wrapping_sub(down)) / 4,
        bad,
        cycle_note(buf),
        list.join(", "),
        crate::platform::loader_hooks::current_guest_frames(8).join(" <- ")
    );
}

/// PM4 type-3 header: `count` = dwords following the header.
pub const fn pm4_hdr(opcode: u32, count: u32, compute: bool) -> u32 {
    (3 << 30) | (((count - 1) & 0x3FFF) << 16) | ((opcode & 0xFF) << 8) | ((compute as u32) << 1)
}

// ---------------------------------------------------------------------------
// Register defaults

/// ShaderRegister offset convention: dword index within the register's
/// space (context 0x28000, SH 0xB000, uconfig 0x30000).
pub fn reg_index(addr: u32) -> u32 {
    match addr {
        0x28000..=0x2FFFF => (addr - 0x28000) / 4,
        0xB000..=0xBFFF => (addr - 0xB000) / 4,
        0x30000..=0x3FFFF => (addr - 0x30000) / 4,
        _ => addr / 4,
    }
}

/// Builds a RegisterDefaults structure in guest memory mirroring the system
/// library's shape: {tbl0..tbl3: ShaderRegister**, u32 counts[4],
/// types: {u32 id, u32 loc, u32 0}*, u32 count}, loc = (pointer index << 2) | table
/// plus run-shape bits (served verbatim).
/// Pointer slots without a known entry are NULL (the title treats them as absent).
fn build_defaults(defs: &[super::agc_defaults::Def], what: &str) -> u64 {
    let s = crate::mem::arena_alloc(0x40, 8);
    unsafe {
        std::ptr::write_bytes(s as *mut u8, 0, 0x40);
        for table in 0..4u32 {
            let ds: Vec<&super::agc_defaults::Def> = defs.iter().filter(|d| d.table() == table).collect();
            let slots = ds.iter().map(|d| d.index() + 1).max().unwrap_or(0);
            if slots == 0 {
                continue;
            }
            let ptrs = crate::mem::arena_alloc(8 * slots as u64, 8);
            std::ptr::write_bytes(ptrs as *mut u8, 0, 8 * slots as usize);
            for d in &ds {
                let regs = crate::mem::arena_alloc(8 * d.regs.len() as u64, 8);
                for (k, &(off, val)) in d.regs.iter().enumerate() {
                    *((regs + 8 * k as u64) as *mut u32) = off;
                    *((regs + 8 * k as u64 + 4) as *mut u32) = val;
                }
                *((ptrs + 8 * d.index() as u64) as *mut u64) = regs;
            }
            *((s + 8 * table as u64) as *mut u64) = ptrs;
            *((s + 0x20 + 4 * table as u64) as *mut u32) = slots;
        }
        let types = crate::mem::arena_alloc(12 * defs.len().max(1) as u64, 8);
        for (i, d) in defs.iter().enumerate() {
            let t = types + 12 * i as u64;
            *(t as *mut u32) = d.id;
            *((t + 4) as *mut u32) = d.loc;
            *((t + 8) as *mut u32) = 0;
        }
        *((s + 0x30) as *mut u64) = types;
        *((s + 0x38) as *mut u32) = defs.len() as u32;
    }
    crate::info!("agc: {what} register defaults: {} register types", defs.len());
    s
}

static DEFAULTS_PTR: Mutex<(u64, u64)> = Mutex::new((0, 0));

// ---------------------------------------------------------------------------
// Shader objects
//
// Agc shader object (version 0x18), found inside the title's `.csdr` files and
// embedded in the eboot: {u32 magic "1234", u32 version, user_data*, code*,
// cx_registers*, sh_registers*, specials*, input_semantics*, output_semantics*,
// u32 header_size, u32 shader_size, u32 ecb_size_dqw, u32 target,
// u32 num_input_semantics, u16 scratch_dw, u16 num_output_semantics,
// u16 special_sizes, u8 type, u8 num_cx_registers, u8 num_sh_registers}.
// Pointers are stored self-relative until sceAgcCreateShader relocates them.

pub use guest_gpu::shader_metadata::{shader_code_size, shader_registration, shader_registrations};

#[inline]
pub fn instance_offset_slot(addr: u64) -> Option<u32> {
    guest_gpu::shader_metadata::instance_offset_slot(addr, crate::gpu::tune::plan_fast)
}

/// Draw-modifier bit of primitive shaders that take an instance offset in
/// a user SGPR (the modifier's layout is otherwise unknown; in this title
/// it comes with bit 2 set as well: 0x40100004 against 0x40000000).
const DRAW_MODIFIER_INSTANCE_OFFSET: u64 = 1 << 20;

/// The instance-offset slot of a primitive shader object: the last dword of
/// its user-data range. In PPSA01341 every shader with the flag has a range
/// one dword longer than its declared resources (ShaderUserData +0x2A), and
/// its code adds the low half of that SGPR to the instance id (s10 in the
/// GPU-driven static meshes' vertex shaders). On hardware an indirect draw
/// has the command processor write its start instance there
/// (START_INST_LOC), and the instance id VGPR counts from 0.
unsafe fn instance_offset_slot_of(h: u64, stage: u8) -> Option<u8> {
    use shader::*;
    let sp = unsafe { rd64(h + SPECIALS) };
    if stage != 2 || sp == 0 {
        return None;
    }
    let modifier = unsafe { rd64(sp + specials::DRAW_MODIFIER) };
    let end = unsafe { *((sp + specials::USER_DATA_RANGE + 2) as *const u16) };
    let slot = (modifier & DRAW_MODIFIER_INSTANCE_OFFSET != 0 && (1..=32).contains(&end)).then(|| (end - 1) as u8);
    static SEEN: Mutex<Option<std::collections::HashSet<(u64, Option<u8>)>>> = Mutex::new(None);
    if SEEN.lock().get_or_insert_with(Default::default).insert((modifier, slot)) {
        crate::info!("agc: primitive shaders with draw modifier {modifier:#x}: start instance in user-data slot {slot:?} (shader {h:#x})");
    }
    slot
}

pub mod shader {
    pub const MAGIC: u32 = 0x3433_3231; // "1234"
    pub const VERSION: u32 = 0x18;
    pub const USER_DATA: u64 = 0x08;
    pub const CODE: u64 = 0x10;
    pub const CX_REGS: u64 = 0x18;
    pub const SH_REGS: u64 = 0x20;
    pub const SPECIALS: u64 = 0x28;
    pub const INPUT_SEMANTICS: u64 = 0x30;
    pub const OUTPUT_SEMANTICS: u64 = 0x38;
    pub const SHADER_SIZE: u64 = 0x44;
    pub const TYPE: u64 = 0x5A;
    pub const NUM_CX: u64 = 0x5B;
    pub const NUM_SH: u64 = 0x5C;
    /// ShaderUserData: {direct_resource_offset*, sharp_resource_offset*[4], ...}.
    pub const UD_DIRECT: u64 = 0x00;
    pub const UD_SHARP: u64 = 0x08;
}

/// SH register (dword index from 0xB000) holding a stage's program address.
fn program_register(stage: u8) -> Option<u32> {
    Some(match stage {
        0 => 0x20C, // COMPUTE_PGM_LO
        1 => 0x008, // SPI_SHADER_PGM_LO_PS
        2 => 0x0C8, // SPI_SHADER_PGM_LO_ES (NGG primitive shader)
        3 => 0x148, // SPI_SHADER_PGM_LO_LS (merged LS/HS)
        6 => 0x088, // SPI_SHADER_PGM_LO_GS
        7 => 0x108, // SPI_SHADER_PGM_LO_HS
        _ => return None,
    })
}

unsafe fn relocate(field: u64) {
    unsafe {
        let v = rd64(field);
        if v != 0 {
            wr64(field, field.wrapping_add(v));
        }
    }
}

/// The code address of a shader object created before (a title may create one again from the
/// same header, WWE 2K26): its pointers are addresses already and its program address holds
/// that code's. None: a header as the title's file has it, its pointers small distances.
unsafe fn created_code(h: u64) -> Option<u64> {
    let (code, regs) = unsafe { (rd64(h + shader::CODE), rd64(h + shader::SH_REGS)) };
    (code != 0 && (1 << 32..1 << 47).contains(&regs)).then_some(code)
}

const ERR_INVALID_SHADER_PROGRAM: i32 = 0x8A6C_0005u32 as i32;

/// `DS_SHADER_INFO=1`: logs each created shader object's header, special
/// registers, user-data layout and SH registers (interface research).
unsafe fn log_shader_info(h: u64) {
    use shader::*;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("DS_SHADER_INFO").is_some()) {
        return;
    }
    let readable = |a: u64, n: u64| a != 0 && crate::platform::loader_hooks::guest_readable(a, n);
    let words = |a: u64, n: u64| (0..n).map(|i| format!("{:08x}", unsafe { rd32(a + 4 * i) })).collect::<Vec<_>>().join(" ");
    unsafe {
        let stage = *((h + TYPE) as *const u8);
        let mut s = format!("agc: shader info {h:#x} stage {stage} header [{}]", words(h, 0x60 / 4));
        let sp = rd64(h + SPECIALS);
        if readable(sp, 0x30) {
            s += &format!(" specials [{}]", words(sp, 0x30 / 4));
        }
        let ud = rd64(h + USER_DATA);
        if readable(ud, 0x40) {
            s += &format!(" userdata [{}]", words(ud, 0x40 / 4));
            let d = rd64(ud + UD_DIRECT);
            if readable(d, 0x40) {
                let v: Vec<String> = (0..32).map(|i| format!("{:04x}", *((d + 2 * i) as *const u16))).collect();
                s += &format!(" direct [{}]", v.join(" "));
            }
        }
        let regs = rd64(h + SH_REGS);
        let n = *((h + NUM_SH) as *const u8) as u64;
        if readable(regs, 8 * n) {
            let v: Vec<String> = (0..n).map(|i| format!("{:x}={:08x}", rd32(regs + 8 * i), rd32(regs + 8 * i + 4))).collect();
            s += &format!(" sh [{}]", v.join(" "));
        }
        crate::info!("{s}");
    }
}

/// ShaderSpecialRegs (0x30 bytes): {ge_cntl, vgt_shader_stages_en: ShaderRegister,
/// u32 dispatch_modifier, u16 user_data start/end, u64 draw_modifier,
/// vgt_gs_out_prim_type, ge_user_vgpr_en: ShaderRegister}.
pub mod specials {
    pub const GE_CNTL: u64 = 0x00;
    pub const VGT_SHADER_STAGES_EN: u64 = 0x08;
    pub const DISPATCH_MODIFIER: u64 = 0x10;
    pub const USER_DATA_RANGE: u64 = 0x14;
    pub const DRAW_MODIFIER: u64 = 0x18;
    pub const VGT_GS_OUT_PRIM_TYPE: u64 = 0x20;
    pub const GE_USER_VGPR_EN: u64 = 0x28;
}

const REG_SPI_PS_INPUT_CNTL_0: u32 = 0x191; // context 0x28644
const REG_VGT_GS_OUT_PRIM_TYPE: u32 = 0x29B; // context 0x28A6C
const REG_VGT_PRIMITIVE_TYPE: u32 = 0x242; // uconfig 0x30908

/// VGT_GS_OUT_PRIM_TYPE for a VGT_DI_PRIM_TYPE (DI_PT_*) draw primitive.
fn gs_out_prim(di_pt: u32) -> u32 {
    match di_pt {
        1 => 0,                       // points
        2 | 3 | 10 | 11 | 18 => 1,    // line types -> LINESTRIP
        7 | 17 => 3,                  // 2D rectangle / rect list -> RECTLIST
        _ => 2,                       // triangle types -> TRISTRIP
    }
}

unsafe fn copy_reg(dst: u64, src: u64) {
    unsafe { wr64(dst, rd64(src)) }
}

/// One SPI_PS_INPUT_CNTL value from a PS input semantic word and the matching
/// GS/VS output semantic word (if any). Semantic word: semantic[7:0],
/// hardware_mapping[15:8], size[19:16], f16 halves mask[21:20], flat[22],
/// linear[23], custom[24], default_value[29:28], default_value_hi[31:30].
/// Register fields: OFFSET[5:0] (bit 5 = use DEFAULT_VAL), DEFAULT_VAL[9:8],
/// FLAT_SHADE[10], FP16_INTERP_MODE[19], USE_DEFAULT_ATTR1[20],
/// DEFAULT_VAL_ATTR1[22:21], ATTR0_VALID[24], ATTR1_VALID[25].
fn ps_input_cntl(ps: u32, gs: Option<u32>) -> u32 {
    let flat = (ps >> 22) & 1 != 0 || (ps >> 24) & 1 != 0;
    let f16 = (ps >> 20) & 3;
    let mut v = ((ps >> 28) & 3) << 8; // DEFAULT_VAL
    match gs {
        Some(g) => v |= (g >> 8) & 0x1F,
        None => v |= 0x20,
    }
    if flat {
        v |= 1 << 10;
    }
    if f16 != 0 {
        v |= 1 << 19;
        v |= (f16 & 1) << 24 | ((f16 >> 1) & 1) << 25;
        v |= ((ps >> 30) & 3) << 21;
        // The second half falls back to its default when the producer does not
        // write it.
        let gs_f16 = gs.map(|g| (g >> 20) & 3).unwrap_or(0);
        if f16 & 2 != 0 && gs_f16 & 2 == 0 {
            v |= 1 << 20;
        }
    }
    v
}

/// Writes SPI_PS_INPUT_CNTL_0..31 for a GS/VS -> PS pair (identity for unused slots).
unsafe fn interpolant_mapping(regs: u64, gs: u64, ps: u64) -> i32 {
    unsafe { interpolant_entries(regs, gs, ps, true) }
}

/// SPI_PS_INPUT_CNTL entries for a GS/VS -> PS pair at `regs`: one per pixel input, then (`tail`)
/// identity entries up to 32. Without the tail (the Update forms) a pixel program with no inputs
/// gets none: the title's array holds only as many.
unsafe fn interpolant_entries(regs: u64, gs: u64, ps: u64, tail: bool) -> i32 {
    use shader::*;
    unsafe {
        let n_in = if ps != 0 { rd32(ps + 0x50) } else { 0 };
        let ins = if ps != 0 { rd64(ps + INPUT_SEMANTICS) } else { 0 };
        let n_out = if gs != 0 { *((gs + 0x56) as *const u16) as u64 } else { 0 };
        let outs = if gs != 0 { rd64(gs + OUTPUT_SEMANTICS) } else { 0 };
        // Custom-interpolated 32-bit inputs (semantic bit 24, no f16 halves): the program
        // interpolates them itself (`rdna::translate::PsInput::custom`).
        if ps != 0 && ins != 0 {
            let custom = (0..n_in.min(32)).filter(|&i| {
                let p = rd32(ins + 4 * i as u64);
                (p >> 24) & 1 != 0 && (p >> 20) & 3 == 0
            });
            let mask = custom.fold(0u32, |m, i| m | 1 << i);
            crate::gpu::shaders::note_custom_inputs(rd64(ps + CODE), mask);
            // `DS_LOG_SEMANTICS=1`: each pixel program's input semantic words, once.
            static LOG: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("DS_LOG_SEMANTICS").ok().as_deref() == Some("1"));
            static SEEN: std::sync::LazyLock<parking_lot::Mutex<std::collections::HashSet<u64>>> = std::sync::LazyLock::new(Default::default);
            if *LOG && SEEN.lock().insert(rd64(ps + CODE)) {
                let words: Vec<String> = (0..n_in.min(32)).map(|i| format!("{:08x}", rd32(ins + 4 * i as u64))).collect();
                crate::info!("agc: pixel program {:#x} input semantics [{}]", rd64(ps + CODE), words.join(" "));
            }
        }
        let count = if tail { 32 } else if ins == 0 { 0 } else { n_in.min(32) };
        for i in 0..count {
            let value = if i < n_in && ins != 0 {
                let p = rd32(ins + 4 * i as u64);
                let g = (0..n_out).map(|j| rd32(outs + 4 * j)).find(|&g| g & 0xFF == p & 0xFF);
                ps_input_cntl(p, g)
            } else {
                i
            };
            *((regs + 8 * i as u64) as *mut u32) = REG_SPI_PS_INPUT_CNTL_0 + i;
            *((regs + 8 * i as u64 + 4) as *mut u32) = value;
        }
    }
    0
}

/// The versions `sceAgcInit` (`ds_agc_init`) was called with: two slots, each with the context
/// defaults (`sceAgcGetDefaultCxStateFlat`'s `instance`).
static INIT_VERSIONS: parking_lot::Mutex<[Option<u32>; 2]> = parking_lot::Mutex::new([None, None]);

/// Records `version` in the next free slot (again: nothing); a third version is refused.
fn init_version(slots: &mut [Option<u32>; 2], version: u32) -> i32 {
    if slots.contains(&Some(version)) {
        return 0;
    }
    match slots.iter_mut().find(|s| s.is_none()) {
        Some(s) => {
            *s = Some(version);
            0
        }
        None => 0x8A6C_0004u32 as i32,
    }
}

/// The context registers' defaults by offset (both slots share them): the context table's
/// entries of the public and internal defaults, the internal ones last.
fn cx_defaults() -> &'static [Option<u32>; 1024] {
    static T: std::sync::OnceLock<Box<[Option<u32>; 1024]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = Box::new([None; 1024]);
        for d in super::agc_defaults::PUBLIC.iter().chain(super::agc_defaults::INTERNAL) {
            if d.loc & 3 == 0 {
                for &(r, v) in d.regs {
                    if (r as usize) < 1024 {
                        t[r as usize] = Some(v);
                    }
                }
            }
        }
        t
    })
}

/// `sceAgcGetDefaultCxStateFlat`'s values for context offsets [first, last): each default, 0 where
/// there is none, and after the highest default one 0 more, then nothing.
fn cx_state_flat(table: &[Option<u32>; 1024], first: u32, last: u32) -> Vec<u32> {
    let Some(top) = table.iter().rposition(|v| v.is_some()) else { return Vec::new() };
    let end = (last as usize).min(top + 2).min(1024);
    (first as usize..end).map(|r| table[r].unwrap_or(0)).collect()
}

/// A GS asks for an 8-byte primitive payload when it sets SPI_SHADER_IDX_FORMAT (0x1C2) to two
/// components, among its context registers ((offset, value) pairs).
fn gs_prim_payload(cx: &[(u32, u32)]) -> u32 {
    if cx.iter().any(|&(r, v)| r == 0x1C2 && v & 0xF == 2) { 8 } else { 0 }
}

sysv! {
    /// NID 23LRUSvYu1M (label "AgcInit" in public research; the plain
    /// `sceAgcInit` name does not hash to it). Called with (state, 13).
    fn ds_agc_init(state: u64, version: u32) -> i32 {
        crate::info!("agc: init(state {state:#x}, version {version})");
        init_version(&mut INIT_VERSIONS.lock(), version)
    }
    fn sceAgcGetRegisterDefaults2(version: u32) -> u64 {
        let mut g = DEFAULTS_PTR.lock();
        if g.0 == 0 { g.0 = build_defaults(super::agc_defaults::PUBLIC, &format!("public (v{version})")); }
        g.0
    }
    fn sceAgcGetRegisterDefaults2Internal(version: u32) -> u64 {
        let mut g = DEFAULTS_PTR.lock();
        if g.1 == 0 { g.1 = build_defaults(super::agc_defaults::INTERNAL, &format!("internal (v{version})")); }
        g.1
    }
    /// Base PS5 (see sceKernelIsTrinityMode).
    fn sceAgcGetIsTrinityMode(out: *mut u8) {
        if !out.is_null() { *out = 0; }
    }

    /// Relocates a shader object in place, records its code address and rebases
    /// the program-address registers; returns the object through `out`.
    fn sceAgcCreateShader(out: *mut u64, h: u64, code: u64) -> i32 {
        use shader::*;
        if out.is_null() || h == 0 || code == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        if rd32(h) != MAGIC || rd32(h + 4) != VERSION {
            crate::error!("agc: shader object {h:#x} has magic {:#x} version {:#x}", rd32(h), rd32(h + 4));
            return ERR_INVALID_SHADER_PROGRAM;
        }
        if code & 0xFF != 0 {
            crate::error!("agc: shader code {code:#x} is not 256-byte aligned");
            return ERR_INVALID_SHADER_PROGRAM;
        }
        let before = created_code(h);
        if before.is_none() {
            for f in [USER_DATA, CX_REGS, SH_REGS, SPECIALS, INPUT_SEMANTICS, OUTPUT_SEMANTICS] {
                relocate(h + f);
            }
            let ud = rd64(h + USER_DATA);
            if ud != 0 {
                relocate(ud + UD_DIRECT);
                for i in 0..4 { relocate(ud + UD_SHARP + 8 * i); }
            }
        }
        wr64(h + CODE, code);
        let stage = *((h + TYPE) as *const u8);
        if let Some(lo_reg) = program_register(stage) {
            let regs = rd64(h + SH_REGS);
            let n = *((h + NUM_SH) as *const u8) as u64;
            let mut patched = false;
            for i in 0..n {
                let e = regs + 8 * i;
                if rd32(e) == lo_reg && i + 1 < n && rd32(e + 8) == lo_reg + 1 {
                    let lo = rd32(e + 4) as u64;
                    let hi = rd32(e + 12);
                    // (The program's place in its code: from the last code's address when created before.)
                    let addr = code.wrapping_add(((lo << 8) | (((hi & 0xFF) as u64) << 40)).wrapping_sub(before.unwrap_or(0)));
                    *((e + 4) as *mut u32) = (addr >> 8) as u32;
                    *((e + 12) as *mut u32) = (hi & !0xFF) | ((addr >> 40) as u32 & 0xFF);
                    patched = true;
                    break;
                }
            }
            if !patched {
                crate::error!("agc: shader {h:#x} (stage {stage}) has no program address register pair {lo_reg:#x}");
                return ERR_INVALID_SHADER_PROGRAM;
            }
        }
        crate::debug!("agc: shader {h:#x} stage {stage} code {code:#x} size {:#x}", rd32(h + SHADER_SIZE));
        log_shader_info(h);
        if let Some(lo_reg) = program_register(stage) {
            // Program address as programmed (code may hold data before it).
            let regs = rd64(h + SH_REGS);
            let n = *((h + NUM_SH) as *const u8) as u64;
            for i in 0..n.saturating_sub(1) {
                let e = regs + 8 * i;
                if rd32(e) == lo_reg {
                    let addr = ((rd32(e + 4) as u64) << 8) | (((rd32(e + 12) & 0xFF) as u64) << 40);
                    let size = (code + rd32(h + SHADER_SIZE) as u64).saturating_sub(addr) as usize;
                    let extent = guest_gpu::shader_metadata::registered_shader_code_extent(size);
                    let instance_slot = instance_offset_slot_of(h, stage);
                    if !crate::gpu::backend::register_shader_code(addr, extent, || {
                        guest_gpu::shader_metadata::register_shader(addr, stage, size, || instance_slot);
                    }) {
                        return ERR_INVALID_SHADER_PROGRAM;
                    }
                    if matches!(stage, 1 | 2) && crate::platform::graphics::precompile() > 0 {
                        crate::platform::graphics::created_graphics(addr);
                    }
                    if stage == 0 && crate::platform::graphics::precompile() > 0 {
                        // The registers a compute dispatch takes from it
                        // (`gpu::precompile`).
                        let reg = |r: u32| (0..n).map(|k| regs + 8 * k).find(|&a| rd32(a) == r).map(|a| rd32(a + 4));
                        let sp = rd64(h + SPECIALS);
                        let modifier = if sp != 0 { rd32(sp + specials::DISPATCH_MODIFIER) } else { 0 };
                        let threads = |r: u32| reg(r).unwrap_or(1) & 0xFFFF;
                        crate::platform::graphics::created(addr, reg(0x213).unwrap_or(0), [threads(0x207), threads(0x208), threads(0x209)], modifier);
                    }
                    break;
                }
            }
        }
        *out = h;
        0
    }

    fn sceAgcCreateInterpolantMapping(regs: u64, gs: u64, ps: u64) -> i32 {
        if regs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_mapping(regs, gs, ps)
    }
    /// Only the pixel program's inputs, none for none (DeS, GR, NBA, Ratchet, SAROS, SM2 the GS
    /// form; Silent Hill the VS one).
    fn sceAgcUpdateInterpolantMapping_10000(regs: u64, gs: u64, ps: u64) -> i32 {
        if regs == 0 || ps == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_entries(regs, gs, ps, false)
    }
    fn sceAgcUpdateInterpolantMapping_0100(regs: u64, vs: u64, ps: u64) -> i32 {
        if regs == 0 || ps == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_entries(regs, vs, ps, false)
    }
    /// (DeS, GR, NBA, Ratchet, SAROS, SM2.)
    fn sceAgcGetGsPrimPayload(payload: *mut u32, gs: u64) -> i32 {
        if payload.is_null() || gs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        let n = *((gs + shader::NUM_CX) as *const u8) as usize;
        let regs = rd64(gs + shader::CX_REGS);
        if n > 0 && regs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        let cx: Vec<(u32, u32)> = (0..n as u64).map(|i| (rd32(regs + 8 * i), rd32(regs + 8 * i + 4))).collect();
        *payload = gs_prim_payload(&cx);
        0
    }
    /// The context registers' defaults for offsets [first, last), as `sceAgcInit` set them up
    /// (DeS, GR, NBA, Ratchet, SAROS, SM2, Silent Hill, Yotei).
    fn sceAgcGetDefaultCxStateFlat(out: *mut u32, first: u32, last: u32, instance: u32) -> i32 {
        if first >= last { return 0; }
        if instance > 1 { return ERR_INVALID_SHADER_PROGRAM; }
        if INIT_VERSIONS.lock()[instance as usize].is_none() { return 0; }
        let v = cx_state_flat(cx_defaults(), first, last);
        if v.is_empty() { return 0; }
        if out.is_null() { return 0x8089_0001u32 as i32; }
        std::ptr::copy_nonoverlapping(v.as_ptr(), out, v.len());
        0
    }
    /// NID dbOlWdppb4o ("CreateInterpolantMapping2" in public research); the title
    /// passes (regs, gs, ps, flag) — the flag's meaning is not known yet.
    fn ds_agc_create_interpolant_mapping2(regs: u64, gs: u64, ps: u64, flag: u64) -> i32 {
        if regs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_mapping(regs, gs, ps)
    }
    /// cx: {VGT_SHADER_STAGES_EN, VGT_GS_OUT_PRIM_TYPE}; uc: {GE_CNTL,
    /// GE_USER_VGPR_EN, VGT_PRIMITIVE_TYPE}, from the shaders' special registers.
    fn sceAgcCreatePrimState(cx: u64, uc: u64, hs: u64, gs: u64, prim: u32) -> i32 {
        use shader::SPECIALS;
        if cx == 0 && uc == 0 { return 0; }
        if gs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        let gsp = rd64(gs + SPECIALS);
        let hsp = if hs != 0 { rd64(hs + SPECIALS) } else { 0 };
        if gsp == 0 || (hs != 0 && hsp == 0) { return ERR_INVALID_SHADER_PROGRAM; }
        if cx != 0 {
            copy_reg(cx, gsp + specials::VGT_SHADER_STAGES_EN);
            let mut stages = rd32(cx + 4);
            if hsp != 0 { stages |= rd32(hsp + specials::VGT_SHADER_STAGES_EN + 4); }
            *((cx + 4) as *mut u32) = stages;
            if stages & 0x20 != 0 {
                copy_reg(cx + 8, gsp + specials::VGT_GS_OUT_PRIM_TYPE); // real GS: its own output type
            } else if hsp != 0 {
                copy_reg(cx + 8, hsp + specials::VGT_GS_OUT_PRIM_TYPE);
            } else {
                *((cx + 8) as *mut u32) = REG_VGT_GS_OUT_PRIM_TYPE;
                *((cx + 12) as *mut u32) = gs_out_prim(prim);
            }
        }
        if uc != 0 {
            copy_reg(uc, gsp + specials::GE_CNTL);
            copy_reg(uc + 8, if hsp != 0 { hsp } else { gsp } + specials::GE_USER_VGPR_EN);
            *((uc + 16) as *mut u32) = REG_VGT_PRIMITIVE_TYPE;
            *((uc + 20) as *mut u32) = prim;
        }
        0
    }
    /// One register pair for a geometry shader's subgroup "oversubscription" by `factor`
    /// (Ghost of Yotei asks with 1.0 for each GS it binds and emits the pair after its other
    /// geometry registers). Taken as GE_CNTL, the register that sizes primitive and vertex
    /// groups: the shader's own value, which a factor of 1.0 leaves as it is. (Which register
    /// the library writes, and how other factors scale it, is not known; only 1.0 is seen.)
    fn sceAgcGetGsOversubscription(out: u64, gs: u64, factor: f32) -> i32 {
        use shader::SPECIALS;
        if out == 0 || gs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        let gsp = rd64(gs + SPECIALS);
        if gsp == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        copy_reg(out, gsp + specials::GE_CNTL);
        0
    }
    fn sceAgcUpdatePrimState(cx: u64, uc: u64, prim: u32) -> i32 {
        if cx != 0 && rd32(cx + 4) & 0x24 == 0 {
            let v = rd32(cx + 12);
            *((cx + 12) as *mut u32) = (v & !7) | gs_out_prim(prim);
        }
        if uc != 0 { *((uc + 20) as *mut u32) = prim; }
        0
    }
}

/// One line about a shader object (diagnosis of the unnamed linking pair below).
unsafe fn describe_shader(sh: u64) -> String {
    use shader::*;
    if sh == 0 {
        return "null".into();
    }
    unsafe {
        let ty = *((sh + TYPE) as *const u8);
        let (ncx, nsh) = (*((sh + NUM_CX) as *const u8), *((sh + NUM_SH) as *const u8));
        let regs = rd64(sh + SH_REGS);
        let sh_regs: Vec<String> = if regs != 0 { (0..nsh as u64).map(|i| format!("{:#x}={:#x}", rd32(regs + 8 * i), rd32(regs + 8 * i + 4))).collect() } else { Vec::new() };
        format!("{sh:#x} type {ty} code {:#x} size {:#x} cx {ncx} sh {nsh} [{}]", rd64(sh + CODE), rd32(sh + SHADER_SIZE), sh_regs.join(" "))
    }
}

/// The fused type of a (front, back) shader pair: GS (2) for an export-stage front (4) with a
/// geometry back (6), HS (3) for a local-stage front (5) with a hull back (7).
unsafe fn fused_type(front: u64, back: u64) -> Option<u8> {
    if front == 0 || back == 0 {
        return None;
    }
    let (f, b) = unsafe { (*((front + shader::TYPE) as *const u8), *((back + shader::TYPE) as *const u8)) };
    match (f, b) {
        (4, 6) => Some(2),
        (5, 7) => Some(3),
        _ => None,
    }
}

/// Bytes of a shader object's fixed part copied when fusing (up to its counts and type).
const SHADER_HEAD: usize = 0x60;

/// sceAgcFuseShaderHalves' result (see `ds_agc_link_shaders`).
unsafe fn fuse(out: u64, front: u64, back: u64, memory: u64, ty: u8) {
    use shader::*;
    unsafe {
        std::ptr::copy(back as *const u8, out as *mut u8, SHADER_HEAD);
        *((out + TYPE) as *mut u8) = ty;
        let n = *((back + NUM_SH) as *const u8) as u64;
        let src = rd64(back + SH_REGS);
        if n != 0 && src != 0 {
            std::ptr::copy(src as *const u8, memory as *mut u8, 8 * n as usize);
            *((out + SH_REGS) as *mut u64) = memory;
        }
        // The front stage's registers: its program address and RSRC1 (VGPRS bits 0-5, SGPRS 6-9).
        let (lo_reg, back_lo) = if ty == 2 { (0x0C8u32, 0x088u32) } else { (0x148, 0x108) };
        let regs = |sh: u64| -> Vec<(u32, u32)> {
            let p = rd64(sh + SH_REGS);
            let k = *((sh + NUM_SH) as *const u8) as u64;
            if p == 0 { Vec::new() } else { (0..k).map(|i| (rd32(p + 8 * i), rd32(p + 8 * i + 4))).collect() }
        };
        let fr = regs(front);
        let front_rsrc1 = fr.iter().find(|(r, _)| *r == lo_reg + 2 || *r == back_lo + 2).map(|x| x.1).unwrap_or(0);
        let front_rsrc2 = fr.iter().find(|(r, _)| *r == lo_reg + 3 || *r == back_lo + 3).map(|x| x.1).unwrap_or(0);
        let code = rd64(front + CODE);
        // (The front stage's address register when the back half lists it, else the back
        // stage's renamed to it: the fused program starts at the front half's code.)
        let has_front = (0..n).any(|i| rd32(memory + 8 * i) == lo_reg);
        for i in 0..n {
            let at = memory + 8 * i;
            let r = rd32(at);
            if r == lo_reg || (!has_front && r == back_lo) {
                *(at as *mut u32) = lo_reg;
                *((at + 4) as *mut u32) = (code >> 8) as u32;
            } else if r == lo_reg + 1 || (!has_front && r == back_lo + 1) {
                *(at as *mut u32) = lo_reg + 1;
                *((at + 4) as *mut u32) = (code >> 40) as u32;
            } else if r == back_lo + 2 || r == lo_reg + 2 {
                let v = rd32(at + 4);
                let vg = (v & 0x3F).max(front_rsrc1 & 0x3F);
                let sg = ((v >> 6) & 0xF).max((front_rsrc1 >> 6) & 0xF);
                *((at + 4) as *mut u32) = (v & !0x3FF) | vg | (sg << 6);
            } else if r == back_lo + 3 || r == lo_reg + 3 {
                // RSRC2: the user SGPRs (count in bits 1-5, its high bit 27) the larger of the
                // two halves': the front half runs first and reads its own (STAR WARS Galactic
                // Racer's sky lookup tables: a back half of none, a front of 8). Scratch if
                // either uses it; for a geometry back, ES_VGPR_COMP_CNT (bits 16-17) the larger.
                let v = rd32(at + 4);
                let user = |x: u32| ((x >> 1) & 0x1F) | ((x >> 27) & 1) << 5;
                let u = user(v).max(user(front_rsrc2));
                let mut w = (v & !(0x3E | 1 << 27)) | (u & 0x1F) << 1 | (u >> 5) << 27 | (front_rsrc2 & 1);
                if ty == 2 {
                    w = (w & !(3 << 16)) | ((v >> 16) & 3).max((front_rsrc2 >> 16) & 3) << 16;
                }
                *((at + 4) as *mut u32) = w;
            }
        }
    }
}

/// How many calls of the unnamed linking pair were logged in full.
static LINK_LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

sysv! {
    /// NID HV4j+E0MBHE (name unknown): a third CreateInterpolantMapping entry point. Astro Bot
    /// calls it as (regs, gs, ps) with a gs-type (2) and a ps-type (1) shader object, checking both
    /// types first, into a 256-byte buffer it then copies whole beside the pair: the 32
    /// SPI_PS_INPUT_CNTL (register, value) pairs `interpolant_mapping` writes. (High confidence.)
    fn ds_agc_interpolant_mapping3(regs: u64, gs: u64, ps: u64) -> i32 {
        if regs == 0 { return ERR_INVALID_SHADER_PROGRAM; }
        interpolant_mapping(regs, gs, ps)
    }
    /// NID dolOmWH+huQ: sceAgcGetFusedShaderSize. The memory fusing a front half (export or
    /// local stage) with a back half (geometry or hull stage) needs, written as {u64 size,
    /// u32 alignment} to `out`: the back half's SH registers (8 bytes each), alignment 4. Other
    /// pairs are refused (0x8A6C0008, the invalid-halves error).
    fn ds_agc_link_shaders_size(out: u64, first: u64, second: u64) -> i32 {
        if LINK_LOGGED.load(std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::info!("agc: fused shader size: front {}; back {}", describe_shader(first), describe_shader(second));
        }
        let Some(_) = fused_type(first, second) else { return 0x8A6C_0008u32 as i32 };
        if out != 0 {
            *(out as *mut u64) = 8 * *((second + shader::NUM_SH) as *const u8) as u64;
            *((out + 8) as *mut u32) = 4;
        }
        0
    }
    /// NID fd5Bp5tGTgo: sceAgcFuseShaderHalves (_0200). `out` becomes a copy of the back half
    /// typed GS (2) or HS (3); its SH registers are copied to `memory` (GetFusedShaderSize's
    /// size), with RSRC1's VGPR and SGPR counts the larger of the two halves' and the front
    /// stage's program address register (ES or LS) pointing at the front half's code, which runs
    /// first and continues into the back half. Halves that are not such a pair are refused.
    fn ds_agc_link_shaders(out: u64, first: u64, second: u64, memory: u64) -> i32 {
        let n = LINK_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 4 {
            crate::info!("agc: fusing into {out:#x} with memory {memory:#x}: front {}; back {}", describe_shader(first), describe_shader(second));
        }
        let Some(ty) = fused_type(first, second) else { return 0x8A6C_0008u32 as i32 };
        if out == 0 || (memory == 0 && *((second + shader::NUM_SH) as *const u8) != 0) {
            return 0x8A6C_0008u32 as i32;
        }
        fuse(out, first, second, memory, ty);
        0
    }
}

pub fn register(r: &mut Registry) {
    r.func_nid("libSceAgc", "HV4j+E0MBHE", "agc_create_interpolant_mapping3 (HV4j+E0MBHE)", ds_agc_interpolant_mapping3 as *const () as u64);
    r.func_nid("libSceAgc", "dolOmWH+huQ", "agc_link_shaders_size (dolOmWH+huQ)", ds_agc_link_shaders_size as *const () as u64);
    r.func_nid("libSceAgc", "fd5Bp5tGTgo", "agc_link_shaders (fd5Bp5tGTgo)", ds_agc_link_shaders as *const () as u64);
    r.func_nid("libSceAgc", "23LRUSvYu1M", "agc_init (23LRUSvYu1M)", ds_agc_init as *const () as u64);
    r.func_nid("libSceAgc", "dbOlWdppb4o", "agc_create_interpolant_mapping2 (dbOlWdppb4o)", ds_agc_create_interpolant_mapping2 as *const () as u64);
    reg!(r, "libSceAgc", [
        sceAgcGetRegisterDefaults2, sceAgcGetRegisterDefaults2Internal, sceAgcGetIsTrinityMode, sceAgcCreateShader,
        sceAgcCreateInterpolantMapping, sceAgcCreatePrimState, sceAgcUpdatePrimState,
        sceAgcUpdateInterpolantMapping_10000, sceAgcUpdateInterpolantMapping_0100, sceAgcGetGsPrimPayload, sceAgcGetDefaultCxStateFlat,
        sceAgcGetGsOversubscription,
    ]);
}

#[cfg(test)]
mod fuse_tests {
    use super::*;

    /// Fusing an export-stage front with a geometry back: a GS-typed copy of the back half
    /// whose registers start at the front half's code with the larger register counts.
    #[test]
    fn fuses_export_and_geometry_halves() {
        let mut front = [0u8; 0x60];
        let mut back = [0u8; 0x60];
        let front_regs: [u32; 6] = [0x0CA, 0x3F | (2 << 6), 0x0C8, 0, 0x08B, 0x3_0010];
        let back_regs: [u32; 8] = [0x088, 0x1234, 0x089, 0, 0x08A, 4 | (9 << 6), 0x08B, 0x8B_0000];
        front[shader::TYPE as usize] = 4;
        back[shader::TYPE as usize] = 6;
        front[shader::NUM_SH as usize] = 3;
        back[shader::NUM_SH as usize] = 4;
        front[shader::CODE as usize..][..8].copy_from_slice(&0x12_3456_7800u64.to_le_bytes());
        front[shader::SH_REGS as usize..][..8].copy_from_slice(&(front_regs.as_ptr() as u64).to_le_bytes());
        back[shader::SH_REGS as usize..][..8].copy_from_slice(&(back_regs.as_ptr() as u64).to_le_bytes());
        let (f, b) = (front.as_ptr() as u64, back.as_ptr() as u64);
        let mut size = [0u64; 2];
        assert_eq!(unsafe { ds_agc_link_shaders_size(size.as_mut_ptr() as u64, f, b) }, 0);
        assert_eq!(size[0], 32);
        let mut out = [0u8; 0x60];
        let mut mem = [0u32; 8];
        assert_eq!(unsafe { ds_agc_link_shaders(out.as_mut_ptr() as u64, f, b, mem.as_mut_ptr() as u64) }, 0);
        assert_eq!(out[shader::TYPE as usize], 2);
        // (RSRC2: the front half's 8 user SGPRs, the back half's LDS size.)
        assert_eq!(mem, [0x0C8, 0x1234_5678, 0x0C9, 0, 0x08A, 0x3F | (9 << 6), 0x08B, 0x8B_0010]);
        // Two back halves are not a pair.
        assert_ne!(unsafe { ds_agc_link_shaders_size(size.as_mut_ptr() as u64, b, b) }, 0);
    }
}

#[cfg(test)]
mod more_tests {
    use super::*;

    #[test]
    fn init_keeps_two_versions() {
        let mut s = [None, None];
        assert_eq!(init_version(&mut s, 13), 0);
        assert_eq!(init_version(&mut s, 13), 0);
        assert_eq!(init_version(&mut s, 10), 0);
        assert_eq!(s, [Some(13), Some(10)]);
        assert_eq!(init_version(&mut s, 11), 0x8A6C_0004u32 as i32);
    }

    #[test]
    fn the_flat_state_stops_one_past_the_highest_default() {
        let mut t = [None; 1024];
        t[3] = Some(7);
        t[5] = Some(9);
        assert_eq!(cx_state_flat(&t, 2, 100), vec![0, 7, 0, 9, 0]);
        assert_eq!(cx_state_flat(&t, 4, 6), vec![0, 9]);
        assert!(cx_state_flat(&[None; 1024], 0, 10).is_empty());
        // (The defaults hold context registers, PA_SU_SC_MODE_CNTL among them.)
        assert_eq!(cx_defaults()[0x205], Some(0x240));
    }

    #[test]
    fn a_two_component_index_format_asks_for_a_payload() {
        assert_eq!(gs_prim_payload(&[(0x1C1, 2), (0x1C2, 0x12)]), 8);
        assert_eq!(gs_prim_payload(&[(0x1C2, 1)]), 0);
        assert_eq!(gs_prim_payload(&[]), 0);
    }

    #[test]
    fn an_update_writes_only_the_pixel_inputs() {
        // (Shader records: the pixel one with two inputs, the GS one with one matching output.)
        let mut ps = vec![0u8; 0x60];
        let mut gs = vec![0u8; 0x60];
        let ins = [0x0000_0001u32, 0x0000_0002];
        let outs = [0x0000_0301u32];
        ps[shader::INPUT_SEMANTICS as usize..][..8].copy_from_slice(&(ins.as_ptr() as u64).to_le_bytes());
        ps[0x50..0x54].copy_from_slice(&2u32.to_le_bytes());
        gs[shader::OUTPUT_SEMANTICS as usize..][..8].copy_from_slice(&(outs.as_ptr() as u64).to_le_bytes());
        gs[0x56..0x58].copy_from_slice(&1u16.to_le_bytes());
        let mut regs = [0xEEEE_EEEEu32; 8];
        let r = regs.as_mut_ptr() as u64;
        unsafe { interpolant_entries(r, gs.as_ptr() as u64, ps.as_ptr() as u64, false) };
        assert_eq!(&regs[..4], &[REG_SPI_PS_INPUT_CNTL_0, 3, REG_SPI_PS_INPUT_CNTL_0 + 1, 0x20]);
        assert_eq!(&regs[4..], &[0xEEEE_EEEE; 4]);
        // (No inputs: nothing written.)
        ps[0x50..0x54].copy_from_slice(&0u32.to_le_bytes());
        let mut none = [0xEEEE_EEEEu32; 2];
        unsafe { interpolant_entries(none.as_mut_ptr() as u64, gs.as_ptr() as u64, ps.as_ptr() as u64, false) };
        assert_eq!(none, [0xEEEE_EEEE; 2]);
    }
}

#[cfg(test)]
mod create_tests {
    use super::{alloc_dw, cb, rd32, rd64, sceAgcCreateShader, shader};

    /// A shader created again from its header, at the same and at another code address, keeps
    /// its pointers and has the program address of the code it is given.
    #[test]
    fn a_shader_is_created_again_from_its_header() {
        // Header (0x60 bytes), then at 0x80 two SH registers: the pixel program's address pair,
        // the program 0x100 into the code.
        let mut mem = Box::new([0u64; 64]);
        let h = mem.as_mut_ptr() as u64;
        unsafe {
            *(h as *mut u32) = shader::MAGIC;
            *((h + 4) as *mut u32) = shader::VERSION;
            *((h + shader::SH_REGS) as *mut u64) = 0x80 - shader::SH_REGS;
            *((h + shader::TYPE) as *mut u8) = 1;
            *((h + shader::NUM_SH) as *mut u8) = 2;
            for (i, v) in [8u32, 1, 9, 0].into_iter().enumerate() {
                *((h + 0x80 + 4 * i as u64) as *mut u32) = v;
            }
        }
        let code = Box::new([0u64; 512]);
        let first = (code.as_ptr() as u64).next_multiple_of(256);
        for at in [first, first, first + 0x400, first] {
            let mut out = 0u64;
            assert_eq!(unsafe { sceAgcCreateShader(&mut out, h, at) }, 0);
            let (lo, hi) = unsafe { (rd32(h + 0x84), rd32(h + 0x8C)) };
            assert_eq!((lo as u64) << 8 | (hi as u64 & 0xFF) << 40, at + 0x100);
            assert_eq!(unsafe { (out, rd64(h + shader::SH_REGS), rd64(h + shader::CODE)) }, (h, h + 0x80, at));
        }
    }

    /// Threads that append to one command buffer get places of their own, one after another.
    #[test]
    fn a_misaligned_command_buffer_still_takes_packets() {
        let mut room = [0u32; 16];
        let base = room.as_mut_ptr() as u64;
        let mut bytes = [0u64; 9];
        let b = bytes.as_mut_ptr() as u64 + 4;
        let put = |at: u64, v: u64| unsafe { ((b + at) as *mut u64).write_unaligned(v) };
        put(cb::BOTTOM, base);
        put(cb::TOP, base + 64);
        put(cb::CURSOR_UP, base);
        put(cb::CURSOR_DOWN, base + 64);
        assert_eq!((alloc_dw(b, 3), alloc_dw(b, 5)), (base, base + 12));
        assert_eq!(alloc_dw(b, 9), 0);
    }

    #[test]
    fn threads_appending_to_one_buffer_share_no_place() {
        const THREADS: u64 = 8;
        const EACH: u64 = 4000;
        let mut room = vec![0u32; (THREADS * EACH * 3) as usize];
        let base = room.as_mut_ptr() as u64;
        let mut buf = [0u64; 8];
        buf[cb::BOTTOM as usize / 8] = base;
        buf[cb::TOP as usize / 8] = base + 4 * room.len() as u64;
        buf[cb::CURSOR_UP as usize / 8] = base;
        buf[cb::CURSOR_DOWN as usize / 8] = base + 4 * room.len() as u64;
        let b = buf.as_mut_ptr() as u64;
        let start = std::sync::Barrier::new(THREADS as usize);
        let mut places: Vec<(u64, u64)> = std::thread::scope(|s| {
            let runs: Vec<_> = (0..THREADS)
                .map(|t| {
                    let start = &start;
                    s.spawn(move || {
                        start.wait();
                        (0..EACH).map(|i| 1 + (t + i) % 3).map(|n| (alloc_dw(b, n as u32), n)).collect::<Vec<_>>()
                    })
                })
                .collect();
            runs.into_iter().flat_map(|r| r.join().unwrap()).collect()
        });
        places.sort_unstable();
        let mut at = base;
        for (p, n) in places {
            assert_eq!(p, at);
            at += 4 * n;
        }
        assert_eq!(unsafe { rd64(b + cb::CURSOR_UP) }, at);
        // Full, with no callback to grow it: refused, the cursor stays.
        assert_eq!(alloc_dw(b, room.len() as u32), 0);
        assert_eq!(unsafe { rd64(b + cb::CURSOR_UP) }, at);
    }
}
