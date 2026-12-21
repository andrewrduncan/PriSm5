//! Guest flips without Vulkan guest work: the measure of the first fully native frame (MAIN
//! 2026-12-21 16:29Z; R2 09:02: one title frame with no Vulkan recording of guest work, present
//! excepted).
//!
//! At each guest flip, the Vulkan recorder's guest work since the previous flip: dispatches
//! (`exec::EXECUTED`), draws (`exec::draw::DRAWN`), GPU DMA (`Cp::gpu_dma`), the batches' fills,
//! CP writes and timestamps (`Exec`'s batch ops), fast clears and block / depth copies. A flip
//! whose sum is 0 had none of the measured work. The census is partial while some guest transfer
//! recording paths remain uncounted. Native dispatches and replaced draws are counted separately.
//!
//! The complete count: every work command recorded through `hal::Cmd` (dispatches, draws,
//! copies and blits, fills and updates, clears, render-pass load clears), and every AMD buffer
//! marker (`vk::defer::write_marker`, the CP stores' leaf), by the module that recorded it
//! (`#[track_caller]`), plus the guest work recorded straight through ash (`raw`: the upscale
//! merge, GPU decompression, guest UI resampling). The CP-store kinds above are attribution only:
//! their fills, copies, updates and markers are already in it. Barriers, state, profiling
//! timestamps and query bookkeeping are not work. Presentation (present, frame generation, frame
//! capture) records straight through ash and is not counted; read-backs for screenshots, dumps
//! and snapshots (`Images::read_back`) are counted apart as excluded. A flip whose complete count
//! is 0 recorded no Vulkan guest work: a candidate until the shown image's provenance is tied to
//! it through the videoout ticket.
//!
//! Logged: the first flip with no Vulkan guest work (and its native work), each new per-flip
//! minimum with its breakdown and the programs Vulkan recorded in it, and a summary every 600
//! flips. `DS_FLIP_VULKAN_LOG=1`: a line for every flip.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Guest DMA the Vulkan recorder performed (`Cp::gpu_dma`).
pub static DMA: AtomicU64 = AtomicU64::new(0);
/// Batch ops: fills, CP writes, timestamps (`exec::push_batch`).
static FILLS: AtomicU64 = AtomicU64::new(0);
static CP_STORES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static TIMESTAMPS: AtomicU64 = AtomicU64::new(0);
/// Native items (Composite native pieces and other native paths).
static NATIVE_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static NATIVE_DRAWS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
pub(super) enum CpDisposition {
    Native,
    PendingVulkanEffects,
    ImageAlias,
    Mapping,
    OtherRefusal,
    VulkanRetiredDuringProbe,
    VulkanNoGpuEdge,
    VulkanUnpublished,
    VulkanCpuRetirement,
    VulkanQueueDependency,
    VulkanPublishedCandidate,
    NativeImageReservation,
    CachedImageData,
    CachedDepthStencil,
    CachedMetadata,
}

const CP_DISPOSITIONS: [&str; CpDisposition::CachedMetadata as usize + 1] = [
    "native", "pending Vulkan effects", "image alias", "mapping", "other refusal",
    "pending Vulkan effects (retired during probe)", "pending Vulkan effects (no GPU edge)",
    "pending Vulkan effects (unpublished)", "pending Vulkan effects (CPU retirement)",
    "pending Vulkan effects (queue dependency)", "pending Vulkan effects (published candidate)",
    "image alias (native reservation)", "image alias (cached image data)",
    "image alias (depth/stencil plane)", "image alias (metadata)",
];
/// Pieces, guest packets, and literal WRITE_DATA packets in this recording interval.
static CP_PIECES: Mutex<[[usize; 3]; CP_DISPOSITIONS.len()]> = Mutex::new([[0; 3]; CP_DISPOSITIONS.len()]);

pub(super) fn cp_refusal_detail() -> bool {
    static DETAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    log_every() && *DETAIL.get_or_init(|| crate::mem::env_is("DS_FLIP_VK_CP_REFUSAL_DETAIL", "1"))
}

impl CpDisposition {
    pub(super) fn image_alias(reason: &str) -> Self {
        if !cp_refusal_detail() { return Self::ImageAlias; }
        match reason.rsplit_once(": ").map(|(_, detail)| detail) {
            Some("buffer access overlaps a native image reservation") => Self::NativeImageReservation,
            Some("write over a GPU-written image" | "write over a cached image" | "read of a GPU-written image") => Self::CachedImageData,
            Some("CP range overlaps a cached depth/stencil plane") => Self::CachedDepthStencil,
            Some("CP range overlaps cached or unbounded image metadata") => Self::CachedMetadata,
            _ => Self::ImageAlias,
        }
    }
}

pub(super) fn cp_piece(piece: &gpu_backend::WorkList, disposition: CpDisposition) {
    if !log_every() { return; }
    use guest_gpu::ir::{Memory, Op};
    let mut counts = CP_PIECES.lock();
    let [pieces, packets, literals] = &mut counts[disposition as usize];
    *pieces += 1;
    *packets += piece.work().len();
    *literals += piece.work().iter().filter(|w| matches!(w.node.op, Op::Memory(Memory::Write { .. }))).count();
}

/// Work commands recorded through `hal::Cmd`, by kind.
#[allow(non_camel_case_types, clippy::upper_case_acronyms)]
#[derive(Clone, Copy)]
pub enum Hal {
    DISPATCH,
    DRAW,
    COPY,
    FILL,
    CLEAR,
    MARKER,
    UPDATE,
}
const HAL_KINDS: [&str; 7] = ["dispatch", "draw", "copy", "fill", "clear", "marker", "update"];
/// The recording modules, by source file stem; the last is every other.
const MODULES: [&str; 11] = ["exec", "draw", "images", "fe2", "pagetable", "resident", "zk", "upmerge", "gdeflate", "uiscale", "other"];
const OTHER: usize = MODULES.len() - 1;
static HAL_COUNTS: [[AtomicU64; HAL_KINDS.len()]; MODULES.len()] = [const { [const { AtomicU64::new(0) }; HAL_KINDS.len()] }; MODULES.len()];
/// Total counted guest commands during the opt-in provenance trace.
static GUEST_WORK_SERIAL: AtomicU64 = AtomicU64::new(0);

pub(super) fn guest_work_serial() -> u64 {
    GUEST_WORK_SERIAL.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
fn count_leaf(module: usize, kind: Hal) {
    if log_every() {
        GUEST_WORK_SERIAL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    HAL_COUNTS[module][kind as usize].fetch_add(1, Relaxed);
}

/// The files counted as `other`, named once each.
static OTHER_FILES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// The exec.rs fill and update call sites in the current recording interval.
static EXEC_FILL_SITES: Mutex<std::collections::BTreeMap<(u32, bool), u64>> =
    Mutex::new(std::collections::BTreeMap::new());

fn trace_exec_fill_sites() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FLIP_VK_EXEC_FILL_SITES").as_deref() == Ok("1"))
}

fn module_of(file: &str) -> usize {
    let stem = file.rsplit(['/', '\\']).next().unwrap_or(file).trim_end_matches(".rs");
    MODULES[..OTHER].iter().position(|m| *m == stem).unwrap_or(OTHER)
}

/// A work command recorded through `hal::Cmd` (from its methods, with the caller's location).
#[track_caller]
#[inline]
pub fn hal(kind: Hal) {
    if EXCLUDED_DEPTH.with(|d| d.get()) > 0 {
        EXCLUDED.fetch_add(1, Relaxed);
        return;
    }
    let site = std::panic::Location::caller();
    let file = site.file();
    let m = module_of(file);
    count_leaf(m, kind);
    if m == 0 && matches!(kind, Hal::FILL | Hal::UPDATE) && trace_exec_fill_sites() {
        let update = matches!(kind, Hal::UPDATE);
        *EXEC_FILL_SITES.lock().entry((site.line(), update)).or_default() += 1;
    }
    if m == OTHER {
        let mut o = OTHER_FILES.lock();
        if !o.contains(&file) && o.len() < 32 {
            o.push(file);
            crate::info!("flipvk: Vulkan work commands recorded from {file} (counted as 'other')");
        }
    }
}

/// Guest work recorded straight through ash, not `hal::Cmd` (`module` one of `MODULES`).
pub fn raw(module: &str, kind: Hal) {
    let m = MODULES.iter().position(|x| *x == module).unwrap_or(OTHER);
    count_leaf(m, kind);
}

fn hal_snapshot() -> [[u64; HAL_KINDS.len()]; MODULES.len()] {
    std::array::from_fn(|m| std::array::from_fn(|k| HAL_COUNTS[m][k].load(Relaxed)))
}

/// The complete Vulkan guest work of a flip: its leaf commands.
fn complete(h: &[[u64; HAL_KINDS.len()]; MODULES.len()]) -> u64 {
    h.iter().flatten().sum()
}

/// Work commands recorded for screenshots, dumps and snapshots (`Excluded`).
static EXCLUDED: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static EXCLUDED_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While held, this thread's work commands are not guest work (read-backs for screenshots,
/// dumps and snapshots).
pub(crate) struct Excluded(());
impl Excluded {
    pub(crate) fn begin() -> Self {
        EXCLUDED_DEPTH.with(|d| d.set(d.get() + 1));
        Excluded(())
    }
}
impl Drop for Excluded {
    fn drop(&mut self) {
        EXCLUDED_DEPTH.with(|d| d.set(d.get() - 1));
    }
}

fn hal_breakdown(h: &[[u64; HAL_KINDS.len()]; MODULES.len()]) -> String {
    let mut parts = Vec::new();
    for (m, row) in h.iter().enumerate() {
        for (k, &n) in row.iter().enumerate() {
            if n != 0 {
                parts.push(format!("{} {} {n}", MODULES[m], HAL_KINDS[k]));
            }
        }
    }
    if parts.is_empty() { "no commands".into() } else { parts.join(", ") }
}

/// The kinds, in log order.
const VULKAN_KINDS: usize = 12;
const KINDS: [&str; VULKAN_KINDS + 2] = [
    "dispatches", "draws", "dma", "fills",
    "cp_release_writes", "cp_literal_writes", "cp_dma_fills", "cp_dma_copies", "cp_gds_copies",
    "timestamps", "fast_clears", "copies",
    "native_dispatches", "native_draws",
];

fn snapshot() -> [u64; KINDS.len()] {
    use super::exec;
    let [released, literal, filled, copied, gds] = CP_STORES.each_ref().map(|n| n.load(Relaxed));
    [
        exec::EXECUTED.load(Relaxed),
        exec::draw::DRAWN.load(Relaxed),
        DMA.load(Relaxed),
        FILLS.load(Relaxed),
        released,
        literal,
        filled,
        copied,
        gds,
        TIMESTAMPS.load(Relaxed),
        exec::FAST_CLEARS.load(Relaxed),
        exec::BLOCK_COPIES.load(Relaxed) + exec::BLOCK_TAIL_COPIES.load(Relaxed) + exec::DEPTH_COPIES.load(Relaxed),
        NATIVE_DISPATCHES.load(Relaxed),
        NATIVE_DRAWS.load(Relaxed),
    ]
}

/// The measured Vulkan guest items of a per-flip delta.
fn vulkan_items(d: &[u64; KINDS.len()]) -> u64 {
    d[..VULKAN_KINDS].iter().sum()
}

struct State {
    last: [u64; KINDS.len()],
    last_hal: [[u64; HAL_KINDS.len()]; MODULES.len()],
    last_excluded: u64,
    /// Programs the Vulkan recorder recorded since the last flip, with their batch counts.
    programs: Vec<(u64, u32)>,
    flips: u64,
    zero: u64,
    /// Flips with no Vulkan guest work but some native work.
    zero_native: u64,
    min: Option<(u64, u64)>,
}

static STATE: Mutex<State> = Mutex::new(State { last: [0; KINDS.len()], last_hal: [[0; HAL_KINDS.len()]; MODULES.len()], last_excluded: 0, programs: Vec::new(), flips: 0, zero: 0, zero_native: 0, min: None });

pub(crate) fn log_every() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FLIP_VULKAN_LOG").as_deref() == Ok("1"))
}

/// A Vulkan batch of guest work was submitted (`exec::push_batch`): its programs, fills,
/// CP stores in their log order, and timestamps.
pub(in crate::gpu) fn batch(shaders: &[u64], fills: u64, cp_stores: [u64; 5], timestamps: u64) {
    FILLS.fetch_add(fills, Relaxed);
    for (counter, count) in CP_STORES.iter().zip(cp_stores) {
        if count > 0 {
            counter.fetch_add(count, Relaxed);
        }
    }
    TIMESTAMPS.fetch_add(timestamps, Relaxed);
    if shaders.is_empty() {
        return;
    }
    let mut s = STATE.lock();
    let programs = &mut s.programs;
    for &a in shaders {
        if let Some(p) = programs.iter_mut().find(|p| p.0 == a) {
            p.1 += 1;
        } else if programs.len() < 256 {
            // (Bounded: a flip's leftovers are what this names.)
            programs.push((a, 1));
        }
    }
}

/// Composite submitted `n` native dispatches.
pub(super) fn native_dispatches(n: u64) {
    NATIVE_DISPATCHES.fetch_add(n, Relaxed);
}

/// Synchronous native graphics replaced one draw.
pub(crate) fn native_draw() {
    NATIVE_DRAWS.fetch_add(1, Relaxed);
}

fn breakdown(d: &[u64; KINDS.len()]) -> String {
    let parts: Vec<String> = KINDS.iter().zip(d).filter(|(_, n)| **n != 0).map(|(k, n)| format!("{k} {n}")).collect();
    if parts.is_empty() { "nothing".into() } else { parts.join(", ") }
}

fn programs(p: &mut [(u64, u32)]) -> String {
    p.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let top: Vec<String> = p.iter().take(12).map(|(a, n)| format!("{a:#x}x{n}")).collect();
    if top.is_empty() { "none".into() } else { top.join(" ") }
}

/// Guest flip `n` (at each `gpu::FRAMES` increment: in work-list mode when the flip-ending list
/// is submitted, which is not the display flip; correlate through the flip's videoout ticket).
pub(in crate::gpu) fn flip(n: u64, ticket: Option<u64>) -> u64 {
    let mut s = STATE.lock();
    // (Read under the lock: the samples of concurrent flips do not interleave.)
    let now = snapshot();
    let now_hal = hal_snapshot();
    let now_excluded = EXCLUDED.load(Relaxed);
    let mut d = [0u64; KINDS.len()];
    for k in 0..KINDS.len() {
        d[k] = now[k].saturating_sub(s.last[k]);
    }
    let h: [[u64; HAL_KINDS.len()]; MODULES.len()] = std::array::from_fn(|m| std::array::from_fn(|k| now_hal[m][k].saturating_sub(s.last_hal[m][k])));
    let excluded = now_excluded.saturating_sub(s.last_excluded);
    s.last = now;
    s.last_hal = now_hal;
    s.last_excluded = now_excluded;
    let mut progs = std::mem::take(&mut s.programs);
    s.flips += 1;
    if log_every() {
        crate::info!("flipvk ticket: boundary {}, gpu frame {n}, videoout ticket {ticket:?}", s.flips);
    }
    let total = complete(&h);
    let [native_dispatches, native_draws] = [d[VULKAN_KINDS], d[VULKAN_KINDS + 1]];
    let boundary = s.flips;
    if log_every() {
        let cp = std::mem::take(&mut *CP_PIECES.lock());
        let parts: Vec<_> = CP_DISPOSITIONS.iter().zip(cp).filter(|(_, n)| n[0] != 0)
            .map(|(reason, [pieces, packets, literals])| format!("{reason}: {pieces}/{packets}/{literals}")).collect();
        if !parts.is_empty() {
            crate::info!("flipvk CP routing: boundary {boundary}, pieces/packets/literals {}", parts.join(", "));
        }
    }
    if trace_exec_fill_sites() {
        let mut sites = EXEC_FILL_SITES.lock();
        let used: Vec<_> = sites.iter_mut().filter(|(_, count)| **count != 0).map(|(&(line, update), count)| {
            let name = if update { "update" } else { "fill" };
            format!("{line}/{name}/{}", std::mem::take(count))
        }).collect();
        drop(sites);
        if !used.is_empty() {
            crate::info!("flipvk exec fill sites: boundary {boundary}, line/kind/count {}", used.join(" "));
        }
    }
    let line = |what: &str, progs: &mut Vec<(u64, u32)>| {
        format!("flipvk: {what}boundary {boundary}, gpu frame {n}: {total} Vulkan guest commands, complete leaf count, present excluded ({}; {excluded} read-back commands excluded); attribution: {}; Vulkan programs {}", hal_breakdown(&h), breakdown(&d), programs(progs))
    };
    if total == 0 {
        s.zero += 1;
        if native_dispatches != 0 || native_draws != 0 {
            s.zero_native += 1;
            if s.zero_native == 1 {
                crate::info!("flipvk: first zero-Vulkan CANDIDATE with native work (complete leaf count): boundary {}, gpu frame {n}, videoout ticket {ticket:?} ({native_draws} native draws, {native_dispatches} native dispatches); a witness once the shown image is tied to this ticket", s.flips);
            }
        } else if s.zero == 1 {
            crate::info!("flipvk: first boundary with no Vulkan guest commands and no native work (idle): boundary {}, gpu frame {n}", s.flips);
        }
    }
    let new_min = s.min.is_none_or(|(m, _)| total < m);
    if new_min {
        s.min = Some((total, n));
        crate::info!("{}", line("new per-flip minimum: ", &mut progs));
    } else if log_every() {
        crate::info!("{}", line("", &mut progs));
    }
    if s.flips % 600 == 0 {
        let (m, at) = s.min.unwrap_or((0, 0));
        crate::info!("flipvk: {} boundaries, {} with no Vulkan guest commands, complete leaf count ({} of them with native work); minimum {m} at gpu frame {at}", s.flips, s.zero, s.zero_native);
    }
    boundary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_is_not_a_vulkan_item() {
        let mut d = [0u64; KINDS.len()];
        d[VULKAN_KINDS] = 7;
        d[VULKAN_KINDS + 1] = 2;
        assert_eq!(vulkan_items(&d), 0);
        d[1] = 2;
        d[3] = 1;
        assert_eq!(vulkan_items(&d), 3);
        assert_eq!(breakdown(&d), "draws 2, fills 1, native_dispatches 7, native_draws 2");
    }

    #[test]
    fn hal_commands_are_counted_by_module() {
        assert_eq!(module_of("crates/runtime/src/gpu/exec.rs"), 0);
        assert_eq!(module_of("crates/runtime/src/gpu/exec/draw.rs"), 1);
        assert_eq!(module_of("crates\\runtime\\src\\gpu\\images.rs"), 2);
        assert_eq!(module_of("crates/runtime/src/gpu/hal/cmd.rs"), OTHER);
        let mut h = [[0u64; HAL_KINDS.len()]; MODULES.len()];
        assert_eq!(complete(&h), 0);
        assert_eq!(hal_breakdown(&h), "no commands");
        h[2][Hal::COPY as usize] = 2;
        h[0][Hal::MARKER as usize] = 1;
        assert_eq!(complete(&h), 3);
        assert_eq!(hal_breakdown(&h), "exec marker 1, images copy 2");
    }

    /// Read-backs are counted apart, and only while excluded.
    #[test]
    fn excluded_commands_are_not_guest_work() {
        let before = HAL_COUNTS[0][Hal::FILL as usize].load(Relaxed);
        let excluded = EXCLUDED.load(Relaxed);
        {
            let _x = Excluded::begin();
            raw_hal_for_test(Hal::FILL);
        }
        assert_eq!(HAL_COUNTS[0][Hal::FILL as usize].load(Relaxed), before);
        assert!(EXCLUDED.load(Relaxed) > excluded);
        assert_eq!(EXCLUDED_DEPTH.with(|d| d.get()), 0);
    }

    #[track_caller]
    fn raw_hal_for_test(k: Hal) {
        hal(k)
    }

    #[test]
    fn programs_list_the_most_recorded_first() {
        let mut p = vec![(0x30, 1), (0x10, 5), (0x20, 5)];
        assert_eq!(programs(&mut p), "0x10x5 0x20x5 0x30x1");
        assert_eq!(programs(&mut []), "none");
    }
}
