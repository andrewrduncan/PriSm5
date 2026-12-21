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
    /// Programs the Vulkan recorder recorded since the last flip, with their batch counts.
    programs: Vec<(u64, u32)>,
    flips: u64,
    zero: u64,
    /// Flips with no Vulkan guest work but some native work.
    zero_native: u64,
    min: Option<(u64, u64)>,
}

static STATE: Mutex<State> = Mutex::new(State { last: [0; KINDS.len()], programs: Vec::new(), flips: 0, zero: 0, zero_native: 0, min: None });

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
pub(in crate::gpu) fn flip(n: u64, ticket: Option<u64>) {
    let now = snapshot();
    let mut s = STATE.lock();
    let mut d = [0u64; KINDS.len()];
    for k in 0..KINDS.len() {
        d[k] = now[k].saturating_sub(s.last[k]);
    }
    s.last = now;
    let mut progs = std::mem::take(&mut s.programs);
    s.flips += 1;
    if log_every() {
        crate::info!("flipvk PARTIAL ticket: boundary {}, gpu frame {n}, videoout ticket {ticket:?}", s.flips);
    }
    let items = vulkan_items(&d);
    let [native_dispatches, native_draws] = [d[VULKAN_KINDS], d[VULKAN_KINDS + 1]];
    if items == 0 {
        s.zero += 1;
        if native_dispatches != 0 || native_draws != 0 {
            s.zero_native += 1;
            if s.zero_native == 1 {
                crate::info!("flipvk PARTIAL count: first zero-measured Vulkan candidate, flip {n} ({native_draws} native draws, {native_dispatches} native dispatches)");
            }
        } else if s.zero == 1 {
            crate::info!("flipvk PARTIAL count: first flip with zero measured Vulkan items and no native work: flip {n}");
        }
    }
    let new_min = s.min.is_none_or(|(m, _)| items < m);
    if new_min {
        s.min = Some((items, n));
        crate::info!("flipvk PARTIAL count: new per-flip minimum: flip {n}, {items} measured Vulkan guest items ({}); Vulkan programs {}", breakdown(&d), programs(&mut progs));
    } else if log_every() {
        crate::info!("flipvk PARTIAL count: flip {n}: {items} measured Vulkan guest items ({}); Vulkan programs {}", breakdown(&d), programs(&mut progs));
    }
    if s.flips % 600 == 0 {
        let (m, at) = s.min.unwrap_or((0, 0));
        crate::info!("flipvk PARTIAL count: {} flips, {} with zero measured Vulkan items ({} of them with native work); minimum {m} at flip {at}", s.flips, s.zero, s.zero_native);
    }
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
    fn programs_list_the_most_recorded_first() {
        let mut p = vec![(0x30, 1), (0x10, 5), (0x20, 5)];
        assert_eq!(programs(&mut p), "0x10x5 0x20x5 0x30x1");
        assert_eq!(programs(&mut []), "none");
    }
}
