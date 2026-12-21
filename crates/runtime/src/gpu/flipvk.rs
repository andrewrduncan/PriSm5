//! Guest flips without Vulkan guest work: the measure of the first fully native frame (MAIN
//! 2026-12-21 16:29Z; R2 09:02: one title frame with no Vulkan recording of guest work, present
//! excepted).
//!
//! At each guest flip, the Vulkan recorder's guest work since the previous flip: dispatches
//! (`exec::EXECUTED`), draws (`exec::draw::DRAWN`), GPU DMA (`Cp::gpu_dma`), the batches' fills,
//! CP writes and timestamps (`Exec`'s batch ops), fast clears and block / depth copies. A flip
//! whose sum is 0 had none. Native work (Composite's native pieces, and whatever other native
//! paths report through [`native`]) is counted alongside, so an idle flip (no work either way)
//! is told apart from a native one.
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
static CP_WRITES: AtomicU64 = AtomicU64::new(0);
static TIMESTAMPS: AtomicU64 = AtomicU64::new(0);
/// Native items (Composite native pieces and other native paths).
static NATIVE: AtomicU64 = AtomicU64::new(0);

/// The kinds, in log order.
const KINDS: [&str; 9] = ["dispatches", "draws", "dma", "fills", "cp_writes", "timestamps", "fast_clears", "copies", "native"];

fn snapshot() -> [u64; KINDS.len()] {
    use super::exec;
    [
        exec::EXECUTED.load(Relaxed),
        exec::draw::DRAWN.load(Relaxed),
        DMA.load(Relaxed),
        FILLS.load(Relaxed),
        CP_WRITES.load(Relaxed),
        TIMESTAMPS.load(Relaxed),
        exec::FAST_CLEARS.load(Relaxed),
        exec::BLOCK_COPIES.load(Relaxed) + exec::BLOCK_TAIL_COPIES.load(Relaxed) + exec::DEPTH_COPIES.load(Relaxed),
        NATIVE.load(Relaxed),
    ]
}

/// The Vulkan guest items of a per-flip delta (everything but `native`).
fn vulkan_items(d: &[u64; KINDS.len()]) -> u64 {
    d[..KINDS.len() - 1].iter().sum()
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

fn log_every() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FLIP_VULKAN_LOG").as_deref() == Ok("1"))
}

/// A Vulkan batch of guest work was submitted (`exec::push_batch`): its programs and its fills,
/// CP writes and timestamps.
pub(in crate::gpu) fn batch(shaders: &[u64], fills: u64, cp_writes: u64, timestamps: u64) {
    FILLS.fetch_add(fills, Relaxed);
    CP_WRITES.fetch_add(cp_writes, Relaxed);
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

/// `n` native items ran (Composite's native pieces; other native paths may report theirs).
pub fn native(n: u64) {
    NATIVE.fetch_add(n, Relaxed);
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
pub(in crate::gpu) fn flip(n: u64) {
    let now = snapshot();
    let mut s = STATE.lock();
    let mut d = [0u64; KINDS.len()];
    for k in 0..KINDS.len() {
        d[k] = now[k].saturating_sub(s.last[k]);
    }
    s.last = now;
    let mut progs = std::mem::take(&mut s.programs);
    s.flips += 1;
    let items = vulkan_items(&d);
    let native = d[KINDS.len() - 1];
    if items == 0 {
        s.zero += 1;
        if native != 0 {
            s.zero_native += 1;
            if s.zero_native == 1 {
                crate::info!("flipvk: FIRST FLIP WITH NO VULKAN GUEST WORK AND NATIVE WORK: flip {n} ({native} native items)");
            }
        } else if s.zero == 1 {
            crate::info!("flipvk: first flip with no Vulkan guest work: flip {n} (no native work either: idle)");
        }
    }
    let new_min = s.min.is_none_or(|(m, _)| items < m);
    if new_min {
        s.min = Some((items, n));
        crate::info!("flipvk: new per-flip minimum: flip {n}, {items} Vulkan guest items ({}); Vulkan programs {}", breakdown(&d), programs(&mut progs));
    } else if log_every() {
        crate::info!("flipvk: flip {n}: {items} Vulkan guest items ({}); Vulkan programs {}", breakdown(&d), programs(&mut progs));
    }
    if s.flips % 600 == 0 {
        let (m, at) = s.min.unwrap_or((0, 0));
        crate::info!("flipvk: {} flips, {} with no Vulkan guest work ({} of them with native work); minimum {m} at flip {at}", s.flips, s.zero, s.zero_native);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_is_not_a_vulkan_item() {
        let mut d = [0u64; KINDS.len()];
        d[KINDS.len() - 1] = 7;
        assert_eq!(vulkan_items(&d), 0);
        d[1] = 2;
        d[3] = 1;
        assert_eq!(vulkan_items(&d), 3);
        assert_eq!(breakdown(&d), "draws 2, fills 1, native 7");
    }

    #[test]
    fn programs_list_the_most_recorded_first() {
        let mut p = vec![(0x30, 1), (0x10, 5), (0x20, 5)];
        assert_eq!(programs(&mut p), "0x10x5 0x20x5 0x30x1");
        assert_eq!(programs(&mut []), "none");
    }
}
