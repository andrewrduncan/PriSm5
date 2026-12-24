//! Memory the title maps for the GPU, imported as it is mapped (`DS_IMPORT_AT_MAP=1`; off by
//! default: only when a command binds it or a program has read it).
//!
//! Programs that compute addresses read through the guest page table with no binding that would
//! import the memory first. A page the table lacks reads as zeros, is reported, and is imported a
//! flip later (`pagetable::page_in_misses`): too late for a pass that builds its lists once, at a
//! load. A title's players and crowd were missing for a whole match in about every third start;
//! with them 742 MiB and more came in through such reads, without them 251 at most (#35). The pages
//! had been mapped 3.6 to 10 s before they were first read, so a thread of its own has the time,
//! and the title's thread waits for nothing.
//!
//! The windows are those a binding makes (`exec::import_span`): the title's own memory, pinned, no
//! copy of it on the card. A remap drops them as any other. Unused they stay (only programs that
//! read by address use them, which leaves no stamp), until the host heap runs short
//! (`exec::evict_cold_imports`): then the coldest go, and nothing more is imported here. Where
//! direct memory is imported once (`dmempool`) there is nothing to do.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Mapped memory is looked at by blocks of this size: titles map pieces of 64 KiB to 2 MiB beside
/// each other, and one import serves them all.
const BLOCK: u64 = 16 << 20;
/// A block is imported once nothing was mapped in it for `SETTLED`, or `LONGEST` after the first.
const SETTLED: Duration = Duration::from_millis(20);
const LONGEST: Duration = Duration::from_millis(200);
/// The GPU's access in a mapping's protection (read, write).
const GPU_PROT: u32 = 0x30;

/// [maps noted, blocks looked at, imports, bytes imported, ns importing, imports that failed,
/// blocks left for a host heap running short].
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Blocks (by number) mapped in since they were last looked at: (first, last map).
static WAITING: (parking_lot::Mutex<BTreeMap<u64, (Instant, Instant)>>, parking_lot::Condvar) = (parking_lot::Mutex::new(BTreeMap::new()), parking_lot::Condvar::new());

/// Whether memory is imported as it is mapped.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(gpu_vulkan) && std::env::var("DS_IMPORT_AT_MAP").is_ok_and(|v| v.trim() == "1"))
}

/// The title mapped [a, a+n) with protection `prot` (its thread, under the mappings' lock: only
/// noted here).
pub(super) fn note(a: u64, n: u64, prot: u32) {
    let blocks = blocks(a, n, prot);
    if blocks.is_empty() || !on() || super::dmempool::on() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STATS[0].fetch_add(1, Ordering::Relaxed);
    let now = Instant::now();
    {
        let mut w = WAITING.0.lock();
        for b in blocks {
            w.entry(b).and_modify(|t| t.1 = now).or_insert((now, now));
        }
    }
    WAITING.1.notify_one();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("gpu-map-in".into()).spawn(run) {
            crate::warn!("gpu: no thread to import memory as it is mapped: {e}");
        }
    });
}

/// The blocks a map of [a, a+n) reaches, none if the GPU has no access.
fn blocks(a: u64, n: u64, prot: u32) -> std::ops::Range<u64> {
    if prot & GPU_PROT == 0 || n == 0 { 0..0 } else { a / BLOCK..(a + n).div_ceil(BLOCK) }
}

/// How long the block mapped in at `first` and `last` still waits.
fn wait_for(first: Instant, last: Instant, now: Instant) -> Duration {
    (last + SETTLED).min(first + LONGEST).saturating_duration_since(now)
}

fn run() {
    loop {
        let block = {
            let mut w = WAITING.0.lock();
            loop {
                let now = Instant::now();
                // (Before the table is made there is nothing to enter them in: they wait.)
                let next = w.iter().map(|(&b, &(f, l))| (wait_for(f, l, now), f, b)).min().filter(|_| super::pagetable::made());
                match next {
                    Some((Duration::ZERO, _, b)) => {
                        w.remove(&b);
                        break b;
                    }
                    Some((t, ..)) => _ = WAITING.1.wait_for(&mut w, t),
                    None => _ = WAITING.1.wait_for(&mut w, Duration::from_millis(100)),
                }
            }
        };
        if super::exec::DEVICE_LOST.load(Ordering::Relaxed) {
            return;
        }
        STATS[1].fetch_add(1, Ordering::Relaxed);
        if super::exec::host_heap_short() {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        import_block(block * BLOCK, (block + 1) * BLOCK);
    }
}

/// Imports what the title has mapped for the GPU in [lo, hi) and no window covers.
fn import_block(lo: u64, hi: u64) {
    let runs = {
        let st = crate::mem::mapping_read();
        let v = st
            .overlapping(lo, hi)
            .filter(|v| matches!(v.kind, crate::mem::VmaKind::Direct | crate::mem::VmaKind::Flexible) && v.prot & GPU_PROT != 0)
            .map(|v| (v.start.max(lo), v.end().min(hi)));
        joined(v)
    };
    for (a, e) in runs {
        let mut x = a;
        while x < e {
            if let Some((_, end, _)) = super::exec::window_of(x) {
                x = end.max(x + 1);
                continue;
            }
            // (Up to the next window: an import over one replaces it.)
            let to = super::exec::next_window(x, e);
            let t = Instant::now();
            let made = super::exec::import_mapped(x, to - x);
            STATS[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            STATS[if made { 2 } else { 5 }].fetch_add(1, Ordering::Relaxed);
            if made {
                STATS[3].fetch_add(to - x, Ordering::Relaxed);
            }
            // (A failed one is left to its use, as before.)
            x = to;
        }
    }
}

/// Ranges by address, those that touch made one.
fn joined(v: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, e) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(e),
            _ => out.push((a, e)),
        }
    }
    out
}

/// Status line ("" while off).
pub fn status() -> String {
    if !on() || super::dmempool::on() {
        return String::new();
    }
    let s: Vec<u64> = STATS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    format!(
        "    memory imported as the title maps it: {} maps, {} blocks of 16 MiB looked at, {} waiting; {} imports ({} MiB, {} ms), {} failed; {} blocks left while the host heap ran short\n",
        s[0],
        s[1],
        WAITING.0.lock().len(),
        s[2],
        s[3] >> 20,
        s[4] / 1_000_000,
        s[5],
        s[6]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_is_imported_once_its_maps_have_settled() {
        let t = Instant::now();
        let ms = Duration::from_millis;
        assert_eq!(wait_for(t, t, t), SETTLED);
        assert_eq!(wait_for(t, t, t + SETTLED), Duration::ZERO);
        // Mapped in again and again: at most `LONGEST` after the first.
        assert_eq!(wait_for(t, t + ms(190), t + ms(190)), ms(10));
        assert_eq!(wait_for(t, t + ms(500), t + ms(500)), Duration::ZERO);
    }

    #[test]
    fn neighbours_are_one_range() {
        assert_eq!(joined([(0, 0x1_0000), (0x1_0000, 0x3_0000), (0x4_0000, 0x5_0000)].into_iter()), vec![(0, 0x3_0000), (0x4_0000, 0x5_0000)]);
        assert!(joined(std::iter::empty()).is_empty());
    }

    /// Only memory the GPU may access is noted, in each block it reaches.
    #[test]
    fn maps_are_noted_by_the_blocks_they_reach() {
        let at = 0x7_0000_0000u64;
        let b = at / BLOCK;
        assert!(blocks(at, 0x1_0000, 0x03).is_empty(), "the CPU's alone");
        assert!(blocks(at, 0, 0x33).is_empty());
        assert_eq!(blocks(at, 0x1_0000, 0x10), b..b + 1);
        assert_eq!(blocks(at, BLOCK, 0x33), b..b + 1);
        assert_eq!(blocks(at + BLOCK - 0x1_0000, 0x2_0000, 0x33), b..b + 2);
    }
}
