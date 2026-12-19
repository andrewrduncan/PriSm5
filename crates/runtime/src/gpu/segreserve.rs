//! System memory for the batch slots and the upload staging, taken while the process starts
//! (`tune seg_reserve`).
//!
//! A slot's snapshot segment and its ring (4 MiB each then) were allocated when the slot first needed
//! them, and staging buffers when the pool had none: in the middle of play, with system memory
//! full and fragmented, one such call took the driver 0.1-2.7 s, and other allocations, imports
//! and submissions did not get through until it returned (GTA 6's diner cutscene, v156d
//! 2026-12-19: 6.5 of 20 s). Doing it on another thread does not help for that reason, so the
//! memory is taken early, when such calls are fast. The slots ended at about as much anyway
//! (260 segments and 274 rings after 135 s): what is set aside is what they would take.

use super::hal;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const SNAPS: usize = 0;
pub(super) const RINGS: usize = 1;
/// Bytes of a buffer, by kind.
pub(super) const SEGS: [u64; 2] = [super::exec::SNAP_SEG, super::exec::RING_SEG];
/// What the host heap must have free (its budget less its use) for a buffer to be set aside.
const KEEP_FREE: u64 = 3 << 30;

type Seg = (hal::Buffer, hal::Memory, usize);
static FREE: [Mutex<Vec<Seg>>; 2] = [const { Mutex::new(Vec::new()) }; 2];
/// By kind: buffers made, set aside or at their use.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// By kind: [taken from the reserve, made at their use, ns making those, the longest].
static USES: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];
/// The fill: [1 running, 2 done, 3 ended early; ms; staging buffers made].
static FILL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn make(kind: usize) -> Result<Seg, String> {
    let (b, m, p) = if kind == SNAPS {
        hal::upload_buffer(SEGS[kind], hal::BufUsage::STORAGE | hal::BufUsage::INDEX)?
    } else {
        hal::host_buffer(SEGS[kind], hal::BufUsage::STORAGE | hal::BufUsage::UNIFORM | hal::BufUsage::TRANSFER_DST | hal::BufUsage::INDIRECT)?
    };
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    Ok((b, m, p as usize))
}

/// Starts setting memory aside, once, when the switch is on.
pub(super) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let want = super::tune::seg_reserve();
    if want == 0 || STARTED.is_completed() {
        return;
    }
    STARTED.call_once(|| {
        FILL[0].store(1, Ordering::Relaxed);
        if std::thread::Builder::new().name("gpu-reserve".into()).spawn(move || fill(want)).is_err() {
            FILL[0].store(3, Ordering::Relaxed);
        }
    });
}

fn fill(want: u64) {
    let t = std::time::Instant::now();
    let room = || !super::shutting_down() && !super::exec::DEVICE_LOST.load(Ordering::Relaxed) && hal::host_budget().is_none_or(|(used, budget)| budget.saturating_sub(used) >= KEEP_FREE);
    let mut full = true;
    'all: while full && MADE.iter().any(|m| m.load(Ordering::Relaxed) < want) {
        for kind in [SNAPS, RINGS] {
            if MADE[kind].load(Ordering::Relaxed) >= want {
                continue;
            }
            match room().then(|| make(kind)) {
                Some(Ok(s)) => FREE[kind].lock().push(s),
                _ => {
                    full = false;
                    break 'all;
                }
            }
        }
    }
    if full {
        // (Classes: 64 KiB << k. The stalls seen were of 2 and 8 MiB.)
        for (k, n) in [(5, 24), (6, 8), (7, 8)] {
            for _ in 0..n {
                if !room() || !super::images::staging_reserve(k) {
                    full = false;
                    break;
                }
                FILL[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let ms = t.elapsed().as_millis() as u64;
    FILL[1].store(ms, Ordering::Relaxed);
    FILL[0].store(if full { 2 } else { 3 }, Ordering::Relaxed);
    crate::info!("gpu: system memory set aside for batch slots in {ms} ms{}: {} snapshot segments, {} rings, {} staging buffers (`tune seg_reserve` {want})", if full { "" } else { ", ended early" }, FREE[SNAPS].lock().len(), FREE[RINGS].lock().len(), FILL[2].load(Ordering::Relaxed));
}

/// A buffer of `kind` (`SEGS` bytes, mapped), its slot's from here on: one set aside, or made now.
pub(super) fn take(kind: usize) -> Result<(hal::Buffer, hal::Memory, *mut u8), String> {
    start();
    let got = FREE[kind].lock().pop();
    let u = &USES[kind];
    if let Some((b, m, p)) = got {
        u[0].fetch_add(1, Ordering::Relaxed);
        return Ok((b, m, p as *mut u8));
    }
    let t = std::time::Instant::now();
    let (b, m, p) = make(kind)?;
    let ns = t.elapsed().as_nanos() as u64;
    u[1].fetch_add(1, Ordering::Relaxed);
    u[2].fetch_add(ns, Ordering::Relaxed);
    u[3].fetch_max(ns, Ordering::Relaxed);
    Ok((b, m, p as *mut u8))
}

/// Snapshot segments of other sizes than `SEGS[SNAPS]`, given back: (bytes, segment).
static BIG: Mutex<Vec<(u64, Seg)>> = Mutex::new(Vec::new());
/// Of `take_big`: [given back ones taken, made at their use, ns making those, the longest].
static BIG_USES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A snapshot segment of `size` bytes, for one snapshot too large for the usual: one given back, or
/// made now.
pub(super) fn take_big(size: u64) -> Result<(hal::Buffer, hal::Memory, *mut u8), String> {
    let got = {
        let mut g = BIG.lock();
        g.iter().position(|b| b.0 == size).map(|i| g.swap_remove(i).1)
    };
    if let Some((b, m, p)) = got {
        BIG_USES[0].fetch_add(1, Ordering::Relaxed);
        return Ok((b, m, p as *mut u8));
    }
    let t = std::time::Instant::now();
    let made = hal::upload_buffer(size, hal::BufUsage::STORAGE | hal::BufUsage::INDEX)?;
    let ns = t.elapsed().as_nanos() as u64;
    BIG_USES[1].fetch_add(1, Ordering::Relaxed);
    BIG_USES[2].fetch_add(ns, Ordering::Relaxed);
    BIG_USES[3].fetch_max(ns, Ordering::Relaxed);
    Ok(made)
}

/// A snapshot segment of `size` bytes from `take` or `take_big` that no batch uses any more.
pub(super) fn give(seg: Seg, size: u64) {
    if size == SEGS[SNAPS] { FREE[SNAPS].lock().push(seg) } else { BIG.lock().push((size, seg)) }
}

/// Status part (always: with the switch off it tells what the calls cost).
pub(super) fn line() -> String {
    let part = |kind: usize| {
        let v = USES[kind].each_ref().map(|c| c.load(Ordering::Relaxed));
        format!("{} taken from the reserve ({} left), {} made at their use in {} ms (longest {} ms)", v[0], FREE[kind].lock().len(), v[1], v[2] / 1_000_000, v[3] / 1_000_000)
    };
    let big = BIG_USES.each_ref().map(|c| c.load(Ordering::Relaxed));
    let state = ["off", "being filled", "filled", "ended early"][FILL[0].load(Ordering::Relaxed).min(3) as usize];
    format!("    slots' system memory (`tune seg_reserve`, {state}, {} ms, {} staging buffers): snapshot segments {}; rings {}; larger snapshot segments {} taken again, {} made at their use in {} ms (longest {} ms)\n", FILL[1].load(Ordering::Relaxed), FILL[2].load(Ordering::Relaxed), part(SNAPS), part(RINGS), big[0], big[1], big[2] / 1_000_000, big[3] / 1_000_000)
}
