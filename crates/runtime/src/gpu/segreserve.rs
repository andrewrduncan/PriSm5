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

fn ring_use() -> hal::BufUsage {
    hal::BufUsage::STORAGE | hal::BufUsage::UNIFORM | hal::BufUsage::TRANSFER_DST | hal::BufUsage::INDIRECT
}

fn make(kind: usize) -> Result<Seg, String> {
    let (b, m, p) = if kind == SNAPS {
        hal::upload_buffer(SEGS[kind], hal::BufUsage::STORAGE | hal::BufUsage::INDEX)?
    } else {
        hal::host_buffer(SEGS[kind], ring_use())?
    };
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    Ok((b, m, p as usize))
}

/// Buffers of `kind` set aside for a switch of `want`. Rings stay with their batch slot, and the
/// slots grow while driving: GTA 6 took 445 for 384 (boat3) and ~480 (boat8, v175), and the
/// top-up's own calls then took 121 and 874 ms on its thread, the flip stalled with them (the
/// driver call blocks others whichever thread makes it). So half as many again are set aside
/// at the start, where all of them take ~40 ms (192 more rings at 384: +384 MiB of system memory).
fn target(kind: usize, want: u64) -> u64 {
    if kind == RINGS { want + want / 2 } else { want }
}

/// `n` rings in one allocation (`sysstock`), none if the driver gave no memory. They name no memory
/// of their own: `hal::free_buffer` of one ends that buffer only.
#[cfg(gpu_vulkan)]
pub(super) fn rings(n: u64) -> Vec<Seg> {
    let made = super::vk::ctx().host_buffers(n, SEGS[RINGS], hal::vulkan::buffer_usage(ring_use())).unwrap_or_default();
    MADE[RINGS].fetch_add(made.len() as u64, Ordering::Relaxed);
    made.into_iter().map(|(b, p)| (b, hal::Memory::default(), p as usize)).collect()
}

/// Bytes of a small ring (`tune ring_stock`). Of 271,000 batches of GTA VI 1,616 used more.
pub(super) const SMALL_RING: u64 = 512 << 10;
/// Small rings made in one allocation while the stock is filled at the start (64 MiB).
const SMALL_AT_ONCE: u64 = 128;
/// With fewer than this left, as many again are made, each on its own: a request of 512 KiB is
/// quick in play too, where one of 2 MiB took up to 2.2 s (GTA VI's boat ashore, 2026-12-30: 45
/// rings, 10.4 s, and submissions did not get through meanwhile).
const SMALL_LOW: usize = 32;
static SMALL: Mutex<Vec<(hal::Buffer, usize)>> = Mutex::new(Vec::new());
/// The stock: 0 not begun, 1 its thread runs, 2 it rests.
static SMALL_STATE: AtomicU64 = AtomicU64::new(0);
/// [made at the start, ms of that, taken ready, made at their use, ns making those, the longest,
/// made ahead in play, given up for a large one].
static SMALL_USES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn small_room() -> bool {
    !super::shutting_down() && !super::exec::DEVICE_LOST.load(Ordering::Relaxed) && hal::host_budget().is_none_or(|(used, budget)| budget.saturating_sub(used) >= KEEP_FREE)
}

/// How many allocations of how many rings fill a stock of `want` at the start.
fn small_batches(want: u64) -> Vec<u64> {
    let mut v = vec![SMALL_AT_ONCE; (want / SMALL_AT_ONCE) as usize];
    v.extend(Some(want % SMALL_AT_ONCE).filter(|&n| n != 0));
    v
}

/// Whether the stock's thread has something to do: `state` as in `SMALL_STATE`, `left` rings.
fn small_due(state: u64, left: usize) -> bool {
    state == 0 || state == 2 && left < SMALL_LOW
}

/// The stock's thread: the first time the whole stock, later `SMALL_LOW` more.
fn small_fill(first: bool, want: u64) {
    if first {
        let t = std::time::Instant::now();
        #[cfg(gpu_vulkan)]
        for n in small_batches(want) {
            if !small_room() {
                break;
            }
            let Ok(made) = super::vk::ctx().host_buffers(n, SMALL_RING, hal::vulkan::buffer_usage(ring_use())) else { break };
            SMALL_USES[0].fetch_add(made.len() as u64, Ordering::Relaxed);
            SMALL.lock().extend(made.into_iter().map(|(b, p)| (b, p as usize)));
        }
        let ms = t.elapsed().as_millis() as u64;
        SMALL_USES[1].store(ms, Ordering::Relaxed);
        crate::info!("gpu: {} rings of 512 KiB for batch slots taken at the start in {ms} ms (`tune ring_stock` {want})", SMALL_USES[0].load(Ordering::Relaxed));
    } else {
        for _ in 0..SMALL_LOW {
            if !small_room() {
                break;
            }
            let Ok((b, _, p)) = hal::host_buffer(SMALL_RING, ring_use()) else { break };
            SMALL.lock().push((b, p as usize));
            SMALL_USES[6].fetch_add(1, Ordering::Relaxed);
        }
    }
    SMALL_STATE.store(2, Ordering::Release);
}

fn small_ask(left: usize) {
    let state = SMALL_STATE.load(Ordering::Acquire);
    if !small_due(state, left) || SMALL_STATE.compare_exchange(state, 1, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return;
    }
    let want = super::tune::ring_stock();
    if std::thread::Builder::new().name("gpu-rings".into()).spawn(move || small_fill(state == 0, want)).is_err() {
        SMALL_STATE.store(state, Ordering::Release);
    }
}

/// A data ring for a new batch slot: its buffer, where the CPU writes it, its bytes.
pub(super) fn take_ring() -> Result<(hal::Buffer, *mut u8, u64), String> {
    if super::tune::ring_stock() == 0 {
        return take(RINGS).map(|(b, _, p)| (b, p, SEGS[RINGS]));
    }
    let (got, left) = {
        let mut g = SMALL.lock();
        (g.pop(), g.len())
    };
    small_ask(left);
    if let Some((b, p)) = got {
        SMALL_USES[2].fetch_add(1, Ordering::Relaxed);
        return Ok((b, ::platform::guestspace::host(p as u64) as *mut u8, SMALL_RING));
    }
    let t = std::time::Instant::now();
    let (b, _, p) = hal::host_buffer(SMALL_RING, ring_use())?;
    let ns = t.elapsed().as_nanos() as u64;
    SMALL_USES[3].fetch_add(1, Ordering::Relaxed);
    SMALL_USES[4].fetch_add(ns, Ordering::Relaxed);
    SMALL_USES[5].fetch_max(ns, Ordering::Relaxed);
    Ok((b, p, SMALL_RING))
}

/// A large ring in place of a slot's small one, for a command that needs more than that; the small
/// one, which no batch uses, serves the next slot.
pub(super) fn large_ring(small: (hal::Buffer, *mut u8)) -> Result<(hal::Buffer, *mut u8, u64), String> {
    let (b, _, p) = take(RINGS)?;
    SMALL.lock().push((small.0, small.1 as usize));
    SMALL_USES[7].fetch_add(1, Ordering::Relaxed);
    Ok((b, p, SEGS[RINGS]))
}

fn small_line() -> String {
    let v = SMALL_USES.each_ref().map(|c| c.load(Ordering::Relaxed));
    if v.iter().all(|&x| x == 0) {
        return String::new();
    }
    format!("    slots' rings of 512 KiB (`tune ring_stock`): {} made at the start in {} ms, {} taken ready ({} left), {} made at their use in {:.1} ms (longest {:.1} ms), {} made ahead in play; {} given up for one of 2 MiB\n", v[0], v[1], v[2], SMALL.lock().len(), v[3], v[4] as f64 / 1e6, v[5] as f64 / 1e6, v[6], v[7])
}

#[cfg(test)]
#[test]
fn the_stock_of_small_rings_is_taken_whole_and_early() {
    assert_eq!(small_batches(448), [128, 128, 128, 64]);
    assert_eq!(small_batches(100), [100]);
    assert!(small_batches(0).is_empty());
    assert!(small_due(0, 0) && small_due(2, SMALL_LOW - 1));
    assert!(!small_due(1, 0), "one thread at a time");
    assert!(!small_due(2, SMALL_LOW));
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
    'all: while full && [SNAPS, RINGS].iter().any(|&k| MADE[k].load(Ordering::Relaxed) < target(k, want)) {
        for kind in [SNAPS, RINGS] {
            if MADE[kind].load(Ordering::Relaxed) >= target(kind, want) {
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
    #[cfg(gpu_vulkan)]
    if let Some((b, m, p)) = if kind == RINGS && super::tune::seg_reserve() == 0 { super::sysstock::take_ring() } else { None } {
        return Ok((b, m, ::platform::guestspace::host(p as u64) as *mut u8));
    }
    let (got, left) = {
        let mut f = FREE[kind].lock();
        let got = f.pop();
        (got, f.len())
    };
    let u = &USES[kind];
    if let Some((b, m, p)) = got {
        u[0].fetch_add(1, Ordering::Relaxed);
        top_up(kind, left);
        return Ok((b, m, ::platform::guestspace::host(p as u64) as *mut u8));
    }
    // (Empty: the reserve's thread makes more for the requests after this one.)
    top_up(kind, 0);
    let t = std::time::Instant::now();
    let (b, m, p) = make(kind)?;
    let ns = t.elapsed().as_nanos() as u64;
    u[1].fetch_add(1, Ordering::Relaxed);
    u[2].fetch_add(ns, Ordering::Relaxed);
    u[3].fetch_max(ns, Ordering::Relaxed);
    Ok((b, m, ::platform::guestspace::host(p as u64) as *mut u8))
}

/// By kind: a top-up asked for and not yet begun by the worker (`top_up`).
static PENDING: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
/// The top-up worker is running (one at a time: the driver's allocations stay serialized).
static WORKER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// When a top-up last found no room (ms since `epoch`, 0: never): none is begun for `COOL_MS`.
static DENIED_AT: AtomicU64 = AtomicU64::new(0);
const COOL_MS: u64 = 2000;
/// Top-ups that ended for want of room.
static DENIALS: AtomicU64 = AtomicU64::new(0);
/// By kind: buffers the top-ups made.
static TOPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// A reserve of `kind` with `left` buffers (0 too: a request found it empty and makes its buffer
/// now), under an eighth of the switch's count (at least 8): another quarter (at least 16) is
/// made on the reserve's thread, while the host heap keeps `KEEP_FREE`. Rings are one a batch
/// slot and stay with it, and the slots grow while driving (GTA 6 boat3, 2026-12-19: 445 rings
/// for 384 set aside; 62 made at their use on the command processors, one of them 468 ms at
/// 741 s): made here while some are left, no command processor waits for the call. One worker
/// serves both kinds' requests in turn; a fill that ended early for want of room may be topped
/// up once there is room again, and a top-up that found none lets `COOL_MS` pass first (before:
/// only a request that found a buffer asked, one kind's top-up kept the other's out, and a short
/// fill never recovered: Codex C6).
fn top_up(kind: usize, left: usize) {
    let fill = FILL[0].load(Ordering::Relaxed);
    let denied = DENIED_AT.load(Ordering::Relaxed);
    let cooling = denied != 0 && now_ms() < denied + COOL_MS;
    if top_up_due(fill, cooling, target(kind, super::tune::seg_reserve()) as usize, left).is_none() {
        return;
    }
    PENDING[kind].store(true, Ordering::Release);
    if WORKER.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new().name("gpu-reserve".into()).spawn(top_up_worker);
    if spawned.is_err() {
        WORKER.store(false, Ordering::Release);
    }
}

fn top_up_worker() {
    loop {
        for kind in [SNAPS, RINGS] {
            if !PENDING[kind].swap(false, Ordering::AcqRel) {
                continue;
            }
            let want = target(kind, super::tune::seg_reserve()) as usize;
            let n = top_up_count(want, FREE[kind].lock().len()).unwrap_or(0);
            for _ in 0..n {
                let room = !super::shutting_down() && !super::exec::DEVICE_LOST.load(Ordering::Relaxed) && hal::host_budget().is_none_or(|(used, budget)| budget.saturating_sub(used) >= KEEP_FREE);
                match room.then(|| make(kind)) {
                    Some(Ok(s)) => {
                        FREE[kind].lock().push(s);
                        TOPPED[kind].fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        DENIED_AT.store(now_ms(), Ordering::Relaxed);
                        DENIALS.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
        WORKER.store(false, Ordering::Release);
        // (A request that came while the flag was still set: served by this thread, unless
        // another worker has taken over meanwhile.)
        if !PENDING.iter().any(|p| p.load(Ordering::Acquire)) || WORKER.swap(true, Ordering::AcqRel) {
            return;
        }
    }
}

/// Whether a top-up is begun for a reserve of `want` with `left` (`top_up`), and of how many: not
/// while the first fill runs (`fill` 1) or after a top-up found no room (`cooling`); after a
/// fill that ended early (3) as after a whole one (2).
fn top_up_due(fill: u64, cooling: bool, want: usize, left: usize) -> Option<usize> {
    if !matches!(fill, 2 | 3) || cooling {
        return None;
    }
    top_up_count(want, left)
}

/// How many buffers a top-up makes for a reserve of `want` with `left` (`top_up`), if one is due.
fn top_up_count(want: usize, left: usize) -> Option<usize> {
    (want != 0 && left < (want / 8).max(8)).then(|| (want / 4).max(16))
}

#[cfg(test)]
#[test]
fn a_reserve_is_topped_up_below_an_eighth() {
    assert_eq!(top_up_count(0, 0), None);
    assert_eq!(top_up_count(384, 48), None);
    assert_eq!(top_up_count(384, 47), Some(96));
    assert_eq!(top_up_count(40, 8), None);
    assert_eq!(top_up_count(40, 7), Some(16));
}

/// An empty reserve asks for a top-up (C6), a short first fill recovers, and none is begun while
/// the first fill runs or a top-up found no room lately.
#[cfg(test)]
#[test]
fn an_empty_or_short_reserve_is_topped_up_again() {
    assert_eq!(top_up_due(2, false, 576, 0), Some(144));
    assert_eq!(top_up_due(3, false, 576, 0), Some(144));
    assert_eq!(top_up_due(1, false, 576, 0), None);
    assert_eq!(top_up_due(0, false, 576, 0), None);
    assert_eq!(top_up_due(2, true, 576, 0), None);
    assert_eq!(top_up_due(2, false, 576, 500), None);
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
        return Ok((b, m, ::platform::guestspace::host(p as u64) as *mut u8));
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
        format!("{} taken from the reserve ({} left), {} made at their use in {} ms (longest {} ms), {} made ahead by top-ups", v[0], FREE[kind].lock().len(), v[1], v[2] / 1_000_000, v[3] / 1_000_000, TOPPED[kind].load(Ordering::Relaxed))
    };
    let big = BIG_USES.each_ref().map(|c| c.load(Ordering::Relaxed));
    let state = ["off", "being filled", "filled", "ended early"][FILL[0].load(Ordering::Relaxed).min(3) as usize];
    small_line() + &format!("    slots' system memory (`tune seg_reserve`, {state}, {} ms, {} staging buffers): snapshot segments {}; rings {}; larger snapshot segments {} taken again, {} made at their use in {} ms (longest {} ms); top-ups ended for want of room {}\n", FILL[1].load(Ordering::Relaxed), FILL[2].load(Ordering::Relaxed), part(SNAPS), part(RINGS), big[0], big[1], big[2] / 1_000_000, big[3] / 1_000_000, DENIALS.load(Ordering::Relaxed))
}
