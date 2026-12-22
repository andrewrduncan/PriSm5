//! Video memory of images in blocks ("slabs"): an image's memory is a range of a slab, so making
//! one costs no `vkAllocateMemory` on the thread that records the frame. Each allocation of its
//! own cost 2-17 ms on the RTX 4090 at area arrivals, 149 ms at worst, whatever the image's size
//! (FINDINGS.md 2026-11-07). A helper thread allocates the next slab ahead; images over an eighth
//! of a slab keep an allocation of their own. Only images go into slabs (all optimally tiled,
//! so bufferImageGranularity does not apply). In the 23 arrivals of 1-1 the time over the median
//! went from 6.1 to 5.8 s and the worst frame from 267 to 217 ms, the GPU's time per frame level.
//!
//! Only with a device-local heap of 16 GiB or more, or a driver with a limit on allocations
//! (`on`): under a small budget the image cache evicts, and an evicted image's range stays a hole
//! in its slab until the slab empties (an 8 GB budget left 29 slabs half used after evicting 1.9
//! GB), video memory that eviction exists to give back. Smaller cards without a limit keep an
//! allocation per image, as before.

use crate::gpu::vk::FreeTracked as _;
use super::vk::ctx;
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// An image's memory: an allocation of its own or a range of a slab.
#[derive(Clone, Copy, Debug)]
pub struct Mem {
    pub memory: ash::vk::DeviceMemory,
    pub offset: u64,
    size: u64,
    /// Its slab's index, or OWN.
    slab: u32,
    /// The memory type of an allocation of its own (NO_TYPE: not known, or a slab's).
    ty: u32,
}

const OWN: u32 = u32::MAX;
const NO_TYPE: u32 = u32::MAX;
/// An allocation of its own in system memory (`vk::SYSTEM_STATS`: video memory was full).
const SYS: u32 = u32::MAX - 1;

impl Mem {
    #[cfg(test)]
    pub(super) fn test_empty() -> Self {
        Self { memory: ash::vk::DeviceMemory::null(), offset: 0, size: 0, slab: OWN, ty: NO_TYPE }
    }

    /// Whether it is system memory (`SYS`), not video memory.
    pub fn in_system(&self) -> bool {
        self.slab == SYS
    }

    /// The slab it is a range of, if any.
    pub fn slab(&self) -> Option<u32> {
        (self.slab != OWN && self.slab != SYS).then_some(self.slab)
    }

    /// Its size, bytes.
    pub fn bytes(&self) -> u64 {
        self.size
    }
}

struct Slab {
    memory: ash::vk::DeviceMemory,
    ty: u32,
    size: u64,
    used: u64,
    /// Free ranges (offset, length) by offset, neighbours merged.
    free: Vec<(u64, u64)>,
}

impl Slab {
    /// First fit of `size` bytes aligned to `align`.
    fn carve(&mut self, size: u64, align: u64) -> Option<u64> {
        let i = self.free.iter().position(|&(o, n)| o.next_multiple_of(align) + size <= o + n)?;
        let (o, n) = self.free[i];
        let at = o.next_multiple_of(align);
        let (head, tail) = (at - o, o + n - (at + size));
        match (head > 0, tail > 0) {
            (true, true) => {
                self.free[i] = (o, head);
                self.free.insert(i + 1, (at + size, tail));
            }
            (true, false) => self.free[i] = (o, head),
            (false, true) => self.free[i] = (at + size, tail),
            (false, false) => {
                self.free.remove(i);
            }
        }
        self.used += size;
        Some(at)
    }

    fn release(&mut self, at: u64, size: u64) {
        let i = self.free.partition_point(|&(o, _)| o < at);
        let joins_prev = i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == at;
        let joins_next = i < self.free.len() && at + size == self.free[i].0;
        match (joins_prev, joins_next) {
            (true, true) => {
                self.free[i - 1].1 += size + self.free[i].1;
                self.free.remove(i);
            }
            (true, false) => self.free[i - 1].1 += size,
            (false, true) => self.free[i] = (at, size + self.free[i].1),
            (false, false) => self.free.insert(i, (at, size)),
        }
        self.used -= size;
    }
}

struct State {
    slabs: Vec<Option<Slab>>,
    /// Slabs allocated ahead, not in use: (memory type, memory).
    spare: Vec<(u32, ash::vk::DeviceMemory)>,
    /// Memory types the helper is to allocate a spare slab of.
    wanted: Vec<u32>,
    helper: bool,
    /// When a slab last failed (`clock_ms`; 0: never): images get memory of their own until
    /// `RETRY_MS` after it.
    failed: u64,
}

static STATE: Mutex<State> = Mutex::new(State { slabs: Vec::new(), spare: Vec::new(), wanted: Vec::new(), helper: false, failed: 0 });

/// How long after a slab failed images keep memory of their own. Until 2026-11-21 night one
/// failure turned slabs off for the session, so a card out of room for a moment made every later
/// image an allocation of its own (on AMD's driver, against its limit of 4,096 allocations).
const RETRY_MS: u64 = 10_000;

fn clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

impl State {
    /// Whether slabs are off for now (a slab failed less than `RETRY_MS` ago).
    fn failing(&self) -> bool {
        self.failed != 0 && clock_ms() < self.failed + RETRY_MS
    }
}
static WAKE: Condvar = Condvar::new();

/// The memory of a large image that was freed, kept for the next one (`KEPT`).
struct Kept {
    memory: ash::vk::DeviceMemory,
    ty: u32,
    size: u64,
    /// `clock_ms` when it was freed.
    at: u64,
}

/// Memory of freed images too large for a slab, for new ones to take. A title whose transient
/// targets move makes every one of them again in one frame (STAR WARS Galactic Racer at each
/// crash and cut: 3-5 GB of 3840x2160 ones), and with the card nearly full the driver moves other
/// memory out for each allocation: 540 ms for one image, over a second for the frame (2026-12-17).
/// Counted as idle (`idle_bytes`), so the image cache's marks see it as free.
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());
/// The least and most kept, bytes, and for how long without a taker.
const KEEP_FROM: u64 = 8 << 20;
const KEEP_MAX: u64 = 2 << 30;
const KEEP_MS: u64 = 30_000;
/// [images that took kept memory, their bytes, kept memory given back to the driver, its bytes].
static KEPT_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether freed images' memory is kept (big cards; `DS_KEEP_IMAGE_MEMORY=0`: given back at once).
pub fn keeping() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| card_size() >= BIG_CARD && std::env::var("DS_KEEP_IMAGE_MEMORY").ok().as_deref() != Some("0"))
}

/// The smallest of `kept` (type, size) an image of `size` bytes and memory types `bits` fits in
/// without wasting more than a quarter of its size.
fn best_kept(kept: impl Iterator<Item = (u32, u64)>, bits: u32, size: u64) -> Option<usize> {
    kept.enumerate().filter(|&(_, (ty, n))| bits & (1 << ty) != 0 && n >= size && n - size <= size / 4).min_by_key(|&(_, (_, n))| n).map(|(i, _)| i)
}

/// Kept memory for `req`, if any fits.
fn take_kept(req: &vk::MemoryRequirements) -> Option<Mem> {
    if req.size < KEEP_FROM || !keeping() {
        return None;
    }
    let mut g = KEPT.lock();
    let i = best_kept(g.iter().map(|k| (k.ty, k.size)), req.memory_type_bits, req.size)?;
    let k = g.swap_remove(i);
    drop(g);
    KEPT_STATS[0].fetch_add(1, Relaxed);
    KEPT_STATS[1].fetch_add(k.size, Relaxed);
    Some(Mem { memory: k.memory, offset: 0, size: k.size, slab: OWN, ty: k.ty })
}

/// Keeps the memory of a freed image; false: the driver is to have it back.
fn keep(m: &Mem) -> bool {
    if m.size < KEEP_FROM || m.ty == NO_TYPE || !keeping() {
        return false;
    }
    let mut g = KEPT.lock();
    if g.iter().map(|k| k.size).sum::<u64>() + m.size > KEEP_MAX {
        return false;
    }
    g.push(Kept { memory: m.memory, ty: m.ty, size: m.size, at: clock_ms() });
    true
}

/// Which of `kept` (size, freed at) go back to the driver at `now`: what no image took for
/// `KEEP_MS`, and of the rest the longest kept until `excess` bytes are given back.
fn to_trim(kept: &[(u64, u64)], now: u64, excess: u64) -> Vec<bool> {
    let mut out: Vec<bool> = kept.iter().map(|&(_, at)| now >= at + KEEP_MS).collect();
    let mut freed: u64 = kept.iter().zip(&out).filter(|(_, o)| **o).map(|(k, _)| k.0).sum();
    let mut rest: Vec<usize> = (0..kept.len()).filter(|&i| !out[i]).collect();
    rest.sort_by_key(|&i| kept[i].1);
    for i in rest {
        if freed >= excess {
            break;
        }
        out[i] = true;
        freed += kept[i].0;
    }
    out
}

/// Gives kept memory back to the driver: what no image took for `KEEP_MS`, and at least `excess`
/// bytes of it (u64::MAX: all).
pub fn trim_kept(excess: u64) {
    let now = clock_ms();
    let out: Vec<Kept> = {
        let mut g = KEPT.lock();
        let go = to_trim(&g.iter().map(|k| (k.size, k.at)).collect::<Vec<_>>(), now, excess);
        let (mut out, mut left) = (Vec::new(), Vec::new());
        for (k, go) in std::mem::take(&mut *g).into_iter().zip(go) {
            if go { out.push(k) } else { left.push(k) }
        }
        *g = left;
        out
    };
    for k in out {
        unsafe { ctx().device.free_tracked(k.memory, None) };
        KEPT_STATS[2].fetch_add(1, Relaxed);
        KEPT_STATS[3].fetch_add(k.size, Relaxed);
    }
}

fn kept_bytes() -> u64 {
    KEPT.lock().iter().map(|k| k.size).sum()
}

/// [images in slabs now, their bytes, images with memory of their own now, their bytes, slabs
/// made, slabs made by the thread that needed one (no spare), its ns, the helper's ns, slabs
/// freed, allocations of their own made, their ns].
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// Images the driver required / preferred an allocation of their own for.
static DEDICATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// ([`super::hal::BIG_CARD`]: a card of 16 GB or more.)
pub(crate) use super::hal::BIG_CARD;

/// Slabs in use: a device-local heap of a big card ([`BIG_CARD`], at most `vram_cap`), or a driver that
/// limits the number of allocations (AMD's Windows driver allows 4,096: a boot holds ~3,100
/// images, so each with an allocation of its own would run out; NVIDIA states no limit).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (`DS_GPU_COMPAT` takes AMD's or Intel's limit as given.)
    *ON.get_or_init(|| card_size() >= BIG_CARD || ctx().limits.max_memory_allocation_count < 1 << 20 || super::vk::gpu_compat().is_some())
}

/// The card's video memory as these choices see it (`vk::card_size`: under `DS_SIM_VRAM_MIB` the
/// smaller card it stands for). Until 2026-11-22 the 7 GB tours kept this 24 GB card's slabs,
/// which a card under 16 GB never uses: evicted images left holes there (679 MiB of 2,816 in one
/// tour) that a real small card gives back.
fn card_size() -> u64 {
    super::vk::card_size()
}

/// A slab's size: a 64th of the video memory, 64-256 MiB.
fn slab_size() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| (card_size() / 64).clamp(64 << 20, 256 << 20) & !((1 << 20) - 1))
}

fn allocate(ty: u32, size: u64) -> Result<ash::vk::DeviceMemory, vk::Result> {
    // (The refusal window after a failure and `DS_SIM_VRAM_MIB`: `Ctx::refuse_alloc`.)
    // (And past this process's budget, `Ctx::past_budget`: the images then go to system memory
    // rather than overcommitting the card; issue #27.)
    if ctx().refuse_alloc(ty, size) || ctx().past_budget(ty, size) {
        return Err(super::vk::SIM_OOM);
    }
    let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
    let t0 = std::time::Instant::now();
    let r = unsafe { crate::gpu::vk::timed_alloc(&ctx().device, &ai) };
    match r {
        Ok(m) => super::vk::track_mem(m, Some("image slabs"), std::panic::Location::caller(), size, ctx().is_local(ty)),
        Err(_) => ctx().note_alloc_fail(ty, size),
    }
    super::vk::note_alloc("an image slab", size, t0);
    r
}

/// The largest image that takes a slab's free room when video memory has no other for it, bytes
/// (one of up to `largest` always goes to a slab).
fn largest_in_hole(slab: u64) -> u64 {
    slab / 4 * 3
}

/// Images too large for a slab of their own accord that took a slab's free room (`hole`), bytes.
static HOLES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A slab's free room for an image too large to go to one otherwise, video memory having no other:
/// it costs no new memory. The slab kept ahead (`State::spare`) counts: another is asked for in its
/// place once there is room (`refill_spare`). A 3840x2160 target of four bytes a texel asks
/// for 32 MiB, and an eighth of a 16 GB card's 254 MiB slabs is 31.75: with 234 MiB free in one
/// piece it went to system memory, 2.6 ms of GPU time a frame more in Galactic Racer (2026-12-22).
fn hole(req: &vk::MemoryRequirements, requires_own: bool) -> Option<Mem> {
    if !on() || requires_own || req.size > largest_in_hole(slab_size()) {
        return None;
    }
    let ty = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let (i, memory, at) = {
        let mut g = STATE.lock();
        match carve_in(&mut g.slabs, ty, req.size, req.alignment.max(1)) {
            Some(f) => f,
            None => from_spare(&mut g, ty, slab_size(), req.size)?,
        }
    };
    HOLES[0].fetch_add(1, Relaxed);
    HOLES[1].fetch_add(req.size, Relaxed);
    Some(placed(i, memory, at, req.size))
}

/// Memory of its own, as images had before slabs; when video memory fails a slab's free room
/// (`hole`; none for an image the driver requires one of its own for), then system memory (`system`).
fn own(req: vk::MemoryRequirements, requires_own: bool) -> Result<Mem, String> {
    let t0 = std::time::Instant::now();
    if let Some(m) = take_kept(&req) {
        STATS[2].fetch_add(1, Relaxed);
        STATS[3].fetch_add(m.size, Relaxed);
        return Ok(m);
    }
    // (Past this process's budget: system memory at once, `Ctx::past_budget`; issue #27.)
    if let Some(ty) = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        if ctx().past_budget(ty, req.size) && super::images::past_budget_to_system() {
            if let Some(m) = hole(&req, requires_own) {
                return Ok(m);
            }
            let m = system(req);
            // (No room there either: the last of video memory rather than an image not made. Not
            // through `Ctx::refuse_alloc`: the request past the budget has just opened its window,
            // which refused every one of these, 768 bytes too.)
            if let Some(m) = m {
                return Ok(m);
            }
            let r = in_floor(ty, req.size);
            if let Ok(m) = &r {
                STATS[9].fetch_add(1, Relaxed);
                STATS[10].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                STATS[2].fetch_add(1, Relaxed);
                STATS[3].fetch_add(m.size, Relaxed);
            }
            return r;
        }
    }
    let memory = match ctx().alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        Ok(m) => m,
        Err(e) => return hole(&req, requires_own).or_else(|| system(req)).ok_or(e),
    };
    STATS[9].fetch_add(1, Relaxed);
    STATS[10].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    STATS[2].fetch_add(1, Relaxed);
    STATS[3].fetch_add(req.size, Relaxed);
    let ty = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap_or(NO_TYPE);
    Ok(Mem { memory, offset: 0, size: req.size, slab: OWN, ty })
}

/// [images made out of video memory's floor, their bytes, refused there].
static IN_FLOOR: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Memory of `size` bytes for an image out of video memory's floor (`vk::fits_in_floor`), the two
/// heaps read anew. A failure of the driver itself refuses these for a second.
fn in_floor(ty: u32, size: u64) -> Result<Mem, String> {
    static FAILED: AtomicU64 = AtomicU64::new(0);
    let refused = |why: &str| {
        IN_FLOOR[2].fetch_add(1, Relaxed);
        Err(format!("vkAllocateMemory({size}): {} (refused: {why})", super::vk::SIM_OOM))
    };
    let failed = FAILED.load(Relaxed);
    if failed != 0 && clock_ms() < failed + 1000 {
        return refused("the driver had no video memory moments ago");
    }
    // (The heaps read anew every 20 ms, as `Ctx::past_budget` does; what went out since counts.)
    static READ: AtomicU64 = AtomicU64::new(0);
    static SINCE: AtomicU64 = AtomicU64::new(0);
    let now = clock_ms();
    if now >= READ.load(Relaxed) + 20 {
        READ.store(now, Relaxed);
        SINCE.store(0, Relaxed);
        ctx().device_budget();
    }
    let asked = SINCE.fetch_add(size, Relaxed) + size;
    if ctx().sim_alloc_fails(ty, size) || !super::vk::fits_in_floor(asked) {
        SINCE.fetch_sub(size.min(SINCE.load(Relaxed)), Relaxed);
        return refused("past this process's video memory budget and its floor");
    }
    let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
    match unsafe { crate::gpu::vk::timed_alloc(&ctx().device, &ai) } {
        Ok(memory) => {
            super::vk::track_mem(memory, Some("images in video memory's floor"), std::panic::Location::caller(), size, ctx().is_local(ty));
            IN_FLOOR[0].fetch_add(1, Relaxed);
            IN_FLOOR[1].fetch_add(size, Relaxed);
            Ok(Mem { memory, offset: 0, size, slab: OWN, ty })
        }
        Err(e) => {
            FAILED.store(clock_ms(), Relaxed);
            ctx().note_alloc_fail(ty, size);
            Err(format!("vkAllocateMemory({size}): {e}"))
        }
    }
}

/// An image's memory in system memory, video memory being full (`vk::SYSTEM_STATS`): slower for
/// the GPU to read and write, where an image not made leaves its draws out or wrong.
fn system(req: vk::MemoryRequirements) -> Option<Mem> {
    let (memory, ty) = ctx().system_alloc(req.memory_type_bits, req.size, false)?;
    if super::vk::SYSTEM_STATS[1].fetch_add(1, Relaxed) == 0 {
        crate::warn!("images: video memory full or under pressure: images go to system memory (memory type {ty}, the image's type bits {:#x}) while it lasts, slower to draw from than video memory", req.memory_type_bits);
    }
    let now = super::vk::SYSTEM_STATS[0].fetch_add(req.size, Relaxed) + req.size;
    super::vk::SYSTEM_PEAK.fetch_max(now, Relaxed);
    super::vk::SYSTEM_COUNT.fetch_add(1, Relaxed);
    Some(Mem { memory, offset: 0, size: req.size, slab: SYS, ty: NO_TYPE })
}

/// The largest image a slab takes, bytes (None: no slabs).
pub fn largest() -> Option<u64> {
    on().then(|| slab_size() / 8)
}

/// Memory for an image with requirements `req` (bound at `offset` of `memory`); with
/// `system_first` system memory before video memory (`system`: a texture while video memory is
/// under pressure).
pub fn alloc(req: vk::MemoryRequirements, requires_own: bool, prefers_own: bool, system_first: bool) -> Result<Mem, String> {
    if requires_own {
        DEDICATED[0].fetch_add(1, Relaxed);
    }
    if prefers_own {
        DEDICATED[1].fetch_add(1, Relaxed);
    }
    // (With slabs, a slab's free room costs no new memory: taken before system memory, below.)
    let slabbed = on() && !requires_own && req.size <= slab_size() / 8;
    if system_first && !slabbed {
        if let Some(m) = hole(&req, requires_own).or_else(|| system(req)) {
            return Ok(m);
        }
    }
    if !on() || requires_own {
        return own(req, requires_own);
    }
    let size = slab_size();
    if req.size > size / 8 {
        return own(req, requires_own);
    }
    let Some(ty) = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else { return own(req, requires_own) };
    let align = req.alignment.max(1);
    let mut g = STATE.lock();
    // In the first slab with room (first fit). (Also while no new slab is to be had, `failing`:
    // until 2026-12-19 the slabs there are were not looked at then, for 10 s after each failure, so
    // with the card full the room of evicted textures went to nobody. GTA VI's world turned black,
    // 10.8 million refusals with up to 3.6 GB free in its slabs, and came back once it was paused.)
    let found = carve_in(&mut g.slabs, ty, req.size, align);
    if let Some((i, memory, at)) = found {
        drop(g);
        return Ok(placed(i, memory, at, req.size));
    }
    if g.failing() {
        drop(g);
        return own(req, requires_own);
    }
    // (A texture under pressure: system memory before a new slab.)
    if system_first {
        drop(g);
        if let Some(m) = system(req) {
            return Ok(m);
        }
        g = STATE.lock();
    }
    // A new slab: the spare, else one allocated here.
    let memory = match g.spare.iter().position(|s| s.0 == ty) {
        Some(i) => g.spare.swap_remove(i).1,
        None => {
            drop(g);
            let t0 = std::time::Instant::now();
            let r = allocate(ty, size);
            let ns = t0.elapsed().as_nanos() as u64;
            STATS[5].fetch_add(1, Relaxed);
            STATS[6].fetch_add(ns, Relaxed);
            super::hitch::note_since(super::hitch::Kind::Upload, t0, || format!("image slab allocation ({} MiB, no spare)", size >> 20));
            g = STATE.lock();
            match r {
                Ok(m) => m,
                Err(e) => {
                    // Out of video memory for a slab: images get memory of
                    // their own for a while (`RETRY_MS`; as before slabs).
                    if g.failed == 0 {
                        crate::warn!("images: a {} MiB slab of video memory failed ({e}): images get memory of their own for {} s after each such failure", size >> 20, RETRY_MS / 1000);
                    }
                    g.failed = clock_ms();
                    drop(g);
                    return own(req, requires_own);
                }
            }
        }
    };
    STATS[4].fetch_add(1, Relaxed);
    let (i, at) = add_slab(&mut g, memory, ty, size, req.size);
    want_spare(&mut g, ty);
    drop(g);
    Ok(placed(i, memory, at, req.size))
}

/// A slab of `size` bytes put to use for an image of `first` bytes, no more than it holds: (its
/// number, where the image is).
fn add_slab(g: &mut State, memory: ash::vk::DeviceMemory, ty: u32, size: u64, first: u64) -> (usize, u64) {
    let mut s = Slab { memory, ty, size, used: 0, free: vec![(0, size)] };
    let at = s.carve(first, 1).expect("the image fits an empty slab");
    let i = match g.slabs.iter().position(Option::is_none) {
        Some(i) => {
            g.slabs[i] = Some(s);
            i
        }
        None => {
            g.slabs.push(Some(s));
            g.slabs.len() - 1
        }
    };
    (i, at)
}

/// The memory type whose spare slab an image without other video memory took (`from_spare`), + 1,
/// until another is asked for or an emptied slab takes its place; 0: none.
static SPARE_OWED: AtomicU64 = AtomicU64::new(0);
/// [spare slabs taken so, others asked for in their place].
static SPARES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether there is room for a spare slab of `slab` bytes again: no pressure, and as much left
/// beside it.
fn spare_fits(pressure: bool, used: u64, budget: u64, slab: u64) -> bool {
    !pressure && used.saturating_add(2 * slab) <= budget
}

/// Has the helper make another spare slab for one an image took, once there is room: without it
/// the next slab is made by the thread that needs one, in the middle of a frame. `used` of
/// `budget` bytes of video memory (each check of the image cache, `images::maybe_evict`).
pub fn refill_spare(pressure: bool, used: u64, budget: u64) {
    let owed = SPARE_OWED.load(Relaxed);
    if owed == 0 || !spare_fits(pressure, used, budget, slab_size()) {
        return;
    }
    let ty = (owed - 1) as u32;
    let mut g = STATE.lock();
    if g.failing() {
        return;
    }
    SPARE_OWED.store(0, Relaxed);
    if !g.spare.iter().any(|s| s.0 == ty) {
        SPARES[1].fetch_add(1, Relaxed);
        want_spare(&mut g, ty);
    }
}

/// Room for `first` bytes in the slab kept ahead of memory type `ty`, put to use (`carve_in`'s
/// answer).
fn from_spare(g: &mut State, ty: u32, size: u64, first: u64) -> Option<(usize, ash::vk::DeviceMemory, u64)> {
    let k = g.spare.iter().position(|s| s.0 == ty)?;
    let memory = g.spare.swap_remove(k).1;
    STATS[4].fetch_add(1, Relaxed);
    SPARES[0].fetch_add(1, Relaxed);
    SPARE_OWED.store(ty as u64 + 1, Relaxed);
    let (i, at) = add_slab(g, memory, ty, size, first);
    Some((i, memory, at))
}

/// Room for `size` bytes in the first of `slabs` of memory type `ty` that has it: (its number, its
/// memory, where).
fn carve_in(slabs: &mut [Option<Slab>], ty: u32, size: u64, align: u64) -> Option<(usize, ash::vk::DeviceMemory, u64)> {
    slabs.iter_mut().enumerate().find_map(|(i, s)| {
        let s = s.as_mut().filter(|s| s.ty == ty)?;
        s.carve(size, align).map(|at| (i, s.memory, at))
    })
}

/// Whether some slab has `size` bytes free in one piece, or that much was kept of a freed image
/// (`KEPT`): an image of about that size costs no new video memory, whatever was refused moments
/// ago.
pub fn has_room(size: u64) -> bool {
    let slab = on() && size <= largest_in_hole(slab_size()) && {
        let g = STATE.lock();
        // (Of the type images are given, `Ctx::memory_type`, whatever types this one could have:
        // the driver's answer is not known before the image is made.)
        let ty = ctx().memory_type(u32::MAX, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        g.spare.iter().any(|s| Some(s.0) == ty) || g.slabs.iter().flatten().any(|s| s.free.iter().any(|&(_, n)| n >= size))
    };
    slab || keeping() && KEPT.lock().iter().any(|k| k.size >= size)
}

fn placed(i: usize, memory: ash::vk::DeviceMemory, at: u64, size: u64) -> Mem {
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(size, Relaxed);
    Mem { memory, offset: at, size, slab: i as u32, ty: NO_TYPE }
}

/// Asks the helper for a spare slab of memory type `ty` (none yet).
fn want_spare(g: &mut State, ty: u32) {
    if g.spare.iter().any(|s| s.0 == ty) || g.wanted.contains(&ty) {
        return;
    }
    g.wanted.push(ty);
    if !g.helper {
        g.helper = true;
        std::thread::Builder::new().name("image-slabs".into()).spawn(helper).ok();
    }
    WAKE.notify_one();
}

fn helper() {
    let mut g = STATE.lock();
    loop {
        while g.wanted.is_empty() {
            WAKE.wait(&mut g);
        }
        let ty = g.wanted.remove(0);
        if g.spare.iter().any(|s| s.0 == ty) {
            continue;
        }
        drop(g);
        let t0 = std::time::Instant::now();
        let r = allocate(ty, slab_size());
        STATS[7].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        g = STATE.lock();
        match r {
            Ok(m) => g.spare.push((ty, m)),
            Err(e) => {
                if g.failed == 0 {
                    crate::warn!("images: a spare {} MiB slab of video memory failed ({e})", slab_size() >> 20);
                }
            }
        }
    }
}

/// Frees an image's memory (its batches are done).
pub fn free(m: Mem) {
    if m.slab == SYS {
        unsafe { ctx().device.free_tracked(m.memory, None) };
        super::vk::SYSTEM_STATS[0].fetch_sub(m.size, Relaxed);
        super::vk::SYSTEM_COUNT.fetch_sub(1, Relaxed);
        return;
    }
    if m.slab == OWN {
        if !keep(&m) {
            unsafe { ctx().device.free_tracked(m.memory, None) };
        }
        STATS[2].fetch_sub(1, Relaxed);
        STATS[3].fetch_sub(m.size, Relaxed);
        return;
    }
    STATS[0].fetch_sub(1, Relaxed);
    STATS[1].fetch_sub(m.size, Relaxed);
    let mut g = STATE.lock();
    let Some(s) = g.slabs.get_mut(m.slab as usize).and_then(|s| s.as_mut()) else { return };
    s.release(m.offset, m.size);
    if s.used > 0 {
        return;
    }
    // Empty: the spare of its type if there is none, else freed.
    let s = g.slabs[m.slab as usize].take().unwrap();
    if !g.spare.iter().any(|x| x.0 == s.ty) {
        g.spare.push((s.ty, s.memory));
        return;
    }
    drop(g);
    unsafe { ctx().device.free_tracked(s.memory, None) };
    STATS[8].fetch_add(1, Relaxed);
}

/// Video memory images hold now, bytes: their slabs (used or not, spares too) and their
/// allocations of their own (`images::over_budget_line`).
pub fn held_bytes() -> Option<u64> {
    let own = STATS[3].load(Relaxed);
    // (Not waited for: the reaper asks, which must not stand behind an allocation.)
    let g = STATE.try_lock()?;
    Some(own + kept_bytes() + g.slabs.iter().flatten().map(|s| s.size).sum::<u64>() + g.spare.len() as u64 * slab_size())
}

/// Video memory the slabs hold but no image uses (free ranges and spares), bytes: memory that
/// new images take without an allocation (`images::maybe_evict` counts it as free).
pub fn idle_bytes() -> u64 {
    if !on() {
        return 0;
    }
    let g = STATE.lock();
    let holes: u64 = g.slabs.iter().flatten().map(|s| s.size - s.used).sum();
    holes + g.spare.len() as u64 * slab_size() + kept_bytes()
}

/// Status line part.
pub fn status() -> String {
    let st: Vec<u64> = STATS.iter().map(|c| c.load(Relaxed)).collect();
    if !on() {
        return format!("image memory: no slabs (a device-local heap under 16 GiB, no allocation limit), {} images with their own ({} MiB; {} allocations, {} ms)", st[2], st[3] >> 20, st[9], st[10] / 1_000_000);
    }
    let g = STATE.lock();
    let slabs: Vec<&Slab> = g.slabs.iter().flatten().collect();
    let bytes: u64 = slabs.iter().map(|s| s.size).sum();
    let used: u64 = slabs.iter().map(|s| s.used).sum();
    let hole = slabs.iter().flat_map(|s| s.free.iter().map(|f| f.1)).max().unwrap_or(0);
    format!(
        "image memory: {} images in {} slabs of {} MiB ({} MiB, {} MiB of it used, largest hole {} MiB; {} spare), {} with their own ({} MiB; {} MiB kept of freed ones, {} images took such memory ({} MiB), {} given back); slabs made {} ({} on the thread that needed one, {} ms; the helper's {} ms), freed {}; allocations of their own {} ({} ms); the driver required one of their own for {} images, preferred it for {}; out of video memory's floor: [images, bytes, refused] {:?}; larger ones in slabs' free room, video memory having no other: {} ({} MiB); spare slabs taken so {}, asked for again {}",
        st[0],
        slabs.len(),
        slab_size() >> 20,
        bytes >> 20,
        used >> 20,
        hole >> 20,
        g.spare.len(),
        st[2],
        st[3] >> 20,
        kept_bytes() >> 20,
        KEPT_STATS[0].load(Relaxed),
        KEPT_STATS[1].load(Relaxed) >> 20,
        KEPT_STATS[2].load(Relaxed),
        st[4],
        st[5],
        st[6] / 1_000_000,
        st[7] / 1_000_000,
        st[8],
        st[9],
        st[10] / 1_000_000,
        DEDICATED[0].load(Relaxed),
        DEDICATED[1].load(Relaxed),
        IN_FLOOR.each_ref().map(|c| c.load(Relaxed)),
        HOLES[0].load(Relaxed),
        HOLES[1].load(Relaxed) >> 20,
        SPARES[0].load(Relaxed),
        SPARES[1].load(Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Room freed in a slab is found again whether or not a new slab can be had: the first slab of
    /// the right memory type with a hole large enough.
    #[test]
    fn freed_room_is_taken_again() {
        let mut slabs = [Some(slab(1 << 20)), None, Some(slab(1 << 20))];
        let first = slabs[0].as_mut().unwrap();
        first.carve(1 << 20, 1).unwrap();
        slabs[2].as_mut().unwrap().carve(1 << 20, 1).unwrap();
        assert!(carve_in(&mut slabs, 0, 4096, 256).is_none());
        slabs[2].as_mut().unwrap().release(8192, 4096);
        assert!(carve_in(&mut slabs, 1, 4096, 256).is_none(), "another memory type");
        assert_eq!(carve_in(&mut slabs, 0, 4096, 256).map(|f| (f.0, f.2)), Some((2, 8192)));
        assert!(carve_in(&mut slabs, 0, 4096, 256).is_none());
    }

    /// A 3840x2160 target of four bytes a texel (32 MiB) is past an eighth of a 16 GB card's slab
    /// (254 MiB), and still fits the free room of one when video memory has no other.
    #[test]
    fn a_4k_target_fits_a_hole() {
        let (size, target) = (254u64 << 20, 32u64 << 20);
        assert!(target > size / 8 && target <= largest_in_hole(size));
        assert!(size > largest_in_hole(size), "no image takes a slab whole");
        let mut slabs = [Some(slab(size))];
        slabs[0].as_mut().unwrap().carve(20 << 20, 1).unwrap();
        assert_eq!(carve_in(&mut slabs, 0, target, 1 << 16).map(|f| (f.0, f.2)), Some((0, 20 << 20)));
        slabs[0].as_mut().unwrap().release(20 << 20, target);
        assert_eq!(slabs[0].as_ref().unwrap().used, 20 << 20);
        slabs[0].as_mut().unwrap().carve(210 << 20, 1).unwrap();
        assert!(carve_in(&mut slabs, 0, target, 1 << 16).is_none(), "no hole that large");
    }

    /// The slab kept ahead is room too: four layers of a 3840x2160 image of four bytes a texel
    /// (over half a 254 MiB slab) went to system memory beside it.
    #[test]
    fn the_spare_slab_is_a_hole() {
        let (size, layers) = (254u64 << 20, 128u64 << 20);
        assert!(layers <= largest_in_hole(size));
        let mut g = State { slabs: vec![None], spare: vec![(3, ash::vk::DeviceMemory::default())], wanted: Vec::new(), helper: false, failed: 0 };
        assert!(from_spare(&mut g, 0, size, layers).is_none(), "another memory type");
        assert_eq!(from_spare(&mut g, 3, size, layers).map(|f| (f.0, f.2)), Some((0, 0)));
        assert!(g.spare.is_empty() && g.wanted.is_empty(), "no other asked for yet: the card is full");
        assert_eq!(SPARE_OWED.load(Relaxed), 4, "but once there is room");
        let budget = 14_325u64 << 20;
        assert!(!spare_fits(true, 12_000 << 20, budget, size), "under pressure");
        assert!(!spare_fits(false, 14_000 << 20, budget, size), "nearly full");
        assert!(spare_fits(false, 12_980 << 20, budget, size));
        assert_eq!(carve_in(&mut g.slabs, 3, 32 << 20, 1 << 16).map(|f| (f.0, f.2)), Some((0, layers)));
        assert!(from_spare(&mut g, 3, size, layers).is_none());
    }

    fn slab(size: u64) -> Slab {
        Slab { memory: ash::vk::DeviceMemory::default(), ty: 0, size, used: 0, free: vec![(0, size)] }
    }

    #[test]
    fn carve_and_release_merge() {
        let mut s = slab(1 << 20);
        let a = s.carve(1000, 256).unwrap();
        let b = s.carve(5000, 4096).unwrap();
        let c = s.carve(100, 1).unwrap();
        assert_eq!(a, 0);
        assert_eq!(b, 4096);
        assert!(c >= 1000 && c + 100 <= 4096, "the gap before b is used: {c}");
        assert_eq!(s.used, 6100);
        s.release(b, 5000);
        s.release(a, 1000);
        s.release(c, 100);
        assert_eq!(s.used, 0);
        assert_eq!(s.free, vec![(0, 1 << 20)]);
    }

    #[test]
    fn kept_memory_goes_to_the_closest_size() {
        let mib = |n: u64| n << 20;
        let kept = [(0, mib(128)), (0, mib(64)), (1, mib(33)), (0, mib(36))];
        let best = |bits, size| best_kept(kept.iter().copied(), bits, size);
        assert_eq!(best(0b11, mib(32)), Some(2));
        assert_eq!(best(0b01, mib(32)), Some(3), "a memory type the image cannot use");
        assert_eq!(best(0b01, mib(64)), Some(1));
        assert_eq!(best(0b01, mib(40)), None, "a quarter of its size wasted at most");
        assert_eq!(best(0b01, mib(129)), None);
    }

    #[test]
    fn kept_memory_goes_back_oldest_first() {
        let kept = [(10, 5_000), (20, 1_000), (30, 3_000)];
        assert_eq!(to_trim(&kept, 6_000, 0), [false, false, false]);
        assert_eq!(to_trim(&kept, 6_000, 15), [false, true, false]);
        assert_eq!(to_trim(&kept, 6_000, 21), [false, true, true]);
        assert_eq!(to_trim(&kept, 6_000, u64::MAX), [true, true, true]);
        assert_eq!(to_trim(&kept, 1_000 + KEEP_MS, 0), [false, true, false], "kept too long without a taker");
    }

    #[test]
    fn full_slab_refuses() {
        let mut s = slab(8192);
        assert_eq!(s.carve(8192, 4096), Some(0));
        assert_eq!(s.carve(1, 1), None);
        s.release(0, 8192);
        assert_eq!(s.carve(4096, 4096), Some(0));
        assert_eq!(s.carve(4096, 4096), Some(4096));
        assert_eq!(s.free, vec![]);
    }
}
