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
    /// The memory type of an allocation of its own (NO_TYPE: not known, or a slab's); in system
    /// memory the video memory type the image would have there (`takes`).
    ty: u32,
    /// Unique allocation identity for a dedicated export, zero for ordinary memory.
    export_id: u64,
    export_handle: vk::ExternalMemoryHandleTypeFlags,
    export_alignment: u64,
}

const OWN: u32 = u32::MAX;
const NO_TYPE: u32 = u32::MAX;
/// An allocation of its own in system memory (`vk::SYSTEM_STATS`: video memory was full).
const SYS: u32 = u32::MAX - 1;
/// From here on up to `SYS`: a range of a piece of system memory (`sysstock`), by its number.
const STOCK: u32 = 1 << 24;
/// No memory: an image without any (`Images::empty_placed`).
const NOTHING: u32 = u32::MAX - 2;

impl Mem {
    /// The memory of an image that has none.
    pub(super) fn nothing() -> Self {
        Self { memory: ash::vk::DeviceMemory::null(), offset: 0, size: 0, slab: NOTHING, ty: NO_TYPE, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 }
    }

    pub fn is_nothing(&self) -> bool {
        self.slab == NOTHING
    }

    #[cfg(test)]
    pub(super) fn test_empty() -> Self {
        Self { memory: ash::vk::DeviceMemory::null(), offset: 0, size: 0, slab: OWN, ty: NO_TYPE, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 }
    }

    /// Whether it is system memory (`SYS`), not video memory.
    pub fn in_system(&self) -> bool {
        self.slab == SYS || self.stock().is_some()
    }

    /// The piece of system memory it is a range of, if any (`sysstock`).
    fn stock(&self) -> Option<u32> {
        (self.slab >= STOCK && self.slab < NOTHING).then(|| self.slab - STOCK)
    }

    /// The slab it is a range of, if any.
    pub fn slab(&self) -> Option<u32> {
        (self.slab < STOCK).then_some(self.slab)
    }

    pub fn export_id(&self) -> Option<u64> {
        (self.export_id != 0).then_some(self.export_id)
    }

    pub fn export_handle(&self) -> vk::ExternalMemoryHandleTypeFlags { self.export_handle }

    pub fn export_alignment(&self) -> u64 { self.export_alignment }

    /// Its size, bytes.
    pub fn bytes(&self) -> u64 {
        self.size
    }
}

pub(super) struct Slab {
    pub(super) memory: ash::vk::DeviceMemory,
    pub(super) ty: u32,
    size: u64,
    pub(super) used: u64,
    /// Free ranges (offset, length) by offset, neighbours merged.
    free: Vec<(u64, u64)>,
    /// Made for textures (else for images the GPU writes): with `tune empty_slabs` the two are kept
    /// apart, as only textures can be moved out of a slab.
    texture: bool,
    /// Being emptied (`empty_one`): nothing new is put into it.
    leaving: bool,
    /// Not chosen to be emptied before this time (`clock_ms`): it could not be the last time.
    not_before: u64,
}

/// The alignment `has_room` counts on, a large image's: a piece with room for it only from an
/// address it cannot start at is none.
const IMAGE_ALIGN: u64 = 1 << 16;

impl Slab {
    /// An empty one of `size` bytes.
    pub(super) fn new(memory: ash::vk::DeviceMemory, ty: u32, size: u64, texture: bool) -> Self {
        Slab { memory, ty, size, used: 0, free: vec![(0, size)], texture, leaving: false, not_before: 0 }
    }

    /// Whether `carve` would find room.
    fn fits(&self, size: u64, align: u64) -> bool {
        self.free.iter().any(|&(o, n)| o.next_multiple_of(align) + size <= o + n)
    }

    /// First fit of `size` bytes aligned to `align`.
    pub(super) fn carve(&mut self, size: u64, align: u64) -> Option<u64> {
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

    /// Whether `carve` would find room.
    pub(super) fn has_room(&self, size: u64, align: u64) -> bool {
        self.free.iter().any(|&(o, n)| o.next_multiple_of(align) + size <= o + n)
    }

    pub(super) fn release(&mut self, at: u64, size: u64) {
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
    Some(Mem { memory: k.memory, offset: 0, size: k.size, slab: OWN, ty: k.ty, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 })
}

/// Keeps the memory of a freed image; false: the driver is to have it back.
fn keep(m: &Mem) -> bool {
    if m.slab != OWN || m.size < KEEP_FROM || m.ty == NO_TYPE || !keeping() {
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

/// What this thread makes image memory for (`limit`): a texture, or an image the GPU writes.
fn image_class() -> super::vk::limit::Class {
    if super::images::making_texture() { super::vk::limit::Class::Texture } else { super::vk::limit::Class::Frame }
}

fn allocate(ty: u32, size: u64) -> Result<ash::vk::DeviceMemory, super::vk::NoMemory> {
    // (The refusal window after a failure and `DS_SIM_VRAM_MIB`: `Ctx::refuse_alloc`.)
    // (And past this process's budget, `Ctx::past_budget`: the images then go to system memory
    // rather than overcommitting the card; issue #27.)
    let class = image_class();
    if ctx().refuse_alloc(ty, size, class) || ctx().past_budget(ty, size, class) {
        return Err(super::vk::NoMemory::Driver(super::vk::SIM_OOM));
    }
    let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
    let t0 = std::time::Instant::now();
    let r = unsafe { crate::gpu::vk::timed_alloc(&ctx().device, &ai, class) };
    match r {
        Ok(m) => super::vk::track_mem(m, Some("image slabs"), std::panic::Location::caller(), size, ctx().is_local(ty)),
        Err(e) => ctx().note_no_memory(ty, size, e),
    }
    super::vk::note_alloc("an image slab", size, t0);
    r
}

/// Memory of its own, as images had before slabs; system memory when video memory fails
/// (`system`; `alone`: the driver requires an allocation of its own).
fn own(req: vk::MemoryRequirements, alone: bool) -> Result<Mem, String> {
    let t0 = std::time::Instant::now();
    WANTED[class_of(req.size)][0].fetch_add(1, Relaxed);
    if let Some(m) = take_kept(&req) {
        STATS[2].fetch_add(1, Relaxed);
        STATS[3].fetch_add(m.size, Relaxed);
        return Ok(m);
    }
    // (Past this process's budget: system memory at once, `Ctx::past_budget`; issue #27. An image
    // that keeps video memory past it is not refused by the window its own question opened, nor
    // by another's request past the budget (2e2d4c97d): before, it went to system memory every
    // time and stayed there as long as it lived.)
    let keeps = !super::images::past_budget_to_system(req.size);
    let mut past = false;
    if let Some(ty) = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        if ctx().lacks_room(ty, req.size, image_class()) {
            WANTED[class_of(req.size)][1].fetch_add(1, Relaxed);
        }
        past = ctx().past_budget(ty, req.size, image_class());
        if past && !keeps {
            let m = system(req, alone);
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
    let memory = match ctx().alloc_as_keeping(req, vk::MemoryPropertyFlags::DEVICE_LOCAL, image_class(), keeps) {
        Ok(m) => {
            if past {
                KEPT_PAST[0].fetch_add(1, Relaxed);
                KEPT_PAST[1].fetch_add(req.size, Relaxed);
            }
            m
        }
        Err(e) => return system(req, alone).ok_or(e),
    };
    STATS[9].fetch_add(1, Relaxed);
    STATS[10].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    STATS[2].fetch_add(1, Relaxed);
    STATS[3].fetch_add(req.size, Relaxed);
    let ty = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap_or(NO_TYPE);
    Ok(Mem { memory, offset: 0, size: req.size, slab: OWN, ty, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 })
}

/// [images that kept video memory past this process's budget (`Ctx::alloc_as_keeping`), their bytes].
static KEPT_PAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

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
    if ctx().sim_alloc_fails(ty, size) || !super::vk::fits_in_floor(asked) && !super::vk::fits_the_limit(size) {
        SINCE.fetch_sub(size.min(SINCE.load(Relaxed)), Relaxed);
        return refused("past this process's video memory budget and its floor");
    }
    let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
    match unsafe { crate::gpu::vk::timed_alloc(&ctx().device, &ai, crate::gpu::vk::limit::Class::Frame) } {
        Ok(memory) => {
            super::vk::track_mem(memory, Some("images in video memory's floor"), std::panic::Location::caller(), size, ctx().is_local(ty));
            IN_FLOOR[0].fetch_add(1, Relaxed);
            IN_FLOOR[1].fetch_add(size, Relaxed);
            Ok(Mem { memory, offset: 0, size, slab: OWN, ty, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 })
        }
        Err(e) => {
            if e != super::vk::NoMemory::Limit {
                FAILED.store(clock_ms(), Relaxed);
            }
            ctx().note_no_memory(ty, size, e);
            Err(format!("vkAllocateMemory({size}): {e}"))
        }
    }
}

/// Dedicated DMA-BUF image backing. It must never enter the ordinary slab or kept-memory pools.
#[cfg(target_os = "linux")]
pub fn alloc_export(image: vk::Image, req: vk::MemoryRequirements, handle: vk::ExternalMemoryHandleTypeFlags) -> Result<Mem, String> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let c = ctx();
    let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no local export memory type")?;
    let class = image_class();
    if c.refuse_alloc(ty, req.size, class) || c.past_budget(ty, req.size, class) {
        return Err("export image allocation would exceed memory budget".into());
    }
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut export).push_next(&mut dedicated);
    let t0 = std::time::Instant::now();
    let memory = unsafe { super::vk::timed_alloc(&c.device, &ai, class) }.map_err(|e| {
        c.note_no_memory(ty, req.size, e);
        format!("export image allocation: {e}")
    })?;
    super::vk::track_mem(memory, Some("exportable image"), std::panic::Location::caller(), req.size, c.is_local(ty));
    super::vk::note_alloc("exportable image", req.size, t0);
    STATS[2].fetch_add(1, Relaxed);
    STATS[3].fetch_add(req.size, Relaxed);
    Ok(Mem { memory, offset: 0, size: req.size, slab: OWN, ty, export_id: NEXT_ID.fetch_add(1, Relaxed), export_handle: handle, export_alignment: req.alignment })
}

/// An image's memory in system memory, video memory being full (`vk::SYSTEM_STATS`): slower for
/// the GPU to read and write, where an image not made leaves its draws out or wrong.
/// Out of the stock where one is kept and has room (`sysstock`), unless it must be `alone`.
fn system(req: vk::MemoryRequirements, alone: bool) -> Option<Mem> {
    let wanted = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap_or(NO_TYPE);
    if let Some((i, memory, offset)) = if alone { None } else { super::sysstock::take(&req) } {
        super::vk::SYSTEM_STATS[1].fetch_add(1, Relaxed);
        super::precache::note_displaced(0, 0, 1);
        return Some(Mem { memory, offset, size: req.size, slab: STOCK + i, ty: wanted, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 });
    }
    let (memory, ty) = ctx().system_alloc(req.memory_type_bits, req.size, false)?;
    if super::vk::SYSTEM_STATS[1].fetch_add(1, Relaxed) == 0 {
        crate::warn!("images: video memory full or under pressure: images go to system memory (memory type {ty}, the image's type bits {:#x}) while it lasts, slower to draw from than video memory", req.memory_type_bits);
    }
    let now = super::vk::SYSTEM_STATS[0].fetch_add(req.size, Relaxed) + req.size;
    super::vk::SYSTEM_PEAK.fetch_max(now, Relaxed);
    super::vk::SYSTEM_COUNT.fetch_add(1, Relaxed);
    super::precache::note_displaced(0, 0, 1);
    Some(Mem { memory, offset: 0, size: req.size, slab: SYS, ty: wanted, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 })
}

/// Memory for an image that is to leave video memory: `alloc` with `system_first` still takes a
/// slab's free room first.
pub fn system_only(req: vk::MemoryRequirements, requires_own: bool) -> Result<Mem, String> {
    if !requires_own && super::sysstock::put_off(&req) {
        return Err("no system memory in stock now".into());
    }
    system(req, requires_own).ok_or_else(|| format!("no system memory for {} KiB", req.size >> 10))
}

/// The largest image a slab takes, bytes (None: no slabs).
pub fn largest() -> Option<u64> {
    on().then(|| slab_size() / 8)
}

/// Memory for an image with requirements `req` (bound at `offset` of `memory`); with
/// `system_first` system memory before video memory (`system`: a texture while video memory is
/// under pressure).
/// `texture`: an image only uploads are expected to write (`Slab::texture`).
pub fn alloc(req: vk::MemoryRequirements, requires_own: bool, prefers_own: bool, system_first: bool, texture: bool) -> Result<Mem, String> {
    if requires_own {
        DEDICATED[0].fetch_add(1, Relaxed);
    }
    if prefers_own {
        DEDICATED[1].fetch_add(1, Relaxed);
    }
    // (With slabs, a slab's free room costs no new memory: taken before system memory, below.)
    let slabbed = on() && !requires_own && req.size <= slab_size() / 8;
    // (A larger image too, where it would have no video memory of its own: `in_a_hole`.)
    if on() && !requires_own && !slabbed {
        let ty = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        if system_first || ty.is_some_and(|ty| ctx().lacks_room(ty, req.size, image_class())) {
            if let Some(m) = take_kept(&req).inspect(|m| {
                STATS[2].fetch_add(1, Relaxed);
                STATS[3].fetch_add(m.size, Relaxed);
            }).or_else(|| in_a_hole(&req, texture)) {
                return Ok(m);
            }
        }
    }
    if system_first && !slabbed {
        if let Some(m) = system(req, requires_own) {
            return Ok(m);
        }
    }
    if !on() || requires_own {
        return own(req, requires_own);
    }
    let size = slab_size();
    if req.size > size / 8 {
        return own(req, false);
    }
    let Some(ty) = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else { return own(req, false) };
    let align = req.alignment.max(1);
    let mut g = STATE.lock();
    // In the first slab with room (first fit). (Also while no new slab is to be had, `failing`:
    // until 2026-12-19 the slabs there are were not looked at then, for 10 s after each failure, so
    // with the card full the room of evicted textures went to nobody. GTA VI's world turned black,
    // 10.8 million refusals with up to 3.6 GB free in its slabs, and came back once it was paused.)
    // (Images the GPU writes only go among textures where no new slab is to be had.)
    let apart = super::tune::empty_slabs() != 0;
    let failing = g.failing();
    let found = carve_apart(&mut g.slabs, ty, req.size, align, texture, !apart || texture || failing);
    if let Some((i, memory, at)) = found {
        drop(g);
        return Ok(placed(i, memory, at, req.size));
    }
    if failing {
        drop(g);
        return own(req, false);
    }
    // (A texture under pressure: system memory before a new slab.)
    if system_first {
        drop(g);
        if let Some(m) = system(req, false) {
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
                    let found = carve_in(&mut g.slabs, ty, req.size, align, None);
                    drop(g);
                    return found.map_or_else(|| own(req, false), |(i, memory, at)| Ok(placed(i, memory, at, req.size)));
                }
            }
        }
    };
    STATS[4].fetch_add(1, Relaxed);
    let mut s = Slab::new(memory, ty, size, texture);
    let at = s.carve(req.size, align).expect("an image an eighth of a slab fits an empty one");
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
    want_spare(&mut g, ty);
    drop(g);
    Ok(placed(i, memory, at, req.size))
}

/// Room for `size` bytes in the first of `slabs` of memory type `ty` that has it and is not being
/// emptied, with `texture` only in those for textures or only in the others: (its number, its
/// memory, where).
fn carve_in(slabs: &mut [Option<Slab>], ty: u32, size: u64, align: u64, texture: Option<bool>) -> Option<(usize, ash::vk::DeviceMemory, u64)> {
    slabs.iter_mut().enumerate().find_map(|(i, s)| {
        let s = s.as_mut().filter(|s| s.ty == ty && !s.leaving && texture.is_none_or(|t| t == s.texture))?;
        s.carve(size, align).map(|at| (i, s.memory, at))
    })
}

/// `carve_in` among the slabs of the image's own kind first (`tune empty_slabs`), then with
/// `anywhere` in all of them.
fn carve_apart(slabs: &mut [Option<Slab>], ty: u32, size: u64, align: u64, texture: bool, anywhere: bool) -> Option<(usize, ash::vk::DeviceMemory, u64)> {
    let own = if super::tune::empty_slabs() != 0 { carve_in(slabs, ty, size, align, Some(texture)) } else { None };
    own.or_else(|| anywhere.then(|| carve_in(slabs, ty, size, align, None)).flatten())
}

/// Memory for a texture that changes its place: free room of a slab not being emptied, a slab with
/// images the GPU writes first (it stays in any case), else none.
pub fn free_room_only(req: vk::MemoryRequirements) -> Result<Mem, String> {
    let ty = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no video memory type")?;
    let align = req.alignment.max(1);
    let mut g = STATE.lock();
    let found = carve_in(&mut g.slabs, ty, req.size, align, Some(false)).or_else(|| carve_in(&mut g.slabs, ty, req.size, align, Some(true)));
    drop(g);
    let (i, memory, at) = found.ok_or("no free room in the slabs")?;
    Ok(placed(i, memory, at, req.size))
}

/// Free pieces smaller than this do not count as room for the images of a slab to be emptied.
const PIECE: u64 = 1 << 20;
/// How long a slab that could not be emptied is left alone.
const STAYS_MS: u64 = 10_000;
/// `tune empty_slabs`: [slabs chosen, given back to the driver, left as they were].
static EMPTIED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The free room of `slabs` of memory type `ty`, those being emptied not counted.
fn free_room(slabs: &[Option<Slab>], ty: u32) -> u64 {
    slabs.iter().flatten().filter(|s| s.ty == ty && !s.leaving).flat_map(|s| &s.free).filter(|f| f.1 >= PIECE).map(|f| f.1).sum()
}

/// The slab to empty: the one with the least in it, all of that movable (`movable`: bytes by slab),
/// if the others' free room takes it and half a slab stays free for new images. One at a time.
fn to_empty(slabs: &[Option<Slab>], movable: &std::collections::HashMap<u32, u64>, now: u64) -> Option<usize> {
    if slabs.iter().flatten().any(|s| s.leaving) {
        return None;
    }
    let can = |i: usize, s: &Slab| {
        let its: u64 = s.free.iter().filter(|f| f.1 >= PIECE).map(|f| f.1).sum();
        s.used > 0 && now >= s.not_before && movable.get(&(i as u32)) == Some(&s.used) && free_room(slabs, s.ty) - its >= s.used + s.size / 2
    };
    slabs.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| can(i, s)).map(|s| (s.used, i))).min().map(|x| x.1)
}

/// Whether the slabs' free room is worth a slab and a half, none being emptied now.
pub fn worth_emptying() -> bool {
    if !on() {
        return false;
    }
    let g = STATE.lock();
    !g.slabs.iter().flatten().any(|s| s.leaving) && g.slabs.iter().flatten().any(|s| free_room(&g.slabs, s.ty) >= s.size + s.size / 2)
}

/// Chooses the slab to empty (`to_empty`); once the last image is out of it, it goes back to the
/// driver (`free`).
pub fn empty_one(movable: &std::collections::HashMap<u32, u64>) -> Option<u32> {
    let mut g = STATE.lock();
    let i = to_empty(&g.slabs, movable, clock_ms())?;
    g.slabs[i].as_mut()?.leaving = true;
    EMPTIED[0].fetch_add(1, Relaxed);
    Some(i as u32)
}

/// Slab `i` could not be emptied: images are put into it again, and it is not chosen for a while.
pub fn stays(i: u32) {
    if let Some(s) = STATE.lock().slabs.get_mut(i as usize).and_then(|s| s.as_mut()).filter(|s| s.leaving) {
        s.leaving = false;
        s.not_before = clock_ms() + STAYS_MS;
        EMPTIED[2].fetch_add(1, Relaxed);
    }
}

/// Status line part: what `tune empty_slabs` did, and the slabs of each kind.
pub fn emptied_line() -> String {
    let n = |i: usize| EMPTIED[i].load(Relaxed);
    let g = STATE.lock();
    let kind = |t: bool| g.slabs.iter().flatten().filter(|s| s.texture == t).fold((0, 0), |a, s| (a.0 + 1, a.1 + s.size - s.used));
    let (t, w) = (kind(true), kind(false));
    format!("slabs for textures {} ({} MiB free), for images the GPU writes {} ({} MiB free); chosen to be emptied {}, given back to the driver {}, left as they were {}", t.0, t.1 >> 20, w.0, w.1 >> 20, n(0), n(1), n(2))
}

/// Whether some slab of memory type `ty` (None: not known yet, any) has `size` bytes free in one
/// piece, or that much was kept of a freed image (`KEPT`): an image of about that size costs no new video memory, whatever was refused moments
/// ago. (Also one over an eighth of a slab: `in_a_hole`.)
pub fn has_room(ty: Option<u32>, size: u64) -> bool {
    on() && room_in(&STATE.lock().slabs, ty, size) || keeping() && KEPT.lock().iter().any(|k| ty.is_none_or(|ty| ty == k.ty) && k.size >= size)
}

/// Whether `carve_in` would find room for a large image of memory type `ty` (None: of any).
fn room_in(slabs: &[Option<Slab>], ty: Option<u32>, size: u64) -> bool {
    slabs.iter().flatten().any(|s| !s.leaving && ty.is_none_or(|ty| ty == s.ty) && s.fits(size, IMAGE_ALIGN))
}

/// Whether an image of `size` bytes and memory type `ty` gets video memory now: free room in the slabs or kept memory
/// that takes it whole, or new memory within this process's budget. The one answer for whoever
/// asks before making or moving an image. (Until 2026-12-25 the moves back from system memory took
/// all the slabs' free room as room for any image, and the budget's check none of it: with 4.8 GB
/// in holes of at most 98 MiB images over 32 MiB were asked for again every few seconds, refused
/// each time, and each refusal held the images' cache under pressure for seconds.)
pub fn takes(ty: u32, size: u64, class: super::vk::limit::Class) -> bool {
    has_room(Some(ty), size) || !ctx().budget_lacks(size, class)
}

/// The largest request the budget refused since the last that was answered (`refusal_answered`).
static REFUSED: Mutex<Option<(u32, u64, super::vk::limit::Class)>> = Mutex::new(None);

pub fn note_refused(ty: u32, size: u64, class: super::vk::limit::Class) {
    let mut g = REFUSED.lock();
    if g.is_none_or(|(_, n, _)| n < size) {
        *g = Some((ty, size, class));
    }
}

impl Mem {
    /// Whether a slab has room for this image in system memory: video memory held already
    /// (`free_room_only` takes it).
    pub fn fits_free_room(&self, size: u64) -> bool {
        on() && room_in(&STATE.lock().slabs, Some(self.ty), size)
    }

    /// Whether an image in system memory would get video memory now (`takes`).
    pub fn fits_video(&self, size: u64, class: super::vk::limit::Class) -> bool {
        takes(self.ty, size, class)
    }
}

/// Whether what the budget refused lately would be granted now (`takes`): nothing has to be freed
/// for it any more. False where the driver itself refused, or nothing is known.
pub fn refusal_answered() -> bool {
    let Some((ty, size, class)) = *REFUSED.lock() else { return false };
    let answered = !super::vk::driver_failed_lately() && takes(ty, size, class);
    if answered {
        *REFUSED.lock() = None;
    }
    answered
}

/// A slab's free room for an image over an eighth of a slab, which has memory of its own while the
/// budget has room for that: asked for where it has none. (Such an image parts a slab for long;
/// system memory costs it more each frame.)
fn in_a_hole(req: &vk::MemoryRequirements, texture: bool) -> Option<Mem> {
    let ty = ctx().memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let (i, memory, at) = carve_apart(&mut STATE.lock().slabs, ty, req.size, req.alignment.max(1), texture, true)?;
    WANTED[class_of(req.size)][2].fetch_add(1, Relaxed);
    Some(placed(i, memory, at, req.size))
}

/// The size classes of the status line's figures: up to 1, 8, 32, 64, 128 MiB, and over.
const CLASSES: [u64; 5] = [1 << 20, 8 << 20, 32 << 20, 64 << 20, 128 << 20];

fn class_of(size: u64) -> usize {
    CLASSES.iter().position(|&c| size <= c).unwrap_or(CLASSES.len())
}

/// By size class: images that asked for memory of their own; those the budget had no room for;
/// images over an eighth of a slab that took a slab's free room instead (`in_a_hole`).
static WANTED: [[AtomicU64; 3]; 6] = [const { [const { AtomicU64::new(0) }; 3] }; 6];

/// The slabs' free ranges by size class (number, bytes), and the slabs by how full they are, in
/// quarters (number, bytes free in them).
fn holes_of<'a>(slabs: impl Iterator<Item = &'a Slab>) -> ([(u64, u64); 6], [(u64, u64); 4]) {
    let (mut holes, mut fill) = ([(0, 0); 6], [(0, 0); 4]);
    for s in slabs {
        for &(_, n) in &s.free {
            let h = &mut holes[class_of(n)];
            *h = (h.0 + 1, h.1 + n);
        }
        let f = &mut fill[(s.used * 4 / s.size.max(1)).min(3) as usize];
        *f = (f.0 + 1, f.1 + s.size - s.used);
    }
    (holes, fill)
}

/// Status line: what the slabs' free room looks like, and what was refused beside it.
pub fn holes_line() -> String {
    if !on() {
        return String::new();
    }
    let (holes, fill) = holes_of(STATE.lock().slabs.iter().flatten());
    let names = ["to 1 MiB", "to 8", "to 32", "to 64", "to 128", "over"];
    let h: Vec<String> = names.iter().zip(holes).map(|(n, (c, b))| format!("{n} {c} ({} MiB)", b >> 20)).collect();
    let f: Vec<String> = ["under 25 %", "to 50", "to 75", "over"].iter().zip(fill).map(|(n, (c, b))| format!("{n} {c} ({} MiB free)", b >> 20)).collect();
    let w: Vec<String> = names.iter().zip(&WANTED).map(|(n, c)| format!("{n} {}/{}/{}", c[0].load(Relaxed), c[1].load(Relaxed), c[2].load(Relaxed))).collect();
    format!(
        "      spare slabs while the card was nearly full: {} given back, {} not asked for; free room in the slabs by its pieces: {}; slabs by how full: {}; images by size, asked for memory of their own / past the budget / put into a slab's free room: {}\n",
        SPARE_BACK.load(Relaxed),
        SPARE_SKIPPED.load(Relaxed),
        h.join(", "),
        f.join(", "),
        w.join(", ")
    )
}

fn placed(i: usize, memory: ash::vk::DeviceMemory, at: u64, size: u64) -> Mem {
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(size, Relaxed);
    Mem { memory, offset: at, size, slab: i as u32, ty: NO_TYPE, export_id: 0, export_handle: vk::ExternalMemoryHandleTypeFlags::empty(), export_alignment: 0 }
}

/// Asks the helper for a spare slab of memory type `ty` (none yet).
fn want_spare(g: &mut State, ty: u32) {
    // (Not while the card is nearly full: `nearly_full` would only give it back.)
    if FULL.load(Relaxed) {
        SPARE_SKIPPED.fetch_add(1, Relaxed);
        return;
    }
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
            Ok(m) => {
                g.spare.push((ty, m));
                SPARE_AT.store(clock_ms(), Relaxed);
            }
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
    if m.is_nothing() {
        return;
    }
    if let Some(i) = m.stock() {
        super::sysstock::give(i, m.offset, m.size);
        return;
    }
    if m.slab == SYS {
        unsafe { ctx().device.free_tracked(m.memory, None) };
        super::vk::SYSTEM_STATS[0].fetch_sub(m.size, Relaxed);
        super::vk::SYSTEM_COUNT.fetch_sub(1, Relaxed);
        return;
    }
    if m.slab == OWN {
        if m.export_id != 0 || !keep(&m) {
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
    // Empty: the spare of its type if there is none, else freed. (One emptied on purpose is freed.)
    let s = g.slabs[m.slab as usize].take().unwrap();
    if s.leaving {
        EMPTIED[1].fetch_add(1, Relaxed);
    } else if !g.spare.iter().any(|x| x.0 == s.ty) {
        g.spare.push((s.ty, s.memory));
        SPARE_AT.store(clock_ms(), Relaxed);
        return;
    }
    drop(g);
    unsafe { ctx().device.free_tracked(s.memory, None) };
    STATS[8].fetch_add(1, Relaxed);
}

/// When a spare slab was last put by (`clock_ms`); the spare slabs given back to the driver.
static SPARE_AT: AtomicU64 = AtomicU64::new(0);
static SPARE_BACK: AtomicU64 = AtomicU64::new(0);
/// How long a spare slab stays while the card is nearly full.
const SPARE_MS: u64 = 4_000;

/// Whether the card was nearly full at the last check (`nearly_full`); the times no spare slab was
/// asked for because of it.
static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPARE_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Told at each check of the image cache whether the card is nearly full (`images::maybe_evict`).
/// While it is, no spare slab is allocated, and those there are go back to the driver, the last of
/// them put by `SPARE_MS` ago or more: a slab nobody uses is room for whatever else asks for some.
/// The next slab is then allocated by the thread that needs it. Always so, no switch: the status
/// counts both.
pub fn nearly_full(full: bool) {
    FULL.store(full, Relaxed);
    if !full || !on() || clock_ms() < SPARE_AT.load(Relaxed) + SPARE_MS {
        return;
    }
    let out = std::mem::take(&mut STATE.lock().spare);
    for (_, memory) in out {
        unsafe { ctx().device.free_tracked(memory, None) };
        SPARE_BACK.fetch_add(1, Relaxed);
    }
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
    let holes: u64 = g.slabs.iter().flatten().filter(|s| !s.leaving).map(|s| s.size - s.used).sum();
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
        "image memory: {} images in {} slabs of {} MiB ({} MiB, {} MiB of it used, largest hole {} MiB; {} spare), {} with their own ({} MiB; {} MiB kept of freed ones, {} images took such memory ({} MiB), {} given back); slabs made {} ({} on the thread that needed one, {} ms; the helper's {} ms), freed {}; allocations of their own {} ({} ms); the driver required one of their own for {} images, preferred it for {}; out of video memory's floor: [images, bytes, refused] {:?}",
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
        IN_FLOOR.each_ref().map(|c| c.load(Relaxed))
    ) + &format!("; images that kept video memory past the budget {} ({} MiB)", KEPT_PAST[0].load(Relaxed), KEPT_PAST[1].load(Relaxed) >> 20)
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
        assert!(carve_in(&mut slabs, 0, 4096, 256, None).is_none());
        slabs[2].as_mut().unwrap().release(8192, 4096);
        assert!(carve_in(&mut slabs, 1, 4096, 256, None).is_none(), "another memory type");
        assert_eq!(carve_in(&mut slabs, 0, 4096, 256, None).map(|f| (f.0, f.2)), Some((2, 8192)));
        assert!(carve_in(&mut slabs, 0, 4096, 256, None).is_none());
    }

    fn slab(size: u64) -> Slab {
        Slab { memory: ash::vk::DeviceMemory::default(), ty: 0, size, used: 0, free: vec![(0, size)], texture: true, leaving: false, not_before: 0 }
    }

    /// An image over an eighth of a slab finds a hole that takes it whole, never two that would
    /// together; the figures name both.
    #[test]
    fn a_large_image_takes_a_hole_that_fits_it_whole() {
        let mib = |n: u64| n << 20;
        let mut slabs = [Some(slab(mib(254))), Some(slab(mib(254)))];
        for s in slabs.iter_mut().flatten() {
            s.carve(mib(254), 1).unwrap();
        }
        slabs[0].as_mut().unwrap().release(0, mib(30));
        slabs[0].as_mut().unwrap().release(mib(100), mib(30));
        slabs[1].as_mut().unwrap().release(mib(50), mib(200));
        assert_eq!(holes_of(slabs.iter().flatten()), ([(0, 0), (0, 0), (2, mib(60)), (0, 0), (0, 0), (1, mib(200))], [(1, mib(200)), (0, 0), (0, 0), (1, mib(60))]));
        assert_eq!(carve_in(&mut slabs, 0, mib(48), 1 << 16, None).map(|f| (f.0, f.2)), Some((1, mib(50))), "60 MiB in two pieces are none");
        assert!(carve_in(&mut slabs, 0, mib(160), 1 << 16, None).is_none());
        // (Room in slabs of another memory type is none: `carve_in` takes only its own.)
        let hole = [Some(slab(mib(254)))];
        assert!(room_in(&hole, Some(0), mib(48)) && room_in(&hole, None, mib(48)));
        assert!(!room_in(&hole, Some(1), mib(48)));
        assert!(!room_in(&hole, Some(NO_TYPE), mib(48)));
        let mut odd = slab(mib(4));
        odd.carve(1 << 12, 1).unwrap();
        let left = mib(4) - (1 << 12);
        assert!(odd.fits(left, 1 << 12) && !odd.fits(left, IMAGE_ALIGN), "the room as the placement counts it");
        assert!(odd.carve(left, IMAGE_ALIGN).is_none());
        assert_eq!(class_of(mib(32)), 2);
        assert_eq!(class_of(mib(32) + 1), 3);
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
        assert!(s.has_room(4096, 4096) && !s.has_room(1 << 20, 1));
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

#[test]
fn a_nearly_full_card_asks_for_no_spare_slab() {
    let mut g = State { slabs: Vec::new(), spare: Vec::new(), wanted: Vec::new(), helper: true, failed: 0 };
    FULL.store(true, Relaxed);
    want_spare(&mut g, 3);
    assert!(g.wanted.is_empty(), "nearly full: none asked for");
    FULL.store(false, Relaxed);
    want_spare(&mut g, 3);
    assert_eq!(g.wanted, vec![3], "room again: asked for as before");
}

/// The slab with the least in it is emptied, only if all in it can be moved and the others' free
/// room takes it with half a slab to spare; nothing new goes into it meanwhile.
#[test]
fn the_emptiest_movable_slab_is_chosen() {
    let slab = |used: u64, texture: bool| {
        let mut s = Slab { memory: ash::vk::DeviceMemory::null(), ty: 1, size: 64 << 20, used: 0, free: vec![(0, 64 << 20)], texture, leaving: false, not_before: 0 };
        s.carve(used, 1 << 16).unwrap();
        Some(s)
    };
    let mut slabs = vec![slab(16 << 20, true), slab(8 << 20, true), slab(4 << 20, false), None];
    let all: std::collections::HashMap<u32, u64> = [(0, 16 << 20), (1, 8 << 20)].into_iter().collect();
    assert_eq!(to_empty(&slabs, &all, 5), Some(1), "the least in it; the third has images that cannot be moved");
    slabs[1].as_mut().unwrap().not_before = 9;
    assert_eq!(to_empty(&slabs, &all, 5), Some(0), "left alone for a while");
    assert_eq!(to_empty(&slabs, &all, 9), Some(1));
    slabs[1].as_mut().unwrap().leaving = true;
    assert_eq!(to_empty(&slabs, &all, 9), None, "one at a time");
    assert_eq!(carve_in(&mut slabs, 1, 1 << 20, 1 << 16, Some(true)).unwrap().0, 0, "nothing new in the one being emptied");
    assert_eq!(carve_in(&mut slabs, 1, 1 << 20, 1 << 16, Some(false)).unwrap().0, 2, "images the GPU writes in their own");
    let full = vec![slab(60 << 20, true), slab(20 << 20, true)];
    let m = [(0, 60 << 20), (1, 20 << 20)].into_iter().collect();
    assert_eq!(to_empty(&full, &m, 5), None, "the others have no room for it");
}
