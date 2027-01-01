//! Guest virtual memory.
//!
//! The PS4 address range used by the guest is reserved once in the host process
//! and pages are committed/decommitted at 4 KiB granularity inside it, so guest
//! pointers are host pointers. A VMA map mirrors what the guest has mapped, and a
//! separate allocator models PS4 "direct memory" (physical) ranges. The range is
//! one placeholder whose 64 MiB windows become write-watched allocations of
//! their own at first use (`mixed`; `DS_MIXED=0`: one write-watched
//! reservation): the kernel serializes write-watch queries within one
//! allocation.
//!
//! Limitation (reported, never silent): mapping the same direct-memory range at
//! two virtual addresses (aliasing) is not shared; it is detected and logged.
//! With `DS_SECTIONS=1` guest memory is section-backed instead (`sections`):
//! mappings are views, physical pages keep their contents across remaps and
//! aliases share them, and the GPU imports alias views.

use parking_lot::Mutex;
use std::collections::BTreeMap;
use crate::platform::os::Win32::System::Memory::*;
use crate::platform::guestvm as vm;

// The guest address space. A title may map at fixed addresses the console gives it, so the range
// it can ask for, [GUEST_BASE, INTERNAL_BASE), holds nothing of the runtime's own; the runtime's
// guest-visible memory (HLE objects, import stubs) lies above it, at addresses no title can request.
// The PS5's own libc maps its heap ('orbis_user_malloc') at a fixed 0x3_0000_0000 (12 GiB), and
// titles map their own fixed ranges from there up (Astro Bot: 0x4_0000_0000, 'GpuOnionMemory');
// before 2026-12-11 the range began at 16 GiB with the runtime's memory at its start, so both were
// refused. Lower addresses are the hosts': x86-64 macOS binaries keep the low 4 GiB unmapped and
// load at 4 GiB, and Windows keeps [8, 12) GiB for NVIDIA's CUDA block (`CUDA_LO`).
// Known limitation (macOS): under Rosetta the system puts the main thread's stack (8 MiB and a
// 56 MiB guard) at about 0x3_0000_0000..0x3_1000_0000, moved by ASLR. The guest range is
// reserved around it, so a fixed map there fails (PS5 libc's heap: a title that uses it does not
// start on the Mac; Demon's Souls does not). The linker cannot move it: ld64 refuses
// -stack_addr for LC_MAIN executables and caps -pagezero_size at 4 GiB. A non-PIE high image
// base does not launch (tested 2026-12-11). The remedy left is at run time: switch to a stack of
// our own and unmap the original after copying argv and the environment. Deferred until a title
// needs it on the Mac.
pub use ::platform::guestmem::GUEST_BASE;
pub use ::platform::guestmem::GUEST_END;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const MODULE_BASE: u64 = 0x8_0000_0000; // eboot image base (matches reference loaders)
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub const MODULE_END: u64 = 0x10_0000_0000;
/// (Native arm64 macOS: the host holds about [6, 448) GiB and the allocator two ~12 GiB ranges
/// above that (to some 506 GiB), so the modules go high: at 976 GiB, below 1008 GiB, where PS5
/// libc's address checks end. Its mspace create (`sceLibcMspaceCreate`) refuses a base outside
/// [4 MiB, 1008 GiB) and [8, 15) TiB, and a title's malloc replacement makes its first mspace in
/// a static buffer of its own image at libc's start: at 1 TiB, Resident Evil Requiem's came back
/// null and libc raised 0xa0020014. Their code runs translated, which works at any address:
/// `recomp`.) Not at 960 GiB itself: GTA VI has a pool at a fixed 0xF0_0000_0000 and makes its
/// pointers from that constant and a 32-bit offset, so the pool cannot go elsewhere.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const MODULE_BASE: u64 = 0xF4_0000_0000;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub const MODULE_END: u64 = 0xF8_0000_0000;
/// Where this run's modules are: `MODULE_BASE`, or where `moduleplace` put them.
static MODULES_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(MODULE_BASE);
pub fn module_base() -> u64 {
    MODULES_AT.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn module_end() -> u64 {
    module_base() + (MODULE_END - MODULE_BASE)
}
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn set_module_base(base: u64) {
    MODULES_AT.store(base, std::sync::atomic::Ordering::Relaxed);
}
/// The application area: where a title's fixed and hinted mappings go (from here up).
pub const MMAP_BASE: u64 = 0x10_0000_0000;
/// Mappings without an address go first in the system-managed area below the executable, as
/// on the console ([0x2_0000_0000, 0x7_FFFF_C000) there; from GUEST_BASE here), and only then
/// in the application area: titles map their own heaps at fixed addresses there with hints and
/// no MAP_FIXED and use the hint addresses (Ratchet & Clank: Rift Apart's 644 MiB heap at
/// 0x10_0000_0000, which libc's heap had taken). macOS keeps the application area: its host
/// holds the lower range.
pub const SYSTEM_MAP_BASE: u64 = if cfg!(target_os = "macos") { MMAP_BASE } else { GUEST_BASE };
pub const SYSTEM_MAP_END: u64 = if cfg!(target_os = "macos") { MMAP_BASE } else { 0x7_FFFF_C000 };
/// Runtime-owned guest-visible memory, [INTERNAL_BASE, GUEST_END): above every address a title
/// may map (`TITLE_END`).
pub const INTERNAL_BASE: u64 = 0x7f0_0000_0000;
/// The end of the range a title's mappings may take, fixed or not.
pub const TITLE_END: u64 = INTERNAL_BASE;
pub use ::platform::guestmem::PAGE;
/// Direct memory available to the title: PS5 game memory of 13.5 GiB minus the
/// default 1 GiB flexible budget (values from public reverse engineering, unconfirmed).
pub use ::platform::guestmem::DMEM_SIZE;

pub use ::platform::guestmem::PROT_CPU_READ;
pub use ::platform::guestmem::PROT_CPU_WRITE;
pub use ::platform::guestmem::PROT_CPU_EXEC;
pub use ::platform::guestmem::PROT_GPU_READ;
pub use ::platform::guestmem::PROT_GPU_WRITE;

pub use ::platform::guestmem::{Vma, VmaKind};

/// The anonymous section's size (`sections`): flexible memory, modules and
/// runtime-owned guest memory.
const ANON_SIZE: u64 = 4 << 30;

/// The shared platform mapping manager with the current runtime's host-operation hooks.
pub type MemState = ::platform::guestmem::GuestMemory<RuntimeMemoryHooks>;

/// Direct-memory mappings whose contents live with the physical pages on the
/// console but with the virtual pages here (diagnostics): `in_place` maps the
/// same physical pages again over their own mapping (we zero them), `moved`
/// maps physical pages last mapped at another address (their data stays
/// there). `released`: physical start -> (address, size) of unmapped ranges.
struct RemapStats {
    in_place: u64,
    in_place_bytes: u64,
    moved: u64,
    moved_bytes: u64,
    logged: u32,
    released: BTreeMap<u64, (u64, u64)>,
}

static REMAP: Mutex<RemapStats> = Mutex::new(RemapStats { in_place: 0, in_place_bytes: 0, moved: 0, moved_bytes: 0, logged: 0, released: BTreeMap::new() });

use ::platform::guestmem::{SPAN_CALLS, SPAN_MISSES, SPAN_FULL, SPAN_SHARED_HITS};

/// One status line (diagnostics).
/// Contents of unmapped direct memory kept with its physical pages
/// (`DS_PHYS_CARRY=1`). On the console a physical page keeps its data while
/// unmapped and shows it wherever it is mapped next; here a mapping's pages
/// are private to its addresses, so the title's remaps of physical memory to
/// new addresses (~27k per tour, 8 GB, mostly `sceKernelBatchMap`) arrived
/// zeroed. Unmapping parks the non-zero 4 KiB pages by physical address
/// (`park`), the next mapping of them copies them in (`unpark`), releasing
/// the physical memory drops them (`drop_parked`).
static PARKED: Mutex<BTreeMap<u64, Box<[u8]>>> = Mutex::new(BTreeMap::new());
/// [pages parked, zero pages left out, pages copied into a new mapping,
/// pages dropped by releases, bytes held, pages not parked (cap)].
pub static PARK_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// Most bytes kept parked.
const PARK_CAP: u64 = 4 << 30;
/// Direct mappings whose address, size and physical offset are all 64 KiB
/// aligned, 16 KiB aligned, or neither.
static MAP_ALIGN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
const PARK_PAGE: u64 = 4096;

/// `DS_PHYS_CARRY=1`: unmapped direct memory keeps its contents (`PARKED`).
pub fn phys_carry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_is("DS_PHYS_CARRY", "1"))
}

/// Parks the non-zero pages of the direct mapping [va, va+size) of physical
/// `phys` (before its pages are decommitted).
fn park(va: u64, phys: u64, size: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !os_readable(va, size) {
        return;
    }
    let mut g = PARKED.lock();
    let mut off = 0;
    while off < size {
        let page = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(va + off) as *const u64, (PARK_PAGE / 8) as usize) };
        let key = phys + off;
        if page.iter().all(|&w| w == 0) {
            if g.remove(&key).is_some() {
                PARK_STATS[4].fetch_sub(PARK_PAGE, Relaxed);
            }
            PARK_STATS[1].fetch_add(1, Relaxed);
        } else if PARK_STATS[4].load(Relaxed) + PARK_PAGE > PARK_CAP && !g.contains_key(&key) {
            PARK_STATS[5].fetch_add(1, Relaxed);
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(va + off) as *const u8, PARK_PAGE as usize) };
            if g.insert(key, bytes.into()).is_none() {
                PARK_STATS[4].fetch_add(PARK_PAGE, Relaxed);
            }
            PARK_STATS[0].fetch_add(1, Relaxed);
        }
        off += PARK_PAGE;
    }
}

/// Copies the parked pages of physical [phys, phys+size) into the new
/// direct mapping at `va` (protection `prot`), and forgets them.
fn unpark(va: u64, phys: u64, size: u64, prot: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut g = PARKED.lock();
    let keys: Vec<u64> = g.range(phys..phys + size).map(|(k, _)| *k).collect();
    if keys.is_empty() {
        return;
    }
    let writable = matches!(win_prot(prot), PAGE_READWRITE | PAGE_EXECUTE_READWRITE);
    if !writable {
        for (a, e) in host_pieces(va, va + size) {
            let _ = vm::protect(a, e - a, PAGE_READWRITE);
        }
    }
    for k in keys {
        if let Some(b) = g.remove(&k) {
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), ::platform::guestspace::host(va + (k - phys)) as *mut u8, PARK_PAGE as usize) };
            PARK_STATS[4].fetch_sub(PARK_PAGE, Relaxed);
            PARK_STATS[2].fetch_add(1, Relaxed);
        }
    }
    if !writable {
        for (a, e) in host_pieces(va, va + size) {
            let _ = vm::protect(a, e - a, win_prot(prot));
        }
    }
}

/// Forgets the parked pages of released physical [start, end).
fn drop_parked(start: u64, end: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut g = PARKED.lock();
    let keys: Vec<u64> = g.range(start..end).map(|(k, _)| *k).collect();
    for k in keys {
        g.remove(&k);
        PARK_STATS[4].fetch_sub(PARK_PAGE, Relaxed);
        PARK_STATS[3].fetch_add(1, Relaxed);
    }
}

/// A mapping's access class from the title's protection bits: "CPU+GPU",
/// "GPU only" (no CPU bit: the title's CPU code cannot touch it), "CPU only"
/// or "none".
pub fn prot_class(prot: u32) -> &'static str {
    match (prot & 7 != 0, prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0) {
        (true, true) => "CPU+GPU",
        (false, true) => "GPU only",
        (true, false) => "CPU only",
        (false, false) => "none",
    }
}

/// The title's protection bits of the mapping holding `a` (None: unmapped).
pub fn prot_at(a: u64) -> Option<u32> {
    MEM.lock().find(a).filter(|v| v.kind != VmaKind::Reserved).map(|v| v.prot)
}

/// The memory type the title allocated the direct memory under `a` with
/// (None: unmapped or not direct memory).
pub fn mtype_at(a: u64) -> Option<i32> {
    let g = MEM.lock();
    let v = g.find(a).filter(|v| v.kind == VmaKind::Direct)?;
    let phys = v.phys + (a - v.start);
    g.dmem.range(..=phys).next_back().filter(|(s, b)| phys < **s + b.size).map(|(_, b)| b.mtype)
}

/// Direct memory mapped at more than one guest address (chunk table, condition (c): whether the
/// mirror's slots may go by guest address): over mappings (start, bytes, direct offset), the
/// pages mapped once, twice and more, and of the twice-or-more those whose mappings lie all in
/// [lo, hi), all outside it, or both.
fn aliased_pages(maps: &[(u64, u64, u64)], lo: u64, hi: u64) -> [u64; 6] {
    // (Every 4 KiB of direct memory: the edges of the mappings over it, a sweep by offset.)
    let mut ev: Vec<(u64, i64, bool)> = Vec::with_capacity(2 * maps.len());
    for &(start, bytes, phys) in maps {
        let inside = start >= lo && start + bytes <= hi;
        ev.push((phys, 1, inside));
        ev.push((phys + bytes, -1, inside));
    }
    ev.sort_by_key(|e| (e.0, e.1));
    let (mut n, mut n_in, mut at) = (0i64, 0i64, 0u64);
    let mut out = [0u64; 6];
    for (x, d, inside) in ev {
        let pages = (x - at) / PAGE;
        match n {
            0 => {}
            1 => out[0] += pages,
            2 => out[1] += pages,
            _ => out[2] += pages,
        }
        if n >= 2 {
            out[if n_in == n { 3 } else if n_in == 0 { 4 } else { 5 }] += pages;
        }
        n += d;
        n_in += if inside { d } else { 0 };
        at = x;
    }
    out
}

#[test]
fn direct_memory_mapped_twice_is_counted_by_where_its_mappings_lie() {
    let p = PAGE;
    // Offsets 0-4 pages once inside; 2-4 again outside; 10-12 twice outside; 20-21 three times inside.
    let maps = [(0x1000_0000, 4 * p, 0), (0x9000_0000, 2 * p, 2 * p), (0x9100_0000, 2 * p, 10 * p), (0x9200_0000, 2 * p, 10 * p), (0x1100_0000, p, 20 * p), (0x1200_0000, p, 20 * p), (0x1300_0000, p, 20 * p)];
    assert_eq!(aliased_pages(&maps, 0x1000_0000, 0x2000_0000), [2, 4, 1, 1, 2, 2]);
}

/// `aliased_pages` of the guest's direct memory now, against the mirror's span: one line.
pub fn alias_census(lo: u64, hi: u64) -> String {
    let maps: Vec<(u64, u64, u64)> = MEM.lock().vmas.values().filter(|v| v.kind == VmaKind::Direct).map(|v| (v.start, v.size, v.phys)).collect();
    let [one, two, more, inside, outside, both] = aliased_pages(&maps, lo, hi);
    let mib = |p: u64| p * PAGE >> 20;
    format!(
        "direct memory mapped at more than one address: {} MiB once, {} MiB twice, {} MiB more often ({} mappings); of the twice or more, all in the mirror's span {} MiB, all outside it {} MiB, both {} MiB",
        mib(one), mib(two), mib(more), maps.len(), mib(inside), mib(outside), mib(both)
    )
}

/// Guest mappings by kind, access class and memory type (MiB, mappings;
/// status report). The memory type is the one the title asked for (direct
/// memory: `sceKernelAllocateDirectMemory`'s), which says how it means to
/// use the memory (CPU-cached for what the CPU reads back, GPU-cached or
/// write-combined for GPU work).
pub fn prot_census() -> String {
    let g = MEM.lock();
    let mut m: std::collections::BTreeMap<(String, &'static str, i32), (u64, u64)> = std::collections::BTreeMap::new();
    for v in g.vmas.values() {
        if v.kind == VmaKind::Reserved {
            continue;
        }
        let e = m.entry((format!("{:?}", v.kind), prot_class(v.prot), v.mtype)).or_insert((0, 0));
        e.0 += v.size;
        e.1 += 1;
    }
    // Direct memory by the type the title allocated it with.
    let mut types: std::collections::BTreeMap<i32, (u64, u64)> = std::collections::BTreeMap::new();
    for b in g.dmem.values() {
        let e = types.entry(b.mtype).or_insert((0, 0));
        e.0 += b.size;
        e.1 += 1;
    }
    drop(g);
    let dm: Vec<String> = types.iter().map(|(t, (b, n))| format!("type {t} {} MiB ({n})", b >> 20)).collect();
    let parts: Vec<String> = m.iter().map(|((k, c, t), (b, n))| format!("{k} {c} type {t} {} MiB ({n})", b >> 20)).collect();
    format!("    direct memory by the type the title allocated it with: {}\n", dm.join(", "))
        + &format!("    guest mappings by kind, the title's access bits and memory type: {}\n", parts.join(", "))
}

pub fn remap_status() -> String {
    let r = REMAP.lock();
    let o = std::sync::atomic::Ordering::Relaxed;
    let carry = if phys_carry() {
        let v: Vec<u64> = PARK_STATS.iter().map(|c| c.load(o)).collect();
        format!(
            "; contents carried (DS_PHYS_CARRY): {} pages parked ({} zero left out), {} copied into later mappings, {} dropped by releases, {} MiB held, {} not parked (cap)",
            v[0],
            v[1],
            v[2],
            v[3],
            v[4] >> 20,
            v[5]
        )
    } else {
        String::new()
    };
    format!(
        "    direct memory remaps: {} in place ({} MiB, zeroed here), {} of pages last mapped elsewhere ({} MiB, contents not carried); mapping changes {}; readable-range checks {} ({} cache misses, {} with the cache full, {} served by the shared runs); mapping bounds looked up {} times from the threads' caches, {} under the table's lock (`DS_VMA_REVALIDATE`: {}); decommits deferred under GPU imports {} ({} MiB; {} done later, {} mapped again first, {} waiting)\n",
        r.in_place,
        r.in_place_bytes >> 20,
        r.moved,
        r.moved_bytes >> 20,
        MAP_GEN.load(o),
        SPAN_CALLS.load(o),
        SPAN_MISSES.load(o),
        SPAN_FULL.load(o),
        SPAN_SHARED_HITS.load(o),
        VMA_STATS[0].load(o),
        VMA_STATS[1].load(o),
        if vma_revalidate() { "kept over changes" } else { "emptied at each change" },
        DEFERRED_STATS[0].load(o),
        DEFERRED_STATS[3].load(o) >> 20,
        DEFERRED_STATS[1].load(o),
        DEFERRED_STATS[2].load(o),
        DEFERRED_LEN.load(o)
    )
    .replace(
        " waiting)\n",
        &format!(
            " waiting){carry}; direct mappings aligned to 64 KiB {}, to 16 KiB {}, less {}; other mappings {}, {}, {}{}\n",
            MAP_ALIGN[0].load(o),
            MAP_ALIGN[1].load(o),
            MAP_ALIGN[2].load(o),
            MAP_ALIGN[3].load(o),
            MAP_ALIGN[4].load(o),
            MAP_ALIGN[5].load(o),
            if mixed() { format!("; {}", mixed_state()) } else { String::new() }
        ),
    )
}

pub use ::platform::guestmem::MAP_GEN;
#[cfg(test)]
use ::platform::guestmem::CHANGES_KEEP;
#[cfg(test)]
use ::platform::guestmem::revalidate;

#[cfg(test)]
pub(crate) fn bump_gen(start: u64, end: u64) {
    ::platform::guestmem::bump_with_observer(&VM_OBSERVER, start, end);
}

/// A mapping change of [start, end) noted as a change does (tests of its readers); the
/// generation after it.
#[cfg(test)]
pub(crate) fn note_change_for_test(start: u64, end: u64) -> u64 {
    let _m = MEM.lock();
    bump_gen(start, end);
    MAP_GEN.load(std::sync::atomic::Ordering::SeqCst)
}

pub use ::platform::guestmem::VMA_STATS;

fn vma_revalidate() -> bool {
    ::platform::guestmem::vma_revalidate(&VM_OBSERVER)
}

/// The guest mapping holding `a`: start, size, name (diagnostics: takes the
/// mapping table's lock).
pub fn vma_label(a: u64) -> Option<(u64, u64, String)> {
    MEM.lock().find(a).map(|v| (v.start, v.size, v.name.clone()))
}

pub type MappingRead = ::platform::guestmem::MappingRead<'static, RuntimeMemoryHooks>;

#[track_caller]
#[inline]
pub fn mapping_read() -> MappingRead {
    MappingRead::new(MEM.lock())
}

#[track_caller]
#[inline]
pub fn try_mapping_read() -> Option<MappingRead> {
    MEM.try_lock().map(MappingRead::new)
}

#[cfg(target_os = "linux")]
#[track_caller]
pub fn mapping_read_for(d: std::time::Duration) -> Option<MappingRead> {
    MEM.try_lock_for(d).map(MappingRead::new)
}

/// Read-only source inspection. Legacy mapping transactions continue to take
/// the exclusive guard because some also order page-table updates and receipts.
#[cfg(target_os = "linux")]
#[track_caller]
pub(crate) fn try_shared_mapping_read() -> Option<MappingRead> {
    MEM.try_read().map(MappingRead::shared)
}

#[cfg(target_os = "linux")]
#[track_caller]
pub(crate) fn shared_mapping_read_for(d: std::time::Duration) -> Option<MappingRead> {
    MEM.try_read_for(d).map(MappingRead::shared)
}

/// Counts mapping writers that had to wait for image handback, repeated
/// mapping-generation changes, and bounded refusals. No wait on the default
/// path when no image ticket is registered.
#[cfg(target_os = "linux")]
static IMAGE_MAPPING_WAITS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(target_os = "linux")]
pub(crate) fn image_mapping_wait_counts() -> [u64; 3] {
    IMAGE_MAPPING_WAITS.each_ref().map(|count| count.load(std::sync::atomic::Ordering::Relaxed))
}

/// Take the memory-table lock for a fixed-range unmap, remap or protection
/// change. The image completion ticket is polled under MEM, but waited on
/// only after releasing MEM. Reacquire and repeat before allowing mutation.
/// For dynamically selected mappings the caller must choose/revalidate the
/// final operation's range with the returned guard, and repeat if it changed.
#[cfg(target_os = "linux")]
pub(crate) fn lock_image_mapping_write(ranges: &[(u64, u64)]) -> crate::memlock::Guard<'static, MemState> {
    lock_image_mapping_write_with(ranges, |ticket, remaining| crate::gpu::backend::active().wait(ticket, remaining))
}

#[cfg(target_os = "linux")]
pub(crate) fn lock_image_mapping_write_with(ranges: &[(u64, u64)], wait: impl FnMut(gpu_backend::Ticket, std::time::Duration) -> gpu_backend::WaitResult) -> crate::memlock::Guard<'static, MemState> {
    let (guard, ()) = lock_image_mapping_plan_with(|_| (), |_, _| image_mapping_tickets_for(ranges), wait);
    guard
}

/// Accumulate all image and raw access receipts for mapping changes.
/// Call under MEM. Both registries are leaf queries and never acquire MEM.
#[cfg(target_os = "linux")]
pub(crate) fn image_mapping_tickets_for(ranges: &[(u64, u64)]) -> gpu_backend::TicketSet {
    let mut tickets = gpu_backend::TicketSet::default();
    for &(base, size) in ranges {
        for &ticket in crate::gpu::images::pending_image_mapping_tickets(base, size).tickets() { tickets.insert(ticket); }
        for &ticket in crate::gpu::backend::pending_raw_mapping_tickets(base, size).tickets() { tickets.insert(ticket); }
    }
    tickets
}

#[cfg(target_os = "linux")]
pub(crate) fn mapping_tickets_active() -> bool {
    crate::gpu::images::image_mapping_tickets_active() || crate::gpu::backend::raw_mapping_tickets_active()
}

/// For non-fixed mapping choice and physical-alias release, re-plan against
/// the live mapping table after every wait. `plan` and `pending` only inspect
/// MEM; the caller commits the returned plan under the returned guard.
#[cfg(target_os = "linux")]
pub(crate) fn lock_image_mapping_plan<T>(plan: impl FnMut(&MemState) -> T, pending: impl FnMut(&MemState, &T) -> gpu_backend::TicketSet) -> (crate::memlock::Guard<'static, MemState>, T) {
    lock_image_mapping_plan_with(plan, pending, |ticket, remaining| crate::gpu::backend::active().wait(ticket, remaining))
}

#[cfg(target_os = "linux")]
fn lock_image_mapping_plan_with<T>(mut plan: impl FnMut(&MemState) -> T, mut pending: impl FnMut(&MemState, &T) -> gpu_backend::TicketSet, mut wait: impl FnMut(gpu_backend::Ticket, std::time::Duration) -> gpu_backend::WaitResult) -> (crate::memlock::Guard<'static, MemState>, T) {
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::{Duration, Instant};
    let mut guard = MEM.lock();
    let mut started = None;
    let mut reported = std::collections::HashSet::new();
    let interval = Duration::from_millis(50);
    loop {
        let generation = MAP_GEN.load(Relaxed);
        let proposal = plan(&guard);
        let tickets = pending(&guard, &proposal);
        if tickets.tickets().is_empty() { return (guard, proposal); }
        drop(proposal);
        drop(guard);
        let start = *started.get_or_insert_with(Instant::now);
        IMAGE_MAPPING_WAITS[0].fetch_add(1, Relaxed);
        for &ticket in tickets.tickets() {
            let ranges = if ticket.queue.is_raw_receipt() {
                crate::gpu::backend::raw_mapping_ticket_ranges(ticket)
            } else {
                crate::gpu::images::image_mapping_ticket_ranges(ticket)
            };
            loop {
                let result = wait(ticket, interval);
                if start.elapsed() >= interval && reported.insert((ticket.queue, ticket.seq)) {
                    IMAGE_MAPPING_WAITS[2].fetch_add(1, Relaxed);
                    crate::warn!("mapping writer stalled on native ticket {ticket:?}, guest ranges {ranges:x?}, waited {:?}", start.elapsed());
                }
                if result == gpu_backend::WaitResult::Failed || crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
                    crate::error!("mapping writer lost native ticket {ticket:?}, guest ranges {ranges:x?}");
                    crate::gpu::exec::lose_device();
                    // The normal device-lost worker terminates the process. Never
                    // return a guest-visible failure or release the mapping early.
                    loop { std::thread::park_timeout(Duration::from_secs(1)); }
                }
                if result == gpu_backend::WaitResult::Complete { break; }
            }
        }
        // A completion notification may race publication of cache retirement.
        std::thread::sleep(Duration::from_micros(100));
        guard = MEM.lock();
        if MAP_GEN.load(Relaxed) != generation { IMAGE_MAPPING_WAITS[1].fetch_add(1, Relaxed); }
        // Recompute a dynamic proposal as well as querying any new tickets.
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn lock_image_mapping_write(_ranges: &[(u64, u64)]) -> crate::memlock::Guard<'static, MemState> {
    MEM.lock()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn image_mapping_tickets_for(_ranges: &[(u64, u64)]) -> gpu_backend::TicketSet {
    gpu_backend::TicketSet::default()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn lock_image_mapping_plan<T>(mut plan: impl FnMut(&MemState) -> T, _pending: impl FnMut(&MemState, &T) -> gpu_backend::TicketSet) -> (crate::memlock::Guard<'static, MemState>, T) {
    let guard = MEM.lock();
    let proposal = plan(&guard);
    (guard, proposal)
}

/// Releasing direct memory invalidates every virtual alias of the physical
/// range, not just its first mapping. Recompute all aliases after a wait and
/// do not release the physical backing until their mapping tickets have retired.
pub(crate) fn release_direct_memory_checked(start: u64, len: u64) {
    #[cfg(target_os = "linux")]
    let (mut guard, ()) = lock_image_mapping_plan(|_| (), |st, _| {
        let mut pending = gpu_backend::TicketSet::default();
        if mapping_tickets_active() {
            for (base, end) in st.direct_release_ranges(start, len) {
                for &ticket in image_mapping_tickets_for(&[(base, end - base)]).tickets() {
                    pending.insert(ticket);
                }
            }
        }
        pending
    });
    #[cfg(not(target_os = "linux"))]
    let mut guard = MEM.lock();
    guard.dmem_release(start, len);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "isolated CPU mapping replan fixture"]
fn image_mapping_wait_replans_after_memory_table_changes() {
    reserve_guest_range().unwrap();
    let start = MEM.lock().find_free(MMAP_BASE, 3 * PAGE, PAGE, TITLE_END).unwrap();
    let ticket = gpu_backend::Ticket { queue: gpu_backend::QueueId(10), seq: 1 };
    let counters = image_mapping_wait_counts();
    let mut timed_out = false;
    let (mut guard, selected) = lock_image_mapping_plan_with(
        |st| st.find_free(start, PAGE, PAGE, start + 3 * PAGE),
        |_, selected| {
            let mut tickets = gpu_backend::TicketSet::default();
            if *selected == Some(start) { tickets.insert(ticket); }
            tickets
        },
        |actual, _| {
            assert_eq!(actual, ticket);
            if !timed_out {
                timed_out = true;
                std::thread::sleep(std::time::Duration::from_millis(55));
                return gpu_backend::WaitResult::Timeout;
            }
            let mut st = MEM.try_lock().expect("mapping wait must release MEM");
            st.map(start, PAGE, VmaKind::Reserved, 0, 0, 0, "mapping-replan-race").unwrap();
            gpu_backend::WaitResult::Complete
        },
    );
    assert_eq!(selected, Some(start + PAGE));
    assert!(guard.find(start).is_some());
    assert!(image_mapping_wait_counts()[0] > counters[0]);
    assert!(image_mapping_wait_counts()[1] > counters[1]);
    assert!(image_mapping_wait_counts()[2] > counters[2]);
    guard.unmap_range(start, start + PAGE);
}

/// Bounds of the non-reserved guest mapping containing this address, cached by generation.
pub fn vma_bounds(a: u64) -> Option<(u64, u64)> {
    ::platform::guestmem::vma_bounds(a, &MEM, &VM_OBSERVER)
}

// The lock-free guest readability map lives in platform. Runtime wrappers preserve live tuning
// and the optional cross-check against the mapping table.
#[cfg(test)]
use ::platform::readability::RG_SHIFT;
#[cfg(test)]
use ::platform::readability::{RG_GRAN, RG_PAGES_VALID, rg_clear, rg_set_pages, rg_set_range};
pub use ::platform::readability::rg_span;

#[inline]
pub fn rg_page_readable(a: u64, len: u64) -> Option<bool> {
    if !VM_OBSERVER.readability_map() { return None; }
    ::platform::readability::rg_page_readable(a, len)
}

#[inline]
pub fn rg_readable(a: u64, len: u64) -> Option<bool> {
    ::platform::guestmem::rg_readable(a, len, &MEM, &VM_OBSERVER)
}

#[inline]
pub fn rg_readable_end(from: u64, end: u64) -> Option<u64> {
    if !VM_OBSERVER.readability_map() { return None; }
    ::platform::readability::rg_readable_end(from, end)
}

#[test]
fn a_readable_end_is_found_by_granules_and_pages() {
    if !VM_OBSERVER.readability_map() {
        return;
    }
    // (Granules far from what other tests map.)
    let base = 0x7f1_0000_0000u64;
    let g = base >> RG_SHIFT;
    rg_set_range(g, g + 3, true, false);
    rg_set_range(g + 3, g + 4, false, true);
    rg_set_pages(g + 3, RG_PAGES_VALID | 0b0111);
    let whole = base + 3 * RG_GRAN;
    assert_eq!(rg_readable_end(base + 0x10, whole), Some(whole), "whole granules");
    assert_eq!(rg_readable_end(base, whole + RG_GRAN), Some(whole + 0x3000), "then three pages of the mixed one");
    assert_eq!(rg_readable_end(whole + 0x1800, whole + 0x2000), Some(whole + 0x2000), "inside its readable pages");
    assert_eq!(rg_readable_end(whole + 0x3008, whole + 0x5000), Some(whole + 0x3008), "none from an unreadable page");
    assert_eq!(rg_readable_end(whole + RG_GRAN, whole + 2 * RG_GRAN), Some(whole + RG_GRAN), "nothing there");
    rg_set_pages(g + 3, 0);
    assert_eq!(rg_readable_end(base, whole + RG_GRAN), None, "a mixed granule without its pages");
    rg_set_range(g, g + 4, false, false);
}

#[test]
fn a_granule_span_holds_the_read() {
    assert_eq!(rg_span(0x3_0001_0004, 8), (0x3_0001_0000, 0x3_0002_0000));
    assert_eq!(rg_span(0x3_0001_fffc, 8), (0x3_0001_0000, 0x3_0003_0000), "across two");
    assert_eq!(rg_span(0x3_0002_0000, 0x1_0000), (0x3_0002_0000, 0x3_0003_0000), "exactly one");
}

/// End of the accessible guest run, up to `end`.
#[track_caller]
pub fn readable_to(from: u64, end: u64) -> u64 {
    ::platform::guestmem::readable_to(from, end, &MEM, &VM_OBSERVER)
}

#[test]
fn a_readable_run_passes_any_number_of_mappings() {
    // (Granules far from what other tests map: bits only, the table holds nothing there.)
    let base = 0x7f0_0000_0000u64 + 5 * RG_GRAN;
    let g = base >> RG_SHIFT;
    rg_set_range(g, g + 800, true, false);
    let whole = base + 800 * RG_GRAN;
    assert_eq!(readable_to(base, whole), whole, "50 MiB in pieces of 64 KiB (GTA VI's pool of vertices)");
    assert_eq!(readable_to(base + 0x1234, base + 0x5678), base + 0x5678, "not past the end asked for");
    assert_eq!(readable_to(base, whole + 0x1000), whole, "up to where nothing is mapped");
    rg_set_range(g + 300, g + 301, false, false);
    assert_eq!(readable_to(base, whole), base + 300 * RG_GRAN, "up to a hole");
    assert_eq!(readable_to(base + 300 * RG_GRAN, whole), base + 300 * RG_GRAN, "none at the hole");
    rg_set_range(g, g + 800, false, false);
}

/// The run of adjacent accessible mappings containing `a` as [start, end)
/// (at most 64 mappings either side), from a per-thread cache when the
/// mappings have not changed since (the GPU command processors check every
/// descriptor and buffer they read, ~2.3 million times per second in the
/// courtyard; the mapping table lock is shared with the title's threads).
#[track_caller]
pub fn readable_span(a: u64) -> Option<(u64, u64)> {
    ::platform::guestmem::readable_span_with(a, true, &MEM, &VM_OBSERVER)
}

/// `readable_span` without waiting for the memory map's lock: None as well when a
/// change holds it and the answer is not cached (`fe2::widen`, an optimization:
/// a mapping change held the lock across its kernel call, 5-68 ms, and every
/// small take's widening waited for it; 0.48 of 0.54 s of slow checks' runs,
/// 2026-12-01).
#[track_caller]
pub fn readable_span_nowait(a: u64) -> Option<(u64, u64)> {
    ::platform::guestmem::readable_span_with(a, false, &MEM, &VM_OBSERVER)
}

/// Whether guest memory [a, a+len) is mapped and the title may write it. (Walks the map under its
/// lock: for calls a title makes now and then, not for every packet.)
#[track_caller]
pub fn writable(a: u64, len: u64) -> bool {
    use ::platform::guestmem::{PROT_CPU_WRITE, PROT_GPU_WRITE};
    let Some(end) = a.checked_add(len.max(1)) else { return false };
    let m = MEM.lock();
    let mut p = a;
    while p < end {
        match m.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && v.prot & (PROT_CPU_WRITE | PROT_GPU_WRITE) != 0 => p = v.end(),
            _ => return false,
        }
    }
    true
}

/// Whether the guest range is accessible.
#[track_caller]
pub fn readable(a: u64, len: u64) -> bool {
    ::platform::guestmem::readable(a, len, &MEM, &VM_OBSERVER)
}

pub use ::platform::guestmem::{repage_seq, repaged_since};

#[inline]
pub fn take_repaged() -> Vec<(u64, u64)> {
    ::platform::guestmem::take_repaged(VM_OBSERVER.repaged_check_first())
}

/// Whether the mapping table covers the guest range with accessible mappings.
#[track_caller]
pub fn mapped(a: u64, len: u64) -> bool {
    ::platform::guestmem::mapped(a, len, &MEM)
}

pub fn host_readable(a: u64, len: u64) -> bool {
    ::platform::guestmem::host_readable(a, len, &MEM, &VM_OBSERVER)
}

pub fn map_readable(a: u64, len: u64) -> bool {
    ::platform::guestmem::map_readable(a, len, &MEM, &VM_OBSERVER)
}

pub fn host_readable_parts(a: u64, len: u64, parts: &[(u64, u64)]) -> (bool, Vec<bool>) {
    ::platform::guestmem::host_readable_parts(a, len, parts, &MEM, &VM_OBSERVER)
}

pub fn mapped_span(a: u64) -> Option<(u64, u64)> {
    ::platform::guestmem::mapped_span(a, &MEM)
}

pub static MEM: crate::memlock::Lock<MemState> = crate::memlock::Lock::with_wait_trace(
    MemState::new(INTERNAL_BASE, RuntimeMemoryHooks),
    crate::memlock::timeline_on,
    crate::memlock::note_wait,
);

pub use ::platform::guestmem::{MemError, align_up, align_down};

#[cfg(test)]
use crate::vm_observer::opens_direct;

#[cfg(test)]
#[test]
fn direct_memory_opened_later_is_pointed_at() {
    assert!(opens_direct(VmaKind::Direct, 0, PROT_GPU_READ));
    assert!(!opens_direct(VmaKind::Direct, PROT_CPU_READ, PROT_GPU_READ));
    assert!(!opens_direct(VmaKind::Direct, 0, 0));
    assert!(!opens_direct(VmaKind::Flexible, 0, PROT_CPU_READ));
}

pub use ::platform::guestmem::win_prot;

fn last_error() -> u32 {
    unsafe { crate::platform::os::Win32::Foundation::GetLastError() }
}

static RESERVED_EARLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The guest range was reserved with write watching (`take_written`).
static WRITE_WATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Why a requested write-watched reservation failed (Win32 error; 0: none).
static WRITE_WATCH_ERROR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether environment variable `name` (ASCII) equals `value`, read without
/// allocating (the heap may not be set up yet).
pub fn env_is(name: &str, value: &str) -> bool {
    use crate::platform::os::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return false;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 64];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    len == value.len() && buf[..len].iter().zip(value.bytes()).all(|(&a, b)| a == b as u16)
}

/// Reserves the whole guest range once, allocating nothing: called by
/// `reserve_guest_range` at the start of `main` and by the first heap
/// allocation should one come earlier (`heap`). With write watching (the
/// system notes which pages the CPU writes; `take_written`) unless
/// `DS_WRITE_WATCH=0`, in 64 MiB windows made at first use unless
/// `DS_MIXED=0` (`mixed`).
pub fn reserve_guest_range_early() {
    if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    // (Something taking part of the range while the process starts may let go of it soon, e.g.
    // a module another program puts into every process, in its own setup: the first call tries
    // again for up to a second (issue #15, 2026-11-25: a player's every shader preparation ended
    // at status 10). Here, at the first allocation and before the heap is chosen: a retry after
    // it would meet the heap's own memory, mimalloc's segments are hinted into 2-6 TiB (the
    // review of 2026-11-25). Sleeping allocates nothing.)
    static TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let tries = if TRIED.swap(true, std::sync::atomic::Ordering::AcqRel) { 1 } else { 11 };
    for i in 0..tries {
        if i > 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        reserve_guest_range_once();
        if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
            cuda_guard_start();
            // (After the guest range and what goes with it (sections' alias slots): the view
            // goes where none of that is.)
            relocation_start();
            relocate_all_for_test();
            return;
        }
    }
}

/// CUDA's window (FINDINGS.md 2026-12-01 "CUDA's window"): NVIDIA's driver starts CUDA inside
/// vkCreateDevice when VK_NVX_binary_import is on (DLSS needs it, so every start on an NVIDIA card
/// with DLSS installed), and CUDA takes a block of at least 4 GiB on a 4 GiB boundary at or above
/// 8 GiB, or the driver ends the process inside vkCreateDevice. The guest range takes 16 GiB to
/// 8 TiB, and the process's other memory fills the address space bottom-up (the heap's segments,
/// hinted into the guest range, land low too), so only [8, 12) and [12, 16) GiB can hold that
/// block, and on a player's laptop both were taken by the device's creation (every start ended
/// there, with RivaTuner's layer on the stack). The window is reserved at the start beside the
/// guest range, so nothing else of the process lands in it, and opened only around the calls that
/// start CUDA (`with_cuda_window`), until CUDA's block is there. With it a spare of up to 2 GiB
/// below 8 GiB: the driver reserves ~1 GiB bottom-up inside vkCreateDevice before CUDA's block,
/// which went into the window when nothing below 8 GiB was free (`DS_SIM_LOW_VA=16`: CUDA then
/// took [12, 16) GiB); released with the window, the spare takes it instead. Since 2026-12-11 the
/// guest range starts at 12 GiB (`GUEST_BASE`: titles map there at fixed addresses), so the window
/// is [8, 12) GiB, room for exactly one block; the guard holding all of it from the start is what
/// keeps that block for CUDA (to be checked on an NVIDIA PC with DLSS).
pub(crate) const CUDA_LO: u64 = 0x2_0000_0000; // 8 GiB
pub(crate) const CUDA_HI: u64 = GUEST_BASE; // 12 GiB (16 GiB before 2026-12-11: [12, 16) GiB is the title's now)
const CUDA_BLOCK: u64 = 0x1_0000_0000; // 4 GiB
const CUDA_SPARE: u64 = 0x8000_0000; // 2 GiB
/// The guard's pieces (base, size), kept without allocating: the window's free runs, then the
/// spare.
const CUDA_PIECES: usize = 16;
static CUDA_GUARD: [std::sync::atomic::AtomicU64; 2 * CUDA_PIECES] = [const { std::sync::atomic::AtomicU64::new(0) }; 2 * CUDA_PIECES];
static CUDA_GUARD_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The guard was made at the start (the bytes it held then: `CUDA_AT_START`).
static CUDA_MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CUDA_AT_START: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// CUDA's block is there: the window is the process's like any other memory from then on.
static CUDA_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The guard, once, beside the guest range (`reserve_guest_range_early`). Allocates nothing.
fn cuda_guard_start() {
    if CUDA_MADE.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    CUDA_AT_START.store(cuda_guard_make(), std::sync::atomic::Ordering::Relaxed);
}

/// Reserves the window's free runs and the spare (at most `CUDA_PIECES` pieces): the window's
/// bytes held. Allocates nothing.
fn cuda_guard_make() -> u64 {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let query = |a: u64| vm::query(a).map(|info| (info.base, info.base + info.size, info.state == MEM_FREE));
    let mut n = CUDA_GUARD_N.load(Relaxed);
    let keep = |s: u64, len: u64, n: &mut usize| {
        if *n < CUDA_PIECES && len > 0 && vm::reserve(s, len).is_ok() {
            CUDA_GUARD[2 * *n].store(s, Relaxed);
            CUDA_GUARD[2 * *n + 1].store(len, Relaxed);
            *n += 1;
            return len;
        }
        0
    };
    let mut total = 0;
    // (The window as the starter claimed it, `starters_claim`: one piece, released like the others.)
    if n == 0 && starters_claim(1, CUDA_LO, CUDA_HI - CUDA_LO) {
        CUDA_GUARD[0].store(CUDA_LO, Relaxed);
        CUDA_GUARD[1].store(CUDA_HI - CUDA_LO, Relaxed);
        n = 1;
        total = CUDA_HI - CUDA_LO;
    }
    let mut a = CUDA_LO;
    while a < CUDA_HI {
        let Some((start, end, free)) = query(a) else { break };
        if free {
            // (Free runs start and end on the 64 KiB allocation granularity.)
            let (s, e) = (start.max(CUDA_LO), end.min(CUDA_HI));
            total += keep(s, e - s, &mut n);
        }
        a = end.max(a + 0x1_0000);
    }
    // The spare: the top of the largest free run in [4, 8) GiB, up to `CUDA_SPARE` of it (the low
    // 4 GiB left alone: some software needs addresses there).
    let (mut best, mut top) = (0u64, 0u64);
    let mut a = 0x1_0000_0000;
    while a < CUDA_LO {
        let Some((start, end, free)) = query(a) else { break };
        let (s, e) = (start.max(0x1_0000_0000), end.min(CUDA_LO));
        if free && e - s > best {
            (best, top) = (e - s, e);
        }
        a = end.max(a + 0x1_0000);
    }
    let len = best.min(CUDA_SPARE);
    keep(top - len, len, &mut n);
    CUDA_GUARD_N.store(n, Release);
    total
}

/// Releases the guard's pieces.
fn cuda_guard_drop() {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    let n = CUDA_GUARD_N.swap(0, AcqRel);
    for i in 0..n {
        let _ = vm::release(CUDA_GUARD[2 * i].load(Relaxed));
    }
}

/// CUDA's block once it is there: a reservation of 4 GiB or more starting on a 4 GiB boundary of
/// the window (its base and size; asked while the guard's own pieces are released).
fn cuda_block() -> Option<(u64, u64)> {
    let query = vm::query;
    let mut b = CUDA_LO;
    while b < CUDA_HI {
        if let Some(info) = query(b).filter(|i| i.state != MEM_FREE && i.allocation == b) {
            // (Its size: its regions' together, parts of it may be committed.)
            let mut end = info.base + info.size;
            while let Some(i) = query(end).filter(|i| i.state != MEM_FREE && i.allocation == b) {
                end = i.base + i.size;
            }
            if end - b >= CUDA_BLOCK {
                return Some((b, end - b));
            }
        }
        b += CUDA_BLOCK;
    }
    None
}

/// Runs `f`, a call that may start CUDA (the game's vkCreateDevice with DLSS's extensions; NGX's
/// start on a driver that would start CUDA later), with CUDA's window free (`CUDA_LO`), and keeps
/// the window again afterwards unless CUDA's block is there by then. Once it is, a plain call.
pub fn with_cuda_window<R>(why: &str, f: impl FnOnce() -> R) -> R {
    use std::sync::atomic::Ordering::{Acquire, Release};
    static LOCK: Mutex<()> = Mutex::new(());
    let _l = LOCK.lock();
    if CUDA_DONE.load(Acquire) || !CUDA_MADE.load(Acquire) {
        return f();
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (below, _, _) = free_in(0x1_0000, CUDA_LO);
    let spare = {
        use std::sync::atomic::Ordering::Relaxed;
        let n = CUDA_GUARD_N.load(Relaxed);
        (0..n).map(|i| (CUDA_GUARD[2 * i].load(Relaxed), CUDA_GUARD[2 * i + 1].load(Relaxed))).find(|&(s, _)| s < CUDA_LO).map_or(0, |(_, len)| len)
    };
    cuda_guard_drop();
    let r = f();
    match cuda_block() {
        Some((b, n)) => {
            CUDA_DONE.store(true, Release);
            crate::info!(
                "address space: CUDA's block {b:#x}+{:.2} GiB made in {why} (its 8-12 GiB window kept free since the start; below 8 GiB {:.2} GiB free then and a spare of {:.2} GiB for the call's own memory)",
                gib(n),
                gib(below),
                gib(spare)
            );
        }
        None => {
            let back = cuda_guard_make();
            crate::debug!("address space: no CUDA block after {why}: its window kept again ({:.2} GiB)", gib(back));
        }
    }
    r
}

/// The address space at the start (`note_address_space`): CUDA's window's guard.
fn cuda_note() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    if !CUDA_MADE.load(Relaxed) {
        return String::new();
    }
    let held = CUDA_AT_START.load(Relaxed);
    format!(
        "; the 8-12 GiB window CUDA needs (DLSS) kept free until the GPU starts it: {:.2} GiB of it{}",
        held as f64 / (1u64 << 30) as f64,
        if held == CUDA_HI - CUDA_LO { "" } else { " (the rest held before the start)" }
    )
}

/// Whether the guest range is reserved (`reserve_guest_range_early`): the heap uses Windows'
/// own when it is not, so a failed start's report names only what really holds the range.
pub fn guest_range_reserved() -> bool {
    RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire)
}

/// What the starter claimed in this process before its first instruction and this process took
/// over (`starters_claim`): [the guest range, CUDA's window].
static CLAIM_TAKEN: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];

/// Whether [at, at+size) is the reservation the starter made in this process before its first
/// instruction (`hosted::run_host`, which sets `DS_CLAIMED=1` for its child only when it will try):
/// exactly one reserved allocation there, nothing committed (`which`: 0 the guest range, 1 CUDA's
/// window). Anything else (no starter, a claim refused, some other holder) goes the present way.
/// Allocates nothing.
fn starters_claim(which: usize, at: u64, size: u64) -> bool {
    if CLAIM_TAKEN[which].load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let ok = cfg!(windows) && env_is("DS_CLAIMED", "1") && vm::query(at).is_some_and(|i| i.allocation == at && i.base == at && i.size == size && i.state == MEM_RESERVE);
    if ok {
        CLAIM_TAKEN[which].store(true, std::sync::atomic::Ordering::Release);
    }
    ok
}

/// The starter's claim, for the log (`hosted::init`): whether this process took over the guest
/// range and CUDA's window from it.
pub fn claim_taken() -> (bool, bool) {
    use std::sync::atomic::Ordering::Relaxed;
    (CLAIM_TAKEN[0].load(Relaxed), CLAIM_TAKEN[1].load(Relaxed))
}

/// Guest address relocation (`platform::guestspace`) turned on, or why not: native Apple
/// silicon macOS, unless `DS_RELOCATE=0`. Once, right after the guest range is reserved (before
/// anything is mapped in it).
static RELOCATION: std::sync::OnceLock<Result<::platform::guestspace::Layout, &'static str>> = std::sync::OnceLock::new();

fn relocation_start() {
    RELOCATION.get_or_init(|| {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Err("guest addresses are the host's here");
        }
        if env_is("DS_RELOCATE", "0") {
            return Err("off (DS_RELOCATE=0)");
        }
        #[cfg(unix)]
        return ::platform::guestspace::init(GUEST_BASE, GUEST_END);
        #[cfg(not(unix))]
        Err("not on this host")
    });
}

/// `DS_RELOCATE_ALL=1`, a test of relocation with titles that need none: every window of the
/// guest range is relocated before the title maps anything, so all its memory is served from
/// the base view and every access translated code makes there is patched. (The windows keep
/// their identity reservation, inaccessible; the memory layer's records stay as they were.)
fn relocate_all_for_test() {
    #[cfg(unix)]
    {
        crate::info!("mem: {}", relocation_status());
        if !env_is("DS_RELOCATE_ALL", "1") {
            return;
        }
        // (Without it the test would test nothing, and pass: it did from 2026-12-28 to 12-30, the
        // alias slots where the view goes.)
        assert!(relocation_on() || !cfg!(all(target_os = "macos", target_arch = "aarch64")), "DS_RELOCATE_ALL: {}", relocation_status());
        if !relocation_on() {
            return;
        }
        let win = mixed_window();
        let _g = MIXED_LOCK.lock();
        let mut n = 0u64;
        // (The title's own memory: from `DS_RELOCATE_ALL_START` to below the modules
        // (`DS_RELOCATE_ALL_END`, hex, else 960 GiB);
        // the runtime's areas above, whose objects host code uses at their addresses, stay.)
        let end = env_hex("DS_RELOCATE_ALL_END").unwrap_or(0xf0_0000_0000).min(GUEST_END);
        let start = (env_hex("DS_RELOCATE_ALL_START").unwrap_or(GUEST_BASE).max(GUEST_BASE) - GUEST_BASE) / win * win + GUEST_BASE;
        for w in (start..end).step_by(win as usize) {
            if mixed_hole(w) || ::platform::guestspace::relocated(w) {
                continue;
            }
            if !::platform::guestspace::relocate(w, win) {
                crate::warn!("mem: DS_RELOCATE_ALL: the window {w:#x} could not be relocated");
                continue;
            }
            // (Its identity held inaccessible too: no host allocation may land there, where
            // `guestspace::host` would send it to the base view.)
            let h = ::platform::guestspace::host(w);
            let none = |at: u64| unsafe { libc::mmap(::platform::guestspace::host(at as u64) as *mut libc::c_void, win as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED | libc::MAP_NORESERVE, -1, 0) } as u64 == at;
            // (An identity something holds already, the start's reservation, stays as it is. Its
            // base view is left free: the memory layer makes the window there when the title
            // first maps in it, as for any window.)
            let _ = (none(w), h);
            n += 1;
        }
        crate::info!("mem: DS_RELOCATE_ALL: {n} windows of {} MiB relocated (test); {}", win >> 20, relocation_status());
    }
}

/// Whether guest address relocation is on (`relocation_start`).
pub fn relocation_on() -> bool {
    RELOCATION.get().is_some_and(|r| r.is_ok())
}

/// One line for the log: relocation's layout, or why it is off.
pub fn relocation_status() -> String {
    match RELOCATION.get() {
        Some(Ok(l)) => format!("guest relocation: on, base {:#x} (view {:#x}..{:#x}), {} window(s) of {} MiB relocated", l.base, l.view.0, l.view.1, ::platform::guestspace::relocated_windows(), ::platform::guestspace::WINDOW >> 20),
        Some(Err(e)) => format!("guest relocation: {e}"),
        None => "guest relocation: not started".into(),
    }
}

/// A fixed mapping over windows the host held at the start (`MIXED_HOLES`): each such window
/// of [a, a+n) relocated (`platform::guestspace`), reserved again in the base view and no longer
/// left out, so the mapping goes on as anywhere else. The title keeps its addresses; its memory
/// lives at the base view's. False, nothing changed: relocation is off, or the range also
/// covers windows that are the host's own addresses (a mapping is relocated whole or not at
/// all).
pub fn relocate_held(a: u64, n: u64) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    if !relocation_on() || n == 0 || a < GUEST_BASE || a + n > GUEST_END {
        return false;
    }
    let win = mixed_window();
    let (s, e) = (a & !(win - 1), (a + n).next_multiple_of(win));
    let _g = MIXED_LOCK.lock();
    if (s..e).step_by(win as usize).any(|w| !mixed_hole(w) && !::platform::guestspace::relocated(w)) {
        return false;
    }
    for w in (s..e).step_by(win as usize) {
        if !mixed_hole(w) {
            continue;
        }
        #[cfg(unix)]
        if !::platform::guestspace::relocate(w, win) {
            return false;
        }
        let r = if mixed() { vm::reserve_placeholder(w, win) } else { vm::reserve(w, win).map(|_| ()) };
        if let Err(err) = r {
            crate::warn!("mem: relocating the window {w:#x}: its base view at {:#x} could not be reserved (error {err})", ::platform::guestspace::host(w));
            return false;
        }
        let i = ((w - GUEST_BASE) >> mixed_shift()) as usize;
        MIXED_HOLES[i / 64].fetch_and(!(1 << (i % 64)), AcqRel);
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Relaxed) < 8 {
            crate::info!("mem: the window {w:#x}+{win:#x}, held by the host, is relocated to {:#x} (the title's fixed mapping {a:#x}+{n:#x})", ::platform::guestspace::host(w));
        }
    }
    true
}

/// One attempt at the whole range (`reserve_guest_range_early`).
fn reserve_guest_range_once() {
    let size = (GUEST_END - GUEST_BASE) as usize;
    // (`DS_SIM_OCCUPIED`, a test: part of the range taken first, as another program's module or
    // Windows' own threads' stacks took part of it on players' PCs (issue #15): `1` 64 KiB at
    // 16.25 GiB, `0x<address>` 64 KiB there, both left out since 2026-11-25 night
    // (`reserve_around_holes`); `big` 8 GiB, more than is left out: the start ends with status
    // 10, naming the region.)
    let sim = if env_is("DS_SIM_OCCUPIED", "1") {
        Some((GUEST_BASE + 0x1000_0000, 0x1_0000u64))
    } else if env_is("DS_SIM_OCCUPIED", "big") {
        Some((GUEST_BASE + 0x1000_0000, 8u64 << 30))
    } else {
        env_hex("DS_SIM_OCCUPIED").filter(|a| (GUEST_BASE..GUEST_END - 0x1_0000).contains(a)).map(|a| (a & !0xFFFF, 0x1_0000u64))
    };
    if let Some((a, n)) = sim {
        let _ = vm::reserve(a, n);
        crate::platform::memory_diagnostics::sim_module();
    }
    // Section-backed guest memory (no write watching: views have none).
    if env_is("DS_SECTIONS", "1") && crate::sections::reserve(GUEST_BASE, size as u64, DMEM_SIZE, ANON_SIZE).is_ok() {
        RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
        return;
    }
    // The mixed range (`mixed`): one placeholder, windows made at first use.
    if !env_is("DS_MIXED", "0") && !env_is("DS_WRITE_WATCH", "0") {
        if let Some(s) = env_u32("DS_MIXED_SHIFT").filter(|s| (MIXED_MIN_SHIFT..=30).contains(s)) {
            MIXED_SHIFT.store(s, std::sync::atomic::Ordering::Relaxed);
        }
        // (The range the starter claimed in this process before its first instruction, `hosted`:
        // taken over as it is, one placeholder; otherwise reserved here.)
        let p = if starters_claim(0, GUEST_BASE, size as u64) { Ok(()) } else { vm::reserve_placeholder(GUEST_BASE, size as u64) };
        // (Part of the range held already: the rest reserved around the windows it touches.)
        let err = p.err().unwrap_or(0);
        if p.is_ok() || reserve_around_holes() {
            MIXED.store(true, std::sync::atomic::Ordering::Release);
            WRITE_WATCH.store(true, std::sync::atomic::Ordering::Release);
            RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        WRITE_WATCH_ERROR.store(err, std::sync::atomic::Ordering::Release);
    }
    if !env_is("DS_WRITE_WATCH", "0") {
        match vm::reserve_watched(GUEST_BASE, size as u64) {
            Ok(_) => {
                WRITE_WATCH.store(true, std::sync::atomic::Ordering::Release);
                RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
                return;
            }
            Err(e) => WRITE_WATCH_ERROR.store(e, std::sync::atomic::Ordering::Release),
        }
    }
    if vm::reserve(GUEST_BASE, size as u64).is_ok() || reserve_guest_around_refused(false) {
        RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// `DS_SIM_LOW_VA=<GiB>` (a test, 1-64): that much address space reserved bottom-up in 64 MiB
/// pieces right after the guest range, as the process's own growth before its Vulkan device takes
/// it on some PCs (the heap's segments, hinted into the guest range, land low; other modules and
/// drivers add theirs): on a player's laptop the 8-12 GiB window CUDA needs was full by the
/// device's creation, and NVIDIA's driver ended the process inside vkCreateDevice (FINDINGS.md
/// 2026-12-01 "CUDA's window"). [GiB asked, bytes placed below 12 GiB, bytes placed above.]
static SIM_LOW_VA: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `DS_SIM_LOW_VA` (`SIM_LOW_VA`). Allocates nothing.
fn sim_low_va() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(gib) = env_u32("DS_SIM_LOW_VA").filter(|g| (1..=64).contains(g)) else { return };
    let want = (gib as u64) << 30;
    let piece = 64u64 << 20;
    let (mut low, mut high) = (0u64, 0u64);
    while low + high < want {
        let Ok(p) = vm::reserve(0, piece) else { break };
        if p < GUEST_BASE {
            low += piece;
        } else {
            high += piece;
        }
    }
    SIM_LOW_VA[0].store(gib as u64, Relaxed);
    SIM_LOW_VA[1].store(low, Relaxed);
    SIM_LOW_VA[2].store(high, Relaxed);
}

/// Free address space in [lo, hi): (bytes, the largest run's size and base).
fn free_in(lo: u64, hi: u64) -> (u64, u64, u64) {
    let (mut total, mut big, mut at) = (0u64, 0u64, 0u64);
    let mut a = lo;
    while a < hi {
        let Some(info) = vm::query(a as u64) else {
            break;
        };
        let (start, end) = (info.base, info.base + info.size);
        if info.state == MEM_FREE {
            let (s, e) = (start.max(lo), end.min(hi));
            total += e - s;
            if e - s > big {
                (big, at) = (e - s, s);
            }
        }
        a = end.max(a + 0x1_0000);
    }
    (total, big, at)
}

/// The address space below the guest range, once the log exists (with `DS_SIM_LOW_VA`'s pieces).
pub fn note_address_space() {
    use std::sync::atomic::Ordering::Relaxed;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (low, big, at) = free_in(0x1_0000, GUEST_BASE);
    let sim = SIM_LOW_VA[0].load(Relaxed);
    let sim = if sim == 0 {
        String::new()
    } else {
        format!(" (`DS_SIM_LOW_VA={sim}`: {:.2} GiB taken below 12 GiB, {:.2} GiB above the guest range)", gib(SIM_LOW_VA[1].load(Relaxed)), gib(SIM_LOW_VA[2].load(Relaxed)))
    };
    crate::info!("address space: {:.2} GiB free below 12 GiB, the largest run {:.2} GiB at {at:#x}{sim}{}", gib(low), gib(big), cuda_note());
}

/// The process's committed memory by area (issue #38: players ran out of commit with 40-44 GB of it
/// the game's, and the log said nothing of where it went): Windows' private usage and working set,
/// then the committed pages by kind and place: private ones inside the guest range, below it and
/// above it (the heap's segments, the drivers' and the port's own allocations), mapped sections and
/// modules. A line every two minutes (`start_commit_census`) and in the end's summary.
#[cfg(unix)]
pub fn commit_census() -> String {
    // (Linux: the kernel's own account of the process, `/proc/self/status`.)
    let st = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| st.lines().find_map(|l| l.strip_prefix(k)).and_then(|r| r.trim().trim_end_matches(" kB").trim().parse::<u64>().ok()).unwrap_or(0);
    let gib = |k: u64| k as f64 / (1u64 << 20) as f64;
    format!("memory: resident {:.2} GiB (anonymous {:.2}, file {:.2}, shared {:.2}), virtual {:.2} GiB (Linux)", gib(kb("VmRSS:")), gib(kb("RssAnon:")), gib(kb("RssFile:")), gib(kb("RssShmem:")), gib(kb("VmSize:")))
}

#[cfg(windows)]
pub fn commit_census() -> String {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let t0 = std::time::Instant::now();
    let (mut guest, mut low, mut high, mut mapped, mut image, mut regions) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    // (`DS_MEM_TOP=1`, diagnosis: the largest committed allocations outside the guest range, by
    // their allocation base: (committed bytes, regions, the protections seen).)
    let top_wanted = env_is("DS_MEM_TOP", "1");
    let mut by_base: std::collections::HashMap<u64, (u64, u32, u32)> = std::collections::HashMap::new();
    let mut a: u64 = 0x1_0000;
    let top: u64 = 0x7FFF_FFFE_0000;
    while a < top {
        let Some(info) = vm::query(a as u64) else {
            break;
        };
        let (start, size) = (info.base, info.size);
        regions += 1;
        if info.state == MEM_COMMIT {
            if top_wanted && !(GUEST_BASE..GUEST_END).contains(&start) && info.kind != MEM_IMAGE {
                let e = by_base.entry(info.allocation).or_insert((0, 0, 0));
                e.0 += size;
                e.1 += 1;
                e.2 |= info.protect;
            }
            match info.kind {
                MEM_PRIVATE if (GUEST_BASE..GUEST_END).contains(&start) => guest += size,
                MEM_PRIVATE if start < GUEST_BASE => low += size,
                MEM_PRIVATE => high += size,
                MEM_MAPPED => mapped += size,
                _ => image += size,
            }
        }
        a = (start + size).max(a + 0x1000);
    }
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) } != 0;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let top = if top_wanted {
        let mut v: Vec<(u64, (u64, u32, u32))> = by_base.into_iter().collect();
        v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        let n = v.len();
        let shown: Vec<String> = v.iter().take(16).map(|(b, (c, r, p))| format!("{b:#x} {:.0} MiB ({r} regions, protect {p:#x})", *c as f64 / (1u64 << 20) as f64)).collect();
        // (By kind, all of them: write-combined ones are the card's and the driver's.)
        let combined: Vec<u64> = v.iter().filter(|(_, (_, _, p))| p & PAGE_WRITECOMBINE != 0).map(|(_, (c, _, _))| *c).collect();
        let little = combined.iter().filter(|&&c| c < (16 << 20));
        let combined = format!("write-combined {:.2} GiB in {} ({:.2} GiB of it in {} under 16 MiB)", gib(combined.iter().sum()), combined.len(), gib(little.clone().sum()), little.count());
        let small: u64 = v.iter().filter(|(_, (c, _, _))| *c < (16 << 20)).map(|(_, (c, _, _))| *c).sum();
        format!("; largest of {n} allocations outside the guest range: {}; those under 16 MiB {:.2} GiB together; {combined}", shown.join(", "), gib(small))
    } else {
        String::new()
    };
    format!(
        "memory: private commit {:.2} GiB, working set {:.2} GiB (Windows); committed: guest range {:.2} GiB, below it {:.2}, above it {:.2}, mapped sections {:.2}, modules {:.2} ({regions} regions, {} ms){top}",
        if ok { gib(c.PrivateUsage as u64) } else { f64::NAN },
        if ok { gib(c.WorkingSetSize as u64) } else { f64::NAN },
        gib(guest),
        gib(low),
        gib(high),
        gib(mapped),
        gib(image),
        t0.elapsed().as_millis()
    )
}

/// What mimalloc really holds of Windows' commit: the committed bytes of every private allocation
/// outside the guest range with one of its pages in it (none: another heap).
#[cfg(windows)]
pub fn heap_commit() -> Option<u64> {
    // (By allocation: committed bytes, whether a page of the heap's was seen in it.)
    let mut by_base: std::collections::HashMap<u64, (u64, bool)> = std::collections::HashMap::new();
    let mut a: u64 = 0x1_0000;
    while a < 0x7FFF_FFFE_0000 {
        let Some(info) = vm::query(a) else {
            break;
        };
        let end = info.base + info.size;
        if info.state == MEM_COMMIT && info.kind == MEM_PRIVATE && info.protect == PAGE_READWRITE && !(GUEST_BASE..GUEST_END).contains(&info.base) {
            let e = by_base.entry(info.allocation).or_insert((0, false));
            e.0 += info.size;
            e.1 = e.1 || crate::heap::has_page(info.base, end);
        }
        a = end.max(a + 0x1000);
    }
    let held: u64 = by_base.values().filter(|e| e.1).map(|e| e.0).sum();
    (held != 0).then_some(held)
}

/// `commit_census` every two minutes (a thread of its own; nothing else waits for it).
pub fn start_commit_census() {
    let _ = std::thread::Builder::new().name("mem-census".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(120));
        crate::info!("{}", commit_census());
        VM_OBSERVER.log_device_memory();
    });
}


/// The mixed guest range (default; `DS_MIXED=0`, boot: one write-watched
/// reservation as before), first stage (FRONTEND2.md "GPU-quiet mappings on
/// sections"): the guest range is one placeholder,
/// and each 64 MiB window of it (`mixed_shift`: front end 2's chunks, the
/// import windows) is replaced at its first commit by a reserve-only private
/// allocation with write watching, in which pages are committed, decommitted
/// and protected as in the one reservation otherwise. No host call or
/// write-watch query may span two allocations (commits and protection
/// changes fail with error 487, decommits with 87:
/// `sections::tests::windowed_private_allocations`): they split at window
/// boundaries (`host_pieces`), and a take skips windows never made. Every
/// mapping is private so far (views for GPU-quiet mappings come next).
/// Write-watch queries in different allocations do not wait for each other
/// (in one they queue in the kernel, ~10 us more for each in flight): +5.3%
/// for front end 2 at the vista, +5.0% for the default (FINDINGS.md
/// 2026-10-29).
static MIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The window size as a power of two (`DS_MIXED_SHIFT=<21..30>`, boot; 26:
/// 64 MiB).
static MIXED_SHIFT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(26);
const MIXED_MIN_SHIFT: u32 = 21;
const MIXED_MAX_WINDOWS: usize = ((GUEST_END - GUEST_BASE) >> MIXED_MIN_SHIFT) as usize;
/// The windows made (their allocation in place), a bit each.
static MIXED_MADE: [std::sync::atomic::AtomicU64; MIXED_MAX_WINDOWS.div_ceil(64)] = [const { std::sync::atomic::AtomicU64::new(0) }; MIXED_MAX_WINDOWS.div_ceil(64)];
/// Windows of the mixed range left out at the reservation, a bit each: other memory of the
/// process sat in them (issue #15, 2026-11-25: on a player's PC the stacks of Windows' own
/// threads lay inside the range at every start, and the start ended with status 10). The guest
/// map holds them as taken (`note_host_holes`) and none is made (`mixed_make`).
static MIXED_HOLES: [std::sync::atomic::AtomicU64; MIXED_MAX_WINDOWS.div_ceil(64)] = [const { std::sync::atomic::AtomicU64::new(0) }; MIXED_MAX_WINDOWS.div_ceil(64)];
/// Windows left out (`MIXED_HOLES`) and what sat in them: (base, size, type) of at most 16
/// regions, kept without allocating for `note_host_holes`.
static HOLE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HOLE_OCC: [std::sync::atomic::AtomicU64; 48] = [const { std::sync::atomic::AtomicU64::new(0) }; 48];
static HOLE_OCC_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// At most this many windows are left out (4 GiB of 64 MiB windows): more is no stray block.
const MAX_HOLE_WINDOWS: usize = 64;
/// The guest map's name for a window left out (`note_host_holes`; `map` never replaces one).
use ::platform::guestmem::HOST_HOLE_NAME;
/// The main module's fixed place (`MODULE_BASE`, its image and trampolines): a held window there
/// fails the reservation as before (status 10 naming the region) instead of the module's load.
const MODULE_SPAN: u64 = 256 << 20;

/// `HOLE_OCC`'s type for the windows the host refused (`claim_by_halves`,
/// `probe_refused_as`); their base is 0 and their size the refused windows' total.
const HOST_REFUSED: u64 = 1;
/// At most this many refused windows (1 TiB of 64 MiB windows): more is not a host reservation
/// but placeholders not working at all.
const MAX_REFUSED_WINDOWS: usize = 16384;

/// Claims the windows [s, e) as placeholders and keeps what it gets: a run the host refuses is
/// claimed by halves, down to the single windows it refuses, which are left out (`MIXED_HOLES`). So
/// one refused place costs its own window and nothing else. The windows refused. Allocates nothing.
fn claim_by_halves(s: u64, e: u64) -> usize {
    let win = mixed_window();
    by_halves(s, e, win, &mut |s, e| vm::reserve_placeholder(s, e - s).is_ok(), &mut |w| {
        let i = ((w - GUEST_BASE) >> mixed_shift()) as usize;
        MIXED_HOLES[i / 64].fetch_or(1 << (i % 64), std::sync::atomic::Ordering::Relaxed);
    })
}

/// `claim` tried on [s, e), a run of windows of `win` bytes, a run it refuses by halves;
/// `left_out` gets each single window refused. How many those were.
fn by_halves(s: u64, e: u64, win: u64, claim: &mut dyn FnMut(u64, u64) -> bool, left_out: &mut dyn FnMut(u64)) -> usize {
    if s >= e || claim(s, e) {
        return 0;
    }
    if e - s <= win {
        left_out(s);
        return 1;
    }
    let mid = s + ((e - s) / win / 2).max(1) * win;
    by_halves(s, mid, win, claim, left_out) + by_halves(mid, e, win, claim, left_out)
}

/// Whether [s, e) (whole windows) can be reserved, with placeholders (`placeholder`) or plain; the
/// windows of it that cannot are marked in `MIXED_HOLES` and counted in `refused`. False: more than
/// `MAX_REFUSED_WINDOWS` refused. Allocates nothing.
fn probe_refused_as(s: u64, e: u64, win: u64, shift: u32, refused: &mut usize, placeholder: bool) -> bool {
    if s >= e {
        return true;
    }
    let p = if placeholder { vm::reserve_placeholder(s, e - s) } else { vm::reserve(s, e - s).map(|_| ()) };
    if p.is_ok() {
        let _ = vm::release(s);
        return true;
    }
    if e - s <= win {
        let i = ((s - GUEST_BASE) >> shift) as usize;
        MIXED_HOLES[i / 64].fetch_or(1 << (i % 64), std::sync::atomic::Ordering::Relaxed);
        *refused += 1;
        return *refused <= MAX_REFUSED_WINDOWS;
    }
    let mid = s + ((e - s) / win / 2).max(1) * win;
    probe_refused_as(s, mid, win, shift, refused, placeholder) && probe_refused_as(mid, e, win, shift, refused, placeholder)
}

/// The guest range reserved in pieces (placeholders or plain reservations) around the spans
/// the host refuses (`probe_refused_as`), left out as `reserve_around_holes` leaves out held
/// windows; `note_host_holes` enters them in the guest map. False, nothing kept: nothing
/// refused (the whole range failed for another reason), too much, the main module's place, or
/// a piece failed. Allocates nothing.
pub fn reserve_guest_around_refused(placeholder: bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let (win, shift) = (mixed_window(), mixed_shift());
    let mut refused = 0usize;
    // (The modules' range must be free: on native ARM macOS it is above the host's, `MODULE_BASE`.)
    let module_needed = true;
    if !probe_refused_as(GUEST_BASE, GUEST_END, win, shift, &mut refused, placeholder) || refused == 0 || (module_needed && mixed_hole(MODULE_BASE)) {
        MIXED_HOLES.iter().for_each(|b| b.store(0, Relaxed));
        return false;
    }
    let mut w = GUEST_BASE;
    while w < GUEST_END {
        if mixed_hole(w) {
            w += win;
            continue;
        }
        let s = w;
        while w < GUEST_END && !mixed_hole(w) {
            w += win;
        }
        let p = if placeholder { vm::reserve_placeholder(s, w - s) } else { vm::reserve(s, w - s).map(|_| ()) };
        if p.is_err() {
            return false;
        }
    }
    HOLE_OCC[0].store(0, Relaxed);
    HOLE_OCC[1].store((refused as u64) << shift, Relaxed);
    HOLE_OCC[2].store(HOST_REFUSED, Relaxed);
    HOLE_OCC_N.store(1, Relaxed);
    HOLE_COUNT.store(refused, Relaxed);
    true
}

/// Whether the window holding guest address `a` was left out (`MIXED_HOLES`).
fn mixed_hole(a: u64) -> bool {
    if !(GUEST_BASE..GUEST_END).contains(&a) {
        return false;
    }
    let w = ((a - GUEST_BASE) >> mixed_shift()) as usize;
    MIXED_HOLES[w / 64].load(std::sync::atomic::Ordering::Acquire) >> (w % 64) & 1 != 0
}

/// The title touched a window left out at the start, or asked for one by address: what the player
/// is told if the game has to end (`fatal_text`).
static LEFT_OUT_MISSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Notes that the title needs the left-out window at `a`, if `a` lies in one.
pub fn note_left_out(a: u64) -> bool {
    let hole = mixed_hole(a);
    if hole {
        LEFT_OUT_MISSED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    hole
}

/// Whether the title needed a window left out at the start (`note_left_out`).
#[cfg(windows)]
pub fn left_out_missed() -> bool {
    LEFT_OUT_MISSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The mixed range claimed in pieces, one placeholder for each run of windows nothing holds yet,
/// the windows other memory of the process holds left out (`MIXED_HOLES`). Memory that lands in the
/// range between the look and the claim costs its own window too (`claim_by_halves`): until
/// 2026-12-24 it cost the write watching of the whole range (one start of 115 on a Windows PC, 9
/// frames a second instead of 55 for the session). False, nothing kept: more than
/// `MAX_HOLE_WINDOWS` windows held or `MAX_REFUSED_WINDOWS` refused, or the main module's place
/// taken. Allocates nothing (it may run inside the heap's first allocation).
fn reserve_around_holes() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let win = mixed_window();
    let shift = mixed_shift();
    let clear = || MIXED_HOLES.iter().for_each(|b| b.store(0, Relaxed));
    let (mut holes, mut occ) = (0usize, 0usize);
    let mut addr = GUEST_BASE;
    while addr < GUEST_END {
        let Some(info) = vm::query(addr as u64) else {
            clear();
            return false;
        };
        let (start, end) = (info.base, info.base + info.size);
        if info.state != MEM_FREE {
            if occ < 16 {
                HOLE_OCC[3 * occ].store(start, Relaxed);
                HOLE_OCC[3 * occ + 1].store(end - start, Relaxed);
                HOLE_OCC[3 * occ + 2].store(info.kind as u64, Relaxed);
                occ += 1;
            }
            if start < MODULE_BASE + MODULE_SPAN && MODULE_BASE < end {
                clear();
                return false;
            }
            let mut w = start.max(GUEST_BASE) & !(win - 1);
            while w < end.min(GUEST_END) {
                let i = ((w - GUEST_BASE) >> shift) as usize;
                if MIXED_HOLES[i / 64].fetch_or(1 << (i % 64), Relaxed) >> (i % 64) & 1 == 0 {
                    holes += 1;
                }
                w += win;
            }
            if holes > MAX_HOLE_WINDOWS {
                clear();
                return false;
            }
        }
        addr = end.max(addr + PAGE);
    }
    // (`DS_SIM_LANDS=1`, a test: 64 KiB that land in the range right here.)
    if env_is("DS_SIM_LANDS", "1") {
        let _ = vm::reserve(MMAP_BASE + (5 << 30), 0x1_0000);
    }
    // (Refused too, although VirtualQuery calls them free: Wine on macOS, the kernel's own
    // reservation of 63-448 GiB in every Apple silicon process, which Wine does not know of.)
    let mut refused = 0usize;
    let mut w = GUEST_BASE;
    while w < GUEST_END {
        if mixed_hole(w) {
            w += win;
            continue;
        }
        let s = w;
        while w < GUEST_END && !mixed_hole(w) {
            w += win;
        }
        refused += claim_by_halves(s, w);
    }
    if refused > MAX_REFUSED_WINDOWS || (0..MODULE_SPAN.div_ceil(win)).any(|k| mixed_hole(MODULE_BASE + k * win)) {
        // (Every window not left out is ours; each piece starts at one, and a release anywhere else
        // in a piece is refused.)
        let mut w = GUEST_BASE;
        while w < GUEST_END {
            if !mixed_hole(w) {
                let _ = vm::release(w);
            }
            w += win;
        }
        clear();
        return false;
    }
    if refused > 0 && occ < 16 {
        HOLE_OCC[3 * occ].store(0, Relaxed);
        HOLE_OCC[3 * occ + 1].store((refused as u64) << shift, Relaxed);
        HOLE_OCC[3 * occ + 2].store(HOST_REFUSED, Relaxed);
        occ += 1;
    }
    holes += refused;
    HOLE_COUNT.store(holes, Relaxed);
    HOLE_OCC_N.store(occ, Relaxed);
    true
}

/// The windows the reservation left out (`reserve_around_holes`), once the log exists: logged
/// with what sat in them, and entered in the guest map as taken, so no mapping is placed there.
pub fn note_host_holes() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = HOLE_COUNT.load(Relaxed);
    if n == 0 {
        return;
    }
    let win = mixed_window();
    let mut runs = Vec::new();
    let mut w = GUEST_BASE;
    while w < GUEST_END {
        if !mixed_hole(w) {
            w += win;
            continue;
        }
        let s = w;
        while w < GUEST_END && mixed_hole(w) {
            w += win;
        }
        runs.push((s, w - s));
    }
    let occ: Vec<String> = (0..HOLE_OCC_N.load(Relaxed))
        .map(|i| {
            let (b, z, t) = (HOLE_OCC[3 * i].load(Relaxed), HOLE_OCC[3 * i + 1].load(Relaxed), HOLE_OCC[3 * i + 2].load(Relaxed) as u32);
            let kind = match t {
                MEM_IMAGE => "a module",
                MEM_MAPPED => "a mapped file",
                t if t as u64 == HOST_REFUSED => "spans the host refused to reserve, in total",
                _ => "private memory",
            };
            let mut name = [0u16; 512];
            #[cfg(windows)]
            let len = if t == MEM_IMAGE || t == MEM_MAPPED {
                unsafe { windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW(windows_sys::Win32::System::Threading::GetCurrentProcess(), b as _, name.as_mut_ptr(), name.len() as u32) as usize }
            } else {
                0
            };
            #[cfg(not(windows))]
            let len = { let _ = (b, t); 0usize };
            let file = if len > 0 { format!(" {}", users_folder_hidden(&crate::log::redact(&String::from_utf16_lossy(&name[..len.min(name.len())])))) } else { String::new() };
            format!("{b:#x}+{z:#x} {kind}{file}")
        })
        .collect();
    let list: Vec<String> = runs.iter().map(|&(s, z)| format!("{s:#x}+{z:#x}")).collect();
    crate::info!("mem: the guest range is reserved around {n} window(s) of {} MiB that other memory of this process held at the start ({}); held there: {}", win >> 20, list.join(", "), occ.join("; "));
    let mut st = MEM.lock();
    for &(s, z) in &runs {
        st.vmas.insert(s, Vma { start: s, size: z, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: HOST_HOLE_NAME.to_string(), slots: 0, off: 0, born: 0 });
    }
}

/// Serializes the making of windows.
static MIXED_LOCK: Mutex<()> = Mutex::new(());
/// [windows made, failures to make one, host calls split at a window
/// boundary, takes split].
static MIXED_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Takes split at window boundaries by caller (`WW_WHO_NAMES`).
static MIXED_SPLIT_WHO: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
const _: () = assert!(GUEST_BASE % (1 << 30) == 0 && GUEST_END % (1 << 30) == 0);

/// The windows' size as a power of two (`MIXED_SHIFT`).
#[inline]
fn mixed_shift() -> u32 {
    MIXED_SHIFT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The windows' size.
#[inline]
fn mixed_window() -> u64 {
    1 << mixed_shift()
}

/// Environment variable `name` (ASCII) as a decimal number, read without
/// allocating (`env_is`).
fn env_u32(name: &str) -> Option<u32> {
    use crate::platform::os::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 16];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let mut v = 0u32;
    for &c in &buf[..len] {
        let d = (c as u32).checked_sub('0' as u32).filter(|d| *d < 10)?;
        v = v.checked_mul(10)?.checked_add(d)?;
    }
    Some(v)
}

/// Environment variable `name` (ASCII) as a hexadecimal number (`0x` first), read without
/// allocating (`env_is`).
fn env_hex(name: &str) -> Option<u64> {
    use crate::platform::os::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 24];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len < 3 || len >= buf.len() || buf[0] != '0' as u16 || (buf[1] | 0x20) != 'x' as u16 {
        return None;
    }
    let mut v = 0u64;
    for &c in &buf[2..len] {
        let d = (c as u8 as char).to_digit(16).filter(|_| c < 128)? as u64;
        v = v.checked_mul(16)?.checked_add(d)?;
    }
    Some(v)
}

/// The mixed guest range is on (unless `DS_MIXED=0`; set at the reservation).
pub fn mixed() -> bool {
    MIXED.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether the window holding guest address `a` has its allocation.
fn mixed_made(a: u64) -> bool {
    if !(GUEST_BASE..GUEST_END).contains(&a) {
        return false;
    }
    let w = ((a - GUEST_BASE) >> mixed_shift()) as usize;
    MIXED_MADE[w / 64].load(std::sync::atomic::Ordering::Acquire) >> (w % 64) & 1 != 0
}

/// Makes the allocations of the windows overlapping guest [a, e) that have
/// none (their placeholders split off and replaced); the Win32 error.
fn mixed_make(a: u64, e: u64) -> Result<(), u32> {
    use std::sync::atomic::Ordering;
    let win = mixed_window();
    let mut w = a & !(win - 1);
    while w < e {
        // (Left out at the reservation: other memory of the process is in it.)
        if mixed_hole(w) {
            MIXED_STATS[1].fetch_add(1, Ordering::Relaxed);
            crate::warn!("mem: the guest range's window {w:#x} was left out at the start (other memory of the process is in it): no mapping there");
            return Err(487);
        }
        if !mixed_made(w) && !view_window(w) {
            let _g = MIXED_LOCK.lock();
            if !mixed_made(w) {
                if let Err(err) = crate::sections::isolate(w, win) {
                    MIXED_STATS[1].fetch_add(1, Ordering::Relaxed);
                    crate::warn!("mem: making the mixed range's window {w:#x}: {err}");
                    return Err(0);
                }
                let p = vm::replace_placeholder_watched(w, win);
                if let Err(err) = p {
                    MIXED_STATS[1].fetch_add(1, Ordering::Relaxed);
                    crate::warn!("mem: making the mixed range's window {w:#x}: error {err}");
                    return Err(err);
                }
                let i = ((w - GUEST_BASE) >> mixed_shift()) as usize;
                MIXED_MADE[i / 64].fetch_or(1 << (i % 64), Ordering::AcqRel);
                MIXED_STATS[0].fetch_add(1, Ordering::Relaxed);
                if let Some(p) = VM_OBSERVER.traced(w, w + win) {
                    VM_OBSERVER.trace_event(p, &format!("its mixed window {w:#x} made"));
                }
            }
        }
        w += win;
    }
    Ok(())
}

/// The pieces of guest [a, e) one host memory call may take: all of it, or
/// with the mixed range (`mixed`) its part in each window.
pub(crate) fn host_pieces(a: u64, e: u64) -> impl Iterator<Item = (u64, u64)> {
    if mixed() && e > a && a >> mixed_shift() != (e - 1) >> mixed_shift() {
        MIXED_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    window_pieces(a, e)
}

/// `host_pieces` without its count (takes count their own).
fn window_pieces(a: u64, e: u64) -> impl Iterator<Item = (u64, u64)> {
    let split = mixed();
    let win = mixed_window();
    let mut p = a;
    std::iter::from_fn(move || {
        if p >= e {
            return None;
        }
        let q = if split { ((p | (win - 1)) + 1).min(e) } else { e };
        let r = (p, q);
        p = q;
        Some(r)
    })
}

/// `DS_MIXED_VIEWS=<name>:<hex size>,...` (boot; the mixed range): direct
/// mappings of that name and size map their whole windows that are still
/// placeholders as views of the direct-memory section at their physical
/// offset, each with an alias view that GPU imports are made of (FRONTEND2.md
/// "GPU-quiet mappings on sections", step 2); their other parts stay private.
/// Takes in view windows are the residency's protection tracking through the
/// host (`gpu::resident::take_written`), and front end 2 may arm the
/// GPU-written pages there (`fe2::try_arm`): the pages the GPU writes through
/// its imports are never the ones protected.
fn view_rules() -> &'static [(String, u64)] {
    static R: std::sync::OnceLock<Vec<(String, u64)>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        let Ok(v) = std::env::var("DS_MIXED_VIEWS") else { return Vec::new() };
        v.split(',')
            .filter_map(|r| {
                let (name, size) = r.split_once(':')?;
                Some((name.trim().to_string(), u64::from_str_radix(size.trim().trim_start_matches("0x"), 16).ok()?))
            })
            .collect()
    })
}

/// The view windows (`view_rules`), a bit each.
static MIXED_VIEW: [std::sync::atomic::AtomicU64; MIXED_MAX_WINDOWS.div_ceil(64)] = [const { std::sync::atomic::AtomicU64::new(0) }; MIXED_MAX_WINDOWS.div_ceil(64)];
/// A window was made a view: the per-window checks run from then on.
static VIEWS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Each view window's alias slot.
static VIEW_SLOTS: Mutex<BTreeMap<u64, u8>> = Mutex::new(BTreeMap::new());
/// [windows made views, released, made private again, windows of chosen
/// mappings left private (made already), takes of view windows, pages they
/// reported, their ns].
static VIEW_STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Some window of the mixed range is (or was) a view (`view_rules`).
#[inline]
pub fn views_on() -> bool {
    VIEWS_ON.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether guest address `a` lies in a view window.
#[inline]
pub fn view_window(a: u64) -> bool {
    if !views_on() || !(GUEST_BASE..GUEST_END).contains(&a) {
        return false;
    }
    let w = ((a - GUEST_BASE) >> mixed_shift()) as usize;
    MIXED_VIEW[w / 64].load(std::sync::atomic::Ordering::Acquire) >> (w % 64) & 1 != 0
}

/// Whether every window of [a, e) is a view window.
pub fn view_span(a: u64, e: u64) -> bool {
    if !views_on() || e <= a {
        return false;
    }
    let win = mixed_window();
    let mut w = a & !(win - 1);
    while w < e {
        if !view_window(w) {
            return false;
        }
        w += win;
    }
    true
}

/// [lo, hi) clipped to the windows around `a` backed as its own is (views or
/// private memory): one GPU import cannot be of both.
pub fn same_backing(a: u64, lo: u64, hi: u64) -> (u64, u64) {
    if !views_on() {
        return (lo, hi);
    }
    let win = mixed_window();
    let v = view_window(a);
    let mut s = a & !(win - 1);
    while s > lo && s > GUEST_BASE && view_window(s - win) == v {
        s -= win;
    }
    let mut e = (a & !(win - 1)) + win;
    while e < hi && e < GUEST_END && view_window(e) == v {
        e += win;
    }
    (lo.max(s), hi.min(e))
}

/// Advances when a window becomes a view or private memory (`set_view`): what `same_backing` says
/// holds for one value.
pub static VIEW_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn set_view(w: u64, on: bool) {
    use std::sync::atomic::Ordering;
    let i = ((w - GUEST_BASE) >> mixed_shift()) as usize;
    if on {
        MIXED_VIEW[i / 64].fetch_or(1 << (i % 64), Ordering::AcqRel);
    } else {
        MIXED_VIEW[i / 64].fetch_and(!(1 << (i % 64)), Ordering::AcqRel);
    }
    VIEW_GEN.fetch_add(1, Ordering::AcqRel);
}

/// The parts of guest [a, e) outside view windows.
fn private_parts(a: u64, e: u64) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (p, q) in window_pieces(a, e) {
        if view_window(p) {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.1 == p => last.1 = q,
            _ => out.push((p, q)),
        }
    }
    out
}

/// Maps the whole windows of the chosen direct mapping [addr, addr+size)
/// (physical `phys`) that are still placeholders as views with aliases
/// (`view_rules`); returns how many.
fn mixed_views_make(addr: u64, size: u64, phys: u64, prot: u32) -> u64 {
    use crate::sections::{self as sec, Sec};
    use std::sync::atomic::Ordering;
    let win = mixed_window();
    let (mut w, end) = (addr.next_multiple_of(win), (addr + size) & !(win - 1));
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::info!("mem: chosen mapping {addr:#x}+{size:#x}: whole windows {w:#x}..{end:#x} (sections made: {})", sec::ready());
    }
    if w >= end {
        return 0;
    }
    if !sec::ready() {
        if let Err(e) = sec::reserve_aliases(GUEST_BASE, GUEST_END - GUEST_BASE, DMEM_SIZE, ANON_SIZE) {
            crate::warn!("mem: the mixed range's views need the sections and alias ranges: error {e} (mappings stay private)");
            return 0;
        }
    }
    let mut made = 0;
    while w < end {
        if mixed_made(w) || view_window(w) {
            VIEW_STATS[3].fetch_add(1, Ordering::Relaxed);
            w += win;
            continue;
        }
        let off = phys + (w - addr);
        VM_OBSERVER.before_map_reuse(w, win, true, off);
        // (The alias first, outside the guard, as in `section_commit`.)
        let slot = match sec::map_alias(w, win, Sec::Dmem, off) {
            Ok(slot) => slot,
            Err(e) => {
                crate::warn!("mem: the mixed range's view at {w:#x}: {e} (the window stays private)");
                w += win;
                continue;
            }
        };
        let _arm = VM_OBSERVER.changing(w, win);
        match sec::map_new_view(w, win, Sec::Dmem, off, win_prot(prot)) {
            Ok(()) => {
                VIEW_SLOTS.lock().insert(w, slot);
                VIEWS_ON.store(true, Ordering::Release);
                set_view(w, true);
                VM_OBSERVER.settled(w, win);
                VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                made += 1;
            }
            Err(e) => {
                crate::warn!("mem: the mixed range's view at {w:#x}: {e} (the window stays private)");
                sec::alias_unref(w, win, slot, |_, _, _| false);
            }
        }
        w += win;
    }
    made
}

/// Unmaps view window `w`: its guest view now (a placeholder again), its
/// alias once no GPU import may use it (`sections::alias_unref`).
fn mixed_view_release(w: u64) {
    let win = mixed_window();
    {
        let _readers_out = GUEST_READERS.write();
        let _arm = VM_OBSERVER.changing(w, win);
        if let Err(e) = crate::sections::unmap_view(w) {
            crate::warn!("mem: {e}");
        }
        set_view(w, false);
        VM_OBSERVER.settled(w, win);
    }
    if let Some(slot) = VIEW_SLOTS.lock().remove(&w) {
        crate::sections::alias_unref(w, win, slot, |a, n, s| VM_OBSERVER.import_in_use_in(a, n, s));
    }
    VIEW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// View window `w` becomes private memory with the same contents (its
/// mapping is split inside it: views cannot be unmapped in part): GPU work
/// writing it through its alias is waited for, its pages copied out, the
/// view released, the window made private and its pages committed with the
/// copy and the mapping's protection `prot`.
fn mixed_view_privatize(w: u64, prot: u32) {
    use std::sync::atomic::Ordering;
    let win = mixed_window();
    if let Some(seq) = VM_OBSERVER.wait_private_copy(w, win) {
        crate::warn!("mem: view window {w:#x} made private while batch {seq} may still write it");
    }
    let mut copy = vec![0u8; win as usize];
    {
        let _readers_out = GUEST_READERS.write();
        let _arm = VM_OBSERVER.changing(w, win);
        // (Readable first: the guest's protection may forbid our reads.)
        let _ = vm::protect(w, win, PAGE_READONLY);
        unsafe { std::ptr::copy_nonoverlapping(::platform::guestspace::host(w as u64) as *const u8, copy.as_mut_ptr(), win as usize) };
        if let Err(e) = crate::sections::unmap_view(w) {
            crate::warn!("mem: {e}");
        }
        set_view(w, false);
        VM_OBSERVER.settled(w, win);
    }
    if let Some(slot) = VIEW_SLOTS.lock().remove(&w) {
        crate::sections::alias_unref(w, win, slot, |a, n, s| VM_OBSERVER.import_in_use_in(a, n, s));
    }
    let ok = mixed_make(w, w + win).is_ok() && {
        let _readers_out = GUEST_READERS.write();
        let _arm = VM_OBSERVER.changing(w, win);
        let committed = vm::commit(w, win, PAGE_READWRITE).is_ok();
        if committed {
            unsafe { std::ptr::copy_nonoverlapping(copy.as_ptr(), ::platform::guestspace::host(w as u64) as *mut u8, win as usize) };
            let _ = vm::protect(w, win, win_prot(prot));
        }
        VM_OBSERVER.settled(w, win);
        committed
    };
    let n = VIEW_STATS[2].fetch_add(1, Ordering::Relaxed);
    if !ok {
        crate::error!("mem: view window {w:#x} could not be made private: its contents are lost");
    } else if n < 8 {
        crate::info!("mem: view window {w:#x} made private (its mapping split inside it)");
    }
}

/// The views' part of the mixed range's state.
fn views_state() -> String {
    let v: Vec<u64> = VIEW_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    format!(
        "; views ({}): {} windows made ({} MiB live), {} released, {} made private again, {} windows of chosen mappings left private; {} takes of view windows ({:.2} us each) reported {} pages{}",
        view_rules().iter().map(|(n, s)| format!("'{n}' of {} MiB", s >> 20)).collect::<Vec<_>>().join(", "),
        v[0],
        VIEW_SLOTS.lock().len() as u64 * (mixed_window() >> 20),
        v[1],
        v[2],
        v[3],
        v[4],
        v[6] as f64 / v[4].max(1) as f64 / 1000.0,
        v[5],
        VM_OBSERVER.view_census()
    )
}

/// The mixed range's state, for the start-up log and the status.
fn mixed_state() -> String {
    let v: Vec<u64> = MIXED_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    let who: Vec<String> = WW_WHO_NAMES.iter().zip(MIXED_SPLIT_WHO.iter()).map(|(n, c)| (n, c.load(std::sync::atomic::Ordering::Relaxed))).filter(|(_, c)| *c > 0).map(|(n, c)| format!("{n} {c}")).collect();
    let views = if view_rules().is_empty() { String::new() } else { views_state() };
    format!("mixed range: {} windows of {} MiB made ({} failed), {} host calls and {} takes split at window boundaries (takes by caller: {}){views}", v[0], mixed_window() >> 20, v[1], v[2], v[3], who.join(", "))
}

/// Whether CPU writes to the guest range are tracked (`take_written`):
/// write watching, or page protection for section-backed memory.
pub fn write_watched() -> bool {
    WRITE_WATCH.load(std::sync::atomic::Ordering::Acquire) || crate::sections::on()
}

/// Write watching of the guest range, for the start-up log.
pub fn write_watch_state() -> String {
    match (write_watched(), WRITE_WATCH_ERROR.load(std::sync::atomic::Ordering::Acquire)) {
        (true, _) if mixed() => format!("on ({})", mixed_state()),
        (true, _) => "on".into(),
        (false, 0) => "off".into(),
        (false, e) => format!("off (reserving with write watch failed: error {e})"),
    }
}

/// Statistics of `take_written`: [calls, ns, pages reported].
pub static WRITE_WATCH_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Takes that the probe query found clean (`tune ww_probe`).
pub static PROBE_CLEAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `take_written` by caller (`WW_WHO_NAMES`) and by size (log2 of the 4 KiB
/// pages, the last bucket 2^20 and more): [calls, ns, found clean by the
/// probe] (profile windows).
pub static WW_BY_WHO: [[std::sync::atomic::AtomicU64; 3]; 10] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 10];
pub static WW_BY_SIZE: [[std::sync::atomic::AtomicU64; 3]; 21] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 21];
pub const WW_WHO_NAMES: [&str; 10] = ["copy-cache checks", "copy-cache inserts", "homes watch", "texture scrubbing", "texture re-uploads", "homes candidates", "shadow windows", "other", "resident data", "front end 2"];
/// `take_written` for front end 2's placements (`gpu::fe2`).
pub const WW_WHO_FE2: usize = 9;

/// Queries in flight (`InFlight`), and the calls and ns by how many other
/// queries were in flight when each began (0..7, 8 or more).
static WW_INFLIGHT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WW_BY_CONC: [[std::sync::atomic::AtomicU64; 3]; 9] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 9];

/// A query in flight (counted while it lives); `others`: those in flight
/// when it began.
struct InFlight {
    others: u64,
}

impl InFlight {
    fn new() -> InFlight {
        InFlight { others: WW_INFLIGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        WW_INFLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The slow ones by caller: [of 1 ms or more, of 5 ms or more, their ns,
/// the longest's ns] (stutters' takes of a few pages took 12-16 ms at
/// Castlewall's arrival, FINDINGS.md 2026-10-31).
pub static WW_TAIL: [[std::sync::atomic::AtomicU64; 4]; 10] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 10];

fn ww_note(who: usize, pages: u64, ns: u64, clean: bool, others: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if ns >= 1_000_000 {
        let t = &WW_TAIL[who.min(9)];
        t[0].fetch_add(1, Relaxed);
        if ns >= 5_000_000 {
            t[1].fetch_add(1, Relaxed);
        }
        t[2].fetch_add(ns, Relaxed);
        t[3].fetch_max(ns, Relaxed);
    }
    let b = (64 - pages.max(1).leading_zeros() as usize - 1).min(20);
    for s in [&WW_BY_WHO[who.min(9)], &WW_BY_SIZE[b], &WW_BY_CONC[(others as usize).min(8)]] {
        s[0].fetch_add(1, Relaxed);
        s[1].fetch_add(ns, Relaxed);
        s[2].fetch_add(clean as u64, Relaxed);
    }
}

/// The breakdown of `take_written` since the last profile reset.
pub fn ww_lines() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let f = |s: &[std::sync::atomic::AtomicU64; 3]| {
        let n = s[0].load(Relaxed);
        format!("{n} ({:.1} us, {} clean)", s[1].load(Relaxed) as f64 / n.max(1) as f64 / 1000.0, s[2].load(Relaxed))
    };
    let who: Vec<String> = WW_WHO_NAMES.iter().zip(WW_BY_WHO.iter()).filter(|(_, s)| s[0].load(Relaxed) > 0).map(|(n, s)| format!("{n} {}", f(s))).collect();
    let size: Vec<String> = WW_BY_SIZE.iter().enumerate().filter(|(_, s)| s[0].load(Relaxed) > 0).map(|(k, s)| format!("{}+ {}", 1u64 << k, f(s))).collect();
    let conc: Vec<String> = WW_BY_CONC.iter().enumerate().filter(|(_, s)| s[0].load(Relaxed) > 0).map(|(k, s)| format!("{k}{} {}", if k == 8 { "+" } else { "" }, f(s))).collect();
    let tail: Vec<String> = WW_WHO_NAMES
        .iter()
        .zip(WW_TAIL.iter())
        .filter(|(_, t)| t[0].load(Relaxed) > 0)
        .map(|(n, t)| format!("{n} {} (5 ms or more {}; {} ms, longest {:.1} ms)", t[0].load(Relaxed), t[1].load(Relaxed), t[2].load(Relaxed) / 1_000_000, t[3].load(Relaxed) as f64 / 1e6))
        .collect();
    format!("    write-watch queries by caller: {}\n    by pages: {}\n    by other queries in flight when one began: {}\n    of 1 ms or more by caller: {}\n", who.join(", "), size.join(", "), conc.join(", "), tail.join(", ")) + &ww_census_lines()
}

pub fn ww_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    for c in WW_BY_WHO.iter().chain(WW_BY_SIZE.iter()).chain(WW_BY_CONC.iter()).flatten().chain(WW_TAIL.iter().flatten()) {
        c.store(0, Relaxed);
    }
}

/// The 4 KiB pages of guest [base, base+size) the CPU wrote since they were
/// last taken (their write marks are reset), into `out` (page addresses);
/// None without write watching or when the query fails (treat as written).
/// `who`: the caller (`WW_WHO_NAMES`; statistics).
/// Whether the CPU wrote guest page `page` (4 KiB) since its last take,
/// without resetting anything (a diagnosis's look: `DS_IMPORT_AUDIT_GPU`).
/// None: not write-watched memory or the query failed.
pub fn written_since_take(page: u64) -> Option<bool> {
    let mut addrs = [0u64; 1];
    vm::written(page & !4095, 4096, false, &mut addrs).ok().map(|count| count != 0)
}

pub fn take_written(base: u64, size: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    let first = out.len();
    let r = take_written_census(base, size, out, who);
    if ww_census_on() && out.len() > first {
        ww_census(&out[first..]);
    }
    // (Pages found written lose their zero-known bits before the next zero store over them:
    // the take resets what the store's own query would see.)
    if out.len() > first {
        VM_OBSERVER.host_wrote_pages(&out[first..]);
    }
    r
}

/// The pages of guest [lo, hi) written since their last take, into `out` (page addresses in
/// order), resetting nothing (`gpu::zk`: the pages of a zero store the CPU wrote); None where a
/// query cannot tell (no write watching, section-backed memory, a view window, whose writes
/// faults tell).
pub fn written_pages(lo: u64, hi: u64, out: &mut Vec<u64>) -> Option<()> {
    if !write_watched() || crate::sections::on() || hi <= lo {
        return None;
    }
    let mut addrs = vec![0u64; 4096];
    let mut query = |a: u64, e: u64, out: &mut Vec<u64>| -> Option<()> {
        let mut at = a;
        while at < e {
            let count = vm::written(at, e - at, false, &mut addrs).ok()?;
            out.extend_from_slice(&addrs[..count]);
            if count < addrs.len() {
                break;
            }
            at = addrs[count - 1] + 4096;
        }
        Some(())
    };
    let (lo, hi) = (lo & !4095, hi.next_multiple_of(4096));
    if mixed() {
        for (a, e) in window_pieces(lo, hi) {
            if view_window(a) {
                return None;
            }
            if mixed_made(a) {
                query(a, e, out)?;
            }
        }
    } else {
        query(lo, hi, out)?;
    }
    Some(())
}

/// `DS_WW_CENSUS=1` (diagnosis; docs/FRONTEND3.md, sizing a take per title
/// submission): where front end 2's per-binding takes find the CPU's writes,
/// by 64 MiB window, and how many windows each epoch's writes touch (epochs
/// end at title submissions and CPU-released waits, `precache::epoch`).
fn ww_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WW_CENSUS").ok().as_deref() == Some("1"))
}

/// window -> pages found written; the current epoch, its windows and pages;
/// closed epochs with writes: [count, windows summed, pages summed] and a
/// histogram of their windows (1, 2, 3, 4-7, 8+); pages each closed epoch.
struct WwCensus {
    by_window: std::collections::HashMap<u64, u64>,
    /// 1 MiB granule -> pages found written.
    by_mib: std::collections::HashMap<u64, u64>,
    epoch: u64,
    epoch_windows: std::collections::HashSet<u64>,
    epoch_pages: u64,
    closed: [u64; 3],
    hist: [u64; 5],
    pages_in_epochs: Vec<u64>,
}

static WW_CENSUS: Mutex<Option<WwCensus>> = Mutex::new(None);

fn ww_census(pages: &[u64]) {
    let ep = VM_OBSERVER.write_epoch();
    let mut g = WW_CENSUS.lock();
    let c = g.get_or_insert_with(|| WwCensus { by_window: Default::default(), by_mib: Default::default(), epoch: ep, epoch_windows: Default::default(), epoch_pages: 0, closed: [0; 3], hist: [0; 5], pages_in_epochs: Vec::new() });
    if c.epoch != ep {
        if !c.epoch_windows.is_empty() {
            let n = c.epoch_windows.len() as u64;
            c.closed[0] += 1;
            c.closed[1] += n;
            c.closed[2] += c.epoch_pages;
            c.hist[match n {
                1 => 0,
                2 => 1,
                3 => 2,
                4..=7 => 3,
                _ => 4,
            }] += 1;
            if c.pages_in_epochs.len() < 1 << 16 {
                c.pages_in_epochs.push(c.epoch_pages);
            }
        }
        c.epoch = ep;
        c.epoch_windows.clear();
        c.epoch_pages = 0;
    }
    for &p in pages {
        *c.by_window.entry(p >> 26).or_insert(0) += 1;
        *c.by_mib.entry(p >> 20).or_insert(0) += 1;
        c.epoch_windows.insert(p >> 26);
    }
    c.epoch_pages += pages.len() as u64;
}

/// The census as a status line (`DS_WW_CENSUS=1`).
pub fn ww_census_lines() -> String {
    if !ww_census_on() {
        return String::new();
    }
    let g = WW_CENSUS.lock();
    let Some(c) = g.as_ref() else { return String::new() };
    let flips = VM_OBSERVER.frame().max(1) as f64;
    let mut w: Vec<(u64, u64)> = c.by_window.iter().map(|(&k, &v)| (k, v)).collect();
    w.sort_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = w.iter().map(|x| x.1).sum();
    let top: Vec<String> = w.iter().take(12).map(|(k, v)| format!("{:#x} {:.1}", k << 26, *v as f64 / flips)).collect();
    let mut m: Vec<u64> = c.by_mib.values().copied().collect();
    m.sort_unstable_by(|a, b| b.cmp(a));
    let cover = |share: f64| {
        let (mut acc, mut k) = (0u64, 0usize);
        while k < m.len() && (acc as f64) < share * total as f64 {
            acc += m[k];
            k += 1;
        }
        k
    };
    let mib = format!("; 1 MiB granules written: {}, holding half the pages {}, 90% {}, 99% {}", m.len(), cover(0.5), cover(0.9), cover(0.99));
    let mut pe = c.pages_in_epochs.clone();
    pe.sort_unstable();
    let pct = |q: f64| pe.get(((pe.len().max(1) as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0);
    format!(
        "    write-watch census (since boot, {flips:.0} flips): pages found written {:.1} a flip in {} windows of 64 MiB, a flip by window: {}; epochs with writes {:.1} a flip, windows each {:.2} on average (1: {}, 2: {}, 3: {}, 4-7: {}, 8+: {}), pages each p50 {} p90 {} max {}\n",
        total as f64 / flips,
        w.len(),
        top.join(", "),
        c.closed[0] as f64 / flips,
        c.closed[1] as f64 / c.closed[0].max(1) as f64,
        c.hist[0],
        c.hist[1],
        c.hist[2],
        c.hist[3],
        c.hist[4],
        pct(0.5),
        pct(0.9),
        pe.last().copied().unwrap_or(0)
    )
    .replace("
", &(mib + "
"))
}

/// Whether CPU writes to section-backed memory may be caught by write faults (pages armed
/// read-only). Not on macOS: under Rosetta 2 a write fault inside an AVX store cannot be
/// restarted ("EmulateForward on a synchronous exception" ends the process), so there sections
/// give shared memory only and writes are found by sampled hashes (`take_written`: None).
pub fn write_faults_usable() -> bool {
    !cfg!(target_os = "macos") && !VM_OBSERVER.force_hash_tracking()
}

fn take_written_census(base: u64, size: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::sections::on() {
        if !write_faults_usable() {
            return None;
        }
        let inflight = InFlight::new();
        let t = VM_OBSERVER.timer_start();
        let r = VM_OBSERVER.take_written(base, size, out);
        let ns = VM_OBSERVER.timer_elapsed(&t).as_nanos() as u64;
        ww_note(who, size.div_ceil(4096), ns, out.is_empty(), inflight.others);
        WRITE_WATCH_STATS[0].fetch_add(1, Relaxed);
        WRITE_WATCH_STATS[1].fetch_add(ns, Relaxed);
        WRITE_WATCH_STATS[2].fetch_add(out.len() as u64, Relaxed);
        return r;
    }
    if !write_watched() || size == 0 {
        return None;
    }
    let (lo, hi) = (base & !4095, (base + size).next_multiple_of(4096));
    take_written_inner(lo, hi, out, who)
}

fn take_written_inner(lo: u64, hi: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    if mixed() {
        // One query per window's allocation (none may span two); a window
        // never made holds no written page.
        if lo < GUEST_BASE || hi > GUEST_END {
            return None;
        }
        let split = lo >> mixed_shift() != (hi - 1) >> mixed_shift();
        if split {
            MIXED_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            MIXED_SPLIT_WHO[who.min(9)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if split || views_on() {
            for (a, e) in window_pieces(lo, hi) {
                if view_window(a) {
                    // (Views have no write watching: their pages are armed
                    // through the host and faults tell their writes.)
                    let (first, t) = (out.len(), VM_OBSERVER.timer_start());
                    VM_OBSERVER.take_written(a, e - a, out)?;
                    VIEW_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    VIEW_STATS[5].fetch_add((out.len() - first) as u64, std::sync::atomic::Ordering::Relaxed);
                    VIEW_STATS[6].fetch_add(VM_OBSERVER.timer_elapsed(&t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                } else if mixed_made(a) {
                    take_written_query(a, e, out, who)?;
                }
            }
            return Some(());
        }
        if !mixed_made(lo) {
            return Some(());
        }
    }
    take_written_query(lo, hi, out, who)
}

/// Front end 4's census (`engine::arena_scan_census`): pages of [lo, hi)
/// written since their last take, by write-watch queries that reset nothing
/// (one per window piece; front end 2's takes see the same pages after it).
/// (pages, queries); None where the memory is not write-watched.
pub fn query_written(lo: u64, hi: u64) -> Option<(u64, u64)> {
    if !write_watched() || crate::sections::on() || hi <= lo {
        return None;
    }
    let mut addrs = vec![0u64; 4096];
    let (mut pages, mut calls) = (0u64, 0u64);
    let mut query = |a: u64, e: u64| -> Option<()> {
        let mut at = a;
        while at < e {
            calls += 1;
            let count = vm::written(at, e - at, false, &mut addrs).ok()?;
            pages += count as u64;
            if count < addrs.len() {
                break;
            }
            at = addrs[count - 1] + 4096;
        }
        Some(())
    };
    let (lo, hi) = (lo & !4095, hi.next_multiple_of(4096));
    if mixed() {
        for (a, e) in window_pieces(lo, hi) {
            if !view_window(a) && mixed_made(a) {
                query(a, e)?;
            }
        }
    } else {
        query(lo, hi)?;
    }
    Some((pages, calls))
}

/// One write-watch take of [lo, hi) (inside one allocation).
fn take_written_query(lo: u64, hi: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let inflight = InFlight::new();
    let t = VM_OBSERVER.timer_start();
    let mut addrs = [0u64; 256];
    let mut at = lo;
    if VM_OBSERVER.probe_write_watch() {
        // Clean ranges (most takes) end with one query that resets nothing;
        // otherwise the resetting queries start at the first written page.
        let r = vm::written(lo, hi - lo, false, &mut addrs[..1]);
        if r == Ok(0) {
            let ns = VM_OBSERVER.timer_elapsed(&t).as_nanos() as u64;
            ww_note(who, (hi - lo) / 4096, ns, true, inflight.others);
            WRITE_WATCH_STATS[0].fetch_add(1, Relaxed);
            WRITE_WATCH_STATS[1].fetch_add(ns, Relaxed);
            PROBE_CLEAN.fetch_add(1, Relaxed);
            return Some(());
        }
        if r == Ok(1) {
            at = addrs[0].clamp(lo, hi);
        }
    }
    while at < hi {
        let count = vm::written(at, hi - at, true, &mut addrs).ok()?;
        out.extend_from_slice(&addrs[..count]);
        if count < addrs.len() {
            break;
        }
        // More than fit: continue after the last page reported.
        at = addrs[count - 1] + 4096;
    }
    let ns = VM_OBSERVER.timer_elapsed(&t).as_nanos() as u64;
    ww_note(who, (hi - lo) / 4096, ns, false, inflight.others);
    WRITE_WATCH_STATS[0].fetch_add(1, Relaxed);
    WRITE_WATCH_STATS[1].fetch_add(ns, Relaxed);
    WRITE_WATCH_STATS[2].fetch_add(out.len() as u64, Relaxed);
    Some(())
}

/// Reserves the whole guest range (`reserve_guest_range_early`). Must run
/// before anything else allocates widely.
pub fn reserve_guest_range() -> Result<(), String> {
    // (A run starts the clock first, linux_main.rs; mapping events carry its time stamp. Tests
    // that map guest memory, often alone in a child process, start it here.)
    #[cfg(test)]
    crate::hle::kernel::time::init();
    // (One at a time: a run reserves once, from its main thread, tests from several.)
    #[cfg(test)]
    static ONE: Mutex<()> = Mutex::new(());
    #[cfg(test)]
    let _one = ONE.lock();
    // (Tried again for up to a second at the first allocation: `reserve_guest_range_early`.)
    reserve_guest_range_early();
    if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
        sim_low_va();
        // (A run enters what the host held once its log exists, linux_main.rs; tests here, before
        // they look for a free range: macOS holds MMAP_BASE itself.)
        #[cfg(test)]
        {
            static HOLES: std::sync::Once = std::sync::Once::new();
            HOLES.call_once(note_host_holes);
        }
    } else {
        let err = last_error();
        // Find what occupies the range for a useful diagnostic: each region's kind and, for a
        // module or a mapped file, its file (it names the program that put it there).
        let mut addr = GUEST_BASE;
        let mut busy = Vec::new();
        let mut private = false;
        while addr < GUEST_END {
            let Some(info) = vm::query(addr) else { break };
            if info.state != MEM_FREE && info.kind != MEM_IMAGE && info.kind != MEM_MAPPED {
                private = true;
            }
            if info.state != MEM_FREE && busy.len() < 16 {
                let kind = match info.kind {
                    0x0100_0000 => "a module",
                    MEM_MAPPED => "a mapped file",
                    _ => "private memory",
                };
                let file = crate::platform::files::mapped_file_name(info.base);
                let file = if file.is_empty() { file } else { format!(" {}", users_folder_hidden(&crate::log::redact(&file))) };
                busy.push(format!("{:#x}+{:#x} {kind}{file}", info.base, info.size));
            }
            addr = info.base + info.size;
        }
        // (Private memory names no owner: the modules other programs put into this process
        // before it reserved the range are its likely owners, issue #15. Listed only then: a
        // module or mapped file names its own, and a bystander listed beside it would be blamed;
        // the review of 2026-11-25 evening.)
        let others = if private { crate::platform::memory_diagnostics::foreign_modules() } else { Vec::new() };
        let others = if others.is_empty() { String::new() } else { format!("; private memory names no owner, other programs' modules loaded then: {}", others.join(", ")) };
        return Err(format!("reserving guest range failed (error {err}); occupied: {}{others}", busy.join("; ")));
    }
    Ok(())
}

/// `path` with the folder after `\Users\` shown as `<user>`: a mapped file's name comes as a
/// device path (`\Device\HarddiskVolumeN\...`), which the log's own rule for the profile folder
/// does not meet (the review of 2026-11-25).
pub(crate) fn users_folder_hidden(path: &str) -> String {
    let low = path.to_ascii_lowercase();
    let Some(i) = low.find("\\users\\") else { return path.to_string() };
    let start = i + "\\users\\".len();
    let end = path[start..].find('\\').map_or(path.len(), |j| start + j);
    format!("{}<user>{}", &path[..start], &path[end..])
}

/// Host memory calls for guest mappings in the profile window
pub use ::platform::legacy_memory::HOST_CALLS;
static FAULTS_AT_RESET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_host_call(k: usize, t0: std::time::Instant) {
    ::platform::legacy_memory::note_host_call(&VM_OBSERVER, k, t0);
}

/// This process's page faults so far.
fn page_faults() -> u64 {
    use crate::platform::os::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(crate::platform::os::Win32::System::Threading::GetCurrentProcess(), &mut c, c.cb) };
    if ok != 0 { c.PageFaultCount as u64 } else { 0 }
}

/// Clears the window's host-call counts (`profile reset`).
pub fn reset_host_calls() {
    use std::sync::atomic::Ordering::Relaxed;
    for c in &HOST_CALLS {
        c.store(0, Relaxed);
    }
    FAULTS_AT_RESET.store(page_faults(), Relaxed);
}

/// One profile line: the window's host memory calls and page faults.
pub fn host_calls_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let v: Vec<u64> = HOST_CALLS.iter().map(|c| c.load(Relaxed)).collect();
    let faults = page_faults().saturating_sub(FAULTS_AT_RESET.load(Relaxed));
    format!(
        "    host memory calls in the window: commits {} ({} ms), decommits {} ({} ms; {} more deferred under GPU imports), protection changes {} ({} ms), unmap notes {} ({} ms); page faults {}\n",
        v[0],
        v[1] / 1_000_000,
        v[2],
        v[3] / 1_000_000,
        v[4],
        v[5],
        v[6] / 1_000_000,
        v[7],
        v[8] / 1_000_000,
        faults
    )
}

/// A commit Windows refused for want of memory (its commit limit: RAM and page file): tried
/// again for about 3 s while memory frees up, then the game ends with a message (the title
/// would fail on the refused mapping in a way the player cannot read). Other failures: false.
fn commit_retry(a: u64, n: u64, prot: u32) -> bool {
    const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
    const ERROR_COMMITMENT_LIMIT: u32 = 1455;
    let e = last_error();
    if e != ERROR_NOT_ENOUGH_MEMORY && e != ERROR_COMMITMENT_LIMIT {
        return false;
    }
    crate::warn!("mem: Windows refused to commit {n:#x} bytes at {a:#x} (error {e}: out of memory); trying again");
    for _ in 0..30 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        if vm::commit(a, n, prot).is_ok() {
            crate::info!("mem: the commit at {a:#x} went through on a later try");
            return true;
        }
    }
    crate::error!("mem: Windows still refuses to commit {n:#x} bytes at {a:#x} (error {}): out of memory", last_error());
    crate::fatal_exit(crate::EXIT_MEMORY, "out of memory")
}

fn host_commit(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    ::platform::legacy_memory::host_commit(&VM_OBSERVER, &RuntimeMemoryHooks, addr, size, prot)
}

pub use ::platform::legacy_memory::DEFERRED_STATS;
use ::platform::legacy_memory::DEFERRED_LEN;

pub fn retry_deferred() {
    ::platform::legacy_memory::retry_deferred(&VM_OBSERVER, &RuntimeMemoryHooks, &MEM);
}

pub use ::platform::guestmem::GUEST_READERS;
#[cfg(unix)]
pub use ::platform::guestmem::GUEST_READER_WAITS;

#[track_caller]
#[inline]
pub fn guest_readers() -> parking_lot::RwLockReadGuard<'static, ()> {
    ::platform::guestmem::guest_readers(|us, at| VM_OBSERVER.note_reader_wait(us, at))
}

#[track_caller]
#[inline]
pub fn guest_readers_recursive() -> parking_lot::RwLockReadGuard<'static, ()> {
    ::platform::guestmem::guest_readers_recursive(|us, at| VM_OBSERVER.note_reader_wait(us, at))
}

pub use ::platform::guestmem::{table_view_held, table_view_held_for};

pub fn os_readable(a: u64, len: u64) -> bool {
    ::platform::vm::os_readable(a, len, vm::query, |page| VM_OBSERVER.hosted_armed(page))
}

pub fn os_regions(a: u64, len: u64, max: usize) -> String {
    ::platform::vm::os_regions(a, len, max, vm::query)
}

pub use ::platform::guestmem::KERNEL_IO;
#[cfg(unix)]
pub use ::platform::guestmem::KERNEL_READ_STATUS;

pub fn kernel_io<T>(what: &dyn Fn() -> String, base: u64, len: u64, into_guest: bool, op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
    let _watch = into_guest.then(|| crate::platform::write_watch::HostWrite::new(base, len));
    ::platform::guestmem::kernel_io(&VM_OBSERVER, what, base, len, into_guest, op)
}

pub fn kernel_read_at(what: &dyn Fn(u64) -> String, buf: &mut [u8], offset: u64,
    read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>) -> std::io::Result<usize> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
    let _watch = crate::platform::write_watch::HostWrite::new(buf.as_ptr() as u64, buf.len() as u64);
    ::platform::guestmem::kernel_read_at(&VM_OBSERVER, what, buf, offset, read)
}

/// `kernel_read_at` for a `read` that may wait for a disk (`guestmem::file_read_at`).
pub fn file_read_at(what: &dyn Fn(u64) -> String, buf: &mut [u8], offset: u64,
    read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>) -> std::io::Result<usize> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal-native"))]
    let _watch = crate::platform::write_watch::HostWrite::new(buf.as_ptr() as u64, buf.len() as u64);
    ::platform::guestmem::file_read_at(&VM_OBSERVER, what, buf, offset, read)
}

/// What guest [base, base+len) looks like now (diagnostics): its mappings,
/// the operating system's regions, the write tracking's page states and the
/// last view split.
pub fn describe_host(base: u64, len: u64) -> String {
    let end = base.saturating_add(len.max(1));
    let mut out = format!("{base:#x}+{len:#x}:");
    match MEM.try_lock_for(std::time::Duration::from_millis(20)) {
        Some(st) => {
            for v in st.overlapping(base, end).iter().take(4) {
                out += &format!(" mapping {:#x}+{:#x} {:?} prot {:#x} '{}';", v.start, v.size, v.kind, v.prot, v.name);
            }
        }
        None => out += " (mappings busy);",
    }
    let mut p = base;
    let mut n = 0;
    while p < end && n < 6 {
        let Some(m) = vm::query(p as u64) else {
            out += " (no region)";
            break;
        };
        out += &format!(" region {:#x}+{:#x} state {:#x} protect {:#x} type {:#x};", m.base, m.size, m.state, m.protect, m.kind);
        p = m.base + m.size;
        n += 1;
    }
    out += &format!(" {}; {}", VM_OBSERVER.describe_tracking(base, len), crate::sections::split_line());
    out
}

fn host_decommit(addr: u64, size: u64) {
    ::platform::legacy_memory::host_decommit(&VM_OBSERVER, &RuntimeMemoryHooks, addr, size);
}

pub fn host_protect(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    ::platform::legacy_memory::host_protect(&VM_OBSERVER, &RuntimeMemoryHooks, addr, size, prot)
}

/// A recent unmap or protection removal (`note_unmap`): its guest range,
/// when (ms since the first note, flip), the thread and its guest frames.
struct UnmapNote {
    start: u64,
    end: u64,
    op: &'static str,
    ms: u64,
    flip: u64,
    thread: String,
    /// Guest return addresses (`exception::current_guest_returns`).
    frames: Vec<u64>,
}

/// The last UNMAP_NOTES unmaps and protection removals (a separate lock:
/// fault reports read it while the memory map's lock may be held).
static UNMAPS: Mutex<std::collections::VecDeque<UnmapNote>> = Mutex::new(std::collections::VecDeque::new());
const UNMAP_NOTES: usize = 8192;

/// `DS_UNMAP_FRAMES=0` (boot): unmap notes without the unmapping thread's
/// guest frames.
fn unmap_frames() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !env_is("DS_UNMAP_FRAMES", "0"))
}

/// Notes an unmap (or a protection change to no access) for fault reports
/// (`unmaps_covering`): the title's level changes free memory that jobs
/// still read in a share of loads (FINDINGS.md 2026-10-19).
fn note_unmap(st: &::platform::guestmem::MappingTable, op: &'static str, start: u64, end: u64) {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let t = std::time::Instant::now();
    let ms = T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let n = UnmapNote {
        start,
        end,
        op,
        ms,
        flip: VM_OBSERVER.frame(),
        thread: crate::log::thread_name(),
        // Guest frames checked against the memory map (the caller holds
        // it), not by an operating-system query per frame: that took ~10 ms
        // per unmap while a level streamed in (11.5 s of a 20 s window at
        // 1-1, the frame rate a third of normal; FINDINGS.md 2026-10-19).
        frames: if unmap_frames() {
            crate::exception::current_guest_returns(6, &|a| st.find(a).is_some_and(|v| v.kind != VmaKind::Reserved && v.prot != 0))
        } else {
            Vec::new()
        },
    };
    // The first notes with frames, once (the walk works where it matters).
    static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !n.frames.is_empty() && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
        let v: Vec<String> = n.frames.iter().map(|&a| crate::exception::describe_guest(a)).collect();
        crate::info!("mem: unmap note {op} {start:#x}..{end:#x} by {}: {}", n.thread, v.join(" <- "));
    }
    let mut g = UNMAPS.lock();
    if g.len() >= UNMAP_NOTES {
        g.pop_front();
    }
    g.push_back(n);
    drop(g);
    note_host_call(7, t);
}

/// The noted unmaps covering `addr`, newest first (at most four): fault
/// reports of reads from memory the title freed. Empty while the notes are
/// being written.
pub fn unmaps_covering(addr: u64) -> Vec<String> {
    let Some(g) = UNMAPS.try_lock() else { return vec!["(notes busy)".into()] };
    let now = g.back().map_or(0, |n| n.ms);
    g.iter()
        .rev()
        .filter(|n| n.start <= addr && addr < n.end)
        .take(4)
        .map(|n| {
            let frames = if n.frames.is_empty() {
                String::new()
            } else {
                let v: Vec<String> = n.frames.iter().map(|&a| crate::exception::describe_guest(a)).collect();
                format!(": {}", v.join(" <- "))
            };
            format!("{} {:#x}..{:#x} at flip {} ({} ms before the last note) by {}{frames}", n.op, n.start, n.end, n.flip, now.saturating_sub(n.ms), n.thread)
        })
        .collect()
}

/// A mapping of direct memory made (`DS_WRITE_HIST=1`).
struct PhysMap {
    phys: u64,
    size: u64,
    addr: u64,
    flip: u64,
    thread: String,
}

static PHYS_MAPS: parking_lot::Mutex<Vec<PhysMap>> = parking_lot::Mutex::new(Vec::new());

/// Every address the physical memory now at guest `at` has been mapped at, the newest first, each
/// with how it was mapped: a write through an address the memory had before shows there and
/// nowhere else (`DS_WRITE_HIST=1`).
pub fn addresses_of_the_page(st: &::platform::guestmem::MappingTable, at: u64) -> Vec<(u64, String)> {
    let Some(v) = st.find(at).filter(|v| v.kind == VmaKind::Direct) else { return Vec::new() };
    let phys = v.phys + (at - v.start);
    let maps = PHYS_MAPS.lock();
    let held = |a: u64| st.find(a).is_some_and(|v| v.kind == VmaKind::Direct && v.phys + (a - v.start) == phys);
    maps.iter()
        .rev()
        .filter(|m| (m.phys..m.phys + m.size).contains(&phys))
        .take(12)
        .map(|m| {
            let a = m.addr + (phys - m.phys);
            (a, format!("{a:#x} (phys {phys:#x}, {:#x}+{:#x} mapped at flip {} by {}{})", m.addr, m.size, m.flip, m.thread, if held(a) { ", mapped now" } else { "" }))
        })
        .collect()
}

/// `DS_TRACE_MAP=<hex lo>-<hex hi>`: logs every map, unmap and protection
/// change that touches [lo, hi), with the calling thread's guest frames.
fn trace_map(op: &str, start: u64, end: u64, detail: std::fmt::Arguments) {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let r = RANGE.get_or_init(|| {
        let v = std::env::var("DS_TRACE_MAP").ok()?;
        let (lo, hi) = v.split_once('-')?;
        let h = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        Some((h(lo)?, h(hi)?))
    });
    if let Some((lo, hi)) = *r {
        if start < hi && lo < end {
            crate::info!("mem trace: {op} {start:#x}..{end:#x} {detail} [{}]: {}", crate::log::thread_name(), crate::exception::current_guest_frames(8).join(" <- "));
        }
    }
}

/// Maps the views of a new mapping (`sections`): the guest view and its
/// alias. Returns (alias slots, as `Vma::slots`; anonymous-section offset).
/// Mappings kept in the process's private memory even when guest memory is section-backed:
/// on macOS the loaded modules, whose code must become executable, which shared memory can
/// never be there (the kernel caps a shared mapping's protection at read and write).
fn private_host(kind: VmaKind) -> bool {
    cfg!(target_os = "macos") && kind == VmaKind::Module
}

fn section_commit(addr: u64, size: u64, kind: VmaKind, prot: u32, phys: u64) -> Result<(u8, u64), MemError> {
    ::platform::guestmem::section_commit(&VM_OBSERVER, crate::sections::hooks(), addr, size, kind, prot, phys)
}

fn section_release(v: &Vma) {
    ::platform::guestmem::section_release(&VM_OBSERVER, v);
}

pub use ::platform::guestmem::ReleasesAfter;

pub fn releases_after_the_lock() -> ReleasesAfter {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = !*OFF.get_or_init(|| env_is("DS_RELEASE_IN_LOCK", "1")) && crate::sections::on();
    ::platform::guestmem::releases_after_the_lock(on, |a, n, s| VM_OBSERVER.import_in_use_in(a, n, s))
}

pub use crate::gpu::dmempool::PENDING_STATS;

/// Alias views mapped by `bridge_aliases`.
pub static BRIDGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Makes one alias slot cover guest [start, end) without a gap (`sections`;
/// a GPU import is of one slot's alias views): a binding over mappings whose
/// aliases lie in different slots (a mapping takes another slot while an
/// older alias at its addresses is still referenced or imported) could not
/// be imported (24,448 such bindings in tour 20261015-163640, bound as zeros
/// or left out). Each mapping there without an alias in the first slot that
/// is free or covered over all of them gets one, referenced like its first.
/// Returns that slot.
pub fn bridge_aliases(start: u64, end: u64) -> Option<u8> {
    use crate::sections::{self as sec, Sec};
    let mut st = MEM.lock();
    let vmas = st.overlapping(start, end);
    let mut p = start;
    for v in &vmas {
        if v.start > p || v.kind == VmaKind::Reserved {
            return None;
        }
        p = v.end();
    }
    if p < end {
        return None;
    }
    let target = |v: &Vma| if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) };
    // (An alias in the slot over a mapping counts only when it maps that
    // mapping's section pages: `sections::alias_maps`.)
    let slot = (0..sec::alias_slots() as u8).find(|&slot| {
        vmas.iter().all(|v| {
            let (which, off) = target(v);
            sec::alias_maps(v.start, v.size, slot, which, off) || sec::alias_free(v.start, v.size, slot)
        })
    })?;
    for v in &vmas {
        let (which, off) = target(v);
        if sec::alias_maps(v.start, v.size, slot, which, off) {
            continue;
        }
        if let Err(e) = sec::map_alias_in(v.start, v.size, which, off, slot) {
            crate::warn!("mem: bridging aliases for {start:#x}..{end:#x}: {e}");
            return None;
        }
        if let Some(m) = st.vmas.get_mut(&v.start) {
            m.slots |= 1 << slot;
        }
        BRIDGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Some(slot)
}

/// The alias slot whose views map guest [start, end) to the section pages
/// its mappings have now, without a gap (`sections::alias_maps`); None when
/// none does (or a part is not mapped).
pub fn alias_slot_current(start: u64, end: u64) -> Option<u8> {
    use crate::sections::{self as sec, Sec};
    let st = MEM.lock();
    let vmas = st.overlapping(start, end);
    let mut p = start;
    for v in &vmas {
        if v.start > p || v.kind == VmaKind::Reserved {
            return None;
        }
        p = v.end();
    }
    if p < end {
        return None;
    }
    (0..sec::alias_slots() as u8).find(|&slot| {
        vmas.iter().all(|v| {
            let (lo, hi) = (v.start.max(start), v.end().min(end));
            let (which, off) = if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) };
            sec::alias_maps(lo, hi - lo, slot, which, off + (lo - v.start))
        })
    })
}

fn section_split(v: &Vma, at: u64, why: usize) {
    ::platform::guestmem::section_split(&VM_OBSERVER, crate::sections::hooks(), crate::log::elapsed_ms, crate::hosted::splitting, v, at, why);
}

// Runtime-specific host operations and diagnostics retained during M3(c)'s pure move.
use ::platform::guestmem::{GuestMemoryHooks, MappingTable, MapRequest, VmObserver};
use crate::vm_observer::{RuntimeVmObserver, VM_OBSERVER};
#[cfg(test)]
use crate::vm_observer::{RECORDED_EVENTS, RecordedEvent};

pub struct RuntimeMemoryHooks;

impl ::platform::legacy_memory::LegacyHostHooks for RuntimeMemoryHooks {
    fn mixed(&self) -> bool { mixed() }
    fn mixed_make(&self, a: u64, e: u64) -> Result<(), u32> { mixed_make(a, e) }
    fn host_pieces(&self, a: u64, e: u64) -> impl Iterator<Item = (u64, u64)> { host_pieces(a, e) }
    fn view_window(&self, a: u64) -> bool { view_window(a) }
    fn views_on(&self) -> bool { views_on() }
    fn mixed_window(&self) -> u64 { mixed_window() }
    fn mixed_view_release(&self, a: u64) { mixed_view_release(a); }
    fn private_parts(&self, a: u64, e: u64) -> Vec<(u64, u64)> { private_parts(a, e) }
    fn commit_retry(&self, a: u64, n: u64, prot: u32) -> bool { commit_retry(a, n, prot) }
}

impl GuestMemoryHooks for RuntimeMemoryHooks {
    type Observer = RuntimeVmObserver;

    #[inline]
    fn observer(&self) -> &Self::Observer { &VM_OBSERVER }

    fn section_backed(&self, kind: VmaKind) -> bool {
        crate::sections::on() && kind != VmaKind::Reserved && !private_host(kind)
    }

    fn split_host_mapping(&self, v: &Vma, addr: u64, why: usize) {
        if view_window(addr) && addr & (mixed_window() - 1) != 0 {
            mixed_view_privatize(addr & !(mixed_window() - 1), v.prot);
        }
        // (Mappings kept in private memory have no views to split: `private_host`.)
        if crate::sections::on() && v.kind != VmaKind::Reserved && !private_host(v.kind) {
            section_split(v, addr, why);
        }
    }

    fn trace_map(&self, op: &str, start: u64, end: u64, detail: std::fmt::Arguments<'_>) {
        trace_map(op, start, end, detail);
    }

    fn note_unmap(&self, table: &MappingTable, op: &'static str, start: u64, end: u64) {
        note_unmap(table, op, start, end);
    }

    fn before_replacement(&self, request: MapRequest<'_>, existing: &[Vma]) {
        let MapRequest { addr, size, kind, phys, name, .. } = request;
        // (Section-backed memory keeps contents with the physical pages, as the console does:
        // nothing to report then.)
        if kind == VmaKind::Direct && !crate::sections::on() {
            // Diagnostics: contents the console would keep.
            let same = existing
                .iter()
                .filter(|v| v.kind == VmaKind::Direct && v.phys.wrapping_sub(phys) == v.start.wrapping_sub(addr))
                .map(|v| v.end().min(addr + size) - v.start.max(addr))
                .sum::<u64>();
            let mut r = REMAP.lock();
            if same > 0 {
                r.in_place += 1;
                r.in_place_bytes += same;
                if r.logged < 24 {
                    r.logged += 1;
                    crate::info!("mem: direct {addr:#x}+{size:#x} (phys {phys:#x}) mapped again over its own pages ({same:#x} bytes zeroed here) '{name}'");
                }
            }
            let prior: Vec<(u64, u64, u64)> = r
                .released
                .range(phys.saturating_sub(1 << 30)..phys + size)
                .filter(|(p, (_, n))| **p < phys + size && phys < **p + *n)
                .map(|(p, (va, n))| (*p, *va, *n))
                .collect();
            for (p, va, n) in prior {
                if va.wrapping_sub(p) != addr.wrapping_sub(phys) {
                    r.moved += 1;
                    r.moved_bytes += n.min(size);
                    if r.logged < 24 {
                        r.logged += 1;
                        crate::info!("mem: direct phys {p:#x}+{n:#x}, last mapped at {va:#x}, now mapped at {:#x} '{name}' (contents not carried over)", addr + p.saturating_sub(phys));
                    }
                }
            }
        }
    }

    fn commit_host_mapping(&self, request: MapRequest<'_>) -> Result<(u8, u64), MemError> {
        let MapRequest { addr, size, kind, prot, phys, name, .. } = request;
        let (mut slots, mut off) = (0u8, 0);
        if kind == VmaKind::Direct && size >= 64 << 20 {
            // (What `DS_MIXED_VIEWS` rules name.)
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                crate::info!("mem: direct mapping '{name}' {addr:#x}+{size:#x} (phys {phys:#x}, prot {prot:#x})");
            }
        }
        if kind == VmaKind::Direct && mixed() && !crate::sections::on() && view_rules().iter().any(|(n, s)| n == name && *s == size) {
            mixed_views_make(addr, size, phys, prot);
        }
        if kind != VmaKind::Reserved {
            if crate::sections::on() && !private_host(kind) {
                (slots, off) = section_commit(addr, size, kind, prot, phys)?;
            } else if let Err(e) = host_commit(addr, size, prot) {
                if views_on() {
                    let win = mixed_window();
                    let mut w = addr & !(win - 1);
                    while w < addr + size {
                        if view_window(w) {
                            mixed_view_release(w);
                        }
                        w += win;
                    }
                }
                return Err(e);
            }
        }
        if kind == VmaKind::Direct && phys_carry() && !crate::sections::on() {
            unpark(addr, phys, size, prot);
        }
        Ok((slots, off))
    }

    fn note_committed_mapping(&self, table: &MappingTable, request: MapRequest<'_>) {
        let MapRequest { addr, size, kind, phys, name, .. } = request;
        if kind != VmaKind::Reserved {
            // Alignment of mappings (64 KiB: what section views may need);
            // direct ones counted with their physical offset.
            let bits = if kind == VmaKind::Direct { addr | size | phys } else { addr | size };
            let k = if bits & 0xFFFF == 0 { 0 } else if bits & 0x3FFF == 0 { 1 } else { 2 };
            MAP_ALIGN[k + if kind == VmaKind::Direct { 0 } else { 3 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if kind == VmaKind::Direct {
            if crate::gpu::writehist::on() {
                PHYS_MAPS.lock().push(PhysMap { phys, size, addr, flip: VM_OBSERVER.frame(), thread: crate::log::thread_name() });
            }
            // Diagnostics: physical memory mapped without an allocation
            // (with sections it shows whatever those pages hold).
            let covered: u64 = table.dmem.range(..phys + size).filter(|(s, b)| **s + b.size > phys).map(|(s, b)| (s + b.size).min(phys + size) - (*s).max(phys)).sum();
            if covered < size {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    crate::warn!("mem: direct {addr:#x}+{size:#x} maps phys {phys:#x} of which {:#x} bytes are not allocated '{name}'", size - covered);
                }
            }
        }
        if kind == VmaKind::Direct && !crate::sections::on() {
            for v in table.vmas.values() {
                if v.kind == VmaKind::Direct && phys < v.phys + v.size && v.phys < phys + size {
                    crate::warn!(
                        "direct memory aliasing: phys {:#x}+{:#x} already mapped at {:#x} (new va {:#x}); contents are NOT shared",
                        phys,
                        size,
                        v.start,
                        addr
                    );
                    break;
                }
            }
        }
    }

    fn release_host_mapping(&self, v: &Vma) {
        if v.kind == VmaKind::Direct {
            let mut r = REMAP.lock();
            if r.released.len() > 1 << 16 {
                r.released.clear();
            }
            r.released.insert(v.phys, (v.start, v.size));
        }
        if v.kind == VmaKind::Direct && phys_carry() && !crate::sections::on() {
            park(v.start, v.phys, v.size);
        }
        if v.kind != VmaKind::Reserved {
            if crate::sections::on() && !private_host(v.kind) {
                section_release(v);
            } else {
                host_decommit(v.start, v.size);
            }
        }
    }

    fn protect_host_mapping(&self, base: u64, len: u64, prot: u32) -> Result<(), MemError> {
        host_protect(base, len, prot)
    }

    fn physical_allocated(&self, start: u64, len: u64) {
        if crate::sections::on() || (mixed() && crate::sections::ready()) {
            crate::sections::dmem_allocated(start, len);
        }
    }

    fn physical_released(&self, start: u64, len: u64) {
        if phys_carry() {
            drop_parked(start, start + len);
        }
        if crate::sections::on() || (mixed() && crate::sections::ready()) {
            crate::sections::dmem_released(start, len);
        }
    }
}

/// Simple bump allocator over internal guest memory for small HLE-owned objects.
pub struct GuestArena {
    cur: u64,
    end: u64,
}

pub static ARENA: Mutex<GuestArena> = Mutex::new(GuestArena { cur: 0, end: 0 });

pub fn arena_alloc(size: u64, align: u64) -> u64 {
    let mut a = ARENA.lock();
    let mut p = align_up(a.cur, align.max(8));
    if a.cur == 0 || p + size > a.end {
        let chunk = align_up(size.max(1 << 20), PAGE);
        let base = MEM
            .lock()
            .alloc_internal(chunk, PROT_CPU_READ | PROT_CPU_WRITE, "hle-arena")
            .expect("internal arena exhausted");
        a.cur = base;
        a.end = base + chunk;
        p = align_up(a.cur, align.max(8));
    }
    a.cur = p + size;
    p
}

/// Copies a NUL-terminated string into the guest arena and returns its address.
pub fn arena_cstr(s: &str) -> u64 {
    let p = arena_alloc(s.len() as u64 + 1, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), ::platform::guestspace::host(p as u64) as *mut u8, s.len());
        *(::platform::guestspace::host(((p + s.len() as u64)) as u64) as *mut u8) = 0;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_the_host_refuses_costs_its_own_window_and_nothing_else() {
        const W: u64 = 64 << 20;
        // (Memory at 5.5 windows, landed after the look; and a run of three.)
        for held in [vec![(5 * W + W / 2, 0x1_0000)], vec![(0, W), (9 * W, 3 * W)], vec![]] {
            let (mut kept, mut out) = (Vec::new(), Vec::new());
            let refuses = |s: u64, e: u64| held.iter().any(|&(a, n)| a < e && s < a + n);
            let n = super::by_halves(0, 100 * W, W, &mut |s, e| { let ok = !refuses(s, e); if ok { kept.push((s, e)); } ok }, &mut |w| out.push(w));
            let want: Vec<u64> = (0..100).map(|k| k * W).filter(|&w| refuses(w, w + W)).collect();
            assert_eq!((n, &out), (want.len(), &want));
            // What was kept and what was left out cover the range once.
            kept.extend(out.iter().map(|&w| (w, w + W)));
            kept.sort();
            assert_eq!(kept.iter().fold(0, |at, &(s, e)| if s == at { e } else { u64::MAX }), 100 * W);
        }
        // Everything refused: every window left out, no end without one.
        assert_eq!(super::by_halves(0, 7 * W, W, &mut |_, _| false, &mut |_| ()), 7);
    }

    /// Record the actual synchronous observer deliveries for a partial replacement, a
    /// protection change and a failed new mapping after unmapping the old pieces.
    #[cfg(unix)]
    #[test]
    fn mapping_notifications_preserve_order_and_identity() {
        const CHILD: &str = "PRISM5_MAPPING_OBSERVER_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "mem::tests::mapping_notifications_preserve_order_and_identity", "--nocapture"])
                .env(CHILD, "1")
                .env("DS_SECTIONS", "1")
                .output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
            assert!(stdout.contains("1 passed"), "mapping observer child did not run: {stdout}");
            return;
        }
        use crate::sections::Sec;
        // (The events carry a time stamp: the clock a run starts first.)
        crate::hle::kernel::time::init();
        reserve_guest_range().unwrap();
        assert!(crate::sections::on());
        let mut st = MEM.lock();
        // (Room for the mapping below that is too large for its section, too.)
        let a = st.find_free(MMAP_BASE, ANON_SIZE + PAGE, PAGE, TITLE_END).unwrap();
        let physical = st.dmem_allocate(0, DMEM_SIZE, 3 * PAGE, PAGE, 3).unwrap();
        let seq = st.observer_sequence();
        RECORDED_EVENTS.with(|events| *events.borrow_mut() = Some(Vec::new()));
        assert_eq!(st.map(a, 0, VmaKind::Reserved, 0, 0, 0, "invalid"), Err(MemError::Invalid));
        st.map(a, 3 * PAGE, VmaKind::Direct, 3, physical, 3, "observer-direct").unwrap();
        st.protect(a + PAGE, a + 2 * PAGE, PROT_CPU_READ).unwrap();
        assert_eq!(st.phys_run(a, 3 * PAGE), Some(vec![(Sec::Dmem, physical, 3 * PAGE)]), "protection split retains contiguous backing");
        st.map(a + PAGE, PAGE, VmaKind::Flexible, 3, 0, 0, "observer-flex").unwrap();
        let anon = st.find(a + PAGE).unwrap().off;
        assert_eq!(st.phys_run(a, 3 * PAGE), Some(vec![
            (Sec::Dmem, physical, PAGE),
            (Sec::Anon, anon, PAGE),
            (Sec::Dmem, physical + 2 * PAGE, PAGE),
        ]));
        assert_eq!(st.phys_run(a + 8, PAGE), Some(vec![
            (Sec::Dmem, physical + 8, PAGE - 8),
            (Sec::Anon, anon, 8),
        ]));
        assert_eq!(st.phys_run(a, 4 * PAGE), None, "unmapped suffix");
        assert_eq!(st.phys_run(u64::MAX, 2), None, "overflow");
        assert_eq!(st.phys_run(a, 0), Some(Vec::new()), "empty interval");
        // The anonymous section cannot allocate more than ANON_SIZE. The old range is
        // already unmapped when the new map fails; its committed unmap must still be delivered.
        assert_eq!(st.map(a, ANON_SIZE + PAGE, VmaKind::Flexible, 3, 0, 0, "observer-no-space"), Err(MemError::NoSpace));
        assert!(st.find(a).is_none());
        let events = RECORDED_EVENTS.with(|events| events.borrow_mut().take().unwrap());
        assert_eq!(st.observer_sequence(), seq + 9);
        assert_eq!(events.len(), 9);
        for (i, event) in events.iter().enumerate() {
            assert_eq!(event.stamp().seq, seq + i as u64 + 1);
        }
        let RecordedEvent::Mapped(direct) = &events[0] else { panic!("first direct map: {:?}", events[0]) };
        assert_eq!((direct.mapping.start, direct.mapping.size, direct.mapping.prot, direct.mapping.mtype), (a, 3 * PAGE, 3, 3));
        assert_eq!(direct.backing, Some((Sec::Dmem, physical)));
        let RecordedEvent::Protected(protected, old_prot) = &events[1] else { panic!("protected middle: {:?}", events[1]) };
        assert_eq!((*old_prot, protected.mapping.prot, protected.mapping.start, protected.mapping.size), (3, PROT_CPU_READ, a + PAGE, PAGE));
        assert_eq!(protected.backing, Some((Sec::Dmem, physical + PAGE)));
        let RecordedEvent::Unmapping(old) = &events[2] else { panic!("old middle: {:?}", events[2]) };
        assert_eq!((old.mapping.start, old.mapping.size, old.mapping.prot), (a + PAGE, PAGE, PROT_CPU_READ));
        assert_eq!(old.backing, Some((Sec::Dmem, physical + PAGE)));
        let RecordedEvent::Unmapped(unmapped) = &events[3] else { panic!("committed unmap: {:?}", events[3]) };
        assert_eq!((unmapped.start, unmapped.end), (a + PAGE, a + 2 * PAGE));
        let RecordedEvent::Mapped(flexible) = &events[4] else { panic!("new flexible map: {:?}", events[4]) };
        assert_eq!(flexible.mapping.kind, VmaKind::Flexible);
        assert_eq!((flexible.mapping.start, flexible.mapping.size), (a + PAGE, PAGE));
        assert_eq!(flexible.backing, Some((Sec::Anon, flexible.mapping.off)));
        for (i, backing) in [Some((Sec::Dmem, physical)), flexible.backing, Some((Sec::Dmem, physical + 2 * PAGE))].into_iter().enumerate() {
            let RecordedEvent::Unmapping(old) = &events[5 + i] else { panic!("failed replacement old piece: {:?}", events[5 + i]) };
            assert_eq!((old.mapping.start, old.mapping.size, old.backing), (a + i as u64 * PAGE, PAGE, backing));
        }
        let RecordedEvent::Unmapped(last) = &events[8] else { panic!("failed replacement unmap: {:?}", events[8]) };
        assert_eq!((last.start, last.end), (a, a + ANON_SIZE + PAGE));
        st.map(a, 3 * PAGE, VmaKind::Direct, 3, physical, 3, "unique backing").unwrap();
        assert!(st.has_unique_section_backing(a + PAGE, PAGE));
        st.protect(a + PAGE, a + 2 * PAGE, PROT_CPU_READ).unwrap();
        assert!(st.has_unique_section_backing(a, 3 * PAGE));
        let alias = a + 4 * PAGE;
        st.map(alias, PAGE, VmaKind::Direct, 3, physical + PAGE, 3, "physical alias").unwrap();
        assert!(!st.has_unique_section_backing(a, 3 * PAGE));
        assert!(st.has_unique_section_backing(a, PAGE));
        st.unmap_range(alias, alias + PAGE);
        assert!(st.has_unique_section_backing(a, 3 * PAGE));
        st.dmem_release(physical, 3 * PAGE);
        assert!(!st.has_unique_section_backing(a, PAGE));
    }

    #[cfg(unix)]
    #[test]
    fn section_backing_index_matches_full_scan_after_mapping_edits() {
        const CHILD: &str = "PRISM5_SECTION_INDEX_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "mem::tests::section_backing_index_matches_full_scan_after_mapping_edits", "--nocapture"])
                .env(CHILD, "1")
                .env("DS_SECTIONS", "1")
                .output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
            assert!(stdout.contains("1 passed"), "section index child did not run: {stdout}");
            return;
        }

        use crate::sections::Sec;
        let scan = |st: &MemState, start: u64, len: u64| {
            let Some(runs) = st.phys_run(start, len) else { return false; };
            let mut expected = start;
            for (section, offset, size) in runs {
                let end = offset + size;
                for mapping in st.vmas.values() {
                    let (other, base) = match mapping.kind {
                        VmaKind::Reserved => continue,
                        VmaKind::Direct => (Sec::Dmem, mapping.phys),
                        _ => (Sec::Anon, mapping.off),
                    };
                    if section != other { continue; }
                    let overlap = offset.max(base);
                    if overlap < end.min(base + mapping.size)
                        && mapping.start + (overlap - base) != expected + (overlap - offset)
                    {
                        return false;
                    }
                }
                expected += size;
            }
            true
        };

        // (Mapping events carry a time stamp: the clock a run starts first.)
        crate::hle::kernel::time::init();
        reserve_guest_range().unwrap();
        assert!(crate::sections::on());
        const PAGES: u64 = 32;
        let mut st = MEM.lock();
        let start = st.find_free(MMAP_BASE, PAGES * PAGE, PAGE, TITLE_END).unwrap();
        let end = start + PAGES * PAGE;
        let mut physical: [u64; 8] =
            std::array::from_fn(|_| st.dmem_allocate(0, DMEM_SIZE, 4 * PAGE, PAGE, 3).unwrap());
        let mut rng = 0x8e67_2d4c_a491_58b7u64;
        let mut next = |limit: u64| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 32) % limit
        };
        let mut unique = 0;
        let mut aliased = 0;
        for step in 0..160 {
            let pages = 1 + next(4);
            let base = start + next(PAGES - pages + 1) * PAGE;
            let size = pages * PAGE;
            let slot = next(physical.len() as u64) as usize;
            match step % 5 {
                0 => {
                    let offset = next(5 - pages) * PAGE;
                    st.map(base, size, VmaKind::Direct, 3, physical[slot] + offset, 3, "index test direct").unwrap();
                }
                1 => {
                    st.map(base, size, VmaKind::Flexible, 3, 0, 0, "index test flexible").unwrap();
                }
                2 => st.protect(base, base + size, PROT_CPU_READ).unwrap(),
                3 => st.unmap_range(base, base + size),
                _ => {
                    st.dmem_release(physical[slot], 4 * PAGE);
                    physical[slot] = st.dmem_allocate(0, DMEM_SIZE, 4 * PAGE, PAGE, 3).unwrap();
                }
            }

            for _ in 0..24 {
                let offset = next(PAGE);
                let address = start + next(PAGES) * PAGE + offset;
                let len = 1 + next((end - address).min(3 * PAGE));
                let expected = scan(&st, address, len);
                assert_eq!(st.has_unique_section_backing(address, len), expected,
                    "section index differs after edit {step} for {address:#x}+{len:#x}");
                unique += usize::from(expected);
                aliased += usize::from(!expected && st.phys_run(address, len).is_some());
            }
        }
        assert!(unique > 100 && aliased > 10, "weak mapping sample: {unique} unique, {aliased} aliased");
    }

    /// Cached readable runs survive mapping changes that do not touch them.
    #[test]
    fn positional_read_eof_and_error_are_not_full_completion() {
        let mut out = [0u8; 16];
        let mut calls = 0;
        let n = kernel_read_at(&|_| "EOF test".into(), &mut out, 41, |buf, off| {
            calls += 1;
            if calls == 1 { assert_eq!(off, 41); buf[..7].fill(0x5a); Ok(7) }
            else { assert_eq!(off, 48); Ok(0) }
        }).unwrap();
        assert_eq!(n, 7);
        assert_eq!(&out[..7], &[0x5a; 7]);
        assert_eq!(&out[7..], &[0; 9]);
        calls = 0;
        let r = kernel_read_at(&|_| "error test".into(), &mut out, 0, |_, off| {
            calls += 1;
            if calls == 1 { Ok(7) } else { assert_eq!(off, 7); Err(std::io::Error::other("read failed")) }
        });
        assert!(r.is_err());
    }

    /// `file_read_at` gives what `kernel_read_at` gives: every byte of a read longer than its
    /// piece, across short reads; the count so far at the file's end; an error as an error.
    #[test]
    fn a_file_read_first_gives_the_same_bytes_counts_and_errors() {
        const N: usize = (9 << 20) + 73;
        let file: Vec<u8> = (0..N).map(|i| (i.wrapping_mul(37) ^ (i >> 9)) as u8).collect();
        let read = |buf: &mut [u8], at: u64| {
            let rest = &file[(at as usize).min(N)..];
            let n = buf.len().min(rest.len()).min(3_000_001);
            buf[..n].copy_from_slice(&rest[..n]);
            Ok(n)
        };
        let what = |_| "file read test".to_string();
        let mut out = vec![0u8; N - 41];
        assert_eq!(file_read_at(&what, &mut out, 41, read).unwrap(), N - 41);
        assert!(out == file[41..]);
        let mut out = vec![0xccu8; 100];
        assert_eq!(file_read_at(&what, &mut out, N as u64 - 7, read).unwrap(), 7);
        assert_eq!(out[..7], file[N - 7..]);
        assert!(out[7..].iter().all(|&b| b == 0xcc), "past the file's end nothing is written");
        assert_eq!(file_read_at(&what, &mut [], 0, read).unwrap(), 0);
        let e = file_read_at(&what, &mut out, 0, |_, at| if at == 0 { Ok(7) } else { Err(std::io::Error::other("read failed")) });
        assert!(e.is_err());
    }

    /// A kernel that refuses the copy (a sandbox) costs no read: this one and all later ones go
    /// the old way, and the copy isn't tried again.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_refused_copy_reads_the_old_way() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
        let file: Vec<u8> = (0..5usize << 20).map(|i| (i.wrapping_mul(37) ^ (i >> 9)) as u8).collect();
        for code in [libc::EPERM, libc::ENOSYS] {
            let (refused, tried) = (AtomicBool::new(false), AtomicU32::new(0));
            for _ in 0..2 {
                let mut out = vec![0u8; file.len()];
                let n = ::platform::guestmem::file_read_through(&VM_OBSERVER, &|_| "refused copy test".into(), &mut out, 0, |buf, at| {
                    let n = buf.len().min(file.len() - at as usize);
                    buf[..n].copy_from_slice(&file[at as usize..][..n]);
                    Ok(n)
                }, |_, _| {
                    tried.fetch_add(1, SeqCst);
                    Err(std::io::Error::from_raw_os_error(code))
                }, &refused).unwrap();
                assert!(n == file.len() && out == file);
            }
            assert!(refused.load(SeqCst) && tried.load(SeqCst) == 1);
        }
    }

    /// While the disk is waited for, a mapping change gets through and guest memory can be looked
    /// at; memory unmapped meanwhile ends the read with EFAULT.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_slow_file_read_holds_nobody_up() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        // (Other tests hold the lock for moments; a disk's wait would hold it to the end.)
        let within = std::time::Duration::from_secs(20);
        let mut out = vec![0u8; 3 * PAGE as usize];
        let looked = AtomicBool::new(false);
        let n = file_read_at(&|_| "slow read test".into(), &mut out, 0, |buf, _| {
            std::thread::scope(|s| {
                s.spawn(|| {
                    drop(GUEST_READERS.try_write_for(within).expect("a release waits for the disk"));
                    drop(GUEST_READERS.try_read_for(within).expect("a lookup waits for the disk"));
                    looked.store(true, SeqCst);
                }).join().unwrap();
            });
            buf.fill(0x5a);
            Ok(buf.len())
        }).unwrap();
        assert!(looked.load(SeqCst) && n == out.len() && out.iter().all(|&b| b == 0x5a));

        // SAFETY: a mapping of the test's own; its second page goes while the file is "read".
        unsafe {
            let page = PAGE as usize;
            let p = libc::mmap(std::ptr::null_mut(), 2 * page, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert_ne!(p, libc::MAP_FAILED);
            let out = std::slice::from_raw_parts_mut(::platform::guestspace::host(p as u64) as *mut u8, 2 * page);
            let r = file_read_at(&|_| "unmapped read test".into(), out, 0, |buf, _| {
                assert_eq!(libc::mprotect((::platform::guestspace::host(p as u64) as *mut u8).add(page).cast(), page, libc::PROT_NONE), 0);
                buf.fill(0x5a);
                Ok(buf.len())
            });
            assert_eq!(r.unwrap_err().raw_os_error(), Some(libc::EFAULT));
            assert_eq!(*(::platform::guestspace::host(p as u64) as *const u8), 0x5a, "what was there got its bytes");
            assert_eq!(libc::munmap(p, 2 * page), 0);
        }
    }

    #[test]
    fn readable_runs_survive_unrelated_changes() {
        let g0 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        let mut runs = vec![(0x1_0000, 0x2_0000, true), (0x5_0000, 0x6_0000, false)];
        bump_gen(0x2_0000, 0x3_0000); // adjacent to the first run
        bump_gen(0x5_8000, 0x5_9000); // inside the second
        let g1 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(revalidate(&mut runs, g0, g1));
        assert_eq!(runs, vec![(0x1_0000, 0x2_0000, true)]);
        assert!(!revalidate(&mut runs, u64::MAX, g1), "a cache never filled");
        for _ in 0..CHANGES_KEEP + 1 {
            bump_gen(0x9_0000, 0x9_1000);
        }
        let g2 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(!revalidate(&mut runs, g1, g2), "changes no longer all known");
    }

    /// Memory mapped in 800 pieces: `readable_span` ends after 64 more than the first,
    /// `readable_to` does not, with the readability map made or with the table alone.
    #[test]
    fn a_buffer_mapped_in_many_pieces_is_readable_to_its_end() {
        let (a, n) = (0x7F0_4000_0000u64, 800u64);
        let end = a + n * RG_GRAN;
        {
            let mut st = MEM.lock();
            for k in 0..n {
                let start = a + k * RG_GRAN;
                st.vmas.insert(start, Vma { start, size: RG_GRAN, kind: VmaKind::Direct, prot: 0x30, phys: 0, mtype: 0, name: "test".into(), slots: 0, off: 0, born: 0 });
            }
            bump_gen(a, end);
        }
        assert_eq!(readable_span(a), Some((a, a + 65 * RG_GRAN)), "what ended a binding after about 4 MiB");
        assert_eq!(rg_readable(a, RG_GRAN), Some(false), "the map not made yet");
        assert_eq!(readable_to(a, end), end, "by the table");
        MEM.lock().rg_update(a, end);
        assert_eq!(readable_to(a, end), end, "by the map");
        assert_eq!(readable_to(a, end + 0x10_0000), end, "and no further");
        assert_eq!(host_readable_parts(a, n * RG_GRAN, &[(a, 1)]), (true, vec![]), "readable as a whole");
        let parts = [(a, RG_GRAN), (end - 0x1000, 0x2000), (end, 1), (end - 1, 1)];
        assert_eq!(host_readable_parts(a, (n + 1) * RG_GRAN, &parts), (false, vec![true, false, false, true]), "part by part");
        {
            let mut st = MEM.lock();
            for k in 0..n {
                st.vmas.remove(&(a + k * RG_GRAN));
            }
            st.rg_update(a, end);
            bump_gen(a, end);
        }
        assert_eq!(readable_to(a, end), a, "gone again");
    }

    /// A mixed granule answers page by page from the map (`rg_page_readable`), and a change in
    /// progress sends it to the table.
    #[test]
    fn a_mixed_granule_answers_by_its_pages() {
        let g = 0x7F2_3000_0000u64;
        let vma = |start: u64, size: u64, prot: u32| Vma { start, size, kind: VmaKind::Flexible, prot, phys: 0, mtype: 0, name: "test".into(), slots: 0, off: 0, born: 0 };
        {
            // Pages 0-2 usable, 3 without access, 4-5 a gap, 6-15 usable.
            let mut st = MEM.lock();
            st.vmas.insert(g, vma(g, 0x3000, 3));
            st.vmas.insert(g + 0x3000, vma(g + 0x3000, 0x1000, 0));
            st.vmas.insert(g + 0x6000, vma(g + 0x6000, 0xA000, 3));
            st.rg_update(g, g + RG_GRAN);
            bump_gen(g, g + RG_GRAN);
        }
        if !VM_OBSERVER.readability_map() {
            return;
        }
        assert_eq!(rg_readable(g, 256), None, "the granule map: mixed");
        assert_eq!(rg_page_readable(g, 256), Some(true));
        assert_eq!(rg_page_readable(g + 0x2F00, 0x100), Some(true), "page 2's end");
        assert_eq!(rg_page_readable(g + 0x2F00, 0x200), Some(false), "into page 3 (no access)");
        assert_eq!(rg_page_readable(g + 0x4100, 256), Some(false), "a gap");
        assert_eq!(rg_page_readable(g + 0x6000, 0xA000), Some(true), "pages 6-15");
        assert_eq!(rg_page_readable(g + 0xF000, 0x2000), Some(false), "past the granule: nothing mapped");
        for (a, n) in [(g, 256u64), (g + 0x2F00, 0x200), (g + 0x4100, 256), (g + 0x6000, 0xA000)] {
            assert_eq!(rg_page_readable(a, n), Some(mapped(a, n)), "as the table: {a:#x}+{n:#x}");
        }
        rg_clear(g, g + RG_GRAN);
        assert_eq!(rg_page_readable(g, 256), None, "a change in progress: the table's way");
        {
            let mut st = MEM.lock();
            for k in [g, g + 0x3000, g + 0x6000] {
                st.vmas.remove(&k);
            }
            st.rg_update(g, g + RG_GRAN);
            bump_gen(g, g + RG_GRAN);
        }
        assert_eq!(rg_page_readable(g, 256), Some(false), "gone");
    }

    /// A native Mac process gets relocation beside everything else the start reserves, the alias
    /// slots too: without it a title that maps at an address macOS holds cannot start.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn relocation_has_its_view_on_a_mac() {
        super::reserve_guest_range().unwrap();
        assert!(super::relocation_on(), "{}", super::relocation_status());
        let (lo, hi) = RELOCATION.get().unwrap().unwrap().view;
        for slot in 0..crate::sections::alias_slots() as u8 {
            let of = |a| crate::sections::alias_of(a, slot);
            assert!(of(GUEST_END) <= lo || of(GUEST_BASE) >= hi, "slot {slot} reaches into the view {lo:#x}..{hi:#x}");
        }
    }

    /// `vma_bounds` answers as the mapping table does, and a mapping change
    /// empties its per-thread cache.
    #[test]
    fn vma_bounds_follows_the_table() {
        let (a, n) = (0x7F12_0000_0000u64, 0x30_0000u64);
        let vma = |start: u64, size: u64, kind: VmaKind| Vma { start, size, kind, prot: 3, phys: 0, mtype: 0, name: "test".into(), slots: 0, off: 0, born: 0 };
        {
            let mut st = MEM.lock();
            st.vmas.insert(a, vma(a, n, VmaKind::Flexible));
            st.vmas.insert(a + n, vma(a + n, 0x1_0000, VmaKind::Reserved));
            bump_gen(a, a + n + 0x1_0000);
        }
        assert_eq!(vma_bounds(a + 0x123), Some((a, a + n)));
        assert_eq!(vma_bounds(a + n - 1), Some((a, a + n)), "cached");
        assert_eq!(vma_bounds(a + n), None, "a reservation");
        assert_eq!(vma_bounds(a + n + 0x1_0000), None, "a gap");
        // The mapping split in two: the cached bounds go with the change.
        {
            let mut st = MEM.lock();
            st.vmas.insert(a, vma(a, 0x10_0000, VmaKind::Flexible));
            st.vmas.insert(a + 0x10_0000, vma(a + 0x10_0000, n - 0x10_0000, VmaKind::Flexible));
            bump_gen(a, a + n);
        }
        assert_eq!(vma_bounds(a + 0x123), Some((a, a + 0x10_0000)));
        assert_eq!(vma_bounds(a + 0x20_0000), Some((a + 0x10_0000, a + n)));
        {
            let mut st = MEM.lock();
            st.vmas.remove(&a);
            st.vmas.remove(&(a + 0x10_0000));
            st.vmas.remove(&(a + n));
            bump_gen(a, a + n + 0x1_0000);
        }
        assert_eq!(vma_bounds(a + 0x123), None, "unmapped");
    }
}
