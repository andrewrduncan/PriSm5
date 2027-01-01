//! Direct/flexible memory, mmap family and memory queries.

use super::errno::*;
use super::{posix_ret, sce};
use crate::hle::{Registry, cstr};
use crate::mem::{self, MEM, MemState, PAGE, VmaKind};
use crate::{reg, sysv};

const MAP_FIXED: i32 = 0x10;
const MAP_NO_OVERWRITE: i32 = 0x80;
const MAP_ANON: i32 = 0x1000;
const MAP_FAILED: u64 = u64::MAX;

/// PS5 default flexible memory budget (param.json has no kernel override).
const FLEXIBLE_TOTAL: u64 = 1024 << 20;

/// Picks a virtual address for a new mapping following PS4 hint/fixed rules.
fn choose_addr(st: &MemState, hint: u64, size: u64, align: u64, flags: i32, kind: VmaKind) -> Result<u64, i32> {
    let align = align.max(PAGE);
    if flags & MAP_FIXED != 0 {
        if hint % PAGE != 0 || hint < mem::GUEST_BASE || hint + size > mem::TITLE_END {
            return Err(EINVAL);
        }
        if let Some(a) = host_held_fixed(st, hint, size, align) {
            return Ok(a);
        }
        // A window the host kept cannot be given, and the title named the address: refused here,
        // whatever the kind (a reservation too), with nothing under the range unmapped.
        if let Some(v) = st.vmas_over(hint, hint + size).find(|v| v.host_hole()) {
            // (Relocated where the host allows (`mem::relocate_held`): the title keeps the
            // address, its memory goes to the base view. `map_common` takes the windows out of
            // the map's holes.)
            if mem::relocate_held(hint, size) {
                return Ok(hint);
            }
            mem::note_left_out(v.start);
            return Err(ENOMEM);
        }
        if flags & MAP_NO_OVERWRITE != 0 {
            let mut a = hint;
            while a < hint + size {
                if let Some(v) = st.find(a) {
                    if v.kind != VmaKind::Reserved {
                        return Err(ENOMEM);
                    }
                    a = v.end();
                } else {
                    a += PAGE;
                }
            }
        }
        return Ok(hint);
    }
    // A mapping's hint whose whole range lies in the title's own reservation
    // (sceKernelReserveVirtualRange) is where the mapping goes, as if fixed: titles reserve a
    // range and then map their heaps in it with hints and no MAP_FIXED, and use the hint
    // addresses afterwards (Ratchet & Clank: Rift Apart; its heaps otherwise landed elsewhere and
    // the hint addresses overlapped other memory). Not a reservation's hint: Demon's Souls
    // reserves again and again with one hint, each beside the last.
    if kind != VmaKind::Reserved && hint % PAGE == 0 && hint >= mem::GUEST_BASE && hint.checked_add(size).is_some_and(|e| e <= mem::TITLE_END) && in_reservation(st, hint, hint + size) {
        return Ok(hint);
    }
    if hint >= mem::GUEST_BASE {
        return st.find_free(hint, size, align, mem::TITLE_END).ok_or(ENOMEM);
    }
    // No address: the system-managed area first (`mem::SYSTEM_MAP_BASE`).
    st.find_free(mem::SYSTEM_MAP_BASE, size, align, mem::SYSTEM_MAP_END)
        .or_else(|| st.find_free(mem::MMAP_BASE, size, align, mem::TITLE_END))
        .ok_or(ENOMEM)
}

/// `DS_FIXED_MOVE=1` (macOS, experiment): a fixed mapping over memory the host held at the
/// start goes where there is room instead, and the title is given that address. A native
/// Apple silicon process has the system's shared library cache at ~11.8-13.4 GiB and a kernel
/// guard at 63-448 GiB; the PS5 C library maps its heap at a fixed 12 GiB (Astro Bot). Only
/// right when the title takes the address it is given back.
fn host_held_fixed(st: &MemState, hint: u64, size: u64, align: u64) -> Option<u64> {
    if !fixed_move() {
        return None;
    }
    let held = st.vmas.range(..hint + size).rev().take_while(|(_, v)| v.end() > hint).any(|(_, v)| v.host_hole());
    if !held {
        return None;
    }
    let a = st.find_free(hint, size, align.max(2 << 20), mem::TITLE_END)?;
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
        crate::info!("map: fixed {hint:#x}+{size:#x} lies in memory the host holds; placed at {a:#x} (`DS_FIXED_MOVE`)");
    }
    Some(a)
}

fn fixed_move() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(target_os = "macos") && *ON.get_or_init(|| std::env::var("DS_FIXED_MOVE").is_ok_and(|v| v == "1"))
}

/// The mapping a title's query at `addr` finds, or with `next` the first one after it. A window
/// the host held at the start is no mapping of the title's: `free` (a fixed mapping there is
/// relocated, `mem::relocate_held`), it is told nothing is there, as on the console. (Unreal
/// asks before it commits memory at an address of its own choosing, and leaves out what is
/// mapped: STAR WARS: Galactic Racer wrote to memory it had never mapped.)
fn queried(st: &MemState, addr: u64, next: bool, free: bool) -> Option<&mem::Vma> {
    let shown = |v: &&mem::Vma| !(free && v.host_hole()) && !v.borrowed();
    st.find(addr).filter(shown).or_else(|| if next { st.vmas.range(addr..).map(|(_, v)| v).find(shown) } else { None })
}

/// Whether [a, e) lies wholly in ranges the title reserved (and has not mapped since).
fn in_reservation(st: &MemState, mut a: u64, e: u64) -> bool {
    while a < e {
        match st.find(a) {
            Some(v) if v.kind == VmaKind::Reserved && v.name == RESERVED_NAME => a = v.end(),
            _ => return false,
        }
    }
    true
}

/// `DS_GTA_LOW_HEAP=1` (GTA VI): where a reservation of 1 GiB or more goes whose hint lies above
/// the GPU's mirror of guest memory: inside the mirror, above the title's other reservations.
/// GTA VI reserves what is free up to 0xFC_0000_0000 (3.3 GiB after our thread stacks) and makes
/// its render buffers there; outside the mirror every one of them was read across PCIe, shadowed
/// or copied into video memory batch after batch (12 ms of GPU time a frame). It asks for a fixed
/// address, and takes the one it is given back. None: as asked.
fn mirrored_place(st: &MemState, hint: u64, len: u64, align: u64) -> Option<u64> {
    use crate::gpu::resident::MIRROR_END;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_GTA_LOW_HEAP").is_ok_and(|v| v == "1")) || len < 1 << 30 || hint < MIRROR_END {
        return None;
    }
    // (The mirror's last GiB stays free: its self-tests use its last pages.)
    st.find_free(0x12_0000_0000, mem::align_up(len, PAGE), align.max(2 << 20), crate::gpu::resident::TESTS_FROM)
}

/// The name of the ranges sceKernelReserveVirtualRange reserves.
const RESERVED_NAME: &str = "reserved";

fn map_common(addr_io: *mut u64, len: u64, prot: i32, flags: i32, kind: VmaKind, phys: u64, align: u64, name: &str) -> i32 {
    if addr_io.is_null() || len == 0 {
        return sce(EINVAL);
    }
    let len = mem::align_up(len, PAGE);
    let hint = unsafe { *addr_io };
    let (mut st, chosen) = mem::lock_image_mapping_plan(
        |st| {
            let moved = if kind == VmaKind::Reserved { mirrored_place(st, hint, len, align) } else { None };
            moved.map_or_else(|| choose_addr(st, hint, len, align, flags, kind), Ok)
        },
        |_st, chosen| match chosen {
            Ok(addr) => {
                #[allow(unused_mut)]
                let mut pending = mem::image_mapping_tickets_for(&[(*addr, len)]);
                #[cfg(target_os = "linux")]
                if kind == VmaKind::Direct && mem::mapping_tickets_active() {
                    for (base, end) in _st.direct_release_ranges(phys, len) {
                        for &ticket in mem::image_mapping_tickets_for(&[(base, end - base)]).tickets() {
                            pending.insert(ticket);
                        }
                    }
                }
                pending
            }
            Err(_) => gpu_backend::TicketSet::default(),
        },
    );
    let addr = match chosen {
        // (Places of the mirror a window borrowed: the title's own mapping goes first.)
        Ok(a) if !crate::gpu::borrowed::give_way(a, len) => return sce(ENOMEM),
        Ok(a) => {
            // (Relocated windows the map still holds as the host's: the mapping's range now
            // the title's.)
            if flags & MAP_FIXED != 0 && ::platform::guestspace::relocated(a) {
                st.forget_host_holes(a, a + len);
            }
            a
        }
        Err(e) => {
            let at = if flags & MAP_FIXED != 0 { st.find(hint).map(|v| format!("{:?} {:#x}+{:#x} '{}'", v.kind, v.start, v.size, v.name)) } else { None };
            crate::warn!("map {kind:?} '{name}' {hint:#x}+{len:#x} flags {flags:#x} refused (errno {e}); at the address: {}", at.as_deref().unwrap_or("nothing"));
            return sce(e);
        }
    };
    // A fixed mapping over mappings the title made without an address (diagnosis: titles pick
    // fixed addresses expecting the area free).
    if flags & MAP_FIXED != 0 {
        let over: Vec<String> = st.vmas.range(..addr + len).rev().take_while(|(_, v)| v.end() > addr)
            .filter(|(_, v)| v.kind != VmaKind::Reserved).map(|(_, v)| format!("{:?} '{}' {:#x}+{:#x}", v.kind, v.name, v.start, v.size)).collect();
        if !over.is_empty() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                crate::info!("map {kind:?} '{name}' fixed {addr:#x}+{len:#x} replaces {}", over.join(", "));
            }
        }
    }
    match st.map(addr, len, kind, prot as u32, phys, 0, name) {
        Ok(a) => {
            unsafe { *addr_io = a };
            // A hint the mapping did not take (titles may use the hint address afterwards).
            if hint >= mem::GUEST_BASE && a != hint && flags & MAP_FIXED == 0 {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                    let at = st.find(hint).map(|v| format!("{:?} '{}' {:#x}+{:#x}", v.kind, v.name, v.start, v.size));
                    crate::info!("map {kind:?} '{name}' hint {hint:#x}+{len:#x} flags {flags:#x} placed at {a:#x}; at the hint: {}", at.as_deref().unwrap_or("nothing"));
                }
            }
            crate::debug!("map {:?} {:#x}+{:#x} prot={:#x} flags={:#x} phys={:#x} '{}'", kind, a, len, prot, flags, phys, name);
            0
        }
        Err(e) => {
            crate::error!("map {:?} at {:#x}+{:#x} failed: {:?}", kind, addr, len, e);
            sce(ENOMEM)
        }
    }
}

fn flexible(addr_io: *mut u64, len: u64, prot: i32, flags: i32, name: &str) -> i32 {
    {
        let st = MEM.lock();
        if st.flexible_used + mem::align_up(len, PAGE) > FLEXIBLE_TOTAL {
            crate::warn!("flexible memory exhausted ({:#x} used, {:#x} requested)", st.flexible_used, len);
            return sce(ENOMEM);
        }
    }
    map_common(addr_io, len, prot, flags, VmaKind::Flexible, 0, 0, name)
}

#[repr(C)]
struct BatchEntry {
    start: u64,
    offset: u64,
    length: u64,
    protection: u8,
    mtype: u8,
    reserved: u16,
    operation: i32,
}

fn batch_map(entries: *const BatchEntry, n: i32, out: *mut i32, flags: i32) -> i32 {
    let mut done = 0;
    let mut result = 0;
    for i in 0..n.max(0) as usize {
        let e = unsafe { &*entries.add(i) };
        let mut a = e.start;
        let r = match e.operation {
            0 => map_common(&mut a, e.length, e.protection as i32, flags | MAP_FIXED, VmaKind::Direct, e.offset, 0, "batch"),
            1 => { mem::lock_image_mapping_write(&[(e.start, e.length)]).unmap_range(e.start, e.start + e.length); 0 },
            2 | 4 => match mem::lock_image_mapping_write(&[(e.start, e.length)]).protect(e.start, e.start + e.length, e.protection as u32) {
                Ok(()) => 0,
                Err(_) => sce(EINVAL),
            },
            3 => flexible(&mut a, e.length, e.protection as i32, flags | MAP_FIXED, "batch-flex"),
            op => {
                crate::error!("sceKernelBatchMap: unsupported operation {op}");
                sce(EINVAL)
            }
        };
        if r != 0 {
            result = r;
            break;
        }
        done += 1;
    }
    if !out.is_null() {
        unsafe { *out = done };
    }
    result
}

#[repr(C)]
struct VirtualQueryInfo {
    start: u64,
    end: u64,
    offset: u64,
    protection: i32,
    memory_type: i32,
    bits: u32,
    name: [u8; 32],
}

sysv! {
    fn sceKernelGetDirectMemorySize() -> u64 { mem::DMEM_SIZE }
    fn sceKernelAllocateDirectMemory(start: i64, end: i64, len: u64, align: u64, mtype: i32, out: *mut i64) -> i32 {
        if out.is_null() || len == 0 || len % PAGE != 0 || (align != 0 && !align.is_power_of_two()) { return sce(EINVAL); }
        match MEM.lock().dmem_allocate(start.max(0) as u64, end.max(0) as u64, len, align, mtype) {
            Some(p) => {
                *out = p as i64;
                crate::debug!("dmem alloc {:#x}+{:#x} align {:#x} type {}", p, len, align, mtype);
                0
            }
            None => {
                crate::warn!("direct memory allocation failed: {:#x} bytes in [{:#x}, {:#x})", len, start, end);
                sce(EAGAIN)
            }
        }
    }
    fn sceKernelAllocateMainDirectMemory(len: u64, align: u64, mtype: i32, out: *mut i64) -> i32 {
        sceKernelAllocateDirectMemory(0, mem::DMEM_SIZE as i64, len, align, mtype, out)
    }
    fn sceKernelReleaseDirectMemory(start: i64, len: u64) -> i32 {
        mem::release_direct_memory_checked(start as u64, len);
        0
    }
    fn sceKernelCheckedReleaseDirectMemory(start: i64, len: u64) -> i32 {
        mem::release_direct_memory_checked(start as u64, len);
        0
    }
    fn sceKernelAvailableDirectMemorySize(start: i64, end: i64, align: u64, out_start: *mut i64, out_size: *mut u64) -> i32 {
        let (s, n) = MEM.lock().dmem_largest_free(start.max(0) as u64, end.max(0) as u64);
        let a = align.max(PAGE);
        let s2 = mem::align_up(s, a);
        let n2 = n.saturating_sub(s2 - s);
        if !out_start.is_null() { *out_start = s2 as i64; }
        if !out_size.is_null() { *out_size = n2; }
        if n2 == 0 { sce(ENOMEM) } else { 0 }
    }
    fn sceKernelGetDirectMemoryType(start: i64, mtype: *mut i32, out_start: *mut i64, out_end: *mut i64) -> i32 {
        let st = MEM.lock();
        let s = start as u64;
        for (&b, blk) in st.dmem.range(..=s).rev().take(1) {
            if s < b + blk.size {
                if !mtype.is_null() { *mtype = blk.mtype; }
                if !out_start.is_null() { *out_start = b as i64; }
                if !out_end.is_null() { *out_end = (b + blk.size) as i64; }
                return 0;
            }
        }
        sce(ENOENT)
    }
    /// MapDirectMemory with a memory type (not used: direct memory keeps the type it was
    /// allocated with).
    fn sceKernelMapDirectMemory2(addr: *mut u64, len: u64, _mtype: i32, prot: i32, flags: i32, phys: i64, align: u64) -> i32 {
        map_common(addr, len, prot, flags, VmaKind::Direct, phys as u64, align, "dmem")
    }
    fn sceKernelMapDirectMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, phys: i64, align: u64) -> i32 {
        map_common(addr, len, prot, flags, VmaKind::Direct, phys as u64, align, "dmem")
    }
    fn sceKernelMapNamedDirectMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, phys: i64, align: u64, name: *const u8) -> i32 {
        map_common(addr, len, prot, flags, VmaKind::Direct, phys as u64, align, cstr(name))
    }
    fn sceKernelMapFlexibleMemory(addr: *mut u64, len: u64, prot: i32, flags: i32) -> i32 {
        flexible(addr, len, prot, flags, "flexible")
    }
    fn sceKernelMapNamedFlexibleMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, name: *const u8) -> i32 {
        flexible(addr, len, prot, flags, cstr(name))
    }
    fn sceKernelMapNamedSystemFlexibleMemory(addr: *mut u64, len: u64, prot: i32, flags: i32, name: *const u8) -> i32 {
        flexible(addr, len, prot, flags, cstr(name))
    }
    /// The flexible-memory map PS5 libc's heap calls (export 4h6F1LLbTiw; its name is
    /// not known): {addr in/out, len, prot, flags, name}. libc passes flag 0x8000 (a heap
    /// mapping; nothing to do here) and the 31-byte name of its heap.
    fn kernel_map_flexible_heap(addr: *mut u64, len: u64, prot: i32, flags: i32, name: *const u8) -> i32 {
        flexible(addr, len, prot, flags & !0x8000, if name.is_null() { "libc heap" } else { cstr(name) })
    }
    fn sceKernelReleaseFlexibleMemory(addr: u64, len: u64) -> i32 {
        let len = mem::align_up(len, PAGE);
        mem::lock_image_mapping_write(&[(addr, len)]).unmap_range(addr, addr + len);
        0
    }
    fn sceKernelAvailableFlexibleMemorySize(out: *mut u64) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        *out = FLEXIBLE_TOTAL.saturating_sub(MEM.lock().flexible_used);
        0
    }
    /// The flexible memory the process was given (what `sceKernelAvailableFlexibleMemorySize`
    /// counts down from).
    fn sceKernelConfiguredFlexibleMemorySize(out: *mut u64) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        *out = FLEXIBLE_TOTAL;
        0
    }
    fn sceKernelMunmap(addr: u64, len: u64) -> i32 {
        if addr % PAGE != 0 || len == 0 { return sce(EINVAL); }
        let len = mem::align_up(len, PAGE);
        mem::lock_image_mapping_write(&[(addr, len)]).unmap_range(addr, addr + len);
        0
    }
    fn sceKernelMprotect(addr: u64, len: u64, prot: i32) -> i32 {
        let start = mem::align_down(addr, PAGE);
        let end = mem::align_up(addr + len, PAGE);
        match mem::lock_image_mapping_write(&[(start, end - start)]).protect(start, end, prot as u32) { Ok(()) => 0, Err(_) => sce(EINVAL) }
    }
    fn sceKernelMtypeprotect(addr: u64, len: u64, mtype: i32, prot: i32) -> i32 {
        sceKernelMprotect(addr, len, prot)
    }
    fn sceKernelReserveVirtualRange(addr: *mut u64, len: u64, flags: i32, align: u64) -> i32 {
        let asked = if addr.is_null() { 0 } else { *addr };
        let r = map_common(addr, len, 0, flags, VmaKind::Reserved, 0, align, RESERVED_NAME);
        if len >= 1 << 30 {
            crate::info!("memory: the title reserves {len:#x} bytes (hint {asked:#x}, flags {flags:#x}, alignment {align:#x}): {r:#x}, at {:#x}", if addr.is_null() { 0 } else { *addr });
        }
        if r == 0 {
            crate::gpu::borrowed::made_for(*addr, mem::align_up(len, PAGE));
        }
        r
    }
    /// Names a range for the console's memory tools; only logged here.
    fn sceKernelSetVirtualRangeName(addr: u64, len: u64, name: *const u8) -> i32 {
        crate::debug!("virtual range {addr:#x}+{len:#x} named '{}'", cstr(name));
        0
    }
    /// Takes a range's name back (as naming, only logged).
    fn sceKernelClearVirtualRangeName(addr: u64, len: u64) -> i32 {
        crate::debug!("virtual range {addr:#x}+{len:#x} name cleared");
        0
    }
    fn sceKernelQueryMemoryProtection(addr: u64, start: *mut u64, end: *mut u64, prot: *mut u32) -> i32 {
        let st = MEM.lock();
        match st.find(addr) {
            Some(v) if v.kind != VmaKind::Reserved => {
                if !start.is_null() { *start = v.start; }
                if !end.is_null() { *end = v.end() - 1; }
                if !prot.is_null() { *prot = v.prot; }
                0
            }
            _ => sce(EACCES),
        }
    }
    fn sceKernelVirtualQuery(addr: u64, flags: i32, info: *mut u8, size: u64) -> i32 {
        if info.is_null() || size < std::mem::size_of::<VirtualQueryInfo>() as u64 { return sce(EINVAL); }
        let st = MEM.lock();
        let v = queried(&st, addr, flags & 1 != 0, mem::relocation_on() && !fixed_move()).cloned();
        let Some(v) = v else {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                let below = st.vmas.range(..addr).next_back().map(|(_, v)| format!("{:?} '{}' {:#x}..{:#x}", v.kind, v.name, v.start, v.end()));
                let above = st.vmas.range(addr..).next().map(|(_, v)| format!("{:?} '{}' {:#x}..{:#x}", v.kind, v.name, v.start, v.end()));
                // Likely callers: module code addresses between this frame and the caller's `info`
                // (on its stack, when this runs on the guest's).
                let local = 0u64;
                let sp = &raw const local as u64;
                let mut callers = Vec::new();
                let top = info as u64;
                if top > sp && top - sp < 0x4000 {
                    let mut a = sp & !7;
                    while a < top && callers.len() < 6 {
                        let w = std::ptr::read(::platform::guestspace::host(a as u64) as *const u64);
                        if crate::loader::module_at(w).is_some() { callers.push(crate::loader::describe_addr(w)); }
                        a += 8;
                    }
                }
                crate::info!("sceKernelVirtualQuery({addr:#x}): nothing mapped (below: {}; above: {}); stack code addresses {:?}", below.as_deref().unwrap_or("-"), above.as_deref().unwrap_or("-"), callers);
            }
            return sce(EACCES);
        };
        let mut q = VirtualQueryInfo { start: v.start, end: v.end(), offset: v.phys, protection: v.prot as i32, memory_type: v.mtype, bits: 0, name: [0; 32] };
        q.bits = match v.kind {
            VmaKind::Flexible => 1 | 0x10,
            VmaKind::Direct => 2 | 0x10,
            VmaKind::Reserved => 0,
            _ => 0x10,
        };
        let n = v.name.len().min(31);
        q.name[..n].copy_from_slice(&v.name.as_bytes()[..n]);
        std::ptr::write_unaligned(::platform::guestspace::host(info as u64) as *mut VirtualQueryInfo, q);
        0
    }
    fn sceKernelBatchMap(entries: *const BatchEntry, n: i32, out: *mut i32) -> i32 {
        batch_map(entries, n, out, MAP_FIXED)
    }
    fn sceKernelBatchMap2(entries: *const BatchEntry, n: i32, out: *mut i32, flags: i32) -> i32 {
        batch_map(entries, n, out, flags)
    }
    fn sceKernelMmap(addr: u64, len: u64, prot: i32, flags: i32, fd: i32, offset: i64, out: *mut u64) -> i32 {
        let r = mmap(addr, len, prot, flags, fd, offset);
        if r == MAP_FAILED { return sce(ENOMEM); }
        *out = r;
        0
    }
    fn mmap(addr: u64, len: u64, prot: i32, flags: i32, fd: i32, offset: i64) -> u64 {
        let mut a = addr;
        if flags & MAP_ANON != 0 || fd < 0 {
            let r = map_common(&mut a, len, prot, flags, VmaKind::Flexible, 0, 0, "mmap");
            if r != 0 { posix_ret(r); return MAP_FAILED; }
            return a;
        }
        // File-backed: private copy of the file contents.
        let r = map_common(&mut a, len, prot | 3, flags, VmaKind::Flexible, 0, 0, "mmap-file");
        if r != 0 { posix_ret(r); return MAP_FAILED; }
        let buf = std::slice::from_raw_parts_mut(::platform::guestspace::host(a as u64) as *mut u8, len as usize);
        match super::fs::pread_fd(fd, buf, offset as u64) {
            Ok(_) => {
                crate::warn!("mmap of fd {fd} at {a:#x}+{len:#x}: private copy (not shared)");
                // (MAP_SHARED 0x1 with PROT_WRITE 0x2: the title's writes would reach the file on
                // the console and never do here. Inside a save data transaction that write is lost:
                // the transaction is not published, `savedata::note_failed_write`.)
                if flags & 1 != 0 && prot & 2 != 0 {
                    if let Some(path) = super::fs::fd_path(fd) {
                        crate::warn!("mmap of '{path}' shared and writable: its writes do not reach the file");
                        crate::hle::libs::savedata::note_failed_write(&path);
                    }
                }
                a
            }
            Err(e) => { super::set_errno(e); MAP_FAILED }
        }
    }
    fn munmap(addr: u64, len: u64) -> i32 {
        posix_ret(sceKernelMunmap(addr, len))
    }
    fn mprotect(addr: u64, len: u64, prot: i32) -> i32 { posix_ret(sceKernelMprotect(addr, len, prot)) }
    fn msync(addr: u64, len: u64, flags: i32) -> i32 { 0 }
    fn madvise(addr: u64, len: u64, advice: i32) -> i32 { 0 }
    /// Guest memory is never paged out by the host on the title's behalf: locking is a no-op.
    fn mlock(addr: u64, len: u64) -> i32 { 0 }
    fn munlock(addr: u64, len: u64) -> i32 { 0 }
    fn mlockall(flags: i32) -> i32 { 0 }
    fn munlockall() -> i32 { 0 }
    fn getpagesize() -> i32 { PAGE as i32 }
    fn sceKernelIsStack(addr: u64, start: *mut u64, end: *mut u64) -> i32 { sce(EINVAL) }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelGetDirectMemorySize, sceKernelAllocateDirectMemory, sceKernelAllocateMainDirectMemory,
        sceKernelReleaseDirectMemory, sceKernelCheckedReleaseDirectMemory, sceKernelAvailableDirectMemorySize,
        sceKernelGetDirectMemoryType, sceKernelMapDirectMemory, sceKernelMapDirectMemory2, sceKernelMapNamedDirectMemory,
        sceKernelMapFlexibleMemory, sceKernelMapNamedFlexibleMemory, sceKernelMapNamedSystemFlexibleMemory,
        sceKernelReleaseFlexibleMemory, sceKernelAvailableFlexibleMemorySize, sceKernelConfiguredFlexibleMemorySize, sceKernelMunmap, sceKernelMprotect,
        sceKernelMtypeprotect, sceKernelReserveVirtualRange, sceKernelSetVirtualRangeName, sceKernelClearVirtualRangeName,
        sceKernelQueryMemoryProtection, sceKernelVirtualQuery,
        sceKernelBatchMap, sceKernelBatchMap2, sceKernelMmap, mmap, munmap, mprotect, msync, madvise, getpagesize, mlock, munlock, mlockall, munlockall,
        sceKernelIsStack,
    ]);
    reg!(r, "libScePosix", [mmap, munmap, mprotect, msync, madvise, getpagesize, mlock, munlock, mlockall, munlockall]);
    r.func_nid("libkernel", "4h6F1LLbTiw", "sceKernelMapFlexibleMemory (libc heap form)", kernel_map_flexible_heap as *const () as usize as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Places a window borrowed: a search goes round them, a query is told nothing is there, and
    /// the title may still name them.
    #[test]
    fn borrowed_places_are_given_only_when_named() {
        let (at, size) = (0x6D0_0000_0000u64, 0x400_0000u64);
        let mut st = MEM.lock();
        let held = mem::Vma { start: at, size, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: ::platform::guestmem::BORROWED_NAME.into(), slots: 0, off: 0, born: 0 };
        st.vmas.insert(at, held);
        for (k, kind) in [VmaKind::Reserved, VmaKind::Flexible, VmaKind::Direct].into_iter().enumerate() {
            // (Whatever the title unmaps: wholly over them, then a part.)
            match k {
                1 => st.unmap_range(at - PAGE, at + size + PAGE),
                2 => st.unmap_range(at + PAGE, at + 3 * PAGE),
                _ => {}
            }
            let a = choose_addr(&st, at + PAGE, 4 * PAGE, 0, 0, kind).unwrap();
            assert!(a + 4 * PAGE <= at || a >= at + size, "{kind:?} -> {a:#x}");
            assert_eq!(choose_addr(&st, at + PAGE, 4 * PAGE, 0, MAP_FIXED, kind), Ok(at + PAGE));
        }
        assert!(queried(&st, at + PAGE, false, false).is_none());
        assert!(st.map(at + PAGE, PAGE, VmaKind::Flexible, 3, 0, 0, "test").is_ok());
        assert_eq!(queried(&st, at, true, false).unwrap().start, at + PAGE, "the title's own");
        st.unmap_range(at, at + size);
        let keys: Vec<u64> = st.vmas.range(at..at + size).filter(|(_, v)| v.borrowed()).map(|(k, _)| *k).collect();
        for k in keys {
            st.vmas.remove(&k);
        }
        assert!(!st.vmas_over(at, at + size).any(|_| true));
    }

    /// A window the host kept is never handed out: not by a search, not at a hint, not at a fixed
    /// address, and not after the title unmapped the range around it.
    #[test]
    fn a_left_out_window_is_never_handed_out() {
        // (Far above what other tests map.)
        let (hole, size) = (0x6E0_0000_0000u64, 0x400_0000u64);
        let mut st = MEM.lock();
        st.vmas.insert(hole, mem::Vma { start: hole, size, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: ::platform::guestmem::HOST_HOLE_NAME.into(), slots: 0, off: 0, born: 0 });
        let clear = |a: u64, n: u64| a + n <= hole || a >= hole + size;
        for unmapped in [false, true] {
            if unmapped {
                st.unmap_range(hole - PAGE, hole + size + PAGE);
                st.unmap_range(hole + PAGE, hole + 2 * PAGE);
            }
            for kind in [VmaKind::Reserved, VmaKind::Flexible, VmaKind::Direct] {
                for hint in [hole - PAGE, hole, hole + 0x80_0000, hole + size - PAGE] {
                    let a = choose_addr(&st, hint, 4 * PAGE, 0, 0, kind).unwrap();
                    assert!(clear(a, 4 * PAGE), "{kind:?} hint {hint:#x} -> {a:#x}, unmapped {unmapped}");
                    assert_eq!(choose_addr(&st, hint, 4 * PAGE, 0, MAP_FIXED, kind), Err(ENOMEM), "{kind:?} fixed {hint:#x}, unmapped {unmapped}");
                    assert!(st.map(hint, 4 * PAGE, kind, 3, 0, 0, "test").is_err());
                }
                assert_eq!(choose_addr(&st, hole + size, PAGE, 0, MAP_FIXED, kind), Ok(hole + size));
            }
        }
        // A query: nothing there where a mapping would be relocated, else what is; the next one
        // is the title's.
        let after = hole + size + 2 * PAGE;
        assert!(st.map(after, PAGE, VmaKind::Flexible, 3, 0, 0, "test").is_ok());
        assert!(queried(&st, hole + PAGE, false, true).is_none());
        assert!(queried(&st, hole + PAGE, false, false).unwrap().host_hole());
        assert_eq!(queried(&st, hole + PAGE, true, true).unwrap().start, after);
        assert_eq!(queried(&st, after, false, true).unwrap().start, after);
        st.unmap_range(after, after + PAGE);
        let keys: Vec<u64> = st.vmas.range(hole..hole + size).map(|(k, _)| *k).collect();
        for k in keys {
            st.vmas.remove(&k);
        }
    }
}
