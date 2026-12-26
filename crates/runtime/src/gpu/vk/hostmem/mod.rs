//! How guest memory reaches the GPU in place, one interface over each platform's way of doing it.
//!
//! The renderer imports windows of guest memory as Vulkan buffers (`Ctx::import_host`) so the GPU
//! reads and writes them where the game's code does. The portable route is
//! VK_EXT_external_memory_host (`Ctx::import_host_pointer`); where a driver refuses or lacks it a
//! backend takes over:
//!
//! - `dmabuf` (Linux): amdgpu accepts host pointers only into anonymous memory, and guest memory
//!   is shared-memory sections, so the sections' pages are wrapped in udmabuf dma-bufs instead.
//! - `metal` (macOS): MoltenVK imports only Metal buffers, so the pages are wrapped in a
//!   no-copy `MTLBuffer` (Apple silicon's memory is the GPU's) and imported as that.
//!
//! Each backend says which device extensions it needs (`device_extensions`), takes imports
//! (`import`), may share one memory object among several windows (`release_shared`) and sets
//! the default cap on live imports (`default_import_cap`).
use super::Ctx;
use ash::vk;
use std::ffi::{CStr, c_char};

#[cfg(target_os = "linux")]
pub mod dmabuf;
#[cfg(target_os = "macos")]
pub mod metal;

/// An imported window: its buffer, its memory and the buffer's GPU address (0 without
/// bufferDeviceAddress).
pub type Imported = Result<(vk::Buffer, vk::DeviceMemory, u64), String>;

/// Adds the device extensions the platform's backend needs, when the device has them and the
/// backend is wanted; whether it is on. `has` answers for the device's extensions.
pub fn device_extensions(has: &dyn Fn(&CStr) -> bool, dexts: &mut Vec<*const c_char>) -> bool {
    #[cfg(target_os = "linux")]
    {
        let ok = dmabuf::wanted() && has(ash::khr::external_memory_fd::NAME) && has(ash::ext::external_memory_dma_buf::NAME);
        if ok {
            dexts.push(ash::khr::external_memory_fd::NAME.as_ptr());
            dexts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }
        ok
    }
    #[cfg(target_os = "macos")]
    {
        let ok = metal::wanted() && has(metal::EXTENSION);
        if ok {
            dexts.push(metal::EXTENSION.as_ptr());
        }
        ok
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (has, dexts);
        false
    }
}

/// Imports [ptr, ptr+size) through the platform's backend when it is on (`Ctx::hostmem`), else
/// through the host-pointer route.
pub fn import(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Imported {
    #[cfg(target_os = "linux")]
    if c.hostmem {
        return dmabuf::import(c, ptr, size, usage, |u| c.import_host_pointer(ptr, size, u));
    }
    #[cfg(target_os = "macos")]
    if c.hostmem {
        return metal::import(c, ptr, size, usage);
    }
    c.import_host_pointer(ptr, size, usage)
}

// --- Pieces of a window ---------------------------------------------------------------------
//
// A window whose guest pages changed in part keeps its other pages: they become buffers of their
// own bound into the window's memory at their offsets (`sub_buffer`), so their GPU addresses, and
// the guest page table's entries for them, stay what they were. Only the changed pages are
// imported again (`exec::revalidate_spans`). Each import buffer's binding is recorded here
// (`note_bound`), and the memory is freed with the last buffer bound into it (`release_shared`).

/// How an import buffer is bound: its memory, the offset into it, its size, the external handle
/// type and usage it was made with.
#[derive(Clone, Copy)]
struct Bound {
    mem: u64,
    offset: u64,
    size: u64,
    handle: vk::ExternalMemoryHandleTypeFlags,
    usage: vk::BufferUsageFlags,
}

static BOUND: parking_lot::Mutex<Option<std::collections::HashMap<u64, Bound>>> = parking_lot::Mutex::new(None);

/// Memory objects with pieces (`sub_buffer`): by memory, the buffers bound into it (the window it
/// was imported with among them; each holds it, `release_shared`) and its whole size (what
/// freeing the last of them gives back: `piece_group`).
static SUB_REFS: parking_lot::Mutex<Option<std::collections::HashMap<u64, Holds>>> = parking_lot::Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Holds {
    buffers: u64,
    size: u64,
}

/// Records how import buffer `buf` is bound (`sub_buffer` reads it).
pub(crate) fn note_bound(buf: vk::Buffer, mem: vk::DeviceMemory, offset: u64, size: u64, handle: vk::ExternalMemoryHandleTypeFlags, usage: vk::BufferUsageFlags) {
    let b = Bound { mem: vk::Handle::as_raw(mem), offset, size, handle, usage };
    BOUND.lock().get_or_insert_with(Default::default).insert(vk::Handle::as_raw(buf), b);
}

/// Forgets `buf`'s binding (it is being destroyed).
pub(crate) fn forget_bound(buf: vk::Buffer) {
    if let Some(m) = BOUND.lock().as_mut() {
        m.remove(&vk::Handle::as_raw(buf));
    }
}

/// [offset, offset+size) of import buffer `parent` as a buffer of its own, bound into the same
/// memory: the same pages at the same GPU addresses. Its memory is then held until this buffer
/// too is freed. Refused for a buffer not recorded (`note_bound`: a sparse window, a backend
/// that does not record), a range outside it, or an offset the device cannot bind at.
pub fn sub_buffer(c: &Ctx, parent: vk::Buffer, offset: u64, size: u64) -> Imported {
    let Some(b) = BOUND.lock().as_ref().and_then(|m| m.get(&vk::Handle::as_raw(parent)).copied()) else {
        return Err("not a recorded import buffer".into());
    };
    if size == 0 || offset.checked_add(size).is_none_or(|e| e > b.size) {
        return Err(format!("{offset:#x}+{size:#x} outside the window's {:#x} bytes", b.size));
    }
    let mem: vk::DeviceMemory = vk::Handle::from_raw(b.mem);
    let at = b.offset + offset;
    unsafe {
        let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(b.handle);
        let bi = c.shared(vk::BufferCreateInfo::default().size(size).usage(b.usage)).push_next(&mut ebi);
        let buf = c.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
        crate::gpu::vk::note_usage(buf, bi.usage);
        let req = c.device.get_buffer_memory_requirements(buf);
        if at % req.alignment.max(1) != 0 || req.size > b.size - offset {
            c.device.destroy_buffer(buf, None);
            return Err(format!("offset {at:#x} or size {:#x} not bindable (alignment {:#x})", req.size, req.alignment));
        }
        if let Err(e) = c.device.bind_buffer_memory(buf, mem, at) {
            c.device.destroy_buffer(buf, None);
            return Err(format!("bind a piece into its window's memory: {e}"));
        }
        // (The first piece: the window's own buffer holds it too; its whole size is the window's,
        // bound at its start.)
        hold_piece(SUB_REFS.lock().get_or_insert_with(Default::default), b.mem, b.offset + b.size);
        note_bound(buf, mem, at, size, b.handle, b.usage);
        let va = if c.device_addresses { c.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
        Ok((buf, mem, va))
    }
}

/// One more buffer bound into `mem` (`sub_buffer`): the first piece makes two holders.
fn hold_piece(refs: &mut std::collections::HashMap<u64, Holds>, mem: u64, size: u64) {
    refs.entry(mem).or_insert(Holds { buffers: 1, size }).buffers += 1;
}

/// A buffer of `mem` freed: true while others still hold the memory (it stays); false for the
/// last (freed now) or a memory without pieces.
fn release_piece(refs: &mut std::collections::HashMap<u64, Holds>, mem: u64) -> bool {
    let Some(h) = refs.get_mut(&mem) else { return false };
    h.buffers -= 1;
    if h.buffers > 0 {
        return true;
    }
    refs.remove(&mem);
    false
}

/// The memory a window with pieces shares with them, as `shared_memory` names one: (an identity,
/// the bytes freeing the last of them gives back). None for a memory without pieces. Eviction
/// sums windows by these (`exec::by_chunk`): a piece alone frees nothing while the others live.
pub fn piece_group(mem: vk::DeviceMemory) -> Option<(u64, u64)> {
    let raw = vk::Handle::as_raw(mem);
    SUB_REFS.lock().as_ref()?.get(&raw).map(|h| (raw, h.size))
}

#[cfg(test)]
#[test]
fn a_window_memory_is_freed_with_its_last_buffer() {
    let mut refs = std::collections::HashMap::new();
    // A window of 96 MiB and two pieces of it: three buffers over one memory.
    hold_piece(&mut refs, 7, 96 << 20);
    hold_piece(&mut refs, 7, 96 << 20);
    assert_eq!(refs[&7], Holds { buffers: 3, size: 96 << 20 });
    assert!(release_piece(&mut refs, 7), "the window freed first leaves two");
    assert!(release_piece(&mut refs, 7), "then one");
    assert_eq!(refs[&7], Holds { buffers: 1, size: 96 << 20 }, "the last piece still names the whole memory");
    assert!(!release_piece(&mut refs, 7), "the last one frees the memory");
    assert!(!refs.contains_key(&7));
    assert!(!release_piece(&mut refs, 8), "a memory without pieces is freed at once");
}

/// Before freeing `mem`: true when it is a memory object other windows still share (the free
/// is then only theirs to make).
pub fn release_shared(mem: vk::DeviceMemory) -> bool {
    // (Pieces first: a window's memory, a dma-buf chunk among them, stays while one is bound.)
    if let Some(refs) = SUB_REFS.lock().as_mut() {
        if release_piece(refs, vk::Handle::as_raw(mem)) {
            return true;
        }
    }
    #[cfg(target_os = "linux")]
    {
        dmabuf::release_shared(mem)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mem;
        false
    }
}

/// The cap on live imports when `DS_IMPORT_MAX` sets none (0: no cap). Each import is a
/// buffer every submission carries on Linux's amdgpu; per-window dma-bufs need the cap.
pub fn default_import_cap() -> usize {
    #[cfg(target_os = "linux")]
    if dmabuf::active() && dmabuf::chunk_bytes() == 0 {
        return 512;
    }
    0
}

/// The memories besides its own that `buffer` holds (a sparse import window over several dma-buf
/// chunks: `dmabuf::release_sparse`); freed by the caller after the buffer is destroyed.
pub fn release_sparse(buffer: vk::Buffer) -> Vec<vk::DeviceMemory> {
    #[cfg(target_os = "linux")]
    return dmabuf::release_sparse(buffer);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = buffer;
        Vec::new()
    }
}
