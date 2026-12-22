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

/// Before freeing `mem`: None when the caller frees it; else it stays (a memory object other windows
/// share, or one kept for the next) and the caller frees the returned ones instead.
pub fn release_shared(mem: vk::DeviceMemory) -> Option<Vec<vk::DeviceMemory>> {
    #[cfg(target_os = "linux")]
    {
        dmabuf::release_shared(mem)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mem;
        None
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
