//! Guest memory imported as a dma-buf (Linux).
//!
//! The guest's memory is shared section memory: a `memfd` mapped into the guest's
//! address space (`platform::os::MapViewOfFile3`). VK_EXT_external_memory_host
//! hands such a pointer to the kernel driver as a user pointer, and amdgpu refuses
//! every one of them: libdrm's `amdgpu_create_bo_from_user_mem` always asks for
//! `AMDGPU_GEM_USERPTR_ANONONLY`, and the kernel answers `-EPERM` for any VMA backed
//! by a file (`amdgpu_ttm_tt_get_user_pages`). RADV reports that as
//! VK_ERROR_UNKNOWN / INVALID_EXTERNAL_HANDLE, every import of guest memory fails,
//! and the renderer falls back to copies on every use (about 2 fps on RDNA4).
//!
//! The same pages can reach the GPU another way: `/dev/udmabuf` wraps ranges of a
//! sealed memfd in a dma-buf, which the driver imports through
//! VK_EXT_external_memory_dma_buf. The GPU then reads and writes the section's own
//! pages, exactly as with a host-pointer import (the import pins them; the
//! renderer's invalidation of imports after remapping is unchanged).
//!
//! Policy (`DS_LINUX_IMPORT`): `auto` (default) tries the host pointer first and
//! turns to dma-bufs for the rest of the run once a host import failed where a
//! dma-buf import worked; `dmabuf` uses dma-bufs first; `host` never uses them.
use super::{Ctx, FreeTracked, track_mem};
use ash::vk;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    Auto,
    DmaBuf,
    Host,
}

fn policy() -> Policy {
    static P: OnceLock<Policy> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("DS_LINUX_IMPORT").ok().as_deref().map(str::trim) {
        Some("dmabuf") | Some("dma-buf") | Some("udmabuf") => Policy::DmaBuf,
        Some("host") | Some("0") => Policy::Host,
        _ => Policy::Auto,
    })
}

/// Whether to enable the dma-buf extensions at all.
pub fn wanted() -> bool {
    policy() != Policy::Host
}

/// Set once dma-bufs took over from failing host-pointer imports (`Auto`).
static PREFER: AtomicBool = AtomicBool::new(false);
/// Whether guest memory goes to the GPU as dma-bufs (then every live import is in every
/// submission's buffer list: `exec::import_cap`).
pub fn active() -> bool {
    policy() == Policy::DmaBuf || PREFER.load(Ordering::Relaxed)
}
pub static IMPORTS: AtomicU64 = AtomicU64::new(0);
pub static FAILS: AtomicU64 = AtomicU64::new(0);

const UDMABUF_FLAGS_CLOEXEC: u32 = 1;
/// `_IOW('u', 0x43, struct udmabuf_create_list)` (the header: flags, count).
const UDMABUF_CREATE_LIST: libc::c_ulong = 0x4008_7543;

fn device() -> Result<i32, String> {
    static DEV: OnceLock<Result<OwnedFd, String>> = OnceLock::new();
    DEV.get_or_init(|| {
        let fd = unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            crate::warn!("gpu: /dev/udmabuf unavailable ({e}): guest memory cannot be imported as dma-bufs; load the udmabuf module and give this user read-write access");
            Err(format!("/dev/udmabuf: {e}"))
        } else {
            crate::info!("gpu: guest memory can be imported as dma-bufs through /dev/udmabuf");
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    })
    .as_ref()
    .map(|f| f.as_raw_fd())
    .map_err(Clone::clone)
}

/// A dma-buf over the section pages behind `ptr..ptr+size`.
fn create(ptr: u64, size: u64) -> Result<OwnedFd, String> {
    let dev = device()?;
    let pieces = crate::platform::os::section_pieces(ptr as usize, size as usize).ok_or_else(|| format!("{ptr:#x}+{size:#x} is not all section memory"))?;
    if pieces.iter().any(|p| p.off % 4096 != 0 || p.len % 4096 != 0) {
        return Err(format!("{ptr:#x}+{size:#x}: section pieces not page aligned"));
    }
    // struct udmabuf_create_list { u32 flags, count; struct { u32 memfd, pad; u64 offset, size; } list[]; }
    let mut words: Vec<u64> = Vec::with_capacity(1 + pieces.len() * 3);
    words.push(UDMABUF_FLAGS_CLOEXEC as u64 | (pieces.len() as u64) << 32);
    for p in &pieces {
        words.push(p.fd.as_raw_fd() as u32 as u64);
        words.push(p.off);
        words.push(p.len);
    }
    let r = unsafe { libc::ioctl(dev, UDMABUF_CREATE_LIST, words.as_mut_ptr()) };
    if r < 0 {
        let e = std::io::Error::last_os_error();
        return Err(format!("udmabuf over {} piece(s) of {ptr:#x}+{size:#x}: {e}", pieces.len()));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(r) })
}

/// Imports `ptr..ptr+size` as a dma-buf buffer (`usage` complete).
fn import_dmabuf(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
    let ext = c.ext_fd.as_ref().ok_or("VK_EXT_external_memory_dma_buf not enabled")?;
    let fd = create(ptr, size)?;
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    unsafe {
        let mut props = vk::MemoryFdPropertiesKHR::default();
        let r = (ext.fp().get_memory_fd_properties_khr)(c.device.handle(), ht, fd.as_raw_fd(), &mut props);
        if r != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryFdPropertiesKHR: {r}"));
        }
        let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let bi = c.shared(vk::BufferCreateInfo::default().size(size).usage(usage)).push_next(&mut ebi);
        let buf = c.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
        let req = c.device.get_buffer_memory_requirements(buf);
        let bits = req.memory_type_bits & props.memory_type_bits;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = c
            .memory_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|| c.memory_type(bits, hv))
            .or_else(|| c.memory_type(bits, vk::MemoryPropertyFlags::empty()));
        let Some(ty) = ty else {
            c.device.destroy_buffer(buf, None);
            return Err(format!("no memory type for an imported dma-buf (bits {bits:#x}, buffer {:#x}, fd {:#x})", req.memory_type_bits, props.memory_type_bits));
        };
        if req.size > size {
            c.device.destroy_buffer(buf, None);
            return Err(format!("buffer needs {:#x} bytes, the dma-buf has {size:#x}", req.size));
        }
        // The driver takes the descriptor over only when the allocation succeeds.
        let raw = fd.into_raw_fd();
        let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(ht).fd(raw);
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp);
        let ai = if c.device_addresses { ai.push_next(&mut fl) } else { ai };
        let mem = match c.device.allocate_memory(&ai, None) {
            Ok(m) => m,
            Err(e) => {
                libc::close(raw);
                c.device.destroy_buffer(buf, None);
                return Err(format!("vkAllocateMemory(dma-buf import {size:#x}): {e}"));
            }
        };
        track_mem(mem, Some("guest memory imports"), std::panic::Location::caller(), size, c.is_local(ty));
        if let Err(e) = c.device.bind_buffer_memory(buf, mem, 0) {
            c.device.destroy_buffer(buf, None);
            c.device.free_tracked(mem, None);
            return Err(format!("bind imported dma-buf: {e}"));
        }
        let va = if c.device_addresses { c.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
        Ok((buf, mem, va))
    }
}

type Imported = Result<(vk::Buffer, vk::DeviceMemory, u64), String>;

/// `Ctx::import_host` with the dma-buf route (`host` is the host-pointer import).
pub fn import(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags, host: impl Fn(vk::BufferUsageFlags) -> Imported) -> Imported {
    let first_dmabuf = match policy() {
        Policy::Host => return host(usage),
        Policy::DmaBuf => true,
        Policy::Auto => PREFER.load(Ordering::Relaxed),
    };
    if first_dmabuf {
        match import_dmabuf(c, ptr, size, usage) {
            Ok(r) => {
                IMPORTS.fetch_add(1, Ordering::Relaxed);
                return Ok(r);
            }
            Err(de) => {
                FAILS.fetch_add(1, Ordering::Relaxed);
                return host(usage).map_err(|he| format!("{he}; as a dma-buf: {de}"));
            }
        }
    }
    let he = match host(usage) {
        Ok(r) => return Ok(r),
        Err(e) => e,
    };
    match import_dmabuf(c, ptr, size, usage) {
        Ok(r) => {
            IMPORTS.fetch_add(1, Ordering::Relaxed);
            if !PREFER.swap(true, Ordering::Relaxed) {
                crate::info!("gpu: host-pointer import of {ptr:#x}+{size:#x} failed ({he}) where a dma-buf import worked: guest memory is imported as dma-bufs from now on");
            }
            Ok(r)
        }
        Err(de) => {
            FAILS.fetch_add(1, Ordering::Relaxed);
            Err(format!("{he}; as a dma-buf: {de}"))
        }
    }
}
