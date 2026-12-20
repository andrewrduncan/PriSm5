//! The kernel side of the VM manager: section chunks imported as udmabufs into BOs on the shared
//! device, va operations at guest addresses, and the BO list native submits carry (imported BOs
//! are not VM_ALWAYS_VALID, so the kernel makes them resident only for submits that list them).

use super::table::{BoId, ChunkId, Kernel, Section};
use crate::device::Device;
use crate::drm::{self, Bo};
use std::collections::HashMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;

/// Where section bytes live: one sealed memfd per section (platform::sections).
pub trait SectionFiles: Send + Sync {
    fn fd(&self, sec: Section) -> Option<RawFd>;
    fn size(&self, sec: Section) -> u64;
}

struct Imported {
    bo: Bo,
    kms: u32,
}

pub struct DrmKernel {
    dev: Arc<Device>,
    files: Arc<dyn SectionFiles>,
    bos: HashMap<BoId, Imported>,
    next: BoId,
    /// Bumped whenever the BO set changes; the BO list is rebuilt lazily.
    generation: u64,
    list: Option<(u64, u32)>,
    udmabuf: Option<OwnedFd>,
    /// Guest-range reservation in libdrm's VA allocator (so it never hands these VAs out).
    reserved: Vec<drm::VaHandle>,
}

// SAFETY: BO handles are thread-safe libdrm objects; the kernel is used under the VM lock.
unsafe impl Send for DrmKernel {}

/// `struct udmabuf_create`, `_IOW('u', 0x42, ...)`.
#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}
const UDMABUF_CREATE: libc::c_ulong = (1 << 30) | ((std::mem::size_of::<UdmabufCreate>() as libc::c_ulong) << 16) | ((b'u' as libc::c_ulong) << 8) | 0x42;
const UDMABUF_FLAGS_CLOEXEC: u32 = 1;

/// The guest's mappings are readable and writeable by the GPU (DESIGN.md §8 Q3: GPU-only
/// protections later); guest code is not executed in place (rewritten code lives in the code
/// window), so not executable.
const GUEST_FLAGS: u64 = drm::PAGE_READABLE | drm::PAGE_WRITEABLE;

impl DrmKernel {
    pub fn new(dev: Arc<Device>, files: Arc<dyn SectionFiles>) -> Result<DrmKernel, String> {
        // SAFETY: open(2) with a valid path.
        let fd = unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        let udmabuf = if fd >= 0 { Some(unsafe { OwnedFd::from_raw_fd(fd) }) } else { None };
        if udmabuf.is_none() {
            return Err(format!("/dev/udmabuf: {} (load the udmabuf module and give this user access)", std::io::Error::last_os_error()));
        }
        Ok(DrmKernel { dev, files, bos: HashMap::new(), next: 0, generation: 0, list: None, udmabuf, reserved: Vec::new() })
    }

    /// Reserves `[base, base + size)` in libdrm's VA allocator (the general, low range).
    pub fn reserve(&mut self, base: u64, size: u64) -> Result<(), String> {
        let (mut start, mut h) = (0u64, std::ptr::null_mut());
        // SAFETY: valid out pointers.
        let r = unsafe { (self.dev.drm.f.amdgpu_va_range_alloc)(self.dev.dev, drm::VA_RANGE_GENERAL, size, 1 << 16, base, &mut start, &mut h, 0) };
        if r != 0 || start != base {
            if r == 0 {
                unsafe { (self.dev.drm.f.amdgpu_va_range_free)(h) };
            }
            return Err(format!("reserving GPU VA {base:#x}+{size:#x}: {}", if r != 0 { drm::errno_text(r) } else { format!("got {start:#x}") }));
        }
        self.reserved.push(h);
        Ok(())
    }

    fn udmabuf(&self, memfd: RawFd, off: u64, len: u64) -> Result<OwnedFd, String> {
        let mut c = UdmabufCreate { memfd: memfd as u32, flags: UDMABUF_FLAGS_CLOEXEC, offset: off, size: len };
        let dev = self.udmabuf.as_ref().unwrap().as_raw_fd();
        // SAFETY: the ioctl reads the struct.
        let fd = unsafe { libc::ioctl(dev, UDMABUF_CREATE as _, &mut c) };
        if fd < 0 {
            return Err(format!("udmabuf {off:#x}+{len:#x}: {}", std::io::Error::last_os_error()));
        }
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// The kernel BO list handle covering every imported chunk (rebuilt when the set changed).
    /// Submits made under the VM lock with this handle see every live and retiring mapping.
    pub fn bo_list(&mut self) -> Result<u32, String> {
        if let Some((g, h)) = self.list {
            if g == self.generation {
                return Ok(h);
            }
            // The kernel resolves a list at submit time: dropping the old one is safe.
            unsafe { (self.dev.drm.f.amdgpu_bo_list_destroy_raw)(self.dev.dev, h) };
            self.list = None;
        }
        if self.bos.is_empty() {
            return Ok(0);
        }
        let mut entries: Vec<drm::BoListEntry> = self.bos.values().map(|b| drm::BoListEntry { bo_handle: b.kms, bo_priority: 0 }).collect();
        let mut h = 0;
        // SAFETY: valid entry array and out pointer.
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_list_create_raw)(self.dev.dev, entries.len() as u32, entries.as_mut_ptr(), &mut h) };
        if r != 0 {
            return Err(format!("amdgpu_bo_list_create_raw ({} BOs): {}", entries.len(), drm::errno_text(r)));
        }
        self.list = Some((self.generation, h));
        Ok(h)
    }

    /// KMS handles of every imported chunk (for callers that build their own lists).
    pub fn handles(&self) -> Vec<u32> {
        self.bos.values().map(|b| b.kms).collect()
    }

    fn va_op(&self, bo: Bo, bo_off: u64, va: u64, len: u64, flags: u64, op: u32) -> Result<(), String> {
        // SAFETY: plain libdrm call on a valid device; bo may be null for CLEAR.
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_va_op_raw)(self.dev.dev, bo, bo_off, len, va, flags, op) };
        if r != 0 { Err(format!("va op {op} at {va:#x}+{len:#x}: {}", drm::errno_text(r))) } else { Ok(()) }
    }
}

impl Kernel for DrmKernel {
    fn import(&mut self, chunk: ChunkId, off: u64, len: u64) -> Result<BoId, String> {
        let memfd = self.files.fd(chunk.sec).ok_or_else(|| format!("no file for section {:?}", chunk.sec))?;
        let len = len.min(self.files.size(chunk.sec).saturating_sub(off));
        if len == 0 {
            return Err(format!("chunk {chunk:?} past the end of its section"));
        }
        let dmabuf = self.udmabuf(memfd, off, len)?;
        let mut res = drm::BoImportResult { buf_handle: std::ptr::null_mut(), alloc_size: 0 };
        // SAFETY: valid dma-buf fd and out pointer; the BO keeps its own reference to the buffer.
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_import)(self.dev.dev, drm::HANDLE_DMA_BUF_FD, dmabuf.as_raw_fd() as u32, &mut res) };
        if r != 0 {
            return Err(format!("importing chunk {chunk:?}: {}", drm::errno_text(r)));
        }
        let mut kms = 0;
        // SAFETY: valid BO.
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_export)(res.buf_handle, drm::HANDLE_KMS, &mut kms) };
        if r != 0 {
            unsafe { (self.dev.drm.f.amdgpu_bo_free)(res.buf_handle) };
            return Err(format!("KMS handle of chunk {chunk:?}: {}", drm::errno_text(r)));
        }
        self.next += 1;
        self.bos.insert(self.next, Imported { bo: res.buf_handle, kms });
        self.generation += 1;
        Ok(self.next)
    }

    fn release(&mut self, bo: BoId) {
        if let Some(b) = self.bos.remove(&bo) {
            // SAFETY: no mapping uses it (the table's rule); in-flight submits hold kernel refs.
            unsafe { (self.dev.drm.f.amdgpu_bo_free)(b.bo) };
            self.generation += 1;
        }
    }

    fn map(&mut self, bo: BoId, bo_off: u64, va: u64, len: u64, replace: bool) -> Result<(), String> {
        let b = self.bos.get(&bo).ok_or("map of an unknown BO")?.bo;
        self.va_op(b, bo_off, va, len, GUEST_FLAGS, if replace { drm::VA_OP_REPLACE } else { drm::VA_OP_MAP })
    }

    fn clear(&mut self, va: u64, len: u64) -> Result<(), String> {
        self.va_op(std::ptr::null_mut(), 0, va, len, 0, drm::VA_OP_CLEAR)
    }
}

impl Drop for DrmKernel {
    fn drop(&mut self) {
        if let Some((_, h)) = self.list.take() {
            unsafe { (self.dev.drm.f.amdgpu_bo_list_destroy_raw)(self.dev.dev, h) };
        }
        for (_, b) in self.bos.drain() {
            unsafe { (self.dev.drm.f.amdgpu_bo_free)(b.bo) };
        }
        for h in self.reserved.drain(..) {
            unsafe { (self.dev.drm.f.amdgpu_va_range_free)(h) };
        }
    }
}
