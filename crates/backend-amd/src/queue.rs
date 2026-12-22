//! Guest queues on our own amdgpu contexts (DESIGN.md §5.1, §5.2): one context, one timeline
//! syncobj and one IB arena per guest queue. A submission signals the queue's syncobj at its
//! ticket's seq, so `done`/`wait` are syncobj queries and another queue can wait on it in the
//! kernel (SYNCOBJ_TIMELINE_WAIT chunk) without a CPU wait.

use crate::device::Device;
use crate::drm::{self, Bo, Ctx};
use crate::sync::{QueueId, Ticket, TicketSet};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// A backend-internal buffer: CPU-visible GTT or VRAM, VM_ALWAYS_VALID (resident for every submit in the VM, so it
/// needs no BO list entry), CPU-mapped, at a libdrm-allocated high-half VA.
pub struct GpuBuf {
    dev: Arc<Device>,
    bo: Bo,
    va_handle: drm::VaHandle,
    pub va: u64,
    pub cpu: *mut u8,
    pub size: u64,
    /// Mapped PAGE_EXECUTABLE: the CP may fetch commands from it (`ib_target`).
    exec: bool,
}

/// A span the CP may fetch as commands: in an executable mapping, inside its buffer, dword
/// aligned, and of a size an INDIRECT_BUFFER (or a submitted IB) can name. Only `ib_target`
/// makes one: every called IB (`pm4::Ib::call`) and every submitted one goes through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IbTarget {
    pub va: u64,
    pub dwords: u32,
}

/// Why `dwords` at `offset` of a buffer (`size` bytes at `va`, executable or not) may not be
/// fetched as commands (08:49Z: a CP fetch from a non-executable mapping is a permission fault
/// and a GPU reset).
pub fn ib_target(va: u64, size: u64, exec: bool, offset: u64, dwords: u64) -> Result<IbTarget, String> {
    let at = va.checked_add(offset).ok_or("IB address overflows")?;
    if !exec {
        return Err(format!("IB at {at:#x} is in a mapping that is not executable"));
    }
    if dwords == 0 || dwords >= 1 << 20 {
        return Err(format!("IB at {at:#x}: {dwords} dwords (1 to 2^20 - 1)"));
    }
    if at % 4 != 0 || offset.checked_add(dwords * 4).is_none_or(|end| end > size) {
        return Err(format!("IB at {at:#x} of {dwords} dwords is unaligned or past its buffer ({size:#x} bytes at {va:#x})"));
    }
    Ok(IbTarget { va: at, dwords: dwords as u32 })
}

// SAFETY: the BO and its CPU mapping are plain shared memory; users synchronise through tickets.
unsafe impl Send for GpuBuf {}
unsafe impl Sync for GpuBuf {}

impl GpuBuf {
    /// `exec`: the CP fetches IBs from it (or shaders run from it).
    pub fn new(dev: &Arc<Device>, size: u64, exec: bool, uswc: bool) -> Result<GpuBuf, String> {
        GpuBuf::with(dev, size, exec, uswc, false)
    }

    /// `uncached`: the GPU reads and writes memory directly (MTYPE_UC), never a stale GL2 line:
    /// for words the CPU writes and the GPU polls.
    pub fn with(dev: &Arc<Device>, size: u64, exec: bool, uswc: bool, uncached: bool) -> Result<GpuBuf, String> {
        Self::allocate(dev, size, exec, uswc, uncached, drm::DOMAIN_GTT)
    }

    /// Shader code and descriptor/host tables prefer CPU-visible device-local
    /// memory on discrete GPUs. APUs keep the shared GTT backing. Polling
    /// labels and command IBs continue to use the ordinary GTT constructors.
    pub fn shader_data(dev: &Arc<Device>, size: u64, exec: bool) -> Result<GpuBuf, String> {
        if dev.info.has_dedicated_vram {
            match Self::vram_cpu_visible(dev, size, exec) {
                Ok(buf) => return Ok(buf),
                Err(e) => eprintln!("native shader allocation: CPU-visible VRAM refused ({e}), using GTT"),
            }
        }
        Self::new(dev, size, exec, false)
    }

    /// CPU-visible device-local memory for code/table placement on a discrete
    /// GPU. A caller can fall back to GTT if the allocation or map is refused.
    pub fn vram_cpu_visible(dev: &Arc<Device>, size: u64, exec: bool) -> Result<GpuBuf, String> {
        Self::allocate(dev, size, exec, false, false, drm::DOMAIN_VRAM)
    }

    fn allocate(dev: &Arc<Device>, size: u64, exec: bool, uswc: bool, uncached: bool, heap: u32) -> Result<GpuBuf, String> {
        let f = &dev.drm.f;
        let size = size.next_multiple_of(1 << 16);
        let mut req = drm::BoAllocRequest {
            alloc_size: size,
            phys_alignment: 1 << 16,
            preferred_heap: heap,
            flags: drm::CREATE_VM_ALWAYS_VALID
                | drm::CREATE_EXPLICIT_SYNC
                | if heap == drm::DOMAIN_VRAM { drm::CREATE_CPU_ACCESS_REQUIRED } else { 0 }
                | if uswc { drm::CREATE_CPU_GTT_USWC } else { 0 }
                | if uncached { drm::CREATE_UNCACHED } else { 0 },
        };
        let mut bo = std::ptr::null_mut();
        // SAFETY: valid request and out pointer.
        let r = unsafe { (f.amdgpu_bo_alloc)(dev.dev, &mut req, &mut bo) };
        if r != 0 {
            return Err(format!("amdgpu_bo_alloc {size:#x}: {}", drm::errno_text(r)));
        }
        let (mut va, mut va_handle) = (0u64, std::ptr::null_mut());
        let r = unsafe { (f.amdgpu_va_range_alloc)(dev.dev, drm::VA_RANGE_GENERAL, va_reservation(size), 1 << 16, 0, &mut va, &mut va_handle, drm::VA_RANGE_HIGH as u64) };
        // DS_NATIVE_BUF_LOG=1: each buffer's VA span (to name the buffer a VM fault lands past).
        if r == 0 && std::env::var("DS_NATIVE_BUF_LOG").as_deref() == Ok("1") {
            eprintln!("native buf {va:#x}..{:#x} ({size:#x}, exec {exec}) at {}", va + size, std::backtrace::Backtrace::force_capture().to_string().lines().filter(|l| l.contains("backend_amd::") && !l.contains("queue::GpuBuf")).take(3).map(str::trim).collect::<Vec<_>>().join(" < "));
        }
        if r != 0 {
            unsafe { (f.amdgpu_bo_free)(bo) };
            return Err(format!("amdgpu_va_range_alloc: {}", drm::errno_text(r)));
        }
        let flags = drm::PAGE_READABLE
            | drm::PAGE_WRITEABLE
            | if exec { drm::PAGE_EXECUTABLE } else { 0 }
            | if uncached { drm::PAGE_MTYPE_UC } else { 0 };
        let r = unsafe { (f.amdgpu_bo_va_op_raw)(dev.dev, bo, 0, size, va, flags, drm::VA_OP_MAP) };
        let mut cpu: *mut c_void = std::ptr::null_mut();
        let r = if r == 0 { unsafe { (f.amdgpu_bo_cpu_map)(bo, &mut cpu) } } else { r };
        if r != 0 {
            unsafe {
                (f.amdgpu_va_range_free)(va_handle);
                (f.amdgpu_bo_free)(bo);
            }
            return Err(format!("mapping a {size:#x} buffer: {}", drm::errno_text(r)));
        }
        Ok(GpuBuf { dev: dev.clone(), bo, va_handle, va, cpu: cpu as *mut u8, size, exec })
    }

    /// A buffer at a fixed GPU VA (inside a range reserved in libdrm's allocator by the caller,
    /// such as the code window or the guest range in tests).
    pub fn at(dev: &Arc<Device>, va: u64, size: u64, exec: bool) -> Result<GpuBuf, String> {
        let f = &dev.drm.f;
        let size = size.next_multiple_of(1 << 16);
        let mut req = drm::BoAllocRequest { alloc_size: size, phys_alignment: 1 << 16, preferred_heap: drm::DOMAIN_GTT, flags: drm::CREATE_VM_ALWAYS_VALID | drm::CREATE_EXPLICIT_SYNC };
        let mut bo = std::ptr::null_mut();
        // SAFETY: valid request and out pointer.
        let r = unsafe { (f.amdgpu_bo_alloc)(dev.dev, &mut req, &mut bo) };
        if r != 0 {
            return Err(format!("amdgpu_bo_alloc {size:#x}: {}", drm::errno_text(r)));
        }
        let flags = drm::PAGE_READABLE | drm::PAGE_WRITEABLE | if exec { drm::PAGE_EXECUTABLE } else { 0 };
        let r = unsafe { (f.amdgpu_bo_va_op_raw)(dev.dev, bo, 0, size, va, flags, drm::VA_OP_MAP) };
        let mut cpu: *mut c_void = std::ptr::null_mut();
        let r = if r == 0 { unsafe { (f.amdgpu_bo_cpu_map)(bo, &mut cpu) } } else { r };
        if r != 0 {
            unsafe { (f.amdgpu_bo_free)(bo) };
            return Err(format!("mapping a {size:#x} buffer at {va:#x}: {}", drm::errno_text(r)));
        }
        Ok(GpuBuf { dev: dev.clone(), bo, va_handle: std::ptr::null_mut(), va, cpu: cpu as *mut u8, size, exec })
    }

    /// `dwords` at `offset` as commands the CP may fetch (`ib_target`).
    pub fn ib_target(&self, offset: u64, dwords: u64) -> Result<IbTarget, String> {
        ib_target(self.va, self.size, self.exec, offset, dwords)
    }

    /// Reads a u64 the GPU writes (volatile: the CPU must see each new value).
    pub fn read_u64(&self, off: u64) -> u64 {
        assert!(off + 8 <= self.size && off % 8 == 0);
        // SAFETY: in bounds and aligned.
        unsafe { std::ptr::read_volatile(self.cpu.add(off as usize) as *const u64) }
    }

    /// Copies bytes the GPU has finished writing.
    pub fn read(&self, off: u64, out: &mut [u8]) {
        assert!(off + out.len() as u64 <= self.size);
        // SAFETY: in bounds; the caller's ticket discipline keeps the GPU off the range.
        unsafe { std::ptr::copy_nonoverlapping(self.cpu.add(off as usize), out.as_mut_ptr(), out.len()) };
    }

    pub fn write(&self, off: u64, data: &[u8]) {
        assert!(off + data.len() as u64 <= self.size);
        // SAFETY: in bounds; the GPU does not use the range now (the caller's ticket discipline).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.cpu.add(off as usize), data.len()) };
        // USWC and uncached buffers are mapped write-combined for the CPU: a store can stay in the
        // core's write-combining buffer with nothing to flush it, and a GPU poll then never sees it
        // (15:13Z, a gate step that had passed twice). Drain it.
        #[cfg(target_arch = "x86_64")]
        // SAFETY: sfence has no preconditions.
        unsafe {
            std::arch::x86_64::_mm_sfence()
        };
        #[cfg(not(target_arch = "x86_64"))]
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Unmapped VA kept after every backend buffer (hang guard D4, R2 20:44): a shader running past
/// the attribute ring, a code block or an image faults at an address the kernel log names,
/// instead of writing into the next buffer.
pub const GUARD_BYTES: u64 = 1 << 16;

/// The VA a buffer of `size` mapped bytes reserves: its mapping, then the guard gap.
pub fn va_reservation(size: u64) -> u64 {
    size.next_multiple_of(1 << 16) + GUARD_BYTES
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        let f = &self.dev.drm.f;
        // SAFETY: owners drop only after the work using the buffer completed.
        unsafe {
            (f.amdgpu_bo_cpu_unmap)(self.bo);
            (f.amdgpu_bo_va_op_raw)(self.dev.dev, self.bo, 0, self.size, self.va, 0, drm::VA_OP_UNMAP);
            if !self.va_handle.is_null() {
                (f.amdgpu_va_range_free)(self.va_handle);
            }
            (f.amdgpu_bo_free)(self.bo);
        }
    }
}

/// Memory from another driver or API (a Vulkan image's dma-buf) imported and mapped at a GPU VA of
/// ours. Not VM_ALWAYS_VALID: a submit that uses it names it in its BO list ([`ImportedBuf::bo_list`]
/// or the `kms` handle in a larger list). No CPU mapping (the memory may be VRAM).
pub struct ImportedBuf {
    dev: Arc<Device>,
    bo: Bo,
    va_handle: drm::VaHandle,
    pub va: u64,
    pub size: u64,
    /// The BO's KMS handle on our device, for BO lists.
    pub kms: u32,
    list: u32,
}

// SAFETY: plain shared GPU memory; users synchronise through the exporter's and our fences.
unsafe impl Send for ImportedBuf {}
unsafe impl Sync for ImportedBuf {}

impl ImportedBuf {
    /// Imports dma-buf `fd` (the caller keeps and closes its fd) and maps all of it read-write.
    pub fn import(dev: &Arc<Device>, fd: std::os::fd::RawFd) -> Result<ImportedBuf, String> {
        let f = &dev.drm.f;
        let mut res = drm::BoImportResult { buf_handle: std::ptr::null_mut(), alloc_size: 0 };
        // SAFETY: valid device and out pointer; the fd is the caller's open dma-buf.
        let r = unsafe { (f.amdgpu_bo_import)(dev.dev, drm::HANDLE_DMA_BUF_FD, fd as u32, &mut res) };
        if r != 0 {
            return Err(format!("amdgpu_bo_import: {}", drm::errno_text(r)));
        }
        let (bo, size) = (res.buf_handle, res.alloc_size);
        // Reserve an aligned VA range, but map exactly the exported allocation.
        // Small Vulkan images can have a 4 KiB BO; mapping 64 KiB fails because
        // it would extend beyond the dma-buf's backing.
        let va_size = size.next_multiple_of(1 << 16);
        let mut kms = 0u32;
        let (mut va, mut va_handle) = (0u64, std::ptr::null_mut());
        // SAFETY: the imported BO and out pointers.
        let r = unsafe { (f.amdgpu_bo_export)(bo, drm::HANDLE_KMS, &mut kms) };
        let r = if r == 0 { unsafe { (f.amdgpu_va_range_alloc)(dev.dev, drm::VA_RANGE_GENERAL, va_size, 1 << 16, 0, &mut va, &mut va_handle, drm::VA_RANGE_HIGH as u64) } } else { r };
        if r != 0 {
            unsafe { (f.amdgpu_bo_free)(bo) };
            return Err(format!("imported BO handle or VA range: {}", drm::errno_text(r)));
        }
        let r = unsafe { (f.amdgpu_bo_va_op_raw)(dev.dev, bo, 0, size, va, drm::PAGE_READABLE | drm::PAGE_WRITEABLE, drm::VA_OP_MAP) };
        if r != 0 {
            unsafe {
                (f.amdgpu_va_range_free)(va_handle);
                (f.amdgpu_bo_free)(bo);
            }
            return Err(format!("mapping an imported {size:#x} BO: {}", drm::errno_text(r)));
        }
        let mut entry = [drm::BoListEntry { bo_handle: kms, bo_priority: 0 }];
        let mut list = 0u32;
        let r = unsafe { (f.amdgpu_bo_list_create_raw)(dev.dev, 1, entry.as_mut_ptr(), &mut list) };
        if r != 0 {
            unsafe {
                (f.amdgpu_bo_va_op_raw)(dev.dev, bo, 0, size, va, 0, drm::VA_OP_UNMAP);
                (f.amdgpu_va_range_free)(va_handle);
                (f.amdgpu_bo_free)(bo);
            }
            return Err(format!("amdgpu_bo_list_create_raw: {}", drm::errno_text(r)));
        }
        Ok(ImportedBuf { dev: dev.clone(), bo, va_handle, va, size, kms, list })
    }

    /// A BO list naming only this buffer (for submits whose other memory is VM_ALWAYS_VALID).
    /// The exporter's BO metadata: (tiling flags, UMD metadata dwords). Gfx9+ tiling flags:
    /// SWIZZLE_MODE bits 0..4, DCC_OFFSET_256B 5..28, DCC_PITCH_MAX 29..42, DCC_INDEPENDENT_64B
    /// 43, DCC_INDEPENDENT_128B 44, SCANOUT 63.
    pub fn metadata(&self) -> Result<(u64, Vec<u32>), String> {
        // SAFETY: zeroed plain C struct as out parameter.
        let mut info: drm::BoInfo = unsafe { std::mem::zeroed() };
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_query_info)(self.bo, &mut info) };
        if r != 0 {
            return Err(format!("amdgpu_bo_query_info: {}", drm::errno_text(r)));
        }
        let n = ((info.size_metadata as usize) / 4).min(64);
        Ok((info.tiling_info, info.umd_metadata[..n].to_vec()))
    }

    pub fn bo_list(&self) -> u32 {
        self.list
    }
}

impl Drop for ImportedBuf {
    fn drop(&mut self) {
        let f = &self.dev.drm.f;
        // SAFETY: owners drop only after the work using the buffer completed.
        unsafe {
            (f.amdgpu_bo_list_destroy_raw)(self.dev.dev, self.list);
            (f.amdgpu_bo_va_op_raw)(self.dev.dev, self.bo, 0, self.size, self.va, 0, drm::VA_OP_UNMAP);
            (f.amdgpu_va_range_free)(self.va_handle);
            (f.amdgpu_bo_free)(self.bo);
        }
    }
}

/// A drm syncobj from another driver or API (a Vulkan timeline semaphore exported as OPAQUE_FD),
/// imported for submit waits: `(handle, point)` in [`Queue::submit`]'s `waits`.
pub struct ImportedSyncobj {
    dev: Arc<Device>,
    pub handle: u32,
}

impl ImportedSyncobj {
    /// Imports syncobj fd `fd` (the caller keeps and closes its fd).
    pub fn import(dev: &Arc<Device>, fd: std::os::fd::RawFd) -> Result<ImportedSyncobj, String> {
        let mut handle = 0u32;
        // SAFETY: valid device, the caller's open syncobj fd, out pointer.
        let r = unsafe { (dev.drm.f.amdgpu_cs_import_syncobj)(dev.dev, fd, &mut handle) };
        if r != 0 {
            return Err(format!("amdgpu_cs_import_syncobj: {}", drm::errno_text(r)));
        }
        Ok(ImportedSyncobj { dev: dev.clone(), handle })
    }
}

impl Drop for ImportedSyncobj {
    fn drop(&mut self) {
        // SAFETY: our handle; owners drop after the submits waiting on it were made.
        unsafe { (self.dev.drm.f.amdgpu_cs_destroy_syncobj)(self.dev.dev, self.handle) };
    }
}

/// Which hardware engine a guest queue runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Gfx,
    Compute { ring: u32 },
}

/// Why a submission or wait failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// The kernel refused the submit (bad IB, context lost): the ticket was not consumed.
    Submit(String),
    /// The context was reset (device loss or a hang we caused): `guilty` when ours.
    Lost { guilty: bool, vram_lost: bool },
}

const ARENA: u64 = 4 << 20;

// Count actual accepted native IBs, including explicit mid-IB acquires.
static GL2_INVALIDATES: AtomicU64 = AtomicU64::new(0);
static NATIVE_SUBMITS: AtomicU64 = AtomicU64::new(0);

pub fn gl2_invalidates() -> u64 {
    GL2_INVALIDATES.load(Ordering::Relaxed)
}

pub fn native_submits() -> u64 {
    NATIVE_SUBMITS.load(Ordering::Relaxed)
}

/// An IB in the arena, not submitted yet (`Queue::reserve`).
#[must_use]
pub struct Reserved {
    at: u64,
    bytes: u64,
    seq: u64,
    gl2_invalidates: u32,
}

/// IB sizes and starts are multiples of this many dwords.
const IB_BLOCK_DW: usize = 256;

/// One guest queue.
pub struct Queue {
    dev: Arc<Device>,
    pub id: QueueId,
    pub engine: Engine,
    ctx: Ctx,
    syncobj: u32,
    arena: GpuBuf,
    /// Next free byte in the arena, and the end of each in-flight IB with its seq (oldest first).
    head: u64,
    inflight: std::collections::VecDeque<(u64, u64, u64)>,
    seq: u64,
    failed_from: Option<u64>,
    /// The queue as the hang watchdog sees it.
    watch: Arc<crate::watchdog::Watched>,
}

// SAFETY: the context is used only through &mut self (submit) or read-only syncobj queries.
unsafe impl Send for Queue {}

/// The thread-safe, read-only side of a queue: its timeline and reset state. The retire thread and
/// waiters use it without the queue's submit lock.
#[derive(Clone)]
pub struct QueueHandle {
    dev: Arc<Device>,
    ctx: Ctx,
    syncobj: u32,
}

// SAFETY: only reset-state and syncobj queries/waits go through it (thread-safe ioctls); the
// context and syncobj outlive every handle (the owner joins its users before dropping the queue).
unsafe impl Send for QueueHandle {}
unsafe impl Sync for QueueHandle {}

impl QueueHandle {
    pub fn syncobj(&self) -> u32 {
        self.syncobj
    }

    /// The queue's timeline syncobj as an fd (drm syncobj; Vulkan imports it as a timeline
    /// semaphore with OPAQUE_FD on RADV). The caller owns and closes the fd.
    pub fn export_fd(&self) -> Result<std::os::fd::RawFd, String> {
        let mut fd = -1;
        // SAFETY: our syncobj and an out pointer.
        let r = unsafe { (self.dev.drm.f.amdgpu_cs_export_syncobj)(self.dev.dev, self.syncobj, &mut fd) };
        if r != 0 {
            return Err(format!("amdgpu_cs_export_syncobj: {}", drm::errno_text(r)));
        }
        Ok(fd)
    }

    /// The signalled point of the timeline (failed work signals too).
    pub fn point(&self) -> u64 {
        let (mut h, mut p) = (self.syncobj, 0u64);
        // SAFETY: valid handle and out pointer.
        let r = unsafe { (self.dev.drm.f.amdgpu_cs_syncobj_query)(self.dev.dev, &mut h, &mut p, 1) };
        if r == 0 { p } else { 0 }
    }

    /// The context's reset state, if it was reset.
    pub fn lost(&self) -> Option<QueueError> {
        let mut flags = 0u64;
        // SAFETY: valid context and out pointer.
        let r = unsafe { (self.dev.drm.f.amdgpu_cs_query_reset_state2)(self.ctx, &mut flags) };
        (r == 0 && flags & drm::CTX_QUERY2_FLAGS_RESET != 0).then_some(QueueError::Lost {
            guilty: flags & drm::CTX_QUERY2_FLAGS_GUILTY != 0,
            vram_lost: flags & drm::CTX_QUERY2_FLAGS_VRAMLOST != 0,
        })
    }

    /// Waits until the timeline reaches `seq` or `timeout` passed. `Ok(true)` reached.
    pub fn wait(&self, seq: u64, timeout: Duration) -> Result<bool, QueueError> {
        // Point zero is the empty ticket, even on a newly created syncobj
        // that has never been submitted or signalled by the kernel.
        if seq == 0 { return Ok(true); }
        wait_any(&self.dev, &[(self.syncobj, seq)], timeout).map(|r| r.is_some())
    }
}

/// Waits until any of the (syncobj, point) pairs is reached (`Some(index)`), or `timeout`
/// (`None`). Failed work reaches its points too: callers check reset state.
pub fn wait_any(dev: &Device, points: &[(u32, u64)], timeout: Duration) -> Result<Option<usize>, QueueError> {
    if points.is_empty() {
        return Ok(None);
    }
    let deadline = monotonic_ns() + timeout.as_nanos().min(i64::MAX as u128 / 2) as i64;
    let mut h: Vec<u32> = points.iter().map(|p| p.0).collect();
    let mut p: Vec<u64> = points.iter().map(|p| p.1).collect();
    let mut first = 0u32;
    // SAFETY: valid arrays of equal length; absolute CLOCK_MONOTONIC timeout; no WAIT_ALL = any.
    let r = unsafe { (dev.drm.f.amdgpu_cs_syncobj_timeline_wait)(dev.dev, h.as_mut_ptr(), p.as_mut_ptr(), h.len() as u32, deadline, drm::SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, &mut first) };
    match r {
        0 => Ok(Some(first as usize)),
        r if r == -libc::ETIME || r == -libc::ETIMEDOUT => Ok(None),
        r => Err(QueueError::Submit(format!("syncobj wait: {}", drm::errno_text(r)))),
    }
}

/// Private queues have no guest retirement ticket to keep their borrowed
/// resources live. Only confirmed completion permits returning to the caller.
fn private_completion(wait: impl FnOnce(Duration) -> Result<bool, QueueError>) -> bool {
    matches!(wait(Duration::from_secs(3)), Ok(true))
}

#[test]
fn private_completion_has_one_deadline_and_requires_success() {
    for (result, expected) in [
        (Ok(true), true),
        (Ok(false), false),
        (Err(QueueError::Lost { guilty: true, vram_lost: false }), false),
        (Err(QueueError::Submit("wait failed".into())), false),
    ] {
        assert_eq!(private_completion(|timeout| {
            assert_eq!(timeout, Duration::from_secs(3));
            result
        }), expected);
    }
}

impl Queue {
    /// For private submissions borrowing caller-owned mappings and buffers.
    /// Unlike guest queues, even a failed ticket must never count as success.
    pub(crate) fn wait_private(&self, seq: u64) {
        if self.failed(seq) || !private_completion(|timeout| self.wait(seq, timeout)) {
            self.watch.fatal_wait();
        }
    }

    // A rejected private submit has no ticket and may fall back. A lost
    // context can also have lost the source BO, so never copy it on the CPU.
    pub(crate) fn private_error(&self, error: QueueError) -> String {
        if matches!(error, QueueError::Lost { .. }) || crate::watchdog::stopped() {
            self.watch.fatal_wait();
        }
        format!("private conversion: {error:?}")
    }

    pub fn handle(&self) -> QueueHandle {
        QueueHandle { dev: self.dev.clone(), ctx: self.ctx, syncobj: self.syncobj }
    }

    pub fn new(dev: &Arc<Device>, id: QueueId, engine: Engine) -> Result<Queue, String> {
        let f = &dev.drm.f;
        let mut ctx = std::ptr::null_mut();
        // SAFETY: valid out pointers.
        let r = unsafe { (f.amdgpu_cs_ctx_create2)(dev.dev, 0, &mut ctx) };
        if r != 0 {
            return Err(format!("amdgpu_cs_ctx_create2: {}", drm::errno_text(r)));
        }
        let mut syncobj = 0;
        let r = unsafe { (f.amdgpu_cs_create_syncobj2)(dev.dev, 0, &mut syncobj) };
        if r != 0 {
            unsafe { (f.amdgpu_cs_ctx_free)(ctx) };
            return Err(format!("syncobj create: {}", drm::errno_text(r)));
        }
        let arena = match GpuBuf::new(dev, ARENA, true, true) {
            Ok(a) => a,
            Err(e) => {
                unsafe {
                    (f.amdgpu_cs_destroy_syncobj)(dev.dev, syncobj);
                    (f.amdgpu_cs_ctx_free)(ctx);
                }
                return Err(e);
            }
        };
        let watch = crate::watchdog::Watched::register(id, QueueHandle { dev: dev.clone(), ctx, syncobj });
        Ok(Queue { dev: dev.clone(), id, engine, ctx, syncobj, arena, head: 0, inflight: Default::default(), seq: 0, failed_from: None, watch })
    }

    pub fn syncobj(&self) -> u32 {
        self.syncobj
    }

    /// The last ticket submitted on this queue (0: none).
    pub fn submitted(&self) -> u64 {
        self.seq
    }

    /// The completed point of the queue's timeline.
    pub fn completed(&self) -> u64 {
        if let Some(f) = self.failed_from {
            // Failed work counts as done (ARCH-SPEC §10 4.5).
            return self.seq.max(f);
        }
        self.handle().point()
    }

    pub fn failed(&self, seq: u64) -> bool {
        self.failed_from.is_some_and(|f| seq >= f)
    }

    /// Waits until `seq` completed or `timeout` passed. `Ok(true)` done, `Ok(false)` timed out.
    /// A reset signals the timeline too: done only if the context was not lost.
    pub fn wait(&self, seq: u64, timeout: Duration) -> Result<bool, QueueError> {
        if self.failed(seq) {
            return Ok(true);
        }
        let h = self.handle();
        let r = h.wait(seq, timeout)?;
        h.lost().map_or(Ok(r), Err)
    }

    /// The context's reset state, if it was reset.
    pub fn lost(&self) -> Option<QueueError> {
        self.handle().lost()
    }

    /// Marks every ticket from `seq` on failed (after a reset): `completed` reports them done.
    pub fn fail_from(&mut self, seq: u64) {
        self.failed_from = Some(self.failed_from.map_or(seq, |f| f.min(seq)));
    }

    /// Room for `bytes` in the arena, waiting for old IBs to complete if needed (back-pressure,
    /// DESIGN.md §5.2). Returns the arena offset.
    fn room(&mut self, bytes: u64) -> Result<u64, QueueError> {
        assert!(bytes <= ARENA / 2, "IB of {bytes} bytes is larger than half the arena");
        loop {
            let done = self.completed();
            while self.inflight.front().is_some_and(|&(_, _, s)| s <= done) {
                self.inflight.pop_front();
            }
            // The live span is [oldest start, head) modulo the arena.
            let start = if self.head + bytes <= ARENA { self.head } else { 0 };
            let free = match self.inflight.front() {
                None => true,
                Some(&(s0, _, _)) => {
                    let (lo, hi) = (start, start + bytes);
                    // In-flight IBs occupy [s0, head) (or wrap: [s0, ARENA) and [0, head)).
                    let busy = |a: u64, b: u64| a < hi && lo < b;
                    if s0 < self.head { !busy(s0, self.head) } else { !busy(s0, ARENA) && !busy(0, self.head) }
                }
            };
            if free {
                return Ok(start);
            }
            let oldest = self.inflight.front().unwrap().2;
            if !self.wait(oldest, Duration::from_secs(10))? {
                return Err(QueueError::Submit(format!("queue {:?}: IB arena full and ticket {oldest} not done in 10 s", self.id)));
            }
        }
    }

    /// Submits `ib` (dwords; padded here) after the kernel waits `waits` (syncobj, point), with
    /// the BO list handle `bo_list` (0: none). Returns the ticket.
    pub fn submit(&mut self, ib: &mut crate::pm4::Ib, waits: &[(u32, u64)], bo_list: u32) -> Result<Ticket, QueueError> {
        let r = self.reserve(ib)?;
        self.submit_reserved(r, waits, bo_list)
    }

    /// The first half of `submit`: pads `ib` and copies it into the arena, waiting for old IBs
    /// to finish if the arena is full. Call it outside the VM lock; `submit_reserved` never
    /// waits. The queue must not submit anything else in between.
    pub fn reserve(&mut self, ib: &mut crate::pm4::Ib) -> Result<Reserved, QueueError> {
        // Whole blocks of `IB_BLOCK_DW` (Mesa's ib_pad_dw_mask 0xff for GFX9+ gfx and compute):
        // the CP fetches IBs ahead in such blocks, so an IB that ended inside a block left its
        // tail fetched, and the next IB written there could run from those stale words. On the
        // EVO that was an intermittent "Illegal opcode in command stream" and a compute ring
        // reset (15:13Z, 15:39Z, 15:46Z, 15:51Z).
        let align = ((self.dev.info.ib_size_alignment / 4) as usize).max(IB_BLOCK_DW);
        ib.pad(align);
        let bytes = (ib.w.len() * 4) as u64;
        debug_assert_eq!(bytes % self.dev.info.ib_start_alignment as u64, 0);
        let at = self.room(bytes)?;
        // SAFETY: [at, at + bytes) is free (no in-flight IB uses it).
        unsafe { std::ptr::copy_nonoverlapping(ib.w.as_ptr() as *const u8, self.arena.cpu.add(at as usize), bytes as usize) };
        Ok(Reserved { at, bytes, seq: self.seq, gl2_invalidates: ib.gl2_invalidates })
    }

    /// Submits an IB `reserve` placed, after the kernel waits `waits` (syncobj, point), with the
    /// BO list handle `bo_list` (0: none). Returns the ticket.
    pub fn submit_reserved(&mut self, r: Reserved, waits: &[(u32, u64)], bo_list: u32) -> Result<Ticket, QueueError> {
        assert_eq!(r.seq, self.seq, "another submit came between reserve and submit_reserved");
        if crate::watchdog::stopped() {
            return Err(QueueError::Submit("the native hang watchdog stopped submissions".into()));
        }
        let (at, bytes) = (r.at, r.bytes);
        let gl2_invalidates = r.gl2_invalidates;
        let seq = self.seq + 1;
        let (ip_type, ring) = match self.engine {
            Engine::Gfx => (drm::HW_IP_GFX, 0),
            Engine::Compute { ring } => (drm::HW_IP_COMPUTE, ring),
        };
        // (The same check as every called IB: executable, inside the arena, sized.)
        if bytes % 4 != 0 {
            return Err(QueueError::Submit(format!("IB of {bytes} bytes is not whole dwords")));
        }
        let target = self.arena.ib_target(at, bytes / 4).map_err(QueueError::Submit)?;
        let mut cib = drm::ChunkIb { va_start: target.va, ib_bytes: bytes as u32, ip_type, ring, ..Default::default() };
        let mut signal = drm::ChunkSyncobj { handle: self.syncobj, flags: 0, point: seq };
        let mut wait: Vec<drm::ChunkSyncobj> = waits.iter().map(|&(handle, point)| drm::ChunkSyncobj { handle, flags: drm::SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, point }).collect();
        let sz = |n: usize| (n * std::mem::size_of::<drm::ChunkSyncobj>() / 4) as u32;
        let mut chunks = vec![
            drm::CsChunk { chunk_id: drm::CHUNK_ID_IB, length_dw: (std::mem::size_of::<drm::ChunkIb>() / 4) as u32, chunk_data: &mut cib as *mut _ as u64 },
            drm::CsChunk { chunk_id: drm::CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL, length_dw: sz(1), chunk_data: &mut signal as *mut _ as u64 },
        ];
        if !wait.is_empty() {
            chunks.push(drm::CsChunk { chunk_id: drm::CHUNK_ID_SYNCOBJ_TIMELINE_WAIT, length_dw: sz(wait.len()), chunk_data: wait.as_mut_ptr() as u64 });
        }
        let mut kseq = 0u64;
        // SAFETY: the chunk structs outlive the call.
        let r = unsafe { (self.dev.drm.f.amdgpu_cs_submit_raw2)(self.dev.dev, self.ctx, bo_list, chunks.len() as i32, chunks.as_mut_ptr(), &mut kseq) };
        if r != 0 {
            // A lost context fails with ECANCELED; anything else is this submit's own error (the
            // reset flags count device resets since the context was made, not this call).
            if r == -libc::ECANCELED {
                if let Some(l) = self.lost() {
                    return Err(l);
                }
            }
            return Err(QueueError::Submit(format!("amdgpu_cs_submit_raw2: {}", drm::errno_text(r))));
        }
        GL2_INVALIDATES.fetch_add(u64::from(gl2_invalidates), Ordering::Relaxed);
        NATIVE_SUBMITS.fetch_add(1, Ordering::Relaxed);
        self.seq = seq;
        self.head = at + bytes;
        self.inflight.push_back((at, self.head, seq));
        let arena = self.arena.cpu;
        self.watch.submitted(seq, || {
            let mut w = vec![0u32; bytes as usize / 4];
            // SAFETY: the IB just copied to [at, at + bytes), in flight (not reused) until done.
            unsafe { std::ptr::copy_nonoverlapping(arena.add(at as usize), w.as_mut_ptr() as *mut u8, bytes as usize) };
            w
        });
        Ok(Ticket { queue: self.id, seq })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Work still in flight keeps the arena in use: wait (bounded) before freeing it.
        let _ = self.wait(self.seq, Duration::from_secs(5));
        self.watch.retire();
        let f = &self.dev.drm.f;
        unsafe {
            (f.amdgpu_cs_destroy_syncobj)(self.dev.dev, self.syncobj);
            (f.amdgpu_cs_ctx_free)(self.ctx);
        }
    }
}

fn monotonic_ns() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec
}

/// The submitted point of every queue (the guard for VM tombstones, §3.3).
pub fn submitted(queues: &[Queue]) -> TicketSet {
    let mut t = TicketSet::EMPTY;
    for q in queues {
        t.add(Ticket { queue: q.id, seq: q.submitted() });
    }
    t
}

/// The completed point of every queue.
pub fn completed(queues: &[Queue]) -> TicketSet {
    let mut t = TicketSet::EMPTY;
    for q in queues {
        t.add(Ticket { queue: q.id, seq: q.completed() });
    }
    t
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    /// 08:49Z (MAIN 08:51): only an executable span inside its buffer, aligned and of an IB's
    /// size, may be fetched as commands.
    #[test]
    fn only_an_executable_span_inside_its_buffer_is_an_ib() {
        let (va, size) = (0x8001_0000_0000u64, 0x4_0000u64);
        assert_eq!(ib_target(va, size, true, 0x100, 66), Ok(IbTarget { va: va + 0x100, dwords: 66 }));
        assert!(ib_target(va, size, false, 0x100, 66).unwrap_err().contains("not executable"));
        assert!(ib_target(va, size, true, size - 8, 3).is_err()); // past the end
        assert!(ib_target(va, size, true, size - 12, 3).is_ok()); // ends exactly at it
        assert!(ib_target(va, size, true, 2, 4).is_err()); // unaligned
        assert!(ib_target(va, size, true, 0, 0).is_err());
        assert!(ib_target(va, 1 << 24, true, 0, 1 << 20).is_err()); // past the size field
        assert!(ib_target(va, size, true, u64::MAX - 3, 1).is_err());
    }

    #[test]
    fn every_buffer_reserves_an_unmapped_guard_gap() {
        assert_eq!(va_reservation(1), (1 << 16) + GUARD_BYTES);
        assert_eq!(va_reservation(22 << 16), (22 << 16) + GUARD_BYTES);
        // The gap starts exactly at the end of the 64 KiB-rounded mapping.
        let size = 0x12345u64;
        assert_eq!(va_reservation(size) - GUARD_BYTES, size.next_multiple_of(1 << 16));
    }
}
