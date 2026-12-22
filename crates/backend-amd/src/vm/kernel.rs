//! The kernel side of the VM manager: section chunks imported as udmabufs into BOs on the shared
//! device, va operations at guest addresses, and the BO list native submits carry (imported BOs
//! are not VM_ALWAYS_VALID, so the kernel makes them resident only for submits that list them).

use super::table::{BoId, ChunkId, Kernel, Section};
use crate::device::Device;
use crate::drm::{self, Bo};
use std::collections::{BTreeSet, HashMap};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;

/// Where section bytes live: one sealed memfd per section (platform::sections).
pub trait SectionFiles: Send + Sync {
    fn fd(&self, sec: Section) -> Option<RawFd>;
    fn size(&self, sec: Section) -> u64;
}

/// The other API supplies its section chunk's dma-buf fd and a residency
/// reference. Both APIs therefore import one BO rather than pinning the
/// same section pages in independent BOs.
pub type ResidencyImport = fn(RawFd, u64, u64) -> Result<(OwnedFd, Box<dyn Send>), String>;

/// A chunk imported ahead of use, outside the VM lock (`Importer`), waiting for the table to adopt
/// it at its first map.
pub struct Prepared {
    bo: Bo,
    kms: u32,
    pinned_bytes: u64,
    residency: Option<Box<dyn Send>>,
}

impl Prepared {
    fn covers(&self, bo_offset: u64, len: u64) -> bool {
        len != 0 && bo_offset.checked_add(len).is_some_and(|end| end <= self.pinned_bytes)
    }

    fn release(self, dev: &Device) {
        // Release the second API's pin before removing the native pin entry.
        drop(self.residency);
        free_bo(dev, self.bo);
    }
}

// SAFETY: a libdrm BO handle, used by one owner at a time.
unsafe impl Send for Prepared {}

/// Imports chunks without the VM lock (udmabuf creation pins the pages: milliseconds per chunk).
#[derive(Clone)]
pub struct Importer {
    dev: Arc<Device>,
    files: Arc<dyn SectionFiles>,
    udmabuf: Arc<OwnedFd>,
    residency: Option<ResidencyImport>,
}

/// Section pages imported chunks pin, by BO: (section, offset, length). A leaf lock. The process
/// reads it before it punches holes in section files (`pinned_ranges`): a pinned page punched out
/// would stay the GPU's while the CPU gets a new one.
type Pins = HashMap<usize, (Section, u64, u64)>;
static PINNED: std::sync::Mutex<Option<Pins>> = std::sync::Mutex::new(None);
/// Runs an import (the pinning and its entry in `PINNED`) with the process's hole punching shut
/// out (`set_pin_guard`); by default it just runs it.
static PIN_GUARD: std::sync::OnceLock<fn(&mut dyn FnMut())> = std::sync::OnceLock::new();

/// Section ranges imported chunks pin now (and any import in progress has finished first if the
/// caller holds what `set_pin_guard`'s function takes).
pub fn pinned_ranges() -> Vec<(Section, u64, u64)> {
    PINNED.lock().unwrap().as_ref().map_or_else(Vec::new, |m| m.values().copied().collect())
}

/// `guard(f)` must run `f` while the process does not punch holes in section files.
pub fn set_pin_guard(guard: fn(&mut dyn FnMut())) {
    let _ = PIN_GUARD.set(guard);
}

fn unpin(bo: Bo) {
    if let Some(m) = PINNED.lock().unwrap().as_mut() {
        m.remove(&(bo as usize));
    }
}

/// Frees an imported chunk's BO and its pin entry.
fn free_bo(dev: &Device, bo: Bo) {
    // SAFETY: the caller owns the BO and nothing maps it any more.
    unsafe { (dev.drm.f.amdgpu_bo_free)(bo) };
    unpin(bo);
}

/// Validates freshly imported chunks with a no-op submit naming only them, in the import worker:
/// the kernel's first validation of an imported BO is costly (the first native submit over DeS's
/// 277 chunks spent 484-618 ms in the CS ioctl, and guest VA operations wait for a running CS's
/// VM work in the kernel). Done chunk by chunk as they come, it never piles up (`DS_NATIVE_WARM=0`:
/// off).
pub struct Warmer {
    q: crate::queue::Queue,
    gfx12: bool,
    /// Chunks warmed, and the longest warm-up ioctl (us).
    pub n: u64,
    pub longest_us: u64,
}

impl Warmer {
    pub fn new(dev: &Arc<Device>) -> Option<Warmer> {
        if std::env::var("DS_NATIVE_WARM").ok().as_deref() == Some("0") {
            return None;
        }
        let q = crate::queue::Queue::new(dev, crate::sync::QueueId(14), crate::queue::Engine::Compute { ring: 0 }).ok()?;
        Some(Warmer { q, gfx12: dev.info.gfx.is_some_and(|g| g.is_gfx12()), n: 0, longest_us: 0 })
    }

    pub fn warm(&mut self, dev: &Device, p: &Prepared) {
        let mut entry = [drm::BoListEntry { bo_handle: p.kms, bo_priority: 0 }];
        let mut h = 0;
        // SAFETY: valid entry array and out pointer.
        if unsafe { (dev.drm.f.amdgpu_bo_list_create_raw)(dev.dev, 1, entry.as_mut_ptr(), &mut h) } != 0 {
            return;
        }
        let t = std::time::Instant::now();
        let mut ib = crate::pm4::Ib::new(self.gfx12);
        let _ = self.q.submit(&mut ib, &[], h);
        self.longest_us = self.longest_us.max(t.elapsed().as_micros() as u64);
        self.n += 1;
        // SAFETY: our list; the kernel resolved it during the submit.
        unsafe { (dev.drm.f.amdgpu_bo_list_destroy_raw)(dev.dev, h) };
    }
}

impl Importer {
    pub fn device(&self) -> &Arc<Device> {
        &self.dev
    }

    pub fn prepare(&self, chunk: ChunkId, off: u64, len: u64) -> Result<Prepared, String> {
        let mut out = Err(String::new());
        let mut f = || out = self.prepare_pinned(chunk, off, len);
        match PIN_GUARD.get() {
            Some(g) => g(&mut f),
            None => f(),
        }
        out
    }

    fn prepare_pinned(&self, chunk: ChunkId, off: u64, len: u64) -> Result<Prepared, String> {
        let memfd = self.files.fd(chunk.sec).ok_or_else(|| format!("no file for section {:?}", chunk.sec))?;
        let len = section_chunk_bytes(self.files.size(chunk.sec), off, len)
            .ok_or_else(|| format!("chunk {chunk:?} past the end of its section"))?;
        let (dmabuf, residency) = match self.residency {
            Some(import) => {
                let (fd, owner) = import(memfd, off, len)?;
                (fd, Some(owner))
            }
            None => (udmabuf(self.udmabuf.as_raw_fd(), memfd, off, len)?, None),
        };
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
        PINNED.lock().unwrap().get_or_insert_with(HashMap::new).insert(res.buf_handle as usize, (chunk.sec, off, len));
        Ok(Prepared { bo: res.buf_handle, kms, pinned_bytes: len, residency })
    }
}

fn section_chunk_bytes(section_size: u64, offset: u64, requested: u64) -> Option<u64> {
    let len = requested.min(section_size.checked_sub(offset)?);
    (len != 0).then_some(len)
}

fn udmabuf(dev: RawFd, memfd: RawFd, off: u64, len: u64) -> Result<OwnedFd, String> {
    let mut c = UdmabufCreate { memfd: memfd as u32, flags: UDMABUF_FLAGS_CLOEXEC, offset: off, size: len };
    // SAFETY: the ioctl reads the struct.
    let fd = unsafe { libc::ioctl(dev, UDMABUF_CREATE as _, &mut c) };
    if fd < 0 {
        return Err(format!("udmabuf {off:#x}+{len:#x}: {}", std::io::Error::last_os_error()));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// A selected BO list retained by its submitter through each ioctl.
pub struct AccessBoList {
    dev: Arc<Device>,
    handle: u32,
}

impl AccessBoList {
    pub(crate) fn handle(&self) -> u32 { self.handle }
}

impl Drop for AccessBoList {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: this list is private to its submitter and all calls using it returned.
            unsafe { (self.dev.drm.f.amdgpu_bo_list_destroy_raw)(self.dev.dev, self.handle) };
        }
    }
}

pub struct DrmKernel {
    dev: Arc<Device>,
    files: Arc<dyn SectionFiles>,
    bos: HashMap<BoId, Prepared>,
    next: BoId,
    /// Bumped whenever the BO set changes; the BO list is rebuilt lazily.
    generation: u64,
    list: Option<(u64, u32)>,
    /// Lists replaced while a submit outside the VM lock may still name them (`free_lists`).
    old_lists: Vec<u32>,
    udmabuf: Arc<OwnedFd>,
    /// Chunks imported ahead (`Importer`), adopted at their first map.
    ready: HashMap<ChunkId, Prepared>,
    residency: Option<ResidencyImport>,
    /// Chunks whose import ahead failed: the next import of each fails at once (no import under
    /// the VM lock) and forgets it, so a later map asks the worker again.
    failed: std::collections::HashSet<ChunkId>,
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
/// protections later), and executable: the console runs shader code from guest memory, the E2
/// path runs lifted code in place, and the GPU checks the PTE's execute bit on instruction
/// fetch (an SQC permission fault without it, EVO 17:02Z).
const GUEST_FLAGS: u64 = drm::PAGE_READABLE | drm::PAGE_WRITEABLE | drm::PAGE_EXECUTABLE;

impl DrmKernel {
    pub fn new(dev: Arc<Device>, files: Arc<dyn SectionFiles>, residency: Option<ResidencyImport>) -> Result<DrmKernel, String> {
        // SAFETY: open(2) with a valid path.
        let fd = unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(format!("/dev/udmabuf: {} (load the udmabuf module and give this user access)", std::io::Error::last_os_error()));
        }
        let udmabuf = Arc::new(unsafe { OwnedFd::from_raw_fd(fd) });
        Ok(DrmKernel { dev, files, bos: HashMap::new(), next: 0, generation: 0, list: None, old_lists: Vec::new(), udmabuf, ready: HashMap::new(), residency, failed: Default::default(), reserved: Vec::new() })
    }

    pub fn importer(&self) -> Importer {
        Importer { dev: self.dev.clone(), files: self.files.clone(), udmabuf: self.udmabuf.clone(), residency: self.residency }
    }

    /// Hands a chunk imported ahead to the kernel; its first map adopts it.
    pub fn adopt(&mut self, chunk: ChunkId, p: Prepared) {
        if let Some(old) = self.ready.insert(chunk, p) {
            old.release(&self.dev);
        }
    }

    /// Frees a chunk imported ahead that is no longer wanted (imported inline meanwhile).
    pub fn discard(&mut self, p: Prepared) {
        p.release(&self.dev);
    }

    /// Imported ahead, or its import ahead failed: either way the worker has nothing to do.
    pub fn is_ready(&self, chunk: &ChunkId) -> bool {
        self.ready.contains_key(chunk) || self.failed.contains(chunk)
    }

    /// The import worker could not import `chunk`.
    pub fn import_failed(&mut self, chunk: ChunkId) {
        self.failed.insert(chunk);
    }

    /// Frees every chunk imported ahead that no map took (nothing queued needs them any more).
    pub fn discard_ready(&mut self) -> usize {
        let n = self.ready.len();
        for (_, p) in self.ready.drain() {
            p.release(&self.dev);
        }
        self.failed.clear();
        n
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

    /// The kernel BO list handle covering every imported chunk (rebuilt when the set changed).
    /// Submits made under the VM lock with this handle see every live and retiring mapping.
    pub fn bo_list(&mut self) -> Result<u32, String> {
        if let Some((g, h)) = self.list {
            if g == self.generation {
                return Ok(h);
            }
            // A submit running outside the VM lock may be about to name it: kept until
            // `free_lists` (the kernel resolves a list at submit time and holds its BOs).
            self.old_lists.push(h);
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
        // DS_NATIVE_BUF_LOG=1: the submit BO list's size as it grows (CS cost scales with it).
        if std::env::var("DS_NATIVE_BUF_LOG").as_deref() == Ok("1") {
            static LAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let last = LAST.load(std::sync::atomic::Ordering::Relaxed);
            if entries.len() >= last + last / 10 + 1 {
                LAST.store(entries.len(), std::sync::atomic::Ordering::Relaxed);
                eprintln!("native bo list: {} BOs (generation {})", entries.len(), self.generation);
            }
        }
        Ok(h)
    }

    /// A one-off list: the mapped BOs and `extra` handles. Kept with the replaced lists, so
    /// `free_lists` destroys it once no submit can still name it.
    pub fn bo_list_plus(&mut self, extra: &[u32]) -> Result<u32, String> {
        let mut entries: Vec<drm::BoListEntry> = self.bos.values().map(|b| b.kms).chain(extra.iter().copied()).map(|bo_handle| drm::BoListEntry { bo_handle, bo_priority: 0 }).collect();
        let mut h = 0;
        // SAFETY: valid entry array and out pointer.
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_list_create_raw)(self.dev.dev, entries.len() as u32, entries.as_mut_ptr(), &mut h) };
        if r != 0 {
            return Err(format!("amdgpu_bo_list_create_raw ({} BOs): {}", entries.len(), drm::errno_text(r)));
        }
        self.old_lists.push(h);
        Ok(h)
    }

    /// A one-off list for proven guest accesses and explicitly imported images.
    pub(super) fn access_bo_list(&self, bos: BTreeSet<BoId>, extra: &[u32]) -> Result<AccessBoList, String> {
        let mut handles: BTreeSet<_> = extra.iter().copied().collect();
        for bo in bos {
            handles.insert(self.bos.get(&bo).ok_or("native Access BO is no longer imported")?.kms);
        }
        if handles.is_empty() {
            return Ok(AccessBoList { dev: self.dev.clone(), handle: 0 });
        }
        let mut entries: Vec<_> = handles.into_iter()
            .map(|bo_handle| drm::BoListEntry { bo_handle, bo_priority: 0 }).collect();
        let mut handle = 0;
        // SAFETY: valid entry array and out pointer.
        let r = unsafe { (self.dev.drm.f.amdgpu_bo_list_create_raw)(self.dev.dev, entries.len() as u32, entries.as_mut_ptr(), &mut handle) };
        if r != 0 {
            return Err(format!("amdgpu_bo_list_create_raw ({} Access BOs): {}", entries.len(), drm::errno_text(r)));
        }
        Ok(AccessBoList { dev: self.dev.clone(), handle })
    }

    /// Destroys replaced lists: call only when no submit can still name them.
    pub fn free_lists(&mut self) {
        for h in self.old_lists.drain(..) {
            // SAFETY: a list handle we created and nothing names any more.
            unsafe { (self.dev.drm.f.amdgpu_bo_list_destroy_raw)(self.dev.dev, h) };
        }
    }

    /// Adopted BO count and pinned section bytes. The last chunk of a
    /// section can be shorter than the VM's nominal chunk size.
    pub(super) fn imported_footprint(&self) -> (usize, u64) {
        (self.bos.len(), self.bos.values().map(|bo| bo.pinned_bytes).sum())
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
        if self.failed.remove(&chunk) {
            return Err(format!("import of chunk {chunk:?} failed in the import worker"));
        }
        let p = match self.ready.remove(&chunk) {
            Some(p) => p,
            None => self.importer().prepare(chunk, off, len)?,
        };
        self.next += 1;
        self.bos.insert(self.next, p);
        self.generation += 1;
        Ok(self.next)
    }

    fn release(&mut self, bo: BoId) {
        if let Some(b) = self.bos.remove(&bo) {
            // No mapping uses it (the table's rule); in-flight submits hold kernel refs.
            b.release(&self.dev);
            self.generation += 1;
        }
    }

    fn map(&mut self, bo: BoId, bo_off: u64, va: u64, len: u64, replace: bool) -> Result<(), String> {
        let b = self.bos.get(&bo).ok_or("map of an unknown BO")?;
        if !b.covers(bo_off, len) {
            return Err(format!("map past the imported chunk: {bo_off:#x}+{len:#x}, BO size {:#x}", b.pinned_bytes));
        }
        self.va_op(b.bo, bo_off, va, len, GUEST_FLAGS, if replace { drm::VA_OP_REPLACE } else { drm::VA_OP_MAP })
    }

    fn clear(&mut self, va: u64, len: u64) -> Result<(), String> {
        self.va_op(std::ptr::null_mut(), 0, va, len, 0, drm::VA_OP_CLEAR)
    }
}

impl Drop for DrmKernel {
    fn drop(&mut self) {
        self.free_lists();
        if let Some((_, h)) = self.list.take() {
            unsafe { (self.dev.drm.f.amdgpu_bo_list_destroy_raw)(self.dev.dev, h) };
        }
        for (_, b) in self.bos.drain() {
            b.release(&self.dev);
        }
        for (_, p) in self.ready.drain() {
            p.release(&self.dev);
        }
        for h in self.reserved.drain(..) {
            unsafe { (self.dev.drm.f.amdgpu_va_range_free)(h) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_tail_limits_both_import_and_native_mapping() {
        const CHUNK: u64 = 256 << 20;
        const TAIL: u64 = 16 << 20;
        let section = CHUNK + TAIL;
        assert_eq!(section_chunk_bytes(section, 0, CHUNK), Some(CHUNK));
        assert_eq!(section_chunk_bytes(section, section, CHUNK), None);
        assert_eq!(section_chunk_bytes(section, section + 1, CHUNK), None);
        let pinned_bytes = section_chunk_bytes(section, CHUNK, CHUNK).unwrap();
        assert_eq!(pinned_bytes, TAIL);
        let tail = Prepared { bo: std::ptr::null_mut(), kms: 0, pinned_bytes, residency: None };
        assert!(tail.covers(TAIL - 4096, 4096));
        assert!(!tail.covers(TAIL - 4096, 8192));
        assert!(!tail.covers(TAIL, 4096));
        assert!(!tail.covers(u64::MAX - 1024, 4096));
    }
}
