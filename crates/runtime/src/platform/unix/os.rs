//! Linux implementations of the small host API surface used by the shared renderer.
//! Names retain the legacy call sites; Windows reexports the original windows-sys APIs.
//! Memory replacement is restricted to reservations owned by this module.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
pub type HANDLE = *mut c_void;
pub const INVALID_HANDLE_VALUE: HANDLE = -1isize as HANDLE;
pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x10000;
pub const MEM_PRIVATE: u32 = 0x20000;
pub const MEM_MAPPED: u32 = 0x40000;
pub const MEM_IMAGE: u32 = 0x1000000;
pub const MEM_WRITE_WATCH: u32 = 0x200000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x40000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 2;
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
pub const SEC_RESERVE: u32 = 0x4000000;
pub const PAGE_NOACCESS: u32 = 1;
pub const PAGE_READONLY: u32 = 2;
pub const PAGE_READWRITE: u32 = 4;
pub const PAGE_WRITECOPY: u32 = 8;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;
/// The host page (`vm::PAGE`: 16 KiB on ARM macOS).
const PAGE: usize = crate::platform::vm::PAGE;
fn prot(p: u32) -> i32 {
    match p & 0xff {
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => 3,
        PAGE_EXECUTE => libc::PROT_EXEC,
        PAGE_EXECUTE_READ => 5,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => 7,
        _ => 0,
    }
}
fn writable(p: u32) -> bool {
    prot(p) & libc::PROT_WRITE != 0
}
/// The section behind a mapped view: its file and the file offset of the view's
/// first byte. The descriptor is a duplicate kept for the view's lifetime (the
/// title closes the section handle once mapped), so the pages can be handed to the
/// GPU as a dma-buf (`section_pieces`).
#[derive(Clone)]
struct Backing {
    fd: std::sync::Arc<std::os::fd::OwnedFd>,
    base: usize,
    off: u64,
}
#[derive(Clone)]
struct Region {
    end: usize,
    allocation: usize,
    protection: u32,
    committed: bool,
    mapped: bool,
    watch: bool,
    backing: Option<Backing>,
}
struct Maps {
    regions: BTreeMap<usize, Region>,
    dirty: BTreeSet<usize>,
}
static MAPS: Mutex<Maps> = Mutex::new(Maps {
    regions: BTreeMap::new(),
    dirty: BTreeSet::new(),
});
impl Maps {
    fn find(&self, at: usize) -> Option<(usize, &Region)> {
        self.regions
            .range(..=at)
            .next_back()
            .filter(|(_, r)| at < r.end)
            .map(|(&a, r)| (a, r))
    }
    fn owns(&self, a: usize, end: usize) -> bool {
        let mut at = a;
        while at < end {
            let Some((_, r)) = self.find(at) else {
                return false;
            };
            at = r.end.min(end);
        }
        true
    }
    fn split(&mut self, a: usize) {
        if let Some((s, r)) = self
            .find(a)
            .filter(|(s, _)| *s < a)
            .map(|(s, r)| (s, r.clone()))
        {
            self.regions.get_mut(&s).unwrap().end = a;
            self.regions.insert(a, r);
        }
    }
    fn remove(&mut self, a: usize, e: usize) {
        self.split(a);
        self.split(e);
        self.regions.retain(|&s, _| s < a || s >= e);
        self.dirty.retain(|&s| s < a || s >= e);
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEMORY_BASIC_INFORMATION {
    pub BaseAddress: *mut c_void,
    pub AllocationBase: *mut c_void,
    pub AllocationProtect: u32,
    pub PartitionId: u16,
    pub RegionSize: usize,
    pub State: u32,
    pub Protect: u32,
    pub Type: u32,
}
#[repr(C)]
pub struct MEMORY_MAPPED_VIEW_ADDRESS {
    pub Value: *mut c_void,
}
fn bounds(a: usize, n: usize) -> Option<(usize, usize)> {
    if n == 0 {
        return None;
    }
    let e = a.checked_add(n)?.checked_add(PAGE - 1)? & !(PAGE - 1);
    Some((a & !(PAGE - 1), e))
}
fn failure() -> *mut c_void {
    std::ptr::null_mut()
}
pub unsafe fn GetLastError() -> u32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EINVAL) as u32
}
pub unsafe fn VirtualAlloc(
    address: *const c_void,
    size: usize,
    flags: u32,
    protection: u32,
) -> *mut c_void {
    if flags & MEM_WRITE_WATCH != 0 {
        if crate::platform::signals::ensure_installed().is_err() {
            return failure();
        }
    }
    let Some((a, e)) = bounds(address as usize, size) else {
        return failure();
    };
    let mut maps = MAPS.lock();
    let commit = flags & MEM_COMMIT != 0;
    if a != 0
        && maps.owns(a, e)
        && (flags & MEM_RESERVE == 0 || flags & MEM_REPLACE_PLACEHOLDER != 0)
    {
        maps.split(a);
        maps.split(e);
        if flags & MEM_REPLACE_PLACEHOLDER != 0 {
            for (_, r) in maps.regions.range_mut(a..e) {
                r.allocation = a;
                r.watch = flags & MEM_WRITE_WATCH != 0;
            }
        }
        for (&s, r) in maps.regions.range_mut(a..e) {
            let access = if commit {
                prot(protection) & if r.watch { !libc::PROT_WRITE } else { -1 }
            } else {
                0
            };
            if unsafe { libc::mprotect(s as *mut _, r.end - s, access) } != 0 {
                return failure();
            }
            r.committed = commit;
            r.protection = protection;
        }
        return a as *mut _;
    }
    let watch = flags & MEM_WRITE_WATCH != 0;
    let access = if commit {
        prot(protection) & if watch { !libc::PROT_WRITE } else { -1 }
    } else {
        0
    };
    let p = unsafe {
        libc::mmap(
            a as *mut _,
            e - a,
            access,
            libc::MAP_PRIVATE
                | libc::MAP_ANONYMOUS
                | libc::MAP_NORESERVE
                | if a != 0 { crate::platform::sys::MAP_FIXED_NOREPLACE } else { 0 },
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return failure();
    }
    if a != 0 && p as usize != a {
        unsafe {
            libc::munmap(p, e - a);
        }
        return failure();
    }
    let at = p as usize;
    maps.regions.insert(
        at,
        Region {
            end: at + e - a,
            allocation: at,
            protection,
            committed: commit,
            mapped: false,
            watch,
            backing: None,
        },
    );
    p
}
pub unsafe fn VirtualAlloc2(
    _process: HANDLE,
    address: *const c_void,
    size: usize,
    flags: u32,
    protection: u32,
    _params: *const c_void,
    _count: u32,
) -> *mut c_void {
    unsafe { VirtualAlloc(address, size, flags, protection) }
}
pub unsafe fn VirtualFree(address: *mut c_void, size: usize, flags: u32) -> i32 {
    let a = address as usize;
    let mut maps = MAPS.lock();
    let Some((_, r)) = maps.find(a).map(|(s, r)| (s, r.clone())) else {
        return 0;
    };
    let end = if size == 0 {
        maps.regions
            .values()
            .filter(|v| v.allocation == r.allocation)
            .map(|r| r.end)
            .max()
            .unwrap_or(r.end)
    } else {
        let Some((_, e)) = bounds(a, size) else {
            return 0;
        };
        e
    };
    if !maps.owns(a, end) {
        return 0;
    }
    let r_allocation = r.allocation;
    if flags & MEM_PRESERVE_PLACEHOLDER != 0
        && maps
            .regions
            .range(a..end)
            .any(|(_, r)| r.committed || r.watch)
    {
        // Releasing private backing preserves the address reservation, but discards contents
        // and write-watch state. A split of an untouched placeholder needs no syscall.
        if r.mapped {
            return 0;
        }
        let p = unsafe {
            libc::mmap(
                address,
                end - a,
                0,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return 0;
        }
        maps.remove(a, end);
        maps.regions.insert(
            a,
            Region {
                end,
                allocation: a,
                protection: PAGE_NOACCESS,
                committed: false,
                mapped: false,
                watch: false,
                backing: None,
            },
        );
        return 1;
    }
    if flags & MEM_PRESERVE_PLACEHOLDER != 0 || flags & MEM_COALESCE_PLACEHOLDERS != 0 {
        // Splitting/coalescing a placeholder only changes bookkeeping. Already inaccessible.
        maps.split(a);
        maps.split(end);
        if flags & MEM_COALESCE_PLACEHOLDERS != 0 {
            if maps
                .regions
                .range(a..end)
                .any(|(_, r)| r.committed || r.mapped)
            {
                return 0;
            }
            maps.remove(a, end);
            maps.regions.insert(
                a,
                Region {
                    end,
                    allocation: a,
                    protection: PAGE_NOACCESS,
                    committed: false,
                    mapped: false,
                    watch: false,
                    backing: None,
                },
            );
        } else {
            for (&s, r) in maps.regions.iter_mut() {
                if !r.committed && r.allocation == r_allocation {
                    r.allocation = s;
                }
            }
        }
        return 1;
    }
    if flags & MEM_DECOMMIT != 0 {
        if unsafe { libc::mprotect(address, end - a, 0) } != 0 {
            return 0;
        }
        if unsafe { libc::madvise(address, end - a, libc::MADV_DONTNEED) } != 0 {
            return 0;
        }
        maps.split(a);
        maps.split(end);
        for (_, r) in maps.regions.range_mut(a..end) {
            r.committed = false;
            r.protection = PAGE_NOACCESS;
        }
        maps.dirty.retain(|&p| p < a || p >= end);
        return 1;
    }
    if flags & MEM_RELEASE != 0 && unsafe { libc::munmap(address, end - a) } == 0 {
        maps.remove(a, end);
        1
    } else {
        0
    }
}
pub unsafe fn VirtualProtect(
    address: *const c_void,
    size: usize,
    protection: u32,
    old: *mut u32,
) -> i32 {
    let Some((a, e)) = bounds(address as usize, size) else {
        return 0;
    };
    let mut maps = MAPS.lock();
    if !maps.owns(a, e) {
        if !old.is_null() {
            unsafe {
                *old = PAGE_READWRITE;
            }
        }
        return (unsafe { libc::mprotect(a as *mut _, e - a, prot(protection)) } == 0) as i32;
    }
    if !old.is_null() {
        unsafe {
            *old = maps.find(a).unwrap().1.protection;
        }
    }
    maps.split(a);
    maps.split(e);
    for (&s, r) in maps.regions.range_mut(a..e) {
        let want = prot(protection) & if r.watch { !libc::PROT_WRITE } else { -1 };
        if unsafe { libc::mprotect(s as *mut _, r.end - s, want) } != 0 {
            return 0;
        }
        r.protection = protection;
    }
    1
}

pub unsafe fn VirtualQuery(
    address: *const c_void,
    out: *mut MEMORY_BASIC_INFORMATION,
    _size: usize,
) -> usize {
    if out.is_null() {
        return 0;
    }
    let a = address as usize;
    let maps = MAPS.lock();
    if let Some((s, r)) = maps.find(a) {
        let (end, armed) = if r.committed && r.protection == PAGE_READWRITE {
            crate::gpu::resident::linux_protection_span(a as u64, r.end as u64)
        } else { (r.end as u64, false) };
        let start = if r.committed && r.protection == PAGE_READWRITE { a & !(PAGE - 1) } else { s };
        unsafe {
            *out = MEMORY_BASIC_INFORMATION {
                BaseAddress: start as _,
                AllocationBase: r.allocation as _,
                AllocationProtect: r.protection,
                PartitionId: 0,
                RegionSize: end as usize - start,
                State: if r.committed { MEM_COMMIT } else { MEM_RESERVE },
                Protect: if armed { PAGE_READONLY } else { r.protection },
                Type: if r.mapped { MEM_MAPPED } else { MEM_PRIVATE },
            };
        }
        return std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    }
    drop(maps);
    // Includes Rust stacks/heap and Vulkan driver mappings; queried only outside signal context.
    if let Ok(text) = std::fs::read_to_string("/proc/self/maps") {
        let mut next = usize::MAX;
        for line in text.lines() {
            let mut fields = line.split_whitespace();
            let Some(range) = fields.next() else { continue };
            let Some((lo, hi)) = range.split_once('-') else {
                continue;
            };
            let (Ok(s), Ok(e)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
            else {
                continue;
            };
            if s > a {
                next = next.min(s);
            }
            if a >= s && a < e {
                let p = fields.next().unwrap_or("---").as_bytes();
                let protection = match (
                    p.first() == Some(&b'r'),
                    p.get(1) == Some(&b'w'),
                    p.get(2) == Some(&b'x'),
                ) {
                    (_, true, true) => PAGE_EXECUTE_READWRITE,
                    (_, true, false) => PAGE_READWRITE,
                    (true, false, true) => PAGE_EXECUTE_READ,
                    (true, false, false) => PAGE_READONLY,
                    (_, _, true) => PAGE_EXECUTE,
                    _ => PAGE_NOACCESS,
                };
                unsafe {
                    *out = MEMORY_BASIC_INFORMATION {
                        BaseAddress: s as _,
                        AllocationBase: s as _,
                        AllocationProtect: protection,
                        PartitionId: 0,
                        RegionSize: e - s,
                        State: MEM_COMMIT,
                        Protect: protection,
                        Type: MEM_PRIVATE,
                    };
                }
                return std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
            }
        }
        if next != usize::MAX {
            let s = a & !(PAGE - 1);
            unsafe {
                *out = MEMORY_BASIC_INFORMATION {
                    BaseAddress: s as _,
                    AllocationBase: std::ptr::null_mut(),
                    AllocationProtect: 0,
                    PartitionId: 0,
                    RegionSize: next - s,
                    State: MEM_FREE,
                    Protect: PAGE_NOACCESS,
                    Type: 0,
                };
            }
            return std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        }
    }
    0
}
pub unsafe fn CreateFileMappingW(
    _file: HANDLE,
    _attrs: *const c_void,
    _protect: u32,
    hi: u32,
    lo: u32,
    _name: *const u16,
) -> HANDLE {
    // (Linux: a memfd sealed against shrinking, which udmabuf requires: `section_pieces`.)
    let len = ((hi as u64) << 32) | lo as u64;
    let fd = crate::platform::sys::shared_memory_file(len);
    if fd < 0 {
        return failure();
    }
    (fd as usize + 1) as HANDLE
}
pub unsafe fn MapViewOfFile3(
    section: HANDLE,
    _process: HANDLE,
    address: *const c_void,
    off: u64,
    size: usize,
    flags: u32,
    protection: u32,
    _params: *const c_void,
    _count: u32,
) -> MEMORY_MAPPED_VIEW_ADDRESS {
    let mut maps = MAPS.lock();
    let a = address as usize;
    let Some((_, e)) = bounds(a, size) else {
        return MEMORY_MAPPED_VIEW_ADDRESS { Value: failure() };
    };
    let fixed = if a == 0 {
        0
    } else if flags & MEM_REPLACE_PLACEHOLDER != 0 && maps.owns(a, e) {
        libc::MAP_FIXED
    } else {
        crate::platform::sys::MAP_FIXED_NOREPLACE
    };
    let p = unsafe {
        libc::mmap(
            a as _,
            size,
            prot(protection),
            libc::MAP_SHARED | fixed,
            section as i32 - 1,
            off as i64,
        )
    };
    if p == libc::MAP_FAILED {
        return MEMORY_MAPPED_VIEW_ADDRESS { Value: failure() };
    }
    // Here or nowhere: macOS has no MAP_FIXED_NOREPLACE, so the address was only a hint and the
    // view may have landed elsewhere (a guest range left unmapped behind it).
    if a != 0 && p as usize != a {
        unsafe { libc::munmap(p, size) };
        return MEMORY_MAPPED_VIEW_ADDRESS { Value: failure() };
    }
    let s = p as usize;
    // (A duplicate: the title may close the section handle while the view lives.)
    let backing = unsafe {
        let d = libc::fcntl(section as i32 - 1, libc::F_DUPFD_CLOEXEC, 3);
        (d >= 0).then(|| Backing {
            fd: std::sync::Arc::new(<std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(d)),
            base: s,
            off,
        })
    };
    maps.remove(s, s + size);
    maps.regions.insert(
        s,
        Region {
            end: s + size,
            allocation: s,
            protection,
            committed: true,
            mapped: true,
            watch: false,
            backing,
        },
    );
    if crate::split::is_game() {
        crate::split::view(s as u64, size as u64, section as i32 - 1, off);
    }
    MEMORY_MAPPED_VIEW_ADDRESS { Value: p }
}

/// The views mapped now: (address, length, section file, offset) (`split`).
pub fn views_snapshot() -> Vec<(u64, u64, i32, u64)> {
    use std::os::fd::AsRawFd;
    let maps = MAPS.lock();
    maps.regions
        .iter()
        .filter(|(_, r)| r.mapped)
        .filter_map(|(&s, r)| r.backing.as_ref().map(|b| (s as u64, (r.end - s) as u64, b.fd.as_raw_fd(), b.off + (s - b.base) as u64)))
        .collect()
}

/// Maps section file `fd` at [va, va + len) read-write, over whatever this process has there
/// (the GPU process of `split`: the title's process's view).
pub fn mirror_view(va: u64, len: u64, fd: i32, off: u64) -> bool {
    let (s, e) = (va as usize, (va + len) as usize);
    let mut maps = MAPS.lock();
    // (Only inside this process's own reservation: elsewhere the host's allocator may hold the
    // range, `mem::reserve_guest_around_refused`.)
    if s % PAGE != 0 || e % PAGE != 0 || off as usize % PAGE != 0 || !maps.owns(s, e) {
        return false;
    }
    let p = unsafe { libc::mmap(s as _, e - s, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, off as i64) };
    if p == libc::MAP_FAILED {
        return false;
    }
    let backing = unsafe {
        let d = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3);
        (d >= 0).then(|| Backing { fd: std::sync::Arc::new(<std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(d)), base: s, off })
    };
    maps.remove(s, e);
    maps.regions.insert(s, Region { end: e, allocation: s, protection: PAGE_READWRITE, committed: true, mapped: true, watch: false, backing });
    true
}

/// [s, e) is all inside this process's reservations.
pub fn reserved_here(s: u64, e: u64) -> bool {
    MAPS.lock().owns(s as usize, e as usize)
}

/// Private memory holding `bytes` at `va` (the GPU process of `split`: the title's loaded
/// modules, which its process keeps in private memory).
pub fn mirror_private(va: u64, bytes: &[u8]) -> bool {
    let s = va as usize & !(PAGE - 1);
    let e = (va as usize + bytes.len() + PAGE - 1) & !(PAGE - 1);
    let mut maps = MAPS.lock();
    if !maps.owns(s, e) {
        return false;
    }
    let p = unsafe { libc::mmap(s as _, e - s, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0) };
    if p == libc::MAP_FAILED {
        return false;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len()) };
    maps.remove(s, e);
    maps.regions.insert(s, Region { end: e, allocation: s, protection: PAGE_READWRITE, committed: true, mapped: false, watch: false, backing: None });
    true
}

/// [va, va + len) back to a placeholder (the GPU process of `split`).
pub fn mirror_unview(va: u64, len: u64) {
    let (s, e) = (va as usize, (va + len) as usize);
    let mut maps = MAPS.lock();
    if s % PAGE != 0 || e % PAGE != 0 || !maps.owns(s, e) {
        return;
    }
    let p = unsafe { libc::mmap(s as _, e - s, 0, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE, -1, 0) };
    if p == libc::MAP_FAILED {
        return;
    }
    maps.remove(s, e);
    maps.regions.insert(s, Region { end: e, allocation: s, protection: PAGE_NOACCESS, committed: false, mapped: false, watch: false, backing: None });
}
/// One contiguous piece of section memory behind a guest range: the section's
/// file, the offset of the piece in it, and its length.
pub struct SectionPiece {
    pub fd: std::sync::Arc<std::os::fd::OwnedFd>,
    pub off: u64,
    pub len: u64,
}
/// The section pieces behind `a..a+n`, in address order, adjacent pieces of one
/// file merged; `None` when any page of it is not a mapped section view.
pub fn section_pieces(a: usize, n: usize) -> Option<Vec<SectionPiece>> {
    let maps = MAPS.lock();
    let end = a.checked_add(n)?;
    let mut out: Vec<SectionPiece> = Vec::new();
    let mut at = a;
    while at < end {
        let (_, r) = maps.find(at)?;
        let b = r.backing.as_ref().filter(|_| r.mapped)?;
        let stop = r.end.min(end);
        let off = b.off + (at - b.base) as u64;
        let len = (stop - at) as u64;
        match out.last_mut() {
            Some(l) if std::sync::Arc::ptr_eq(&l.fd, &b.fd) && l.off + l.len == off => l.len += len,
            _ => out.push(SectionPiece { fd: b.fd.clone(), off, len }),
        }
        at = stop;
    }
    Some(out)
}
/// Give the upper half its own allocation base so UnmapViewOfFile2 can
/// release either half independently. The caller holds the guest VMA lock.
pub(crate) fn split_section_view(base: usize, at: usize, end: usize) -> bool {
    if !(base < at && at < end && at % PAGE == 0) {
        return false;
    }
    let mut maps = MAPS.lock();
    // VirtualProtect may already have split this view into several records.
    // Verify the entire allocation before changing any of them.
    let mut next = base;
    for (&start, r) in maps.regions.range(base..end) {
        if start != next || r.allocation != base || !r.committed || !r.mapped {
            return false;
        }
        next = r.end;
    }
    if next != end || maps.regions.range(end..).next().is_some_and(|(_, r)| r.allocation == base) {
        return false;
    }
    maps.split(at);
    for (_, r) in maps.regions.range_mut(at..end) {
        r.allocation = at;
    }
    true
}

pub unsafe fn UnmapViewOfFile2(
    _process: HANDLE,
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    flags: u32,
) -> i32 {
    let mut maps = MAPS.lock();
    let a = view.Value as usize;
    let Some((s, mut r)) = maps.find(a).map(|(s, r)| (s, r.clone())) else {
        return 0;
    };
    if a != s {
        return 0;
    }
    r.end = maps
        .regions
        .values()
        .filter(|v| v.allocation == r.allocation)
        .map(|v| v.end)
        .max()
        .unwrap_or(r.end);
    if flags & MEM_PRESERVE_PLACEHOLDER != 0 {
        let p = unsafe {
            libc::mmap(
                view.Value,
                r.end - a,
                0,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return 0;
        }
        maps.remove(a, r.end);
        maps.regions.insert(
            a,
            Region {
                protection: PAGE_NOACCESS,
                committed: false,
                mapped: false,
                backing: None,
                ..r
            },
        );
        if crate::split::is_game() {
            crate::split::unview(a as u64, (r.end - a) as u64);
        }
        1
    } else {
        if unsafe { libc::munmap(view.Value, r.end - a) } != 0 {
            return 0;
        }
        maps.remove(a, r.end);
        if crate::split::is_game() {
            crate::split::unview(a as u64, (r.end - a) as u64);
        }
        1
    }
}
/// A queued fault may outlive the temporary no-access interval of a section split. Only
/// retry when our owned, committed mapping currently permits the actual access. Unowned
/// addresses, guard pages and genuine protection violations remain fatal.
pub fn mapping_allows(address: usize, write: bool) -> bool {
    let maps = MAPS.lock();
    maps.find(address).is_some_and(|(_, r)| {
        r.committed
            && r.protection & PAGE_GUARD == 0
            && prot(r.protection)
                & if write {
                    libc::PROT_WRITE
                } else {
                    libc::PROT_READ
                }
                != 0
            && !(write && r.watch)
    })
}

/// Called by the fault service, never directly from the signal handler.
pub fn write_watch_fault(address: usize) -> bool {
    let page = address & !(PAGE - 1);
    let mut maps = MAPS.lock();
    let Some((_, r)) = maps.find(page) else {
        return false;
    };
    if !r.watch || !r.committed || !writable(r.protection) {
        return false;
    }
    let access = prot(r.protection);
    if unsafe { libc::mprotect(page as _, PAGE, access) } != 0 {
        return false;
    }
    maps.dirty.insert(page);
    true
}
pub unsafe fn GetWriteWatch(
    flags: u32,
    address: *const c_void,
    size: usize,
    pages: *mut *mut c_void,
    count: *mut usize,
    granularity: *mut u32,
) -> u32 {
    if count.is_null() || granularity.is_null() {
        return libc::EINVAL as u32;
    }
    let Some((a, e)) = bounds(address as usize, size) else {
        return libc::EINVAL as u32;
    };
    let mut maps = MAPS.lock();
    let Some((_, r)) = maps.find(a) else {
        return libc::EINVAL as u32;
    };
    if !r.watch || !maps.owns(a, e) {
        return libc::EINVAL as u32;
    }
    let dirty: Vec<_> = maps.dirty.range(a..e).copied().collect();
    let cap = unsafe { *count };
    unsafe {
        *granularity = PAGE as u32;
        *count = dirty.len();
    }
    if dirty.len() > cap {
        return libc::ENOSPC as u32;
    }
    if pages.is_null() && !dirty.is_empty() {
        return libc::EINVAL as u32;
    }
    for (i, p) in dirty.iter().enumerate() {
        unsafe {
            *pages.add(i) = *p as _;
        }
    }
    if flags & 1 != 0 {
        maps.split(a);
        maps.split(e);
        for (&s, r) in maps.regions.range(a..e) {
            if r.committed
                && unsafe {
                    libc::mprotect(s as _, r.end - s, prot(r.protection) & !libc::PROT_WRITE)
                } != 0
            {
                return unsafe { GetLastError() };
            }
        }
        maps.dirty.retain(|&p| p < a || p >= e);
    }
    0
}
pub unsafe fn CloseHandle(h: HANDLE) -> i32 {
    if h as isize > 0 {
        (unsafe { libc::close(h as i32 - 1) } == 0) as i32
    } else {
        1
    }
}
pub unsafe fn GetCurrentProcess() -> HANDLE {
    INVALID_HANDLE_VALUE
}
pub unsafe fn GetCurrentProcessId() -> u32 {
    std::process::id()
}
pub unsafe fn GetCurrentThreadId() -> u32 {
    unsafe { (crate::platform::sys::gettid() as i64) as u32 }
}
pub unsafe fn GetCurrentThread() -> HANDLE {
    unsafe { (-(GetCurrentThreadId() as isize) - 2) as HANDLE }
}
pub unsafe fn GetCurrentProcessorNumber() -> u32 {
    crate::platform::sys::current_cpu()
}
pub unsafe fn QueryPerformanceCounter(out: *mut i64) -> i32 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } != 0 {
        return 0;
    }
    unsafe {
        *out = ts.tv_sec * 1_000_000_000 + ts.tv_nsec;
    }
    1
}
pub unsafe fn QueryPerformanceFrequency(out: *mut i64) -> i32 {
    unsafe {
        *out = 1_000_000_000;
    }
    1
}
pub const INFINITE: u32 = u32::MAX;
pub unsafe fn WaitOnAddress(
    address: *const c_void,
    compare: *const c_void,
    size: usize,
    ms: u32,
) -> i32 {
    static RETURN_ON_WAKE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let return_on_wake = *RETURN_ON_WAKE.get_or_init(|| std::env::var("DS_LINUX_ADDRESS_WAKE").ok().as_deref() != Some("0"));
    unsafe { wait_on_address(address, compare, size, ms, return_on_wake) }
}

unsafe fn wait_on_address(address: *const c_void, compare: *const c_void, size: usize, ms: u32, return_on_wake: bool) -> i32 {
    if !matches!(size, 1 | 2 | 4 | 8) {
        return 0;
    }
    let deadline = std::time::Instant::now()
        + std::time::Duration::from_millis(if ms == INFINITE { 86_400_000 } else { ms } as u64);
    loop {
        if unsafe { libc::memcmp(address, compare, size) } != 0 {
            return 1;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return 0;
        }
        // Futex operates on the low 32 bits; a wake accompanies changes to either half.
        let timeout = (deadline - now).min(std::time::Duration::from_millis(10));
        let ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: timeout.as_nanos() as _,
        };
        if size >= 4 && address as usize % 4 == 0 {
            // Compare against the caller's snapshot, not a newly loaded word that could
            // have changed since memcmp. EAGAIN is a valid early wake too.
            let seen = unsafe { if return_on_wake { std::ptr::read_unaligned(compare as *const u32) } else { std::ptr::read_volatile(address as *const u32) } };
            let result = unsafe { crate::platform::sys::futex_wait(address, seen, Some(&ts)) };
            // A wake can publish a GPU label promise without writing the guest word.
            // The caller rechecks both conditions. Hiding that wake here forced a full
            // 1ms timeout per cross-queue wait. Do not weaken any renderer dependency.
            if return_on_wake && (result == 0 || unsafe { *crate::platform::sys::errno() } == libc::EAGAIN) {
                return 1;
            }
        } else {
            std::thread::sleep(timeout);
        }
    }
}
pub unsafe fn WakeByAddressAll(address: *const c_void) {
    unsafe { crate::platform::sys::futex_wake(address, true) }
}
pub const THREAD_PRIORITY_NORMAL: i32 = 0;
pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
pub const THREAD_PRIORITY_LOWEST: i32 = -2;
pub const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
pub const THREAD_PRIORITY_HIGHEST: i32 = 2;
pub const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0;
pub const THREAD_SET_LIMITED_INFORMATION: u32 = 0;
pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0;
pub unsafe fn SetThreadPriority(_h: HANDLE, _priority: i32) -> i32 {
    unsafe {
        *crate::platform::sys::errno() = libc::ENOTSUP;
    }
    0
} // No silent realtime elevation.
pub unsafe fn OpenThread(_access: u32, _inherit: i32, id: u32) -> HANDLE {
    (-(id as isize) - 2) as HANDLE
}
pub unsafe fn OpenProcess(_access: u32, _inherit: i32, id: u32) -> HANDLE {
    (-(id as isize) - 2) as HANDLE
}
pub unsafe fn GetExitCodeProcess(h: HANDLE, out: *mut u32) -> i32 {
    unsafe {
        *out = if libc::kill((-(h as isize) - 2) as i32, 0) == 0 {
            259
        } else {
            0
        };
    }
    1
}
pub unsafe fn ReadProcessMemory(
    _h: HANDLE,
    base: *const c_void,
    to: *mut c_void,
    size: usize,
    read: *mut usize,
) -> i32 {
    let n = unsafe { crate::platform::sys::read_memory(base as u64, to, size) };
    if !read.is_null() {
        unsafe {
            *read = n.max(0) as usize;
        }
    }
    (n == size as isize) as i32
}
pub unsafe fn GetEnvironmentVariableW(name: *const u16, out: *mut u16, size: u32) -> u32 {
    let mut n = 0;
    while unsafe { *name.add(n) } != 0 {
        n += 1;
    }
    let name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, n) });
    let Ok(value) = std::env::var(name) else {
        return 0;
    };
    let w: Vec<_> = value.encode_utf16().chain(Some(0)).collect();
    if w.len() > size as usize {
        return w.len() as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(w.as_ptr(), out, w.len());
    }
    (w.len() - 1) as u32
}
#[repr(C)]
#[derive(Default)]
pub struct MEMORYSTATUSEX {
    pub dwLength: u32,
    pub dwMemoryLoad: u32,
    pub ullTotalPhys: u64,
    pub ullAvailPhys: u64,
    pub ullTotalPageFile: u64,
    pub ullAvailPageFile: u64,
    pub ullTotalVirtual: u64,
    pub ullAvailVirtual: u64,
    pub ullAvailExtendedVirtual: u64,
}
pub unsafe fn GlobalMemoryStatusEx(out: *mut MEMORYSTATUSEX) -> i32 {
    let Some((total, free, swap, swap_free)) = crate::platform::sys::physical_memory() else {
        return 0;
    };
    unsafe {
        (*out).ullTotalPhys = total;
        (*out).ullAvailPhys = free;
        (*out).ullTotalPageFile = total + swap;
        (*out).ullAvailPageFile = free + swap_free;
    }
    1
}
#[repr(C)]
#[derive(Default)]
pub struct PROCESS_MEMORY_COUNTERS {
    pub cb: u32,
    pub PageFaultCount: u32,
    pub PeakWorkingSetSize: usize,
    pub WorkingSetSize: usize,
    pub QuotaPeakPagedPoolUsage: usize,
    pub QuotaPagedPoolUsage: usize,
    pub QuotaPeakNonPagedPoolUsage: usize,
    pub QuotaNonPagedPoolUsage: usize,
    pub PagefileUsage: usize,
    pub PeakPagefileUsage: usize,
}
#[repr(C)]
pub struct PROCESS_MEMORY_COUNTERS_EX {
    pub base: PROCESS_MEMORY_COUNTERS,
    pub PrivateUsage: usize,
}
pub unsafe fn GetProcessMemoryInfo(
    _h: HANDLE,
    out: *mut PROCESS_MEMORY_COUNTERS,
    _size: u32,
) -> i32 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } != 0 {
        return 0;
    }
    unsafe {
        (*out).PageFaultCount = (u.ru_minflt + u.ru_majflt) as u32;
        (*out).PeakWorkingSetSize = u.ru_maxrss as usize * 1024;
    }
    if let Ok(s) = std::fs::read_to_string("/proc/self/statm") {
        let v: Vec<usize> = s
            .split_whitespace()
            .filter_map(|v| v.parse().ok())
            .collect();
        if v.len() > 1 {
            unsafe {
                (*out).WorkingSetSize = v[1] * PAGE;
                (*out).PagefileUsage = v[0] * PAGE;
            }
        }
    }
    1
}
pub mod Win32 {
    pub mod Foundation {
        pub use super::super::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
    }
    pub mod Storage {
        pub mod FileSystem {
            pub use super::super::super::GetDiskFreeSpaceExW;
        }
    }
    pub mod System {
        pub mod Memory {
            pub use super::super::super::*;
        }
        pub mod Threading {
            pub use super::super::super::*;
        }
        pub mod Performance {
            pub use super::super::super::{QueryPerformanceCounter, QueryPerformanceFrequency};
        }
        pub mod Environment {
            pub use super::super::super::GetEnvironmentVariableW;
        }
        pub mod SystemInformation {
            pub use super::super::super::{
                GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX,
                RelationCache, RelationProcessorCore,
            };
        }
        pub mod ProcessStatus {
            pub use super::super::super::{
                GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
            };
        }
        pub mod WindowsProgramming {
            pub use super::super::super::QueryThreadCycleTime;
        }
        pub mod Diagnostics {
            pub mod Debug {
                pub use super::super::super::super::{
                    CONTEXT, GetThreadContext, ReadProcessMemory, RtlCaptureStackBackTrace,
                };
            }
            pub mod ToolHelp {
                pub use super::super::super::super::{
                    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First,
                    Thread32Next,
                };
            }
        }
    }
}

pub trait OsStrExt {
    fn encode_wide(&self) -> std::vec::IntoIter<u16>;
}
impl OsStrExt for std::ffi::OsStr {
    fn encode_wide(&self) -> std::vec::IntoIter<u16> {
        self.to_string_lossy()
            .encode_utf16()
            .collect::<Vec<_>>()
            .into_iter()
    }
}
pub unsafe fn GetDiskFreeSpaceExW(
    path: *const u16,
    free: *mut u64,
    total: *mut u64,
    available: *mut u64,
) -> i32 {
    let mut n = 0;
    while unsafe { *path.add(n) } != 0 {
        n += 1;
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(path, n) });
    let Ok(p) = std::ffi::CString::new(s) else {
        return 0;
    };
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(p.as_ptr(), &mut st) } != 0 {
        return 0;
    }
    unsafe {
        if !free.is_null() {
            *free = st.f_bavail as u64 * st.f_frsize as u64;
        }
        if !total.is_null() {
            *total = st.f_blocks as u64 * st.f_frsize as u64;
        }
        if !available.is_null() {
            *available = st.f_bfree as u64 * st.f_frsize as u64;
        }
    }
    1
}
/// The logical CPUs the process was started on (the main thread's mask, read
/// once; `linux_main` reads it before any thread is pinned). Linux affinity is
/// per thread, so `sched_getaffinity(0)` on a thread pinned by `tune cp_cpus` or
/// `DS_GFX_CPUS` would report that thread's CPUs as the process's: worker counts
/// sized from it halved (8 chunk workers became 4 with the front end on 8 CPUs),
/// and "back to the process's mask" kept the pin. 0 when unreadable.
pub fn launch_cpu_mask() -> usize {
    static MASK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        crate::platform::sys::process_cpu_mask()
    })
}
pub unsafe fn GetProcessAffinityMask(_h: HANDLE, process: *mut usize, system: *mut usize) -> i32 {
    let mask = launch_cpu_mask();
    if mask == 0 {
        return 0;
    }
    unsafe {
        *process = mask;
        *system = mask;
    }
    1
}
pub unsafe fn SetThreadAffinityMask(h: HANDLE, mask: usize) -> usize {
    let allowed = launch_cpu_mask();
    let mask = mask & allowed;
    if mask == 0 { return 0; }

    if crate::platform::sys::set_thread_cpus((-(h as isize) - 2) as i32, mask) == 0
    {
        mask
    } else {
        0
    }
}
pub unsafe fn QueryThreadCycleTime(_h: HANDLE, _cycles: *mut u64) -> i32 {
    0
}
pub const RelationProcessorCore: i32 = 0;
pub const RelationCache: i32 = 2;
pub unsafe fn GetLogicalProcessorInformationEx(
    _relation: i32,
    _buffer: *mut c_void,
    _len: *mut u32,
) -> i32 {
    0
}
pub const THREAD_GET_CONTEXT: u32 = 0;
pub const THREAD_SUSPEND_RESUME: u32 = 0;
pub const TH32CS_SNAPTHREAD: u32 = 4;
#[repr(C)]
pub struct THREADENTRY32 {
    pub dwSize: u32,
    pub cntUsage: u32,
    pub th32ThreadID: u32,
    pub th32OwnerProcessID: u32,
    pub tpBasePri: i32,
    pub tpDeltaPri: i32,
    pub dwFlags: u32,
}
pub unsafe fn CreateToolhelp32Snapshot(_flags: u32, _pid: u32) -> HANDLE {
    INVALID_HANDLE_VALUE
}
pub unsafe fn Thread32First(_h: HANDLE, _entry: *mut THREADENTRY32) -> i32 {
    0
}
pub unsafe fn Thread32Next(_h: HANDLE, _entry: *mut THREADENTRY32) -> i32 {
    0
}
pub unsafe fn SuspendThread(_h: HANDLE) -> u32 {
    u32::MAX
}
impl std::ops::Deref for PROCESS_MEMORY_COUNTERS_EX {
    type Target = PROCESS_MEMORY_COUNTERS;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}
impl std::ops::DerefMut for PROCESS_MEMORY_COUNTERS_EX {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.base
    }
}

#[repr(C)]
pub struct CONTEXT {
    pub ContextFlags: u32,
}
pub unsafe fn GetThreadContext(_h: HANDLE, _ctx: *mut CONTEXT) -> i32 {
    0
}
pub unsafe fn ResumeThread(_h: HANDLE) -> u32 {
    u32::MAX
}
pub unsafe fn RtlCaptureStackBackTrace(
    skip: u32,
    count: u32,
    out: *mut *mut c_void,
    _hash: *mut u32,
) -> u16 {
    unsafe extern "C" {
        fn backtrace(buffer: *mut *mut c_void, size: i32) -> i32;
    }
    let mut frames = [std::ptr::null_mut(); 128];
    let n = unsafe { backtrace(frames.as_mut_ptr(), 128) }.max(0) as usize;
    let skip = (skip as usize).min(n);
    let take = (count as usize).min(n - skip);
    unsafe {
        std::ptr::copy_nonoverlapping(frames.as_ptr().add(skip), out, take);
    }
    take as u16
}

/// Host I/O cannot take a userspace write fault: explicitly dirty/unprotect watched buffers.
pub fn prepare_kernel_write(base: u64, len: u64) {
    let Some(end) = base.checked_add(len) else {
        return;
    };
    let mut page = base as usize & !(PAGE - 1);
    while page < (end as usize) {
        write_watch_fault(page);
        page += PAGE;
    }
}

#[cfg(test)]
mod tests {
    // Use a kernel-confirmed wake, not a scheduler-sensitive sleep before waking.
    // (Linux: it counts the waiters FUTEX_WAKE reports.)
    #[cfg(target_os = "linux")]
    fn wake_unchanged_word(return_on_wake: bool) -> i32 {
        use std::sync::{Arc, atomic::AtomicU64};
        let word = Arc::new(AtomicU64::new(7));
        let other = word.clone();
        let waiter = std::thread::spawn(move || {
            let expected = 7u64;
            unsafe { super::wait_on_address(other.as_ptr() as _, &expected as *const _ as _, 8, 250, return_on_wake) }
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let woken = unsafe { libc::syscall(libc::SYS_futex, word.as_ptr(), libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG, i32::MAX) };
            if woken > 0 { break; }
            assert!(!waiter.is_finished() && std::time::Instant::now() < deadline, "waiter never slept");
            std::thread::yield_now();
        }
        waiter.join().unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn address_wake_returns_to_check_external_predicate() {
        // The old shim consumes the wake and eventually times out with unchanged memory.
        assert_eq!(wake_unchanged_word(false), 0);
        assert_eq!(wake_unchanged_word(true), 1);
    }

    #[test]
    fn address_wait_preserves_changed_value_and_timeout() {
        let word = 7u64;
        let changed = 6u64;
        unsafe {
            assert_eq!(super::wait_on_address(&word as *const _ as _, &changed as *const _ as _, 8, 0, true), 1);
            assert_eq!(super::wait_on_address(&word as *const _ as _, &word as *const _ as _, 8, 0, true), 0);
            assert_eq!(super::wait_on_address(&word as *const _ as _, &word as *const _ as _, 3, 0, true), 0);
        }
    }

    use super::*;

    // (Linux: it re-arms the fault-based write watch between the calls.)
    #[cfg(target_os = "linux")]
    #[test]
    fn positional_file_read_completes_after_short_copy_and_efault() {
        use std::os::fd::{FromRawFd, AsRawFd};
        use std::os::unix::fs::FileExt;
        crate::hle::kernel::time::init();
        unsafe {
            let fd = crate::platform::sys::scratch_file();
            assert!(fd >= 0);
            let file = std::fs::File::from_raw_fd(fd);
            let bytes: Vec<u8> = (0..6 * PAGE + 73).map(|i| (i.wrapping_mul(37) ^ (i >> 9)) as u8).collect();
            assert_eq!(file.write_at(&bytes, 0).unwrap(), bytes.len());
            let p = VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
            assert!(!p.is_null());
            let _stack = crate::platform::signals::SignalStack::new().unwrap();
            std::ptr::write_bytes(p, 0xcc, 8 * PAGE);
            let reset = || {
                let mut pages = [std::ptr::null_mut(); 8];
                let mut n = pages.len();
                let mut granularity = 0;
                assert_eq!(GetWriteWatch(1, p, 8 * PAGE, pages.as_mut_ptr(), &mut n, &mut granularity), 0);
            };
            reset();
            // Mixed pages before entry, then force a re-arm between preparation and the
            // actual syscall. Linux returns a real short count first, then real EFAULT.
            assert!(write_watch_fault(p as usize));
            assert!(write_watch_fault(p as usize + 2 * PAGE));
            let out = std::slice::from_raw_parts_mut((p as *mut u8).add(17), bytes.len());
            let _write = crate::platform::file_hooks::host_write(out.as_ptr() as u64, out.len() as u64);
            let mut calls = 0;
            let mut saw_short = false;
            let mut saw_fault = false;
            let n = crate::mem::kernel_read_at(&|_| "mixed-protection file test".into(), out, 0, |buf, offset| {
                calls += 1;
                if calls <= 2 {
                    reset();
                    if calls == 1 { assert!(write_watch_fault(p as usize)); }
                }
                let r = file.read_at(buf, offset);
                if calls == 1 { saw_short = r.as_ref().is_ok_and(|&n| n > 0 && n < buf.len()); }
                if calls == 2 { saw_fault = r.as_ref().is_err_and(|e| e.raw_os_error() == Some(libc::EFAULT)); }
                r
            }).unwrap();
            assert!(saw_short && saw_fault && calls >= 3);
            assert_eq!(n, bytes.len());
            assert_eq!(out, bytes, "every byte, including offsets after partial copies");
            assert!(std::slice::from_raw_parts(p.cast::<u8>(), 17).iter().all(|&b| b == 0xcc));
            assert!(std::slice::from_raw_parts((p as *const u8).add(17 + n), 8 * PAGE - 17 - n).iter().all(|&b| b == 0xcc));
            assert!(file.as_raw_fd() >= 0);
            drop(_write);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn split_section_preserves_protection_and_independent_unmap() {
        unsafe {
            let len = 4 * PAGE;
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile3(section, GetCurrentProcess(), std::ptr::null(), 0, len, 0, PAGE_READWRITE, std::ptr::null(), 0);
            assert!(!view.Value.is_null());
            let base = view.Value as usize;
            let mid = base + PAGE;
            let tail = base + 3 * PAGE;
            *(tail as *mut u8) = 37;
            let mut old = 0;
            assert_eq!(VirtualProtect(tail as _, PAGE, PAGE_READONLY, &mut old), 1);
            assert!(!split_section_view(base, mid, tail));
            assert!(split_section_view(base, mid, base + len));
            assert!(split_section_view(mid, tail, base + len));
            let release = |a: usize| UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: a as _ }, MEM_PRESERVE_PLACEHOLDER);
            assert_eq!(release(mid), 1);
            assert!(!mapping_allows(mid, false));
            assert!(mapping_allows(base, true));
            assert_eq!(release(base), 1);
            assert_eq!(*(tail as *const u8), 37);
            assert!(!mapping_allows(tail, true));
            assert_eq!(release(tail), 1);
            for a in [base, mid, tail] {
                assert_eq!(VirtualFree(a as _, 0, MEM_RELEASE), 1);
            }
            CloseHandle(section);
        }
    }

    #[test]
    fn partial_decommit_zeros_only_recommitted_private_pages() {
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            std::ptr::write_bytes(p, 0xff, 3 * PAGE);
            assert_eq!(VirtualAlloc(p, 3 * PAGE, MEM_COMMIT, PAGE_READWRITE), p);
            assert_eq!(*(p as *const u64), u64::MAX, "commit of committed memory preserves it");
            let middle = (p as *mut u8).add(PAGE);
            assert_eq!(VirtualFree(middle.cast(), PAGE, MEM_DECOMMIT), 1);
            assert_eq!(VirtualAlloc(middle.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE), middle.cast());
            assert!(std::slice::from_raw_parts(middle, PAGE).iter().all(|&x| x == 0));
            assert_eq!(*(p as *const u64), u64::MAX);
            assert_eq!(*(middle.add(PAGE) as *const u64), u64::MAX);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    // (Linux: macOS has no fault-based write watch under Rosetta 2.)
    #[cfg(target_os = "linux")]
    #[test]
    fn write_watch_recovers_and_kernel_io_marks_dirty() {
        unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                8 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            let address = p as usize;
            // Actual concurrent SIGSEGVs, not simulated calls to the recovery routine.
            std::thread::scope(|scope| {
                for i in 0..8 {
                    scope.spawn(move || {
                        let _stack = crate::platform::signals::SignalStack::new().unwrap();
                        std::ptr::write_volatile((address + i * PAGE) as *mut u32, i as u32 + 1);
                    });
                }
            });
            let take = || {
                let mut pages = [std::ptr::null_mut(); 8];
                let (mut count, mut granularity) = (8, 0);
                assert_eq!(
                    GetWriteWatch(
                        1,
                        p,
                        8 * PAGE,
                        pages.as_mut_ptr(),
                        &mut count,
                        &mut granularity
                    ),
                    0
                );
                assert_eq!(granularity, 4096);
                pages[..count]
                    .iter()
                    .map(|v| *v as usize - address)
                    .collect::<Vec<_>>()
            };
            assert_eq!(take(), (0..8).map(|i| i * PAGE).collect::<Vec<_>>());
            assert!(take().is_empty());
            std::ptr::write_volatile((address + 3 * PAGE) as *mut u32, 99);
            assert_eq!(take(), vec![3 * PAGE]);
            let fd = libc::memfd_create(c"prism5-io-test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            let bytes = [1u8, 2, 3, 4];
            assert_eq!(libc::write(fd, bytes.as_ptr().cast(), 4), 4);
            // Kernel copy_to_user returns EFAULT, without delivering SIGSEGV to this thread.
            assert_eq!(libc::pread(fd, p, 4, 0), -1);
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EFAULT)
            );
            let n = crate::mem::kernel_io(
                &|| "Linux protected I/O test".into(),
                address as u64,
                4,
                true,
                || {
                    let n = libc::pread(fd, p, 4, 0);
                    if n < 0 {
                        Err(std::io::Error::last_os_error())
                    } else {
                        Ok(n)
                    }
                },
            )
            .unwrap();
            assert_eq!(n, 4);
            assert_eq!(std::slice::from_raw_parts(p.cast::<u8>(), 4), bytes);
            assert_eq!(take(), vec![0]);
            assert_eq!(libc::close(fd), 0);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn fixed_collision_never_replaces_existing_memory() {
        unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            std::ptr::write_volatile(p.cast::<u32>(), 0x12345678);
            assert!(VirtualAlloc(p, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).is_null());
            assert_eq!(std::ptr::read_volatile(p.cast::<u32>()), 0x12345678);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }
}
