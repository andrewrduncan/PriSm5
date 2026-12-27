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
const PAGE: usize = crate::reservation::PAGE;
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
/// first byte. The descriptor is a duplicate kept while a view of the section lives (the
/// title closes the section handle once mapped), so the pages can be handed to the
/// GPU as a dma-buf (`section_pieces`). All views of a section share one (`section_descriptor`).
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
    /// Forgets the regions in [a, e) (split at both ends first). Only the keys in the range are
    /// visited: a title that maps its memory in many small pieces (GTA 6 maps a pool of
    /// gigabytes 64 KiB at a time) would otherwise pay for every region on every call.
    fn remove(&mut self, a: usize, e: usize) {
        self.split(a);
        self.split(e);
        let keys: Vec<usize> = self.regions.range(a..e).map(|(&s, _)| s).collect();
        for s in keys {
            self.regions.remove(&s);
        }
        let dirty: Vec<usize> = self.dirty.range(a..e).copied().collect();
        for s in dirty {
            self.dirty.remove(&s);
        }
    }
    /// The regions of the allocation that starts at `allocation`, in address order, from its
    /// start to the first region of another allocation. (A placeholder split gives each of its
    /// uncommitted pieces an allocation of its own, so the pieces still sharing one follow its
    /// start; a split costs the pieces it touches, not every region of the process.)
    fn allocation_regions(&mut self, allocation: usize) -> impl Iterator<Item = (&usize, &mut Region)> {
        self.regions.range_mut(allocation..).take_while(move |(_, r)| r.allocation == allocation)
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
/// The host address of guest address `a` (`guestspace`: the base view's for a relocated window).
/// Every host call on a range goes through it; records stay at the guest addresses. A range of
/// one call never mixes relocated and other windows (relocated windows are allocations of their
/// own), so its start says where all of it is.
#[inline]
fn h(a: usize) -> usize {
    crate::guestspace::host(a as u64) as usize
}
#[inline]
fn hp(p: *const c_void) -> *mut c_void {
    h(p as usize) as *mut c_void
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
    ensure_watch: impl FnOnce() -> bool,
) -> *mut c_void {
    if flags & MEM_WRITE_WATCH != 0 {
        if !ensure_watch() {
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
            if unsafe { libc::mprotect(h(s) as *mut _, r.end - s, access) } != 0 {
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
            h(a) as *mut _,
            e - a,
            access,
            libc::MAP_PRIVATE
                | libc::MAP_ANONYMOUS
                | libc::MAP_NORESERVE
                | if a != 0 { crate::sys::fixed_noreplace(a, e) } else { 0 },
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return failure();
    }
    if a != 0 && p as usize != h(a) {
        unsafe {
            libc::munmap(p, e - a);
        }
        return failure();
    }
    let at = if a != 0 { a } else { p as usize };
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
    at as *mut c_void
}
pub unsafe fn VirtualAlloc2(
    _process: HANDLE,
    address: *const c_void,
    size: usize,
    flags: u32,
    protection: u32,
    _params: *const c_void,
    _count: u32,
    ensure_watch: impl FnOnce() -> bool,
) -> *mut c_void {
    unsafe { VirtualAlloc(address, size, flags, protection, ensure_watch) }
}
pub unsafe fn VirtualFree(address: *mut c_void, size: usize, flags: u32) -> i32 {
    let a = address as usize;
    let mut maps = MAPS.lock();
    let Some((_, r)) = maps.find(a).map(|(s, r)| (s, r.clone())) else {
        return 0;
    };
    let end = if size == 0 {
        // (Its records that follow one another from `a`: `view_end`.)
        view_end(&maps, a, r.allocation, false).max(r.end)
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
                hp(address),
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
            for (&s, r) in maps.allocation_regions(r_allocation) {
                if !r.committed {
                    r.allocation = s;
                }
            }
        }
        return 1;
    }
    if flags & MEM_DECOMMIT != 0 {
        // (A later commit reads zeros, as on Windows: macOS's `MADV_DONTNEED` keeps the pages'
        // contents, `reservation::zero_kept_pages`. Writable first: committed pages may be
        // read-only or watched, and the rest are never touched.)
        // Only private records: a section view's pages are physical memory other views may map.
        #[cfg(target_os = "macos")]
        {
            maps.split(a);
            maps.split(end);
            let private: Vec<(usize, usize)> = maps.regions.range(a..end).filter(|(_, r)| r.committed && r.backing.is_none()).map(|(&s, r)| (s, r.end)).collect();
            for (s, e) in private {
                if unsafe { libc::mprotect(h(s) as *mut c_void, e - s, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
                    return 0;
                }
                unsafe { crate::reservation::zero_kept_pages(h(s) as *mut c_void, e - s) };
            }
        }
        if unsafe { libc::mprotect(hp(address), end - a, 0) } != 0 {
            return 0;
        }
        if unsafe { libc::madvise(hp(address), end - a, libc::MADV_DONTNEED) } != 0 {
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
    if flags & MEM_RELEASE != 0 && unsafe { libc::munmap(hp(address), end - a) } == 0 {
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
        return (unsafe { libc::mprotect(h(a) as *mut _, e - a, prot(protection)) } == 0) as i32;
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
        if unsafe { libc::mprotect(h(s) as *mut _, r.end - s, want) } != 0 {
            return 0;
        }
        r.protection = protection;
    }
    1
}

/// `protection_span` runs with MAPS held. It must only read the runtime's lock-free protection
/// state and must not re-enter the VM, acquire MAPS, or wait on another mapping operation.
pub unsafe fn VirtualQuery(
    address: *const c_void,
    out: *mut MEMORY_BASIC_INFORMATION,
    _size: usize,
    protection_span: impl FnOnce(u64, u64) -> (u64, bool),
) -> usize {
    if out.is_null() {
        return 0;
    }
    let a = address as usize;
    let maps = MAPS.lock();
    if let Some((s, r)) = maps.find(a) {
        let (end, armed) = if r.committed && r.protection == PAGE_READWRITE {
            protection_span(a as u64, r.end as u64)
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
    let fd = crate::sys::shared_memory_file(len);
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
        crate::sys::fixed_noreplace(a, e)
    };
    let p = unsafe {
        libc::mmap(
            h(a) as _,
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
    if a != 0 && p as usize != h(a) {
        unsafe { libc::munmap(p, size) };
        return MEMORY_MAPPED_VIEW_ADDRESS { Value: failure() };
    }
    let s = if a != 0 { a } else { p as usize };
    // (Its own: the title may close the section handle while the view lives.)
    let backing = section_descriptor(section as i32 - 1).map(|fd| Backing { fd, base: s, off });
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
    MEMORY_MAPPED_VIEW_ADDRESS { Value: s as *mut c_void }
}
/// A descriptor of the section open at `fd`, apart from the title's own handle: one for all its
/// views. (One a view reached the open-file limit in titles that map direct memory in many small
/// pieces: Ghost of Yotei 65,536, 2026-12-22.)
fn section_descriptor(fd: i32) -> Option<std::sync::Arc<std::os::fd::OwnedFd>> {
    use std::sync::{Arc, Weak};
    /// By the section's identity (`section_id`), its own while a descriptor of it is open.
    static OPEN: Mutex<BTreeMap<(u64, u64), Weak<std::os::fd::OwnedFd>>> = Mutex::new(BTreeMap::new());
    let Some(key) = section_id(fd) else {
        // (Not known by anything: one of the view's own.)
        return duplicate(fd).map(Arc::new);
    };
    let mut open = OPEN.lock();
    if let Some(d) = open.get(&key).and_then(Weak::upgrade) {
        return Some(d);
    }
    let d = Arc::new(duplicate(fd)?);
    open.retain(|_, w| w.strong_count() > 0);
    open.insert(key, Arc::downgrade(&d));
    Some(d)
}

/// What tells the section open at `fd` from every other: the file's device and inode.
#[cfg(target_os = "linux")]
fn section_id(fd: i32) -> Option<(u64, u64)> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    (unsafe { libc::fstat(fd, &mut st) } == 0).then_some((st.st_dev as u64, st.st_ino as u64))
}

/// What tells the section open at `fd` from every other: the process and number in the name
/// `sys::shared_memory_file` gave it, never given twice (macOS's shared-memory objects have no
/// inode number, but keep their name once unlinked).
#[cfg(target_os = "macos")]
fn section_id(fd: i32) -> Option<(u64, u64)> {
    unsafe extern "C" {
        fn proc_pidfdinfo(pid: i32, fd: i32, flavor: i32, buffer: *mut c_void, size: i32) -> i32;
    }
    /// `struct pshm_fdinfo` (<sys/proc_info.h>).
    #[repr(C, align(8))]
    struct Info {
        file_stat_and_address: [u8; 168],
        name: [u8; 1024],
    }
    const PROC_PIDFDPSHMINFO: i32 = 5;
    let mut i: Info = unsafe { std::mem::zeroed() };
    let size = size_of::<Info>() as i32;
    if unsafe { proc_pidfdinfo(libc::getpid(), fd, PROC_PIDFDPSHMINFO, (&raw mut i).cast(), size) } != size {
        return None;
    }
    let name = std::ffi::CStr::from_bytes_until_nul(&i.name).ok()?.to_str().ok()?;
    let (pid, n) = name.strip_prefix("/rgx.")?.split_once('.')?;
    Some((pid.parse().ok()?, n.parse().ok()?))
}

fn duplicate(fd: i32) -> Option<std::os::fd::OwnedFd> {
    let d = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    (d >= 0).then(|| unsafe { std::os::fd::FromRawFd::from_raw_fd(d) })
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
    if let Some((fd, off)) = crate::sections::dmem_view_piece(a as u64, n as u64) {
        return Some(vec![SectionPiece { fd, off, len: n as u64 }]);
    }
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
pub fn split_section_view(base: usize, at: usize, end: usize) -> bool {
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

/// Drops the page table entries of a view [a, end) in pieces before it is unmapped. One call over
/// a large view holds the kernel's locks for all its pages, and every other thread's page scan
/// waits for it (816 MiB: 12-19 ms against 0.04 ms in pieces, 2026-12-17). The section keeps the
/// contents: only shared views come here.
unsafe fn empty_view(a: usize, end: usize) {
    const PIECE: usize = 16 << 20;
    if end - a <= PIECE {
        return;
    }
    for x in (a..end).step_by(PIECE) {
        // (A failure leaves the entries to the unmap.)
        unsafe { libc::madvise(h(x) as *mut c_void, PIECE.min(end - x), libc::MADV_DONTNEED) };
    }
}

/// The end of the view that starts at `a` (of `allocation`): its records from `a` on, while they
/// follow one another and are pieces of that allocation (mapped ones, when `mapped`; `VirtualProtect`
/// and `Maps::split` cut one view or allocation into several). Never the furthest record anywhere with that
/// allocation: a placeholder that an unmap left keeps the allocation of the view it replaced, so a
/// new view mapped at that view's address shares its allocation with the placeholder's remains,
/// and the views mapped into those remains lay between: the unmap of that one view took them all
/// out with it, and the title's next read of their pages faulted (Madden 27 on macOS, 12-25).
fn view_end(maps: &Maps, a: usize, allocation: usize, mapped: bool) -> usize {
    let mut end = a;
    for (&s, r) in maps.regions.range(a..) {
        if s != end || r.allocation != allocation || (mapped && !r.mapped) {
            break;
        }
        end = r.end;
    }
    end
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
    r.end = view_end(&maps, a, r.allocation, true);
    unsafe { empty_view(a, r.end) };
    if flags & MEM_PRESERVE_PLACEHOLDER != 0 {
        let p = unsafe {
            libc::mmap(
                hp(view.Value),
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
        1
    } else {
        if unsafe { libc::munmap(hp(view.Value), r.end - a) } != 0 {
            return 0;
        }
        maps.remove(a, r.end);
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
    if unsafe { libc::mprotect(h(page) as _, PAGE, access) } != 0 {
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
                    libc::mprotect(h(s) as _, r.end - s, prot(r.protection) & !libc::PROT_WRITE)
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
    (crate::sys::gettid() as i64) as u32
}
pub unsafe fn GetCurrentThread() -> HANDLE {
    unsafe { (-(GetCurrentThreadId() as isize) - 2) as HANDLE }
}
pub unsafe fn GetCurrentProcessorNumber() -> u32 {
    crate::sys::current_cpu()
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
    // (A guest word: its host address, `guestspace`.)
    let address = hp(address) as *const c_void;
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
            let result = unsafe { crate::sys::futex_wait(address, seen, Some(&ts)) };
            // A wake can publish a GPU label promise without writing the guest word.
            // The caller rechecks both conditions. Hiding that wake here forced a full
            // 1ms timeout per cross-queue wait. Do not weaken any renderer dependency.
            if return_on_wake && (result == 0 || unsafe { *crate::sys::errno() } == libc::EAGAIN) {
                return 1;
            }
        } else {
            std::thread::sleep(timeout);
        }
    }
}
pub unsafe fn WakeByAddressAll(address: *const c_void) {
    unsafe { crate::sys::futex_wake(hp(address), true) }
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
        *crate::sys::errno() = libc::ENOTSUP;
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
    let n = unsafe { crate::sys::read_memory(h(base as usize) as u64, to, size) };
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
    let Some((total, free, swap, swap_free)) = crate::sys::physical_memory() else {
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
        crate::sys::process_cpu_mask()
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

    if crate::sys::set_thread_cpus((-(h as isize) - 2) as i32, mask) == 0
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
    fn placeholder(end: usize, allocation: usize, committed: bool) -> super::Region {
        super::Region { end, allocation, protection: 0, committed, mapped: false, watch: false, backing: None }
    }

    #[test]
    fn removing_a_range_keeps_the_regions_around_it() {
        let mut m = super::Maps { regions: Default::default(), dirty: Default::default() };
        for i in 0..8usize {
            m.regions.insert(i * 0x10000, placeholder((i + 1) * 0x10000, 0, false));
            m.dirty.insert(i * 0x10000);
        }
        m.remove(0x28000, 0x48000); // splits the regions at 0x20000 and 0x40000
        let starts: Vec<usize> = m.regions.keys().copied().collect();
        assert_eq!(starts, [0, 0x10000, 0x20000, 0x48000, 0x50000, 0x60000, 0x70000]);
        assert_eq!(m.regions[&0x20000].end, 0x28000);
        assert!(!m.dirty.contains(&0x30000) && m.dirty.contains(&0x50000));
    }

    #[test]
    fn an_allocations_regions_end_at_the_next_allocation() {
        let mut m = super::Maps { regions: Default::default(), dirty: Default::default() };
        m.regions.insert(0, placeholder(0x10000, 0, false));
        m.regions.insert(0x10000, placeholder(0x20000, 0, true));
        m.regions.insert(0x20000, placeholder(0x30000, 0x20000, false));
        m.regions.insert(0x30000, placeholder(0x40000, 0, false));
        let starts: Vec<usize> = m.allocation_regions(0).map(|(&s, _)| s).collect();
        assert_eq!(starts, [0, 0x10000]);
    }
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

    /// A placeholder an unmap left keeps the allocation of the view it replaced: a view mapped at
    /// that address again shares it with the placeholder's remains, and its unmap must not take
    /// out a view mapped into those remains (`view_end`).
    #[test]
    fn unmapping_a_view_leaves_the_views_past_it() {
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, 8 * PAGE as u32, std::ptr::null());
            assert!(!section.is_null());
            let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null(), 0, || true) as usize;
            assert_ne!(base, 0);
            let map = |at: usize, len: usize| {
                let v = MapViewOfFile3(section, GetCurrentProcess(), at as _, (at - base) as u64, len, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null(), 0);
                assert_eq!(v.Value as usize, at);
            };
            let unmap = |at: usize| UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as _ }, MEM_PRESERVE_PLACEHOLDER);
            map(base, 8 * PAGE);
            assert_eq!(unmap(base), 1);
            let later = base + 4 * PAGE;
            map(later, 2 * PAGE);
            *(later as *mut u32) = 0x5eed;
            map(base, PAGE);
            assert_eq!(unmap(base), 1);
            assert!(!mapping_allows(base, false));
            assert!(mapping_allows(later, true), "the view past it is still mapped");
            assert_eq!(*(later as *const u32), 0x5eed);
            assert_eq!(unmap(later), 1);
            CloseHandle(section);
        }
    }

    #[test]
    fn partial_decommit_zeros_only_recommitted_private_pages() {
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, || true);
            assert!(!p.is_null());
            std::ptr::write_bytes(p, 0xff, 3 * PAGE);
            assert_eq!(VirtualAlloc(p, 3 * PAGE, MEM_COMMIT, PAGE_READWRITE, || true), p);
            assert_eq!(*(p as *const u64), u64::MAX, "commit of committed memory preserves it");
            let middle = (p as *mut u8).add(PAGE);
            assert_eq!(VirtualFree(middle.cast(), PAGE, MEM_DECOMMIT), 1);
            assert_eq!(VirtualAlloc(middle.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE, || true), middle.cast());
            assert!(std::slice::from_raw_parts(middle, PAGE).iter().all(|&x| x == 0));
            assert_eq!(*(p as *const u64), u64::MAX);
            assert_eq!(*(middle.add(PAGE) as *const u64), u64::MAX);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }



    /// Descriptors of this process open on the section of `fd`.
    fn open_on_the_file_of(fd: i32) -> usize {
        let section = section_id(fd).expect("a section");
        std::fs::read_dir(if cfg!(target_os = "linux") { "/proc/self/fd" } else { "/dev/fd" }).unwrap()
            .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
            .filter(|&d: &i32| section_id(d) == Some(section)).count()
    }

    #[test]
    fn the_views_of_a_section_share_one_descriptor() {
        const VIEWS: usize = 1000;
        const THREADS: usize = 4;
        unsafe {
            let len = 2 * PAGE;
            let make = || CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let (section, other) = (make() as usize, make() as usize);
            let map = |section: usize| {
                let v = MapViewOfFile3(section as _, GetCurrentProcess(), std::ptr::null(), 0, len, 0, PAGE_READWRITE, std::ptr::null(), 0);
                assert!(!v.Value.is_null());
                v.Value as usize
            };
            let unmap = |a: usize| assert_eq!(UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: a as _ }, 0), 1);
            // (Several threads at once, as a title maps.)
            let views: Vec<usize> = std::thread::scope(|s| {
                let t: Vec<_> = (0..THREADS).map(|_| s.spawn(|| (0..VIEWS / THREADS).map(|_| map(section)).collect::<Vec<_>>())).collect();
                t.into_iter().flat_map(|t| t.join().unwrap()).collect()
            });
            let b = map(other);
            let (fd, fd_b) = (section as i32 - 1, other as i32 - 1);
            assert_eq!(open_on_the_file_of(fd), 2, "the handle and one for all views");
            assert_eq!(open_on_the_file_of(fd_b), 2, "another section has its own");
            let piece = |a: usize| section_pieces(a, len).expect("a mapped view").remove(0).fd;
            assert!(!std::sync::Arc::ptr_eq(&piece(views[0]), &piece(b)));

            // The views outlive the title's handle, and the descriptor ends with the last of them.
            let kept = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3);
            assert_eq!(CloseHandle(section as _), 1);
            *(views[0] as *mut u8) = 91;
            for &v in &views[1..] {
                assert_eq!(*(v as *const u8), 91);
                unmap(v);
            }
            assert_eq!(open_on_the_file_of(kept), 2);
            assert_eq!(section_pieces(views[0], len).map(|p| p.len()), Some(1));
            unmap(views[0]);
            assert_eq!(open_on_the_file_of(kept), 1, "only the test's own");

            // Mapped again after that: a new one.
            let again = map(kept as usize + 1);
            assert_eq!(*(again as *const u8), 91);
            assert_eq!(open_on_the_file_of(kept), 2);
            unmap(again);
            unmap(b);
            libc::close(kept);
            CloseHandle(other as _);
        }
    }

    #[test]
    fn neighbouring_views_of_one_section_are_one_piece() {
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, 4 * PAGE as u32, std::ptr::null());
            let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null(), 0, || true) as usize;
            assert_ne!(base, 0);
            for i in 0..2 {
                assert_eq!(VirtualFree((base + i * PAGE) as _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 1);
            }
            let map = |i: usize, off: usize| {
                let v = MapViewOfFile3(section, GetCurrentProcess(), (base + i * PAGE) as _, (off * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null(), 0);
                assert_eq!(v.Value as usize, base + i * PAGE);
            };
            map(0, 0);
            map(1, 1); // goes on in the file
            map(2, 3); // does not
            let pieces: Vec<(u64, u64)> = section_pieces(base, 3 * PAGE).unwrap().iter().map(|p| (p.off, p.len)).collect();
            assert_eq!(pieces, [(0, 2 * PAGE as u64), (3 * PAGE as u64, PAGE as u64)]);
            // One of the two unmapped: no piece reaches over it.
            let at = MEMORY_MAPPED_VIEW_ADDRESS { Value: (base + PAGE) as _ };
            assert_eq!(UnmapViewOfFile2(GetCurrentProcess(), at, MEM_PRESERVE_PLACEHOLDER), 1);
            assert!(section_pieces(base, 2 * PAGE).is_none());
            assert_eq!(section_pieces(base, PAGE).map(|p| p.len()), Some(1));
            for i in [0, 2] {
                let v = MEMORY_MAPPED_VIEW_ADDRESS { Value: (base + i * PAGE) as _ };
                assert_eq!(UnmapViewOfFile2(GetCurrentProcess(), v, MEM_PRESERVE_PLACEHOLDER), 1);
            }
            for i in 0..3 {
                assert_eq!(VirtualFree((base + i * PAGE) as _, 0, MEM_RELEASE), 1);
            }
            CloseHandle(section);
        }
    }

    #[test]
    fn write_watch_installation_failure_prevents_allocation() {
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE, || false)
        };
        assert!(p.is_null());
    }

    #[test]
    fn query_reports_runtime_protection_overlay() {
        let p = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE, || true) };
        assert!(!p.is_null());
        let a = p as u64;
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut queried = None;
        let size = unsafe {
            VirtualQuery(p, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>(), |start, end| {
                queried = Some((start, end));
                (a + PAGE as u64, true)
            })
        };
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
        assert_ne!(size, 0);
        assert_eq!(queried, Some((a, a + (2 * PAGE) as u64)));
        assert_eq!(info.BaseAddress, p);
        assert_eq!(info.RegionSize, PAGE);
        assert_eq!(info.Protect, PAGE_READONLY);
    }

    #[test]
    fn fixed_collision_never_replaces_existing_memory() {
        unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
                || true,
            );
            assert!(!p.is_null());
            std::ptr::write_volatile(p.cast::<u32>(), 0x12345678);
            assert!(VirtualAlloc(p, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, || true).is_null());
            assert_eq!(std::ptr::read_volatile(p.cast::<u32>()), 0x12345678);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }
}
