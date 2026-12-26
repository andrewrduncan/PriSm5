//! The guest address space's host operations (ARCH-SPEC M3 step 1: the guest half of
//! `platform::vm`). Each operation is named for what the memory manager wants, not for the
//! Win32 call that does it today: Windows keeps those calls, and so does Linux for now, through
//! `platform::os`'s emulation. A later step gives Linux its own implementation (one
//! `mmap` per map or unmap, no placeholders: report D, M5) behind these same functions.
//!
//! Errors are the host's error codes (`GetLastError` on Windows and in the emulation).
//! Unix write-watch allocation and query accept temporary callbacks for signal installation and
//! resident protection overlays while those services are still in runtime.

use crate::os::Win32::Foundation::{GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use crate::os::Win32::System::Memory::{
    CreateFileMappingW, GetWriteWatch, MapViewOfFile3, UnmapViewOfFile2, VirtualFree, VirtualProtect,
    MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, SEC_RESERVE,
};
use crate::os::Win32::System::Threading::GetCurrentProcess;
use crate::os::Win32::System::Memory::{VirtualAlloc, VirtualAlloc2, VirtualQuery};

/// VirtualFree's MEM_COALESCE_PLACEHOLDERS, VirtualAlloc's MEM_WRITE_WATCH and GetWriteWatch's
/// WRITE_WATCH_FLAG_RESET (not named by windows-sys).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// A section: memory that views map (direct memory, the anonymous section).
pub type Section = HANDLE;

fn last_error() -> u32 {
    unsafe { GetLastError() }
}

/// A section of `size` bytes, nothing of it committed until a view maps it.
pub fn create_section(size: u64) -> Result<Section, u32> {
    let h = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_EXECUTE_READWRITE | SEC_RESERVE, (size >> 32) as u32, size as u32, std::ptr::null()) };
    if h.is_null() { Err(last_error()) } else { Ok(h) }
}

/// Reserves [at, at+size) as one placeholder that views can replace.
pub fn reserve_placeholder(at: u64, size: u64) -> Result<(), u32> {
    let p = unsafe { VirtualAlloc2(std::ptr::null_mut(), at as _, size as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0, #[cfg(unix)] || true) };
    if p.is_null() { Err(last_error()) } else { Ok(()) }
}

/// Reserves [at, at+size) (anywhere when `at` is 0), inaccessible; where it went.
pub fn reserve(at: u64, size: u64) -> Result<u64, u32> {
    let p = unsafe { VirtualAlloc(at as _, size as usize, MEM_RESERVE, PAGE_NOACCESS, #[cfg(unix)] || true) };
    if p.is_null() { Err(last_error()) } else { Ok(p as u64) }
}

/// Reserves [at, at+size) inaccessible, its pages' writes watched once committed
/// (`written`).
pub fn reserve_watched(at: u64, size: u64, #[cfg(unix)] ensure_watch: impl FnOnce() -> bool) -> Result<u64, u32> {
    let p = unsafe { VirtualAlloc(at as _, size as usize, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS, #[cfg(unix)] ensure_watch) };
    if p.is_null() { Err(last_error()) } else { Ok(p as u64) }
}

/// Allocates committed write-watched private memory at an address chosen by the host.
pub fn allocate_watched(size: u64, prot: u32, #[cfg(unix)] ensure_watch: impl FnOnce() -> bool) -> Result<u64, u32> {
    let p = unsafe { VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, prot, #[cfg(unix)] ensure_watch) };
    if p.is_null() { Err(last_error()) } else { Ok(p as u64) }
}

/// Puts write-watched private memory, reserved and inaccessible, in place of the placeholder
/// that is exactly [at, at+size).
pub fn replace_placeholder_watched(at: u64, size: u64, #[cfg(unix)] ensure_watch: impl FnOnce() -> bool) -> Result<(), u32> {
    let p = unsafe { VirtualAlloc2(std::ptr::null_mut(), at as _, size as usize, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_NOACCESS, std::ptr::null_mut(), 0, #[cfg(unix)] ensure_watch) };
    if p.is_null() { Err(last_error()) } else { Ok(()) }
}

/// Releases the whole allocation (reservation or placeholder) that starts at `at`.
pub fn release(at: u64) -> Result<(), u32> {
    if unsafe { VirtualFree(at as _, 0, MEM_RELEASE) } == 0 { Err(last_error()) } else { Ok(()) }
}

/// Decommits [a, a+n): reserved again, its contents gone.
pub fn decommit(a: u64, n: u64) -> Result<(), u32> {
    if unsafe { VirtualFree(a as _, n as usize, MEM_DECOMMIT) } == 0 { Err(last_error()) } else { Ok(()) }
}

/// The pages of [a, a+n) written since their last reset (`reserve_watched` memory), into `out`
/// in order: how many (as many as fit). `reset` resets the ones reported.
#[inline]
pub fn written(a: u64, n: u64, reset: bool, out: &mut [u64]) -> Result<usize, u32> {
    let mut count = out.len();
    let mut gran = 0u32;
    // (Pointers and u64s are the same size on every host this runs on.)
    let r = unsafe { GetWriteWatch(if reset { WRITE_WATCH_FLAG_RESET } else { 0 }, a as _, n as usize, out.as_mut_ptr().cast(), &mut count, &mut gran) };
    if r != 0 { Err(last_error()) } else { Ok(count) }
}

/// Splits [a, a+n) off the placeholder holding it, as a placeholder of its own.
pub fn split_placeholder(a: u64, n: u64) -> Result<(), u32> {
    if unsafe { VirtualFree(a as _, n as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 { Err(last_error()) } else { Ok(()) }
}

/// Joins the adjacent placeholders that make up [a, a+n) into one.
pub fn coalesce_placeholders(a: u64, n: u64) -> Result<(), u32> {
    if unsafe { VirtualFree(a as _, n as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) } == 0 { Err(last_error()) } else { Ok(()) }
}

/// Maps bytes [off, off+n) of `sec` at `va` with protection `prot` (a Win32 page protection),
/// in place of the placeholder that is exactly [va, va+n).
pub fn map_view(sec: Section, va: u64, off: u64, n: u64, prot: u32) -> Result<(), u32> {
    let v = unsafe { MapViewOfFile3(sec, GetCurrentProcess(), va as _, off, n as usize, MEM_REPLACE_PLACEHOLDER, prot, std::ptr::null_mut(), 0) };
    if v.Value.is_null() { Err(last_error()) } else { Ok(()) }
}

/// Commits [va, va+n) with protection `prot`.
pub fn commit(va: u64, n: u64, prot: u32) -> Result<(), u32> {
    if unsafe { VirtualAlloc(va as _, n as usize, MEM_COMMIT, prot, #[cfg(unix)] || true) }.is_null() { Err(last_error()) } else { Ok(()) }
}

/// Unmaps the view that starts at `va`; its range becomes a placeholder again.
pub fn unmap_view(va: u64) -> Result<(), u32> {
    if unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: va as _ }, MEM_PRESERVE_PLACEHOLDER) } == 0 { Err(last_error()) } else { Ok(()) }
}

/// Sets the protection of [va, va+n) (a Win32 page protection); the old one of its first page.
#[inline]
pub fn protect(va: u64, n: u64, prot: u32) -> Result<u32, u32> {
    let mut old = 0u32;
    if unsafe { VirtualProtect(va as _, n as usize, prot, &mut old) } == 0 { Err(last_error()) } else { Ok(old) }
}

/// Sets [va, va+n) read-only or read-write with the host's own call, past the emulation's
/// bookkeeping (resident's `LINUX_DIRECT`: pages whose protection only it changes).
#[cfg(unix)]
#[inline]
pub fn protect_direct(va: u64, n: u64, writable: bool) -> bool {
    let native = if writable { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
    unsafe { libc::mprotect(crate::guestspace::host(va) as _, n as usize, native) == 0 }
}

/// What the host has at an address (`query`): the region from `base` for `size` bytes with the
/// same attributes, inside the allocation that starts at `allocation`.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub allocation: u64,
    pub base: u64,
    pub size: u64,
    /// MEM_COMMIT, MEM_RESERVE or MEM_FREE.
    pub state: u32,
    /// MEM_MAPPED, MEM_PRIVATE or MEM_IMAGE (0 for free memory).
    pub kind: u32,
    pub protect: u32,
}

/// The region holding `a`, when the host answers. On Unix the protection overlay callback
/// runs under the host mapping lock and must only read lock-free state without re-entering VM.
#[inline]
pub fn query(a: u64, #[cfg(unix)] protection_span: impl FnOnce(u64, u64) -> (u64, bool)) -> Option<Region> {
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { VirtualQuery(a as _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>(), #[cfg(unix)] protection_span) } == 0 {
        return None;
    }
    Some(Region { allocation: m.AllocationBase as u64, base: m.BaseAddress as u64, size: m.RegionSize as u64, state: m.State, kind: m.Type, protect: m.Protect })
}

/// Splits the view [base, end) at `at` into two views that unmap separately, in place (no
/// window without a mapping). Linux only; false when it cannot.
#[cfg(unix)]
pub fn split_view(base: u64, at: u64, end: u64) -> bool {
    crate::os::split_section_view(base as usize, at as usize, end as usize)
}

/// Whether every page of [a, a+len) is committed and readable now (operating
/// system query; takes none of our locks).
pub fn os_readable(a: u64, len: u64, query: impl Fn(u64) -> Option<Region>, hosted_armed: impl Fn(u64) -> bool) -> bool {
    use crate::os::Win32::System::Memory::{MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        let Some(mbi) = query(p as u64) else {
            return false;
        };
        if mbi.state != MEM_COMMIT || mbi.protect == 0 || mbi.protect & PAGE_GUARD != 0 {
            return false;
        }
        let next = mbi.base + mbi.size;
        if next <= p {
            return false;
        }
        // (No-access pages armed through the host read as readable: an
        // access is answered there, or waits for the page's words when it is
        // held: `hosted::hold`.)
        if mbi.protect & PAGE_NOACCESS != 0 && !(p & !4095..next.min(end)).step_by(4096).all(|page| hosted_armed(page)) {
            return false;
        }
        p = next;
    }
    true
}

/// The operating system's regions over [a, a+len): one clause each
/// (state, protection, type), at most `max` (diagnostics of failed imports).
pub fn os_regions(a: u64, len: u64, max: usize, query: impl Fn(u64) -> Option<Region>) -> String {
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    let mut out = Vec::new();
    while p < end && out.len() < max {
        let Some(mbi) = query(p as u64) else {
            out.push(format!("{p:#x}: query failed"));
            break;
        };
        let next = (mbi.base + mbi.size).min(end);
        let state = match mbi.state {
            0x1000 => "commit",
            0x2000 => "reserve",
            0x10000 => "free",
            _ => "?",
        };
        let ty = match mbi.kind {
            0x20000 => "private",
            0x40000 => "mapped",
            0x1000000 => "image",
            _ => "-",
        };
        out.push(format!("{p:#x}+{:#x} {state} prot {:#x} {ty}", next - p, mbi.protect));
        if next <= p {
            break;
        }
        p = next;
    }
    out.join(", ")
}
