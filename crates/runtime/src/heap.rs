//! The host heap: mimalloc, or the Windows process heap with
//! `DS_ALLOC=system` (decided once, at the process's first allocation).
//!
//! The command processors allocate and free many small blocks per draw
//! (prepared stages, binding lists): with the Windows heap ~19% of the
//! graphics command processor's busy samples and ~23% of the parallel
//! workers' were in RtlAllocateHeap/RtlFreeHeap (profile run
//! 20261011-211613).
//!
//! mimalloc places its segments at hint addresses between 2 and 6 TiB on
//! 64-bit Windows, inside the guest address range (`mem::GUEST_BASE` ..
//! `GUEST_END`), which must be reserved in one piece. `main` reserves it
//! before it allocates anything (nothing is allocated before `main`); should
//! an allocation ever come first, it reserves the range itself.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering};

pub struct HostAlloc;

unsafe extern "C" {
    /// mimalloc's own: its free pages given back to Windows (`force`: all of them now).
    fn mi_collect(force: bool);
}

/// The heap's free pages given back to Windows (the commit guard, `exec::maybe_evict_pipes`): with
/// mimalloc, its collection; Windows' heap keeps its own.
pub fn give_back() {
    #[cfg(target_os = "linux")]
    let mi = linux::on();
    #[cfg(not(target_os = "linux"))]
    let mi = MODE.load(Ordering::Acquire) == MIMALLOC;
    if mi {
        unsafe { mi_collect(true) };
    }
}

/// The bytes the heap gave for the live block at `p`, of which `size` were asked for (`heapsites`):
/// mimalloc's block; with another heap what was asked for.
pub fn given(p: *mut u8, size: usize) -> usize {
    #[cfg(windows)]
    if MODE.load(Ordering::Acquire) == MIMALLOC {
        unsafe extern "C" {
            fn mi_usable_size(p: *const u8) -> usize;
        }
        return unsafe { mi_usable_size(p) };
    }
    let _ = p;
    size
}

/// Whether `[lo, hi)` holds one of mimalloc's pages in use (`heapsites`: the allocation around it
/// is then the heap's; its own count of what it has committed runs away from Windows' in GTA VI:
/// 7.1 GiB said, with two of its 1 GiB areas there).
#[cfg(windows)]
pub fn has_page(lo: u64, hi: u64) -> bool {
    unsafe extern "C" {
        fn mi_is_in_heap_region(p: *const u8) -> bool;
    }
    // (Its smallest page is 64 KiB, and starts on such a border.)
    MODE.load(Ordering::Acquire) == MIMALLOC && (lo..hi).step_by(64 << 10).any(|a| unsafe { mi_is_in_heap_region(a as *const u8) })
}

const UNDECIDED: u8 = 0;
const MIMALLOC: u8 = 1;
const SYSTEM: u8 = 2;
const DECIDING: u8 = 3;

static MODE: AtomicU8 = AtomicU8::new(UNDECIDED);

#[inline]
fn mode() -> u8 {
    let m = MODE.load(Ordering::Acquire);
    if m == MIMALLOC || m == SYSTEM {
        return m;
    }
    decide()
}

#[cold]
fn decide() -> u8 {
    if MODE.compare_exchange(UNDECIDED, DECIDING, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        crate::mem::reserve_guest_range_early();
        // (Without the guest range the start ends at status 10 (`main`): Windows' heap then, so
        // mimalloc's segments, hinted into 2-6 TiB, do not appear in the report as the holder.
        // Should main's later attempt succeed, the session runs on it: `name` says so in the
        // log's first line.)
        let for_range = !crate::mem::guest_range_reserved();
        if for_range {
            SYSTEM_FOR_RANGE.store(true, Ordering::Relaxed);
        }
        let m = if env_is_system() || for_range { SYSTEM } else { MIMALLOC };
        #[cfg(windows)]
        if m == MIMALLOC && !crate::mem::env_is("DS_HEAP_ON_DEMAND", "0") {
            commit_on_demand();
        }
        MODE.store(m, Ordering::Release);
        return m;
    }
    loop {
        let m = MODE.load(Ordering::Acquire);
        if m == MIMALLOC || m == SYSTEM {
            return m;
        }
        std::hint::spin_loop();
    }
}

/// mimalloc commits its pages piece by piece as blocks are taken from them; set before its first
/// allocation. `DS_HEAP_ON_DEMAND=0`: each whole, as it does by itself (64 KiB, 512 KiB or 4 MiB, one
/// or more for every block size of every thread). Measured 2026-12-31 in a large game: 4.2 GiB of
/// Windows' commit instead of 6.9 for 2.5 GiB in live blocks. The price: a block freed and taken
/// anew costs about 8 ns more (70.8 to 78.6 with 16 threads, slower in 9 of 10 pairs); a frame of
/// that game showed no loss (slower in 5 of 12 pairs of 8 s).
#[cfg(windows)]
fn commit_on_demand() {
    unsafe extern "C" {
        fn mi_option_set(option: i32, value: std::ffi::c_long);
    }
    /// `mi_option_page_commit_on_demand` (mimalloc v3's `mi_option_t`).
    const PAGE_COMMIT_ON_DEMAND: i32 = 40;
    unsafe { mi_option_set(PAGE_COMMIT_ON_DEMAND, 1) };
    ON_DEMAND.store(true, Ordering::Relaxed);
}

/// mimalloc commits its pages as they are used (`commit_on_demand`).
static ON_DEMAND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `DS_ALLOC=system` (read without allocating).
fn env_is_system() -> bool {
    crate::mem::env_is("DS_ALLOC", "system")
}

/// Windows' heap was chosen because the guest range was not reserved at the first allocation.
static SYSTEM_FOR_RANGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Which heap is in use (status line).
pub fn name() -> &'static str {
    match MODE.load(Ordering::Acquire) {
        SYSTEM if SYSTEM_FOR_RANGE.load(Ordering::Relaxed) => "Windows heap (the guest range was held at the first allocation, reserved later: slower)",
        SYSTEM => "Windows heap (DS_ALLOC=system)",
        _ if ON_DEMAND.load(Ordering::Relaxed) => "mimalloc (its pages committed as used; DS_HEAP_ON_DEMAND=0: whole)",
        _ => "mimalloc",
    }
}

unsafe impl GlobalAlloc for HostAlloc {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            if mode() == SYSTEM {
                System.alloc(l)
            } else {
                mimalloc::MiMalloc.alloc(l)
            }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe {
            if mode() == SYSTEM {
                System.alloc_zeroed(l)
            } else {
                mimalloc::MiMalloc.alloc_zeroed(l)
            }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            if mode() == SYSTEM {
                System.dealloc(p, l)
            } else {
                mimalloc::MiMalloc.dealloc(p, l)
            }
        }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        unsafe {
            if mode() == SYSTEM {
                System.realloc(p, l, n)
            } else {
                mimalloc::MiMalloc.realloc(p, l, n)
            }
        }
    }
}

/// The Linux heap: glibc's (through `System`) unless `DS_ALLOC=mimalloc`, and then mimalloc only
/// from the guest range's reservation on (`start_after_reserve`): mimalloc hints its segments into
/// 2-6 TiB on Linux too, inside the guest range, and reserving the range here at the first
/// allocation is not possible (its environment reads and mapping shims allocate). Blocks glibc
/// gave before go back to glibc (`mi_is_in_heap_region`, exact: mimalloc's arenas and segment map).
///
/// GTA VI, the rig's CPU samples of 2026-12-19: 6.9 % of the graphics command processor's and
/// 5.4-5.6 % of its parallel workers' samples in glibc's allocator, most in its slow paths (blocks
/// past the per-thread cache); the Windows build went to mimalloc for the same.
#[cfg(target_os = "linux")]
pub mod linux {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicBool, Ordering};

    static ON: AtomicBool = AtomicBool::new(false);

    unsafe extern "C" {
        fn mi_is_in_heap_region(p: *const u8) -> bool;
        fn mi_option_set(option: i32, value: std::ffi::c_long);
        fn mi_manage_os_memory(start: *mut u8, size: usize, is_committed: bool, is_large: bool, is_zero: bool, numa_node: i32) -> bool;
    }

    /// `mi_option_disallow_os_alloc` (mimalloc v2's `mi_option_t`; libmimalloc-sys's
    /// `mi_option_limit_os_alloc`).
    const MI_OPTION_DISALLOW_OS_ALLOC: i32 = 17;
    /// The address space mimalloc's one arena takes (reserved only: committed as used).
    const ARENA_BYTES: usize = 256 << 30;

    /// Called once the guest range is reserved (`mem::reserve_guest_range`): mimalloc from now on
    /// with `DS_ALLOC=mimalloc`, in one arena of its own the kernel placed outside the guest range,
    /// and no other memory from the system (the review's GH-35: its own reservations are hinted
    /// into 2-6 TiB, and a hole the guest's mappings leave there later would take one, which the
    /// guest's fixed mappings then overwrite). glibc's when that arena cannot be made.
    pub fn start_after_reserve() {
        if std::env::var("DS_ALLOC").as_deref() != Ok("mimalloc") || !crate::mem::guest_range_reserved() {
            return;
        }
        let p = unsafe { libc::mmap(std::ptr::null_mut(), ARENA_BYTES, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        if p == libc::MAP_FAILED {
            crate::warn!("host heap: no address space for mimalloc's arena; glibc's stays");
            return;
        }
        let a = p as u64;
        if a < crate::mem::GUEST_END && a + ARENA_BYTES as u64 > crate::mem::GUEST_BASE {
            unsafe { libc::munmap(p, ARENA_BYTES) };
            crate::warn!("host heap: mimalloc's arena would be inside the guest range ({a:#x}); glibc's stays");
            return;
        }
        unsafe { mi_option_set(MI_OPTION_DISALLOW_OS_ALLOC, 1) };
        if !unsafe { mi_manage_os_memory(::platform::guestspace::host(p as u64) as *mut u8, ARENA_BYTES, false, false, true, -1) } {
            crate::warn!("host heap: mimalloc refused its arena; glibc's stays");
            return;
        }
        ARENA_AT.store(a, Ordering::Relaxed);
        ON.store(true, Ordering::Release);
    }

    static ARENA_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// MI_OPTION_DISALLOW_OS_ALLOC is a number of mimalloc's option enum (the crate's name for it
    /// needs a feature whose dependency the locked build does not have): this mimalloc must refuse
    /// a block when it is set and no arena was given (any other option set leaves the block to the
    /// system). mimalloc is not this test process's heap, and no other test uses it.
    #[test]
    fn mimallocs_option_17_disallows_system_memory() {
        unsafe extern "C" {
            fn mi_malloc(size: usize) -> *mut u8;
        }
        unsafe { mi_option_set(MI_OPTION_DISALLOW_OS_ALLOC, 1) };
        let p = unsafe { mi_malloc(64) };
        assert!(p.is_null(), "mimalloc gave a block from the system with option {MI_OPTION_DISALLOW_OS_ALLOC} set: it is not disallow_os_alloc in this version");
    }

    /// Whether mimalloc takes new blocks.
    pub fn on() -> bool {
        ON.load(Ordering::Acquire)
    }

    /// Which heap is in use (log).
    pub fn name() -> String {
        if on() {
            format!("mimalloc (DS_ALLOC=mimalloc; its arena {:#x}+{} GiB, no other system memory; glibc's before the guest range was reserved)", ARENA_AT.load(Ordering::Relaxed), ARENA_BYTES >> 30)
        } else {
            "glibc".into()
        }
    }

    #[inline]
    pub unsafe fn alloc(l: Layout) -> *mut u8 {
        unsafe { if on() { mimalloc::MiMalloc.alloc(l) } else { System.alloc(l) } }
    }

    #[inline]
    pub unsafe fn alloc_zeroed(l: Layout) -> *mut u8 {
        unsafe { if on() { mimalloc::MiMalloc.alloc_zeroed(l) } else { System.alloc_zeroed(l) } }
    }

    #[inline]
    pub unsafe fn dealloc(p: *mut u8, l: Layout) {
        unsafe {
            if on() && mi_is_in_heap_region(p) {
                mimalloc::MiMalloc.dealloc(p, l)
            } else {
                System.dealloc(p, l)
            }
        }
    }

    /// (A block glibc gave stays glibc's.)
    #[inline]
    pub unsafe fn realloc(p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        unsafe {
            if on() && mi_is_in_heap_region(p) {
                mimalloc::MiMalloc.realloc(p, l, n)
            } else {
                System.realloc(p, l, n)
            }
        }
    }
}
