//! Guest address relocation: guest addresses the host cannot give, served elsewhere.
//!
//! A title may map memory at fixed addresses and use them directly. It ignores the address the
//! map call returns, and derives pointers from the fixed base: Resident Evil Requiem's allocator
//! maps at 128 GiB and packs addresses into bit fields. Where the host holds such an address
//! for itself, the guest's memory there must live at another host address while the guest goes
//! on using its own. Native Apple silicon macOS keeps [63, 448) GiB of every process to itself;
//! its shared library cache and allocator hold more below it.
//!
//! Nothing here is a fixed host address. At start-up [`init`] looks for free host address space
//! for a *base view* of the whole guest range: guest address `a` can live at host `a + base`.
//! The base is the smallest power of two at or above the guest range's end whose view the host
//! leaves free. The guest range is cut into windows of [`WINDOW`] bytes. A window whose own
//! addresses the host holds is *relocated* when the title first maps there ([`relocate`]); its
//! memory then lives only in the base view. Every other window keeps host address = guest
//! address, as before.
//!
//! [`host`] gives a guest address's host address (one table load).
//! - The memory manager's host calls go through it, so their bookkeeping stays in guest
//!   addresses.
//! - Translated code reaches relocated windows through a fault: the first access an instruction
//!   makes there is patched to look the table up (`recomp::rt`). Code that never touches a
//!   relocated window pays nothing.
//! - Host code given a guest pointer (HLE, GPU) converts it with `host`.
//!
//! Hosts where guest addresses are always host ones (x86-64 running the title's code natively:
//! Linux, Windows) never call [`init`]: the table stays null and `host` is the identity.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

/// A window's size as a power of two: the smallest window the memory manager uses (its mixed
/// range's, `mem::MIXED_MIN_SHIFT`), so a window it leaves out is whole windows here.
pub const WINDOW_SHIFT: u32 = 21;
pub const WINDOW: u64 = 1 << WINDOW_SHIFT;
/// Bits of a host address (user space on every host this runs on).
pub const ADDRESS_BITS: u32 = 47;
/// The table's entries: one byte per window of the whole address space (64 MiB of address
/// space for the table, pages backed only where a window was relocated).
pub const ENTRIES: u64 = 1 << (ADDRESS_BITS - WINDOW_SHIFT);

/// The table (0: relocation off, every address is the host's).
static TABLE: AtomicU64 = AtomicU64::new(0);
/// log2 of the base: entry 1 adds `1 << BASE_SHIFT`.
static BASE_SHIFT: AtomicU8 = AtomicU8::new(0);
/// Windows relocated so far.
static RELOCATED: AtomicU64 = AtomicU64::new(0);

/// The table's address, for code that looks it up itself (0: relocation off). Entry
/// `(a >> WINDOW_SHIFT) & (ENTRIES - 1)` is 1 when `a`'s window is relocated.
#[inline]
pub fn table() -> u64 {
    TABLE.load(Relaxed)
}

/// log2 of the base (valid once [`table`] is non-zero).
#[inline]
pub fn base_shift() -> u32 {
    BASE_SHIFT.load(Relaxed) as u32
}

/// The base: a relocated window's memory is at its guest address plus this (0: off).
#[inline]
pub fn base() -> u64 {
    if table() == 0 { 0 } else { 1 << base_shift() }
}

/// The host address of guest address `a`.
#[inline]
pub fn host(a: u64) -> u64 {
    let t = table();
    if t == 0 || a >> ADDRESS_BITS != 0 {
        return a;
    }
    let e = unsafe { *((t + (a >> WINDOW_SHIFT)) as *const u8) } as u64;
    a + (e << base_shift())
}

/// Whether guest address `a` lies in a relocated window.
#[inline]
pub fn relocated(a: u64) -> bool {
    host(a) != a
}

/// The guest address of host address `h` if `h` is in the base view of a relocated window.
pub fn guest_of(h: u64) -> Option<u64> {
    let b = base();
    if b == 0 || h < b {
        return None;
    }
    let g = h - b;
    relocated(g).then_some(g)
}

/// How many windows have been relocated.
pub fn relocated_windows() -> u64 {
    RELOCATED.load(Relaxed)
}

/// What [`init`] chose: the base, the guest range's view, the table.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub base: u64,
    pub view: (u64, u64),
    pub table: u64,
}

/// Turns relocation on for the guest range `[lo, hi)`: finds a base whose view of the range
/// the host leaves free, reserves that view (inaccessible) and the table (below the view). Once, before any
/// guest memory is mapped. Errors leave relocation off. Allocates nothing (it runs before the
/// heap is chosen).
#[cfg(unix)]
pub fn init(lo: u64, hi: u64) -> Result<Layout, &'static str> {
    if table() != 0 {
        return Ok(Layout { base: base(), view: (lo + base(), hi + base()), table: table() });
    }
    // (The table goes below the view, in the base's own room for guest addresses under `lo`,
    // which no title has: never where the guest range is about to be reserved.)
    assert!(ENTRIES <= lo, "the relocation table fits below the guest range's view");
    // (On macOS first where the alias slots leave room for it, whichever of the two is reserved
    // first; elsewhere they leave none there.)
    let least = 64 - (hi - 1).leading_zeros();
    let gap = crate::sections::RELOCATED_VIEW.trailing_zeros();
    for shift in std::iter::once(gap).filter(|&s| cfg!(target_os = "macos") && s >= least).chain(least..ADDRESS_BITS) {
        let b = 1u64 << shift;
        if hi + b > 1 << ADDRESS_BITS {
            break;
        }
        if reserve_at(b, hi as usize) {
            let t = b;
            if unsafe { libc::mprotect(t as *mut _, ENTRIES as usize, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
                unsafe { libc::munmap(b as *mut _, hi as usize) };
                return Err("the relocation table could not be made writable");
            }
            BASE_SHIFT.store(shift as u8, Relaxed);
            TABLE.store(t, Relaxed);
            return Ok(Layout { base: b, view: (lo + b, hi + b), table: t });
        }
    }
    Err("no free host range for a view of the guest range")
}

/// Makes the windows of guest `[a, a + n)` relocated (whole windows): their base view's
/// addresses are given up by the view's reservation, for the caller to map there. False, nothing
/// changed: relocation is off, or the range is outside the view.
#[cfg(unix)]
pub fn relocate(a: u64, n: u64) -> bool {
    let t = table();
    if t == 0 || n == 0 {
        return false;
    }
    let (s, e) = (a & !(WINDOW - 1), (a + n).next_multiple_of(WINDOW));
    let b = base();
    for w in (s..e).step_by(WINDOW as usize) {
        let slot = (t + (w >> WINDOW_SHIFT)) as *mut u8;
        if unsafe { *slot } != 0 {
            continue;
        }
        // (The view's reservation gives the window up: the memory manager reserves it again
        // as its own, at the guest address's host address.)
        unsafe { libc::munmap((w + b) as *mut _, WINDOW as usize) };
        unsafe { std::ptr::write_volatile(slot, 1) };
        RELOCATED.fetch_add(1, Relaxed);
    }
    true
}

/// Reserves exactly `[at, at + n)`, inaccessible, if nothing holds any of it.
#[cfg(unix)]
fn reserve_at(at: u64, n: usize) -> bool {
    let p = unsafe { libc::mmap(at as *mut _, n, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
    if p == libc::MAP_FAILED {
        return false;
    }
    if p as u64 != at {
        unsafe { libc::munmap(p, n) };
        return false;
    }
    true
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn identity_until_relocated_then_in_the_base_view() {
        // (A range of its own, high: the test process's other memory is elsewhere.)
        let (lo, hi) = (0x300_0000_0000u64, 0x300_4000_0000u64);
        let l = init(lo, hi).expect("a base");
        assert!(l.base >= hi && l.base.is_power_of_two());
        let a = lo + 3 * WINDOW + 0x1234;
        assert_eq!(host(a), a);
        assert!(relocate(a, 1));
        assert_eq!(host(a), a + l.base);
        assert_eq!(guest_of(a + l.base), Some(a));
        // Its neighbours keep their own addresses.
        assert_eq!(host(lo + 2 * WINDOW), lo + 2 * WINDOW);
        assert_eq!(host(lo + 4 * WINDOW), lo + 4 * WINDOW);
        // The view's window was given up: it can be mapped as the memory manager would.
        let w = (lo + 3 * WINDOW + l.base) as *mut libc::c_void;
        let p = unsafe { libc::mmap(w, WINDOW as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_eq!(p, w);
        unsafe { *(host(a) as *mut u32) = 7 };
        assert_eq!(unsafe { *(host(a) as *const u32) }, 7);
        // Addresses beyond the host's never index the table.
        assert_eq!(host(1 << 50), 1 << 50);
    }
}
