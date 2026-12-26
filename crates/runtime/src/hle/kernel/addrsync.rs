//! sceKernelSyncOnAddressWait{8,16,32,64} / sceKernelSyncOnAddressWake: a futex-like wait on a
//! guest word (libc's atomic wait, as Gran Turismo 7's libc.prx uses it).
//!
//! Wait: returns at once when the word no longer holds `expected`; else sleeps until a Wake on
//! the same address, or the timeout. Without a timeout it also returns after a bounded sleep
//! (`SPURIOUS`): such callers loop on the value, so a spurious return is allowed, and it keeps a
//! store that comes without a Wake (or an argument layout we read wrong) from hanging a thread.
//! Argument layout is inferred (addr, expected, timeout pointer in microseconds or null); the
//! first call of each entry is logged with all its arguments to confirm it.

use super::errno::*;
use super::sce;
use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::time::{Duration, Instant};

const BUCKETS: usize = 64;
const SPURIOUS: Duration = Duration::from_millis(50);

struct Bucket {
    /// Bumped by every Wake that hashes here: a waiter leaves when it changes.
    epoch: Mutex<u64>,
    cv: Condvar,
}

static TABLE: [Bucket; BUCKETS] = [const { Bucket { epoch: Mutex::new(0), cv: Condvar::new() } }; BUCKETS];

fn bucket(addr: u64) -> &'static Bucket {
    // Key on the aligned 8-byte word, so waits of any size on one word meet the same wakes.
    let k = (addr >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    &TABLE[(k >> 58) as usize % BUCKETS]
}

fn first_call(key: &'static str, text: impl FnOnce() -> String) {
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock();
    if !s.contains(&key) {
        s.push(key);
        crate::info!("addrsync: first {key}: {}", text());
    }
}

unsafe fn load(addr: u64, size: u32) -> u64 {
    unsafe {
        match size {
            1 => std::ptr::read_volatile(::platform::guestspace::host(addr as u64) as *const u8) as u64,
            2 => std::ptr::read_volatile(::platform::guestspace::host(addr as u64) as *const u16) as u64,
            4 => std::ptr::read_volatile(::platform::guestspace::host(addr as u64) as *const u32) as u64,
            _ => std::ptr::read_volatile(::platform::guestspace::host(addr as u64) as *const u64),
        }
    }
}

fn mask(size: u32) -> u64 {
    if size >= 8 { u64::MAX } else { (1u64 << (size * 8)) - 1 }
}

unsafe fn wait(addr: u64, expected: u64, timeout: *mut u32, size: u32) -> i32 {
    if addr == 0 || addr % size as u64 != 0 {
        return sce(EINVAL);
    }
    let expected = expected & mask(size);
    let start = Instant::now();
    let deadline = if timeout.is_null() { None } else { Some(start + Duration::from_micros(unsafe { *timeout } as u64)) };
    let b = bucket(addr);
    let mut g = b.epoch.lock();
    // The value check under the bucket lock: a Wake after a store takes this lock, so it cannot
    // fall between the check and the sleep.
    if unsafe { load(addr, size) } != expected {
        return 0;
    }
    let seen = *g;
    let _w = crate::thread::waiting("sync on address", addr, None);
    let cap = deadline.unwrap_or(start + SPURIOUS);
    let mut timed_out = false;
    while *g == seen {
        if crate::hle::kernel::guest_exception::wait_until(&b.cv, &mut g, Some(cap)) {
            timed_out = true;
            break;
        }
    }
    drop(g);
    if !timeout.is_null() {
        let el = start.elapsed().as_micros().min(u32::MAX as u128) as u32;
        unsafe { *timeout = (*timeout).saturating_sub(el) };
        if timed_out && unsafe { load(addr, size) } == expected {
            return sce(ETIMEDOUT);
        }
    }
    0
}

fn wake(addr: u64) -> i32 {
    if addr == 0 {
        return sce(EINVAL);
    }
    let b = bucket(addr);
    *b.epoch.lock() += 1;
    // Other addresses share the bucket: they recheck their value and their spurious return is allowed.
    b.cv.notify_all();
    0
}

sysv! {
    fn sceKernelSyncOnAddressWait8(addr: u64, expected: u64, timeout: *mut u32, a3: u64) -> i32 {
        first_call("Wait8", || format!("{addr:#x} {expected:#x} {timeout:p} {a3:#x}"));
        wait(addr, expected, timeout, 1)
    }
    fn sceKernelSyncOnAddressWait16(addr: u64, expected: u64, timeout: *mut u32, a3: u64) -> i32 {
        first_call("Wait16", || format!("{addr:#x} {expected:#x} {timeout:p} {a3:#x}"));
        wait(addr, expected, timeout, 2)
    }
    fn sceKernelSyncOnAddressWait32(addr: u64, expected: u64, timeout: *mut u32, a3: u64) -> i32 {
        first_call("Wait32", || format!("{addr:#x} {expected:#x} {timeout:p} {a3:#x}"));
        wait(addr, expected, timeout, 4)
    }
    fn sceKernelSyncOnAddressWait64(addr: u64, expected: u64, timeout: *mut u32, a3: u64) -> i32 {
        first_call("Wait64", || format!("{addr:#x} {expected:#x} {timeout:p} {a3:#x}"));
        wait(addr, expected, timeout, 8)
    }
    /// The word's size is not in the name. The caller read (libc.prx's call_once, 2K27) loads 64
    /// bits, passes the value 1 for them, no timeout, and looks at the word again after it.
    fn sceKernelSyncOnAddressWait(addr: u64, expected: u64, timeout: *mut u32, a3: u64) -> i32 {
        first_call("Wait", || format!("{addr:#x} {expected:#x} {timeout:p} {a3:#x}"));
        wait(addr, expected, timeout, 8)
    }
    fn sceKernelSyncOnAddressWake(addr: u64, a1: u64, a2: u64) -> i32 {
        first_call("Wake", || format!("{addr:#x} {a1:#x} {a2:#x}"));
        wake(addr)
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelSyncOnAddressWait8, sceKernelSyncOnAddressWait16, sceKernelSyncOnAddressWait32,
        sceKernelSyncOnAddressWait64, sceKernelSyncOnAddressWait, sceKernelSyncOnAddressWake,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn returns_when_value_differs() {
        let w = AtomicU64::new(5);
        assert_eq!(unsafe { wait(w.as_ptr() as u64, 4, std::ptr::null_mut(), 8) }, 0);
    }

    #[test]
    fn times_out_with_timeout() {
        let w = AtomicU64::new(5);
        let mut t: u32 = 2000;
        assert_eq!(unsafe { wait(w.as_ptr() as u64, 5, &mut t, 8) }, sce(ETIMEDOUT));
        assert_eq!(t, 0);
    }

    #[test]
    fn wake_releases_waiter() {
        static W: AtomicU64 = AtomicU64::new(1);
        let addr = W.as_ptr() as u64;
        let h = std::thread::spawn(move || {
            let mut t: u32 = 5_000_000;
            let r = unsafe { wait(addr, 1, &mut t, 8) };
            (r, t)
        });
        std::thread::sleep(Duration::from_millis(20));
        W.store(2, Ordering::SeqCst);
        wake(addr);
        let (r, t) = h.join().unwrap();
        assert_eq!(r, 0);
        assert!(t > 1_000_000, "left by the wake, not the timeout");
    }

    #[test]
    fn narrow_compare_uses_low_bytes() {
        let w = AtomicU64::new(0x1234_00ff);
        let mut t: u32 = 1000;
        // 8-bit wait: the byte is 0xff, expected 0x1ff masked to 0xff -> it waits (times out).
        assert_eq!(unsafe { wait(w.as_ptr() as u64, 0x1ff, &mut t, 1) }, sce(ETIMEDOUT));
    }
}
