//! Host address waits used by GPU queues and workers. A wake can mean that a
//! submitted GPU promise is available even before the guest word changes;
//! the caller always rechecks its condition.
use core::ffi::c_void;
use crate::os::Win32::System::Threading;

pub use Threading::INFINITE;

/// Wait for an address to differ from the caller's snapshot, to be woken, or
/// for the timeout. Both pointers must remain valid for `size` bytes.
#[inline]
pub unsafe fn wait(address: *const c_void, compare: *const c_void, size: usize, ms: u32) -> bool {
    unsafe { Threading::WaitOnAddress(address, compare, size, ms) != 0 }
}

/// Wake the waiters on this address. Their condition and the storage it
/// refers to are managed by the caller.
#[inline]
pub unsafe fn wake_all(address: *const c_void) {
    unsafe { Threading::WakeByAddressAll(address) };
}
