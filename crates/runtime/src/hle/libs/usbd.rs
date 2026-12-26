//! libSceUsbd (libusb-like): no USB devices are attached. Init succeeds, the device list is
//! empty (the console's: each attached device), event handling waits out its timeout (wheel libraries poll it in a loop), and
//! every per-device call answers that there is no such device.

use crate::hle::Registry;
use crate::{reg, sysv};
use std::time::Duration;

const ERROR_INVALID_ARG: i32 = 0x8024_0002u32 as i32;
const ERROR_NO_DEVICE: i32 = 0x8024_0004u32 as i32;

/// The empty device list handed out (its terminating null only); never freed.
static EMPTY_LIST: [u64; 1] = [0];

sysv! {
    fn sceUsbdInit() -> i32 {
        crate::info!("libSceUsbd: initialized (no USB devices attached)");
        0
    }
    fn sceUsbdExit() {}
    /// The number of devices (0), the list a null-terminated array of device pointers.
    fn sceUsbdGetDeviceList(list: *mut u64) -> i64 {
        if list.is_null() { return ERROR_INVALID_ARG as i64; }
        *list = EMPTY_LIST.as_ptr() as u64;
        0
    }
    fn sceUsbdFreeDeviceList(list: u64, unref: i32) {}
    /// Waits out the timeout (struct timeval {sec, usec}; at most 1 s, 10 ms when none): no
    /// device raises an event.
    fn sceUsbdHandleEventsTimeout(tv: *const i64) -> i32 {
        let d = if tv.is_null() {
            Duration::from_millis(10)
        } else {
            let (s, us) = (*tv, *tv.add(1));
            Duration::from_micros((s.clamp(0, 1) as u64) * 1_000_000 + us.clamp(0, 999_999) as u64).min(Duration::from_secs(1))
        };
        std::thread::sleep(d);
        0
    }
    fn sceUsbdOpen(dev: u64, handle: *mut u64) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdClose(handle: u64) {}
    fn sceUsbdClaimInterface(handle: u64, iface: i32) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdReleaseInterface(handle: u64, iface: i32) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdResetDevice(handle: u64) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdKernelDriverActive(handle: u64, iface: i32) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdAttachKernelDriver(handle: u64, iface: i32) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdGetDeviceDescriptor(dev: u64, out: u64) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdGetConfigDescriptor(dev: u64, index: u8, out: u64) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdFreeConfigDescriptor(cfg: u64) {}
    fn sceUsbdGetDeviceAddress(dev: u64) -> i32 { 0 }
    fn sceUsbdGetBusNumber(dev: u64) -> i32 { 0 }
    /// Transfers: the console gives a transfer's address; none (0) here, as there is no device for one.
    fn sceUsbdAllocTransfer(iso: i32) -> u64 { 0 }
    fn sceUsbdFreeTransfer(t: u64) {}
    fn sceUsbdSubmitTransfer(t: u64) -> i32 { ERROR_NO_DEVICE }
    fn sceUsbdFillInterruptTransfer(t: u64, handle: u64, ep: u8, buf: u64, len: i32, cb: u64, user: u64, timeout: u32) {}
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceUsbd", [
        sceUsbdInit, sceUsbdExit, sceUsbdGetDeviceList, sceUsbdFreeDeviceList, sceUsbdHandleEventsTimeout,
        sceUsbdOpen, sceUsbdClose, sceUsbdClaimInterface, sceUsbdReleaseInterface, sceUsbdResetDevice,
        sceUsbdKernelDriverActive, sceUsbdAttachKernelDriver, sceUsbdGetDeviceDescriptor, sceUsbdGetConfigDescriptor,
        sceUsbdFreeConfigDescriptor, sceUsbdGetDeviceAddress, sceUsbdGetBusNumber, sceUsbdAllocTransfer,
        sceUsbdFreeTransfer, sceUsbdSubmitTransfer, sceUsbdFillInterruptTransfer,
    ]);
}
