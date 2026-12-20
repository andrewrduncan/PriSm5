//! Runtime compatibility facade for the platform's host memory emulation.
//! These three hooks leave write-watch/fault handling and physical-memory ownership in runtime
//! until the corresponding M3 guest memory move.

#![allow(non_snake_case)]
pub use ::platform::os::*;

use std::ffi::c_void;

pub unsafe fn VirtualAlloc(address: *const c_void, size: usize, flags: u32, protection: u32) -> *mut c_void {
    unsafe { ::platform::os::VirtualAlloc(address, size, flags, protection, || crate::platform::signals::ensure_installed().is_ok()) }
}

pub unsafe fn VirtualAlloc2(process: HANDLE, address: *const c_void, size: usize, flags: u32, protection: u32, params: *const c_void, count: u32) -> *mut c_void {
    unsafe { ::platform::os::VirtualAlloc2(process, address, size, flags, protection, params, count, || crate::platform::signals::ensure_installed().is_ok()) }
}

pub unsafe fn VirtualQuery(address: *const c_void, out: *mut MEMORY_BASIC_INFORMATION, size: usize) -> usize {
    unsafe { ::platform::os::VirtualQuery(address, out, size, crate::gpu::resident::linux_protection_span) }
}

pub fn section_pieces(a: usize, n: usize) -> Option<Vec<SectionPiece>> {
    if let Some((fd, off)) = crate::sections::dmem_view_piece(a as u64, n as u64) {
        return Some(vec![SectionPiece { fd, off, len: n as u64 }]);
    }
    ::platform::os::section_pieces(a, n)
}

#[allow(non_snake_case)]
pub mod Win32 {
    pub use ::platform::os::Win32::*;
    pub mod System {
        pub use ::platform::os::Win32::System::*;
        pub mod Memory {
            pub use ::platform::os::Win32::System::Memory::*;
            pub use super::super::super::{VirtualAlloc, VirtualAlloc2, VirtualQuery};
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::vm::PAGE;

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
}
