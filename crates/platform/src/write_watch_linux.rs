//! Linux userfaultfd async write protection and PAGEMAP_SCAN primitives.
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

const PAGE: u64 = 4096;
const WRITTEN: u64 = 2;
const FEATURES: u64 = (1 << 12) | (1 << 13) | (1 << 15); // shmem WP, unpopulated, async
const fn ioc(dir: u64, ty: u64, nr: u64, size: usize) -> libc::c_ulong {
    ((dir << 30) | ((size as u64) << 16) | (ty << 8) | nr) as libc::c_ulong
}
#[repr(C)]
#[derive(Default)]
struct Api { api: u64, features: u64, ioctls: u64 }
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Range { start: u64, len: u64 }
#[repr(C)]
#[derive(Default)]
struct Register { range: Range, mode: u64, ioctls: u64 }
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct PageRegion { start: u64, end: u64, categories: u64 }
#[repr(C)]
#[derive(Default)]
struct Scan {
    size: u64, flags: u64, start: u64, end: u64, walk_end: u64, vec: u64,
    vec_len: u64, max_pages: u64, category_inverted: u64, category_mask: u64,
    category_anyof_mask: u64, return_mask: u64,
}
const API: libc::c_ulong = ioc(3, 0xaa, 0x3f, size_of::<Api>());
const REGISTER: libc::c_ulong = ioc(3, 0xaa, 0, size_of::<Register>());
const UNREGISTER: libc::c_ulong = ioc(2, 0xaa, 1, size_of::<Range>());
const SCAN: libc::c_ulong = ioc(3, b'f' as u64, 16, size_of::<Scan>());
fn error(op: &str) -> String { format!("{op}: {}", std::io::Error::last_os_error()) }

/// The kernel descriptors remain live for all registrations and scans.
pub struct AsyncWriteWatch {
    uffd: OwnedFd,
    pagemap: std::fs::File,
}

impl AsyncWriteWatch {
    pub fn new() -> Result<Self, String> {
        let fd = unsafe { libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC | libc::O_NONBLOCK | 1) };
        if fd < 0 { return Err(error("userfaultfd(USER_MODE_ONLY)")); }
        let uffd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
        let mut api = Api { api: 0xaa, features: FEATURES, ..Default::default() };
        if unsafe { libc::ioctl(uffd.as_raw_fd(), API, &mut api) } != 0 { return Err(error("UFFDIO_API async WP")); }
        if api.features & FEATURES != FEATURES { return Err("kernel lacks async WP/unpopulated/shmem features".into()); }
        let pagemap = std::fs::File::open("/proc/self/pagemap").map_err(|e| format!("pagemap: {e}"))?;
        Ok(Self { uffd, pagemap })
    }

    pub fn register(&self, a: u64, e: u64) -> Result<(), String> {
        let mut r = Register { range: Range { start: a, len: e-a }, mode: 2, ..Default::default() };
        if unsafe { libc::ioctl(self.uffd.as_raw_fd(), REGISTER, &mut r) } != 0 { return Err(error("UFFDIO_REGISTER WP")); }
        Ok(())
    }

    pub fn unregister(&self, start: u64, end: u64) -> Result<(), String> {
        let range = Range { start, len: end-start };
        if unsafe { libc::ioctl(self.uffd.as_raw_fd(), UNREGISTER, &range) } != 0 && std::io::Error::last_os_error().raw_os_error() != Some(libc::EINVAL) {
            return Err(error("UFFDIO_UNREGISTER after mapping change"));
        }
        Ok(())
    }

    /// File descriptor used for concurrent scans; the caller must retain the watch.
    pub fn pagemap_fd(&self) -> i32 {
        self.pagemap.as_raw_fd()
    }
}

/// PAGEMAP_SCAN over [lo, hi): appends the pages written since their last scan and
/// write-protects them again (WP_MATCHING | CHECK_WPASYNC). Needs no watch mutex.
pub fn scan_fd(fd: i32, lo: u64, hi: u64, out: &mut Vec<u64>, mut note_scan: impl FnMut(u64, u64, i32, u64)) -> Result<(), String> {
    let mut at = lo;
    let mut regions = [PageRegion::default(); 128];
    while at < hi {
        let mut arg = Scan { size: size_of::<Scan>() as u64, flags: 3,
            start: at, end: hi, vec: regions.as_mut_ptr() as u64, vec_len: regions.len() as u64,
            category_mask: WRITTEN, return_mask: WRITTEN, ..Default::default() };
        let ts = std::time::Instant::now();
        let n = unsafe { libc::ioctl(fd, SCAN, &mut arg) };
        let us = ts.elapsed().as_micros() as u64;
        note_scan(at, arg.walk_end, n, us);
        if n < 0 { return Err(error("PAGEMAP_SCAN")); }
        if n as usize > regions.len() || arg.walk_end <= at || arg.walk_end > hi { return Err("PAGEMAP_SCAN invalid progress".into()); }
        for r in &regions[..n as usize] {
            if r.start < at || r.end > arg.walk_end || r.start >= r.end || r.categories & WRITTEN == 0 {
                return Err("PAGEMAP_SCAN invalid region".into());
            }
            out.extend((r.start..r.end).step_by(PAGE as usize));
        }
        at = arg.walk_end;
    }
    Ok(())
}
