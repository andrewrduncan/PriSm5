//! Linux userfaultfd async write protection and PAGEMAP_SCAN primitives.
use std::collections::BTreeMap;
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

/// Runtime range-journal implementation, kept generic to preserve the existing range union.
pub trait DirtyJournal: Default {
    fn insert(&mut self, a: u64, n: u64);
    fn remove(&mut self, a: u64, n: u64);
    fn intersect(&self, a: u64, n: u64) -> Vec<(u64, u64)>;
    fn len(&self) -> usize;
}

/// Runtime mapping-query and diagnostic callbacks. The query returns mapping end and commit state.
pub trait WatchHooks {
    fn query(a: u64) -> Result<(u64, bool), String>;
    fn registered();
    fn note_scan(at: u64, walk_end: u64, regions: i32, us: u64);
    fn fatal(error: &str) -> !;
}

#[derive(Clone, Copy)]
struct Region { end: u64, committed: bool, registered: bool }
pub struct Watch<J: DirtyJournal, H: WatchHooks> {
    kernel: AsyncWriteWatch,
    regions: BTreeMap<u64, Region>,
    dirty: J,
    // Overlapping writes and identical nested announcements retain separate counts.
    writers: BTreeMap<(u64, u64), u32>,
    hooks: std::marker::PhantomData<H>,
}

impl<J: DirtyJournal, H: WatchHooks> Watch<J, H> {
    pub fn new() -> Result<Self, String> {
        Ok(Self { kernel: AsyncWriteWatch::new()?, regions: BTreeMap::new(), dirty: J::default(), writers: BTreeMap::new(), hooks: std::marker::PhantomData })
    }

    /// Register a known committed range and remember its kernel registration.
    /// The caller must ensure that the interval does not overlap remembered regions.
    pub fn register_committed(&mut self, a: u64, e: u64) -> Result<(), String> {
        self.kernel.register(a, e)?;
        H::registered();
        self.regions.insert(a, Region { end: e, committed: true, registered: true });
        Ok(())
    }

    pub fn pagemap_fd(&self) -> i32 { self.kernel.pagemap_fd() }

    pub fn gauges(&self) -> [usize; 3] { [self.regions.len(), self.dirty.len(), self.writers.len()] }

    /// A failed take may have reset the kernel's dirty bits; journal the whole range again.
    pub fn mark_dirty(&mut self, a: u64, n: u64) { self.dirty.insert(a, n); }

    pub fn host_write(&mut self, a: u64, e: u64, begin: bool) {
        self.dirty.insert(a, e-a);
        if begin {
            *self.writers.entry((a, e)).or_default() += 1;
        } else if let Some(n) = self.writers.get_mut(&(a, e)) {
            *n -= 1;
            if *n == 0 { self.writers.remove(&(a, e)); }
        }
    }

    fn ensure(&mut self, lo: u64, hi: u64) -> Result<(), String> {
        let mut p = lo;
        while p < hi {
            if let Some((_, r)) = self.regions.range(..=p).next_back().filter(|(_, r)| r.end > p) {
                p = r.end;
                continue;
            }
            let (end, committed) = H::query(p)?;
            // Register the remainder of this mapping once, but never overlap a cached part.
            let end = self.regions.range(p..).next().map_or(end, |(&a, _)| end.min(a));
            if end <= p { return Err("write-watch region made no progress".into()); }
            if committed {
                self.register_committed(p, end)?;
            } else {
                self.regions.insert(p, Region { end, committed, registered: false });
            }
            p = end;
        }
        Ok(())
    }

    /// The bookkeeping half of a take, under the watch mutex: registers what the range needs,
    /// and returns the committed parts to scan plus the journal's dirty pages over the range
    /// (removed from the journal: this take reports them). The kernel scans happen after the
    /// mutex is released (`scan_fd`): PAGEMAP_SCAN is safe to run concurrently, and the
    /// caller's mapping guard keeps remaps (`forget`) out while it runs.
    pub fn plan(&mut self, lo: u64, hi: u64, parts: &mut Vec<(u64, u64)>, dirty: &mut Vec<(u64, u64)>) -> Result<(), String> {
        self.ensure(lo, hi)?;
        // A syscall/host write can use an untracked alias, or span this take. Announced
        // writes remain conservatively dirty until end, which journals them once again.
        dirty.extend(self.dirty.intersect(lo, hi-lo));
        for (&(a, e), _) in &self.writers {
            if a < hi && e > lo { dirty.push((a.max(lo), e.min(hi)-a.max(lo))); }
        }
        for (&a, r) in self.regions.range(..hi).rev().take_while(|(_, r)| r.end > lo) {
            if r.committed { push_part(parts, a.max(lo), r.end.min(hi)); }
        }
        self.dirty.remove(lo, hi-lo);
        Ok(())
    }

    pub fn scan(&self, lo: u64, hi: u64, out: &mut Vec<u64>) -> Result<(), String> {
        scan_fd(self.kernel.pagemap_fd(), lo, hi, out, H::note_scan)
    }

    pub fn take(&mut self, lo: u64, hi: u64, out: &mut Vec<u64>) -> Result<(), String> {
        self.ensure(lo, hi)?;
        // A syscall/host write can use an untracked alias, or span this take. Announced
        // writes remain conservatively dirty until end, which journals them once again.
        let mut dirty = self.dirty.intersect(lo, hi-lo);
        for (&(a, e), _) in &self.writers {
            if a < hi && e > lo { dirty.push((a.max(lo), e.min(hi)-a.max(lo))); }
        }
        let first = out.len();
        for (&a, r) in self.regions.range(..hi).rev().take_while(|(_, r)| r.end > lo) {
            if !r.committed { continue; }
            let (a, e) = (a.max(lo), r.end.min(hi));
            self.scan(a, e, out)?;
            for &(d, n) in &dirty {
                out.extend((a.max(d)..e.min(d+n)).step_by(PAGE as usize));
            }
        }
        out[first..].sort_unstable();
        // Adjacent kernel runs don't overlap; the explicit host journal can.
        let mut write = first;
        for read in first..out.len() {
            if write == first || out[read] != out[write-1] { out[write] = out[read]; write += 1; }
        }
        out.truncate(write);
        self.dirty.remove(lo, hi-lo);
        Ok(())
    }

    pub fn forget(&mut self, lo: u64, hi: u64) {
        let old: Vec<_> = self.regions.range(..hi).rev().take_while(|(_, r)| r.end > lo).map(|(&a, &r)| (a, r)).collect();
        for (a, r) in old {
            let (start, end) = (a.max(lo), r.end.min(hi));
            if r.registered {
                // mmap/munmap already dropped registration; mprotect may have retained it.
                if let Err(err) = self.kernel.unregister(start, end) {
                    // Do not silently keep stale PTE tracking after a remap.
                    H::fatal(&err);
                }
            }
            self.regions.remove(&a);
            if a < lo { self.regions.insert(a, Region { end: lo, ..r }); }
            if r.end > hi { self.regions.insert(hi, r); }
        }
        self.dirty.remove(lo, hi-lo);
    }
}

/// Adds [a, e) to the parts a take scans, which come from the highest address down. One touching
/// the part before joins it: a scan goes over any number of registered mappings, and each costs
/// the kernel its set-up (titles map their memory 64 KiB to a few MiB at a time: four scans a
/// take). Only across a hole or an unregistered mapping does another one begin.
fn push_part(parts: &mut Vec<(u64, u64)>, a: u64, e: u64) {
    match parts.last_mut() {
        Some(l) if l.0 == e && join_scans() => l.0 = a,
        _ => parts.push((a, e)),
    }
}

/// `DS_LINUX_WW_JOIN=0`: a scan per mapping, as before 2026-12-17.
fn join_scans() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LINUX_WW_JOIN").ok().as_deref() != Some("0"))
}

#[cfg(test)]
mod join_tests {
    use super::*;

    #[test]
    fn touching_mappings_take_one_scan() {
        let mut parts = Vec::new();
        for (a, e) in [(0x9000, 0xa000), (0x5000, 0x9000), (0x4000, 0x5000), (0x1000, 0x3000), (0, 0x1000)] {
            push_part(&mut parts, a, e);
        }
        assert_eq!(parts, [(0x4000, 0xa000), (0, 0x3000)]);
    }
}
