//! Native arm64 write watch for private guest mappings. Rosetta can terminate
//! the process on a protection fault in a translated AVX store.
#[cfg(all(target_arch = "aarch64", feature = "metal-native"))]
mod native {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::*};
    use std::time::{Duration, Instant};

    const PAGE: u64 = 16384;
    const CHUNK: u64 = 16 << 20;
    const PAGES: usize = (CHUNK / PAGE) as usize;
    type Chunk = [AtomicU64; PAGES];

    // Published chunks remain allocated so the signal handler can use the table
    // without allocation or a lock. Individual pages are reset on remap.
    static CHUNKS: [AtomicPtr<Chunk>; (crate::mem::GUEST_END / CHUNK) as usize] =
        [const { AtomicPtr::new(std::ptr::null_mut()) }; (crate::mem::GUEST_END / CHUNK) as usize];
    const UNWATCHED: u64 = 0;
    const BUSY: u64 = 1;
    const ARMED: u64 = 2;
    const DIRTY: u64 = 3;
    const STATE: u64 = 3;
    static GENERATION: AtomicU64 = AtomicU64::new(0);
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    static FAULT_NS: AtomicU64 = AtomicU64::new(0);
    static TAKES: AtomicU64 = AtomicU64::new(0);
    static PAGES_DIRTY: AtomicU64 = AtomicU64::new(0);
    static TAKE_NS: AtomicU64 = AtomicU64::new(0);
    static UNSUPPORTED: AtomicU64 = AtomicU64::new(0);
    static ERRORS: AtomicU64 = AtomicU64::new(0);
    static WATCH: Mutex<Watch> = Mutex::new(Watch {
        host_writes: Vec::new(),
        views: BTreeMap::new(),
    });

    struct Watch {
        host_writes: Vec<(u64, u64)>,
        views: BTreeMap<u64, View>,
    }

    #[derive(Clone, Copy)]
    struct View {
        end: u64,
        section: crate::sections::Sec,
        offset: u64,
        aliased: bool,
    }

    impl Watch {
        fn remove(&mut self, base: u64, end: u64) {
            let replaced: Vec<_> = self.views.range(..end).filter(|(_, view)| view.end > base)
                .map(|(&start, &view)| (start, view)).collect();
            for (start, view) in replaced {
                self.views.remove(&start);
                if start < base {
                    self.views.insert(start, View { end: base, ..view });
                }
                if end < view.end {
                    self.views.insert(end, View { offset: view.offset + end - start, ..view });
                }
            }
        }

        fn update_aliases(&mut self) {
            let mut views: Vec<_> = self.views.iter().map(|(&base, &view)| (base, view)).collect();
            views.sort_unstable_by_key(|(_, v)| (v.section == crate::sections::Sec::Anon, v.offset));
            let mut prior = None;
            let mut prior_end = 0;
            for (i, &(base, view)) in views.iter().enumerate() {
                let end = view.offset + view.end - base;
                if prior != Some(view.section) {
                    prior = Some(view.section);
                    prior_end = 0;
                }
                let aliased = view.offset < prior_end || views.get(i + 1).is_some_and(|(_, next)| {
                    next.section == view.section && next.offset < end
                });
                prior_end = prior_end.max(end);
                if aliased && !view.aliased {
                    dirty_existing(base, view.end - base);
                }
                self.views.get_mut(&base).unwrap().aliased = aliased;
            }
        }
    }

    pub fn mapped(base: u64, size: u64, backing: Option<(crate::sections::Sec, u64)>) {
        let mut watch = WATCH.lock().unwrap();
        if let Some((section, offset)) = backing {
            watch.remove(base, base + size);
            watch.views.insert(base, View { end: base + size, section, offset, aliased: false });
            watch.update_aliases();
        }
    }

    pub fn unmapping(base: u64, size: u64) {
        WATCH.lock().unwrap().remove(base, base + size);
    }

    pub fn unmapped() {
        WATCH.lock().unwrap().update_aliases();
    }

    fn page_slot(address: u64, create: bool) -> Option<&'static AtomicU64> {
        let entry = CHUNKS.get((address / CHUNK) as usize)?;
        let mut chunk = entry.load(Acquire);
        if chunk.is_null() && create {
            // Only the ordinary path can create, serialized by WATCH.
            chunk = Box::into_raw(Box::new([const { AtomicU64::new(0) }; PAGES]));
            entry.store(chunk, Release);
        }
        let chunk = unsafe { chunk.as_ref()? };
        Some(&chunk[((address % CHUNK) / PAGE) as usize])
    }

    fn modify<T>(slot: &AtomicU64, mut state: u64, f: impl FnOnce(u64) -> (u64, T)) -> T {
        loop {
            if state & STATE != BUSY {
                match slot.compare_exchange_weak(state, BUSY, Acquire, Relaxed) {
                    Ok(_) => break,
                    Err(current) => state = current,
                }
            } else {
                std::hint::spin_loop();
                state = slot.load(Acquire);
            }
        }
        let (next, result) = f(state);
        slot.store(next, Release);
        result
    }

    fn generation() -> u64 {
        (GENERATION.fetch_add(1, Relaxed) + 1) << 2
    }

    fn protect(page: u64, writable: bool) -> bool {
        if ::platform::vm::protect_direct(page, PAGE, writable) {
            true
        } else {
            ERRORS.fetch_add(1, Relaxed);
            false
        }
    }

    pub fn fault(address: u64) -> bool {
        let Some(slot) = page_slot(address, false) else { return false };
        let state = slot.load(Acquire);
        if state == UNWATCHED {
            return false;
        }
        // This path uses atomics and system calls only. No code holding a
        // page's BUSY state reads or writes the watched guest memory.
        let start = Instant::now();
        let recovered = modify(slot, state, |old| match old & STATE {
            ARMED if protect(address & !(PAGE - 1), true) => (generation() | DIRTY, true),
            DIRTY => (old, true), // A concurrent fault already opened it.
            _ => (old, false),
        });
        if recovered {
            FAULTS.fetch_add(1, Relaxed);
            FAULT_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        }
        recovered
    }

    fn range(base: u64, size: u64) -> Option<(u64, u64)> {
        let end = base.checked_add(size)?.checked_next_multiple_of(PAGE)?;
        (size != 0 && end <= crate::mem::GUEST_END).then_some((base & !(PAGE - 1), end))
    }

    fn visit_existing(base: u64, size: u64, f: impl Fn(u64, &AtomicU64)) {
        let Some((mut page, end)) = range(base, size) else { return };
        while page < end {
            if let Some(slot) = page_slot(page, false) {
                if slot.load(Relaxed) != UNWATCHED {
                    f(page, slot);
                }
                page += PAGE;
            } else {
                page = (page / CHUNK + 1) * CHUNK;
            }
        }
    }

    pub fn remapped(base: u64, size: u64) {
        let _watch = WATCH.lock().unwrap();
        visit_existing(base, size, |_, slot| modify(slot, slot.load(Acquire), |_| (UNWATCHED, ())));
    }

    fn dirty_existing(base: u64, size: u64) {
        visit_existing(base, size, |page, slot| {
            modify(slot, slot.load(Acquire), |old| {
                if old & STATE != ARMED || protect(page, true) {
                    (generation() | DIRTY, ())
                } else {
                    (old, ())
                }
            });
        });
    }

    /// Clear active protection before the mapping changes under the readers gate.
    pub fn before_remap(base: u64, size: u64) {
        let _watch = WATCH.lock().unwrap();
        dirty_existing(base, size);
    }

    pub fn host_write(base: u64, size: u64, begin: bool) {
        let Some((lo, hi)) = range(base, size) else { return };
        let mut watch = WATCH.lock().unwrap();
        if begin {
            watch.host_writes.push((lo, hi));
        } else if let Some(i) = watch.host_writes.iter().position(|&entry| entry == (lo, hi)) {
            watch.host_writes.swap_remove(i);
        }
        dirty_existing(base, size);
    }

    pub struct HostWrite(u64, u64);
    impl HostWrite {
        pub fn new(base: u64, size: u64) -> Self {
            host_write(base, size, true);
            Self(base, size)
        }
    }
    impl Drop for HostWrite {
        fn drop(&mut self) {
            host_write(self.0, self.1, false);
        }
    }

    fn snapshot(base: u64, size: u64, mut dirty: impl FnMut(u64)) -> Option<u64> {
        use crate::platform::os::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, PAGE_READWRITE};
        let start = Instant::now();
        let (lo, hi) = range(base, size)?;
        // Mapping callbacks can hold the writer gate while waiting for the
        // recorder, so contention conservatively forces a fresh upload.
        let _mapping = crate::mem::GUEST_READERS.try_read_recursive()?;
        let _arming = crate::gpu::resident::try_arm_guard_for(Duration::ZERO)?;
        let watch = WATCH.lock().unwrap();
        if watch.host_writes.iter().any(|&(a, b)| a < hi && lo < b) {
            return None;
        }

        if watch.views.range(..hi).rev().take_while(|(_, view)| view.end > lo).any(|(_, view)| view.aliased) {
            return None;
        }
        let mut newest = 0;
        let mut writable_until = 0;
        let mut count = 0;
        for page in (lo..hi).step_by(PAGE as usize) {
            let slot = page_slot(page, true)?;
            let state = slot.load(Acquire);
            if state & STATE == ARMED {
                newest = newest.max(state & !STATE);
                continue;
            }
            if state == UNWATCHED && page >= writable_until {
                let region = crate::platform::guestvm::query(page)?;
                let end = region.base + region.size;
                let unique_end = match region.kind {
                    MEM_PRIVATE => Some(end),
                    MEM_MAPPED => watch.views.range(..=page).next_back().and_then(|(_, view)| {
                        (!view.aliased && page < view.end).then_some(end.min(view.end))
                    }),
                    _ => None,
                };
                if region.state != MEM_COMMIT || unique_end.is_none() || region.protect != PAGE_READWRITE {
                    if UNSUPPORTED.fetch_add(1, Relaxed) == 0 {
                        crate::info!("macOS write watch: first unsupported page {page:#x} ({region:?})");
                    }
                    return None;
                }
                writable_until = unique_end.unwrap();
            }
            let epoch = modify(slot, state, |old| {
                let epoch = if old == UNWATCHED { generation() } else { old & !STATE };
                if !protect(page, false) {
                    return (old, None);
                }
                (epoch | ARMED, Some(epoch))
            })?;
            dirty(page);
            count += 1;
            newest = newest.max(epoch);
        }
        TAKES.fetch_add(1, Relaxed);
        PAGES_DIRTY.fetch_add(count, Relaxed);
        TAKE_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        Some(newest)
    }

    pub fn enabled() -> bool {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64 == PAGE)
    }

    pub fn take(base: u64, size: u64, out: &mut Vec<u64>) -> Option<()> {
        if !enabled() {
            return None;
        }
        if size == 0 {
            return Some(());
        }
        let len = out.len();
        if snapshot(base, size, |page| out.push(page)).is_none() {
            if out.len() != len {
                before_remap(base, size);
                out.truncate(len);
            }
            return None;
        }
        Some(())
    }

    /// Multiple queue caches can consume the same page generation independently.
    pub fn epoch() -> u64 {
        GENERATION.load(Acquire) << 2
    }

    pub fn stamp(base: u64, size: u64) -> Option<u64> {
        enabled().then_some(())?;
        snapshot(base, size, |_| {})
    }

    pub fn counters() -> [u64; 7] {
        let [takes, faults, pages, ns, fault_ns, errors] =
            [&TAKES, &FAULTS, &PAGES_DIRTY, &TAKE_NS, &FAULT_NS, &ERRORS].map(|v| v.load(Relaxed));
        [takes, faults, pages, ns, fault_ns, errors, UNSUPPORTED.load(Relaxed)]
    }

    #[cfg(test)]
    #[test]
    fn write_watch_recovers_and_kernel_io_marks_dirty() {
        use crate::platform::os::Win32::System::Memory::*;
        use std::os::fd::AsRawFd;

        let _stack = crate::platform::signals::SignalStack::new().unwrap();
        crate::platform::signals::install(2).unwrap();
        let ptr = unsafe {
            crate::platform::os::VirtualAlloc(std::ptr::null(), (2 * PAGE) as usize,
                MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!ptr.is_null());
        let base = ptr as u64;
        let collect = || {
            let mut pages = Vec::new();
            take(base, 2 * PAGE, &mut pages).unwrap();
            pages
        };
        assert_eq!(collect(), [base, base + PAGE]);
        assert!(collect().is_empty());

        let faults = FAULTS.load(Relaxed);
        unsafe { (::platform::guestspace::host(ptr as u64) as *mut u32).write_volatile(71) };
        assert_eq!(FAULTS.load(Relaxed) - faults, 1);
        assert_eq!(collect(), [base]);
        assert!(collect().is_empty());
        unsafe { (::platform::guestspace::host(ptr as u64) as *mut u32).write_volatile(72) };
        assert_eq!(collect(), [base]);

        let file = std::fs::File::open("/dev/zero").unwrap();
        let address = base + PAGE - 1;
        let n = crate::mem::kernel_io(&|| "macOS write-watch test".into(), address, 2, true, || {
            let n = unsafe { libc::read(file.as_raw_fd(), ::platform::guestspace::host(address as u64) as *mut _, 2) };
            if n < 0 { Err(std::io::Error::last_os_error()) } else { Ok(n) }
        }).unwrap();
        assert_eq!(n, 2);
        assert_eq!(collect(), [base, base + PAGE]);
        assert!(collect().is_empty());
        before_remap(base, 2 * PAGE);
        remapped(base, 2 * PAGE);
        assert_eq!(unsafe { VirtualFree(ptr, 0, MEM_RELEASE) }, 1);
    }
}

#[cfg(all(target_arch = "aarch64", feature = "metal-native"))]
pub use native::*;

#[cfg(not(all(target_arch = "aarch64", feature = "metal-native")))]
mod unavailable {
    pub fn enabled() -> bool { false }
    pub fn take(_base: u64, _size: u64, _out: &mut Vec<u64>) -> Option<()> { None }
    pub fn remapped(_base: u64, _size: u64) {}
    pub fn host_write(_base: u64, _size: u64, _begin: bool) {}
    pub fn counters() -> [u64; 7] { [0; 7] }
}
#[cfg(not(all(target_arch = "aarch64", feature = "metal-native")))]
pub use unavailable::*;

pub fn detail() -> [u64; 7] { [0; 7] }
pub fn play_telemetry() -> bool { false }
pub fn initialize() { crate::info!("{}", status()); }
pub fn status() -> String {
    if !enabled() {
        return "macOS write watch: unavailable".into();
    }
    let [takes, faults, pages, ns, fault_ns, errors, unsupported] = counters();
    format!("macOS write watch: {takes} snapshots, {pages} pages armed, {ns} ns in snapshots, {faults} faults, {fault_ns} ns in fault recovery, {errors} protection failures, {unsupported} ineligible snapshots")
}
pub fn check() -> Result<(), String> {
    enabled().then_some(()).ok_or_else(status)
}
