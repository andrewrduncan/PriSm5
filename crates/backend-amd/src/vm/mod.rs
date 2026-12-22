//! The VM manager (DESIGN.md §3): guest memory at its own addresses in the GPU VM that RADV and
//! our contexts share. `table` holds the rules; `kernel` carries them out on the shared device.

pub mod table;
#[cfg(target_os = "linux")]
pub mod kernel;

#[cfg(target_os = "linux")]
pub use manager::VmManager;

#[cfg(target_os = "linux")]
mod manager {
    use super::kernel::{DrmKernel, Importer, SectionFiles, Warmer};
    use super::table::{Section, Stats, Table};
    use crate::device::Device;
    use crate::sync::TicketSet;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard};

    const MIB: u64 = 1 << 20;
    const DEFAULT_CHUNK_MB: u64 = 32;
    const STANDALONE_CHUNK_MB: u64 = 256;
    const LARGE_HOST_KIB: u64 = 24 << 20;
    const UDMABUF_SIZE_LIMIT: &str = "/sys/module/udmabuf/parameters/size_limit_mb";

    fn configured_chunk_mb(value: Option<&str>) -> Option<u64> {
        value.and_then(|value| value.parse().ok()).filter(|mb| (1..=1024).contains(mb))
    }

    fn chunk_bytes() -> u64 {
        configured_chunk_mb(std::env::var("DS_NATIVE_CHUNK_MB").ok().as_deref())
            .unwrap_or(DEFAULT_CHUNK_MB) * MIB
    }

    fn host_ram_kib(meminfo: &str) -> Option<u64> {
        let mut fields = meminfo.lines().find_map(|line| line.strip_prefix("MemTotal:"))?.split_whitespace();
        let size = fields.next()?.parse().ok()?;
        (fields.next() == Some("kB")).then_some(size)
    }

    fn standalone_chunk_bytes(override_mb: Option<&str>, kernel_limit_mb: Option<&str>, ram_kib: Option<u64>) -> u64 {
        let limit = kernel_limit_mb
            .and_then(|value| value.trim().parse::<u64>().ok()).filter(|&mb| mb != 0);
        // Large chunks pin all section pages in the chunk. Retain the old
        // granularity on memory-constrained hosts, as in the Vulkan importer.
        let default = if limit.is_some() && ram_kib.is_some_and(|size| size >= LARGE_HOST_KIB) {
            STANDALONE_CHUNK_MB
        } else {
            DEFAULT_CHUNK_MB
        };
        configured_chunk_mb(override_mb).unwrap_or(default).min(limit.unwrap_or(u64::MAX)) * MIB
    }

    /// One guest event not yet applied (queue order is the guest's order).
    enum Ev {
        Map(u64, u64, Option<(Section, u64)>, TicketSet),
        Unmap(u64, u64, TicketSet),
        Retire(TicketSet),
    }

    /// The event queue: what guest calls touch. Its lock is held only to push or pop.
    struct Events {
        q: VecDeque<Ev>,
        /// Events ever queued.
        queued: u64,
        max: usize,
        stop: bool,
    }

    /// The table and the kernel: what the worker and submits touch.
    struct State {
        t: Table,
        k: DrmKernel,
        /// Events ever applied (in queue order).
        applied: u64,
        /// Chunks imported ahead that nothing took, freed.
        discarded: u64,
        /// Chunks the worker validated ahead (`Warmer`), and its longest such submit (us).
        warmed: (u64, u64),
    }

    impl State {
        fn apply(&mut self, ev: Ev) -> u64 {
            match ev {
                Ev::Map(va, len, src, sub) => self.t.mapped(&mut self.k, va, len, src, &sub),
                Ev::Unmap(va, len, sub) => {
                    self.t.unmapping(va, len, &sub);
                    0
                }
                Ev::Retire(done) => self.t.retire(&mut self.k, &done) as u64,
            }
        }
    }

    struct Shared {
        ev: Mutex<Events>,
        /// Wakes the worker.
        ev_cv: Condvar,
        st: Mutex<State>,
        /// Signalled when `applied` moves.
        st_cv: Condvar,
    }

    /// Guest memory in the GPU VM. Lock order: `ev` before `st`; neither is held across a fence
    /// wait.
    ///
    /// With the worker (the default), a guest call only samples tickets and queues its event
    /// (ARCH-SPEC §12 F4): every kernel VA operation and chunk import runs in the
    /// "native-vm-import" thread. That matters beyond imports: a guest VA ioctl can wait in the
    /// kernel for a running CS's VM work, and for a job naming the chunk (the EVO with
    /// DS_NATIVE_VM_CHECK: 127-229 ms when they ran in the guest's call). Anything that needs
    /// the GPU view current (a submit's BO list, queries) waits until every event queued before
    /// it is applied. `DS_NATIVE_VM_DEFER=0`: events are applied in the guest's call instead.
    pub struct VmManager {
        sh: Arc<Shared>,
        worker: Option<std::thread::JoinHandle<()>>,
        /// Submits between their BO list and the end of their ioctl (outside the locks).
        in_ioctl: AtomicUsize,
    }

    struct BoListUse<'a>(&'a AtomicUsize);

    impl Drop for BoListUse<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn defer_on() -> bool {
        std::env::var("DS_NATIVE_VM_DEFER").ok().as_deref() != Some("0")
    }

    impl VmManager {
        /// Reserves the guest range in libdrm's VA allocator and starts empty.
        pub fn new(dev: Arc<Device>, files: Arc<dyn SectionFiles>, guest: (u64, u64)) -> Result<VmManager, String> {
            Self::with_residency(dev, files, guest, None, None)
        }

        /// A standalone VM can amortize CS validation over larger private
        /// section imports. A shared residency importer retains its own geometry.
        pub fn new_standalone(dev: Arc<Device>, files: Arc<dyn SectionFiles>, guest: (u64, u64)) -> Result<Self, String> {
            let override_mb = std::env::var("DS_NATIVE_CHUNK_MB").ok();
            let limit_mb = std::fs::read_to_string(UDMABUF_SIZE_LIMIT).ok();
            let ram_kib = std::fs::read_to_string("/proc/meminfo").ok().and_then(|text| host_ram_kib(&text));
            let chunk = standalone_chunk_bytes(override_mb.as_deref(), limit_mb.as_deref(), ram_kib);
            Self::with_residency(dev, files, guest, None, Some(chunk))
        }

        /// Optionally import each native chunk into the other API before its
        /// guest VA can be published. The residency reference follows the BO's
        /// existing chunk and retirement lifetime.
        pub fn with_residency(dev: Arc<Device>, files: Arc<dyn SectionFiles>, guest: (u64, u64), residency: Option<super::kernel::ResidencyImport>, shared_chunk_bytes: Option<u64>) -> Result<VmManager, String> {
            let mut k = DrmKernel::new(dev, files, residency)?;
            k.reserve(guest.0, guest.1 - guest.0)?;
            let importer = k.importer();
            let sh = Arc::new(Shared {
                ev: Mutex::new(Events { q: VecDeque::new(), queued: 0, max: 0, stop: false }),
                ev_cv: Condvar::new(),
                st: Mutex::new(State { t: Table::new(shared_chunk_bytes.unwrap_or_else(chunk_bytes)), k, applied: 0, discarded: 0, warmed: (0, 0) }),
                st_cv: Condvar::new(),
            });
            let worker = if defer_on() {
                let s2 = sh.clone();
                Some(std::thread::Builder::new().name("native-vm-import".into()).spawn(move || worker(s2, importer)).map_err(|e| e.to_string())?)
            } else {
                None
            };
            Ok(VmManager { sh, worker, in_ioctl: AtomicUsize::new(0) })
        }

        /// Queues `ev` with the tickets `sample` gives (under the queue lock: ordered with
        /// `with_bo_list`'s publication), or applies it at once without the worker.
        fn event(&self, make: impl FnOnce(TicketSet) -> Ev, sample: impl FnOnce() -> TicketSet) -> u64 {
            if self.worker.is_none() {
                let mut st = self.sh.st.lock().unwrap();
                let ev = make(sample());
                return st.apply(ev);
            }
            let mut e = self.sh.ev.lock().unwrap();
            let ev = make(sample());
            e.q.push_back(ev);
            e.queued += 1;
            e.max = e.max.max(e.q.len());
            drop(e);
            self.sh.ev_cv.notify_one();
            0
        }

        /// A guest mapping was committed (seq order, exactly once). Never waits for GPU work, a
        /// kernel VA operation or a chunk import. `submitted` is sampled in queue order with every
        /// submit's ticket publication (`with_bo_list`). Returns the bytes the GPU cannot reach
        /// (private memory, a failed import or map) when applied at once; 0 when queued
        /// (failures then show in `status`).
        pub fn mapped(&self, va: u64, len: u64, src: Option<(Section, u64)>, submitted: impl FnOnce() -> TicketSet) -> u64 {
            self.event(|t| Ev::Map(va, len, src, t), submitted)
        }

        /// A guest mapping is going: it stays on the GPU until `submitted` (sampled as for
        /// `mapped`) completes.
        pub fn unmapping(&self, va: u64, len: u64, submitted: impl FnOnce() -> TicketSet) {
            self.event(|t| Ev::Unmap(va, len, t), submitted);
        }

        /// Retires tombstones and chunks `completed` allows, in queue order. Returns the number
        /// retired when applied at once; 0 when queued.
        pub fn retire(&self, completed: &TicketSet) -> usize {
            let c = *completed;
            self.event(|_| Ev::Retire(c), || TicketSet::EMPTY) as usize
        }

        /// The state with every event queued before `target` applied.
        fn applied(&self, target: u64) -> MutexGuard<'_, State> {
            let mut st = self.sh.st.lock().unwrap();
            while st.applied < target {
                self.sh.ev_cv.notify_one();
                st = self.sh.st_cv.wait(st).unwrap();
            }
            st
        }

        /// The state with every event queued so far applied.
        fn current(&self) -> MutexGuard<'_, State> {
            if self.worker.is_none() {
                return self.sh.st.lock().unwrap();
            }
            let target = self.sh.ev.lock().unwrap().queued;
            self.applied(target)
        }

        /// A submit's BO list. `publish` must publish the ticket the submit will get (the
        /// queue's next timeline point) where `mapped`/`unmapping`'s samplers read it; it runs in
        /// queue order with them. The submit then waits until every event queued before it is
        /// applied, takes the list, and `f` submits outside every lock: the CS ioctl validates
        /// the list's BOs and does VM work the kernel deferred to it, which guest calls must not
        /// wait for. Safe because an unmapping sampled before `publish` is applied before the
        /// list is taken, and one sampled after keeps the range until the ticket completes; the
        /// kernel list holds its BOs, so a chunk released meanwhile stays valid for the submit;
        /// a replaced list handle is destroyed only when no submit is between its list and the
        /// end of its ioctl. If the submit fails, the queue's next submit signals the published
        /// point (later than needed, never early). `f` must not wait for the GPU.
        pub fn with_bo_list<R>(&self, publish: impl FnOnce(), f: impl FnOnce(u32) -> R) -> Result<R, String> {
            self.with_bo_list_plus(&[], publish, f)
        }

        /// `with_bo_list` with `extra` KMS handles (imported BOs, such as another process's or
        /// driver's images) in the list as well. A list with extras is made for this submit only
        /// and destroyed like a replaced list.
        pub fn with_bo_list_plus<R>(&self, extra: &[u32], publish: impl FnOnce(), f: impl FnOnce(u32) -> R) -> Result<R, String> {
            self.with_bo_list_plus_mode(extra, publish, f, true)
        }

        /// Refuse before publication or submission if a mapping event or the
        /// VM state is busy. For callers holding an external image lease,
        /// waiting for a mapping worker while holding that lease is unsafe.
        pub fn try_with_bo_list_plus<R>(&self, extra: &[u32], publish: impl FnOnce(), f: impl FnOnce(u32) -> R) -> Result<R, String> {
            self.with_bo_list_plus_mode(extra, publish, f, false)
        }

        fn with_bo_list_plus_mode<R>(&self, extra: &[u32], publish: impl FnOnce(), f: impl FnOnce(u32) -> R, wait: bool) -> Result<R, String> {
            let h = {
                let mut st = if self.worker.is_none() {
                    let st = if wait { self.sh.st.lock().unwrap() } else { self.sh.st.try_lock().map_err(|_| "native VM state busy")? };
                    publish();
                    st
                } else if !wait {
                    let events = self.sh.ev.try_lock().map_err(|_| "native VM event queue busy")?;
                    let st = self.sh.st.try_lock().map_err(|_| "native VM state busy")?;
                    if st.applied < events.queued {
                        return Err("native VM mapping events pending".into());
                    }
                    publish();
                    st
                } else {
                    let target = {
                        let e = self.sh.ev.lock().unwrap();
                        publish();
                        e.queued
                    };
                    self.applied(target)
                };
                if self.in_ioctl.load(Ordering::Acquire) == 0 {
                    st.k.free_lists();
                }
                let h = if extra.is_empty() { st.k.bo_list()? } else { st.k.bo_list_plus(extra)? };
                self.in_ioctl.fetch_add(1, Ordering::AcqRel);
                h
            };
            let _out = BoListUse(&self.in_ioctl);
            Ok(f(h))
        }

        /// Validate all named guest ranges and submit under the same GPU VM
        /// mapping state. Guest map/unmap events may queue concurrently, but
        /// their kernel operations cannot overtake the CS ioctl. This guards
        /// addressability; callers still establish CPU snapshot and alias ordering.
        ///
        /// The callback only issues the ioctl. It must not wait for fences,
        /// read guest memory, or call back into this manager.
        pub fn with_live_bo_list<R>(
            &self, spans: &[(u64, u64)], publish: impl FnOnce(),
            submit: impl FnOnce(u32) -> R,
        ) -> Result<R, String> {
            let (mut state, events) = if self.worker.is_none() {
                (self.sh.st.lock().unwrap(), None)
            } else {
                loop {
                    let target = self.sh.ev.lock().unwrap().queued;
                    drop(self.applied(target));
                    let events = self.sh.ev.lock().unwrap();
                    let state = self.sh.st.lock().unwrap();
                    if state.applied == events.queued {
                        break (state, Some(events));
                    }
                }
            };
            if let Some(&(va, len)) = spans.iter().find(|&&(va, len)| !state.t.gpu_live(va, len)) {
                return Err(format!("native submit range {va:#x}+{len:#x} is not live"));
            }
            if self.in_ioctl.load(Ordering::Acquire) == 0 {
                state.k.free_lists();
            }
            let list = state.k.bo_list()?;
            publish();
            drop(events);
            // Keep state locked until the ioctl has captured the mappings and its BO list.
            let result = submit(list);
            drop(state);
            Ok(result)
        }

        /// Select the live BOs of complete Access. The caller keeps guest
        /// map/replace exclusion from its snapshot through all submits that
        /// use the list. Pending VM operations refuse a guarded preflight.
        pub fn prepare_access_bo_list(
            &self, spans: &[(u64, u64)], extra: &[u32], wait: bool,
        ) -> Result<super::kernel::AccessBoList, String> {
            let st = if wait {
                self.current()
            } else {
                self.sh.st.try_lock().map_err(|_| "native VM state busy")?
            };
            if self.worker.is_some() {
                let events = self.sh.ev.try_lock().map_err(|_| "native VM event queue busy")?;
                if st.applied < events.queued {
                    return Err("native VM mapping events pending".into());
                }
            }
            st.k.access_bo_list(st.t.live_bos(spans)?, extra)
        }

        /// Publish a ticket with a prepared Access list. Caller-held guest
        /// mapping exclusion keeps the list valid after the preflight and
        /// through the CS ioctl. Use the same manager that prepared the list.
        /// The kernel retains its own BO references.
        pub fn with_prepared_access_bo_list<R>(
            &self, list: &super::kernel::AccessBoList, publish: impl FnOnce(), submit: impl FnOnce(u32) -> R,
        ) -> R {
            if self.worker.is_some() {
                let _events = self.sh.ev.lock().unwrap();
                publish();
            } else {
                let _state = self.sh.st.lock().unwrap();
                publish();
            }
            submit(list.handle())
        }

        /// The one-ioctl form of prepared Access residency.
        pub(crate) fn with_access_bo_list<R>(
            &self, spans: &[(u64, u64)], extra: &[u32], wait: bool,
            publish: impl FnOnce(), submit: impl FnOnce(u32) -> R,
        ) -> Result<R, String> {
            let list = self.prepare_access_bo_list(spans, extra, wait)?;
            Ok(self.with_prepared_access_bo_list(&list, publish, submit))
        }

        /// Diagnostic snapshot only. Never block the watchdog behind a
        /// mapping worker or report stale state while events are queued.
        pub(crate) fn try_gpu_live(&self, va: u64, len: u64) -> Option<bool> {
            let events = if self.worker.is_some() { Some(self.sh.ev.try_lock().ok()?) } else { None };
            let st = self.sh.st.try_lock().ok()?;
            if events.as_ref().is_some_and(|ev| st.applied < ev.queued) {
                return None;
            }
            Some(st.t.gpu_live(va, len))
        }

        pub fn gpu_live(&self, va: u64, len: u64) -> bool {
            self.current().t.gpu_live(va, len)
        }

        pub(crate) fn unique_load_source(&self, va: u64, len: u64) -> bool {
            self.current().t.unique_load_source(va, len)
        }

        pub(crate) fn shadow_generation(&self, va: u64, len: u64) -> Option<u64> {
            self.current().t.shadow_generation(va, len)
        }

        pub(crate) fn unaliased(&self, va: u64, len: u64) -> bool {
            self.current().t.unaliased(va, len)
        }

        pub fn unbacked_in(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
            self.current().t.unbacked_in(va, len)
        }

        /// Whether the guest maps nothing in `[va, va + len)`.
        pub fn empty(&self, va: u64, len: u64) -> bool {
            self.current().t.empty(va, len)
        }

        pub fn pending(&self) -> Option<TicketSet> {
            self.current().t.pending()
        }

        /// Waits until the worker has applied every queued event (tests, reports).
        pub fn settle(&self) {
            drop(self.current());
        }

        pub fn status(&self, out: &mut String) {
            let (queued, now, max) = {
                let e = self.sh.ev.lock().unwrap();
                (e.queued, e.q.len(), e.max)
            };
            let st = self.sh.st.lock().unwrap();
            let s: Stats = st.t.stats();
            let (n, bytes) = st.k.imported_footprint();
            let (va_bytes, used) = st.t.backing_bytes();
            out.push_str(&format!(
                "vm: {n} chunks ({} MiB pinned for {} MiB of section bytes behind {} MiB of guest VA), {} MiB per chunk, maps {} replaces {} clears {} imports {} releases {} failures {} map-over-live {}, events queued {queued} (waiting now {now}, max {max}; not yet on the GPU until applied), chunks imported ahead and discarded {}, stale after a failed CLEAR {} bytes, chunks validated ahead {} (longest {:.1} ms)",
                bytes >> 20, used >> 20, va_bytes >> 20, st.t.chunk_size() >> 20, s.maps, s.replaces, s.clears, s.imports, s.releases, s.failures, s.map_over_live, st.discarded, st.t.stale_bytes(), st.warmed.0, st.warmed.1 as f64 / 1e3
            ));
        }
    }

    impl Drop for VmManager {
        fn drop(&mut self) {
            self.sh.ev.lock().unwrap().stop = true;
            self.sh.ev_cv.notify_all();
            if let Some(w) = self.worker.take() {
                let _ = w.join();
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn standalone_import_size_respects_override_and_udmabuf_limit() {
            let large = host_ram_kib("MemTotal:       25165824 kB\nMemFree: 6 kB");
            let small = host_ram_kib("MemTotal:       16777216 kB\n");
            assert_eq!(large, Some(LARGE_HOST_KIB));
            let chunk = |override_mb, limit| standalone_chunk_bytes(override_mb, limit, large);
            assert_eq!(chunk(None, Some("8192\n")), 256 * MIB);
            assert_eq!(chunk(None, Some("64\n")), 64 * MIB);
            assert_eq!(chunk(None, None), 32 * MIB);
            assert_eq!(chunk(None, Some("0")), 32 * MIB);
            assert_eq!(chunk(Some("512"), Some("128")), 128 * MIB);
            assert_eq!(chunk(Some("32"), Some("8192")), 32 * MIB);
            assert_eq!(chunk(Some("512"), None), 512 * MIB);
            assert_eq!(chunk(Some("1025"), Some("8192")), 256 * MIB);
            assert_eq!(standalone_chunk_bytes(None, Some("8192"), small), 32 * MIB);
            assert_eq!(standalone_chunk_bytes(None, Some("8192"), None), 32 * MIB);
            assert_eq!(standalone_chunk_bytes(Some("128"), Some("8192"), small), 128 * MIB);
        }
    }

    /// Applies queued events in order: imports what a map needs without any lock (and validates
    /// it ahead), then applies the event under the state lock.
    fn worker(sh: Arc<Shared>, importer: Importer) {
        let mut warmer = Warmer::new(importer.device());
        loop {
            let batch: Vec<Ev> = {
                let mut e = sh.ev.lock().unwrap();
                while e.q.is_empty() && !e.stop {
                    e = sh.ev_cv.wait(e).unwrap();
                }
                if e.q.is_empty() {
                    return;
                }
                e.q.drain(..).collect()
            };
            for ev in batch {
                if let Ev::Map(_, len, Some((sec, off)), _) = ev {
                    let (missing, chunk) = {
                        let st = sh.st.lock().unwrap();
                        let m: Vec<_> = st.t.missing(sec, off, len).into_iter().filter(|c| !st.k.is_ready(c)).collect();
                        (m, st.t.chunk_size())
                    };
                    let done: Vec<_> = missing.into_iter().map(|c| (c, importer.prepare(c, c.index * chunk, chunk))).collect();
                    if let Some(w) = warmer.as_mut() {
                        for (_, r) in &done {
                            if let Ok(p) = r {
                                w.warm(importer.device(), p);
                            }
                        }
                    }
                    let mut st = sh.st.lock().unwrap();
                    if let Some(w) = &warmer {
                        st.warmed = (w.n, w.longest_us);
                    }
                    for (c, r) in done {
                        match r {
                            Ok(p) => st.k.adopt(c, p),
                            // The table's import of it then fails at once (counted, unbacked).
                            Err(_) => st.k.import_failed(c),
                        }
                    }
                    st.apply(ev);
                    // Whatever the map did not take (imported meanwhile by nothing else: only
                    // this thread imports) is freed.
                    st.discarded += st.k.discard_ready() as u64;
                    st.applied += 1;
                } else {
                    let mut st = sh.st.lock().unwrap();
                    st.apply(ev);
                    st.applied += 1;
                }
                sh.st_cv.notify_all();
            }
        }
    }
}
