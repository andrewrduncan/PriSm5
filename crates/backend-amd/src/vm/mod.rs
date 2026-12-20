//! The VM manager (DESIGN.md §3): guest memory at its own addresses in the GPU VM that RADV and
//! our contexts share. `table` holds the rules; `kernel` carries them out on the shared device.

pub mod table;
#[cfg(target_os = "linux")]
pub mod kernel;

#[cfg(target_os = "linux")]
pub use manager::VmManager;

#[cfg(target_os = "linux")]
mod manager {
    use super::kernel::{DrmKernel, Importer, SectionFiles};
    use super::table::{ChunkId, Section, Stats, Table};
    use crate::device::Device;
    use crate::sync::TicketSet;
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};

    /// Section offset space per imported BO (`DS_NATIVE_CHUNK_MB`, default 32: under udmabuf's
    /// default 64 MiB size limit).
    pub fn chunk_bytes() -> u64 {
        let mb = std::env::var("DS_NATIVE_CHUNK_MB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| (1..=1024).contains(&m)).unwrap_or(32);
        mb << 20
    }

    /// One guest event not yet applied (seq order is queue order).
    enum Ev {
        Map(u64, u64, Option<(Section, u64)>, TicketSet),
        Unmap(u64, u64, TicketSet),
        Retire(TicketSet),
    }

    struct Inner {
        t: Table,
        k: DrmKernel,
        /// Events waiting for chunk imports, in order. While it is not empty every new event
        /// joins it, so the table sees the stream in order.
        queue: VecDeque<Ev>,
        /// Chunks the queue's head needs, for the import worker.
        want: Vec<ChunkId>,
        stop: bool,
        deferred: u64,
        deferred_max: usize,
        /// Events ever queued and ever applied from the queue (`current` waits on these).
        queued: u64,
        applied: u64,
        /// Chunks imported ahead that nothing took, freed.
        discarded: u64,
    }

    impl Inner {
        /// Chunks `src` bytes need that are neither imported nor imported ahead.
        fn needs(&self, src: Option<(Section, u64)>, len: u64) -> Vec<ChunkId> {
            match src {
                Some((sec, off)) => self.t.missing(sec, off, len).into_iter().filter(|c| !self.k.is_ready(c)).collect(),
                None => Vec::new(),
            }
        }

        fn push(&mut self, ev: Ev) {
            self.queue.push_back(ev);
            self.queued += 1;
        }

        /// Whether a queued map still needs `c`.
        fn queue_needs(&self, c: ChunkId) -> bool {
            let size = self.t.chunk_size();
            self.queue.iter().any(|ev| match *ev {
                Ev::Map(_, len, Some((sec, off)), _) => sec == c.sec && off < (c.index + 1) * size && c.index * size < off + len,
                _ => false,
            })
        }

        fn apply(&mut self, ev: Ev) {
            match ev {
                Ev::Map(va, len, src, sub) => {
                    self.t.mapped(&mut self.k, va, len, src, &sub);
                }
                Ev::Unmap(va, len, sub) => self.t.unmapping(va, len, &sub),
                Ev::Retire(done) => {
                    self.t.retire(&mut self.k, &done);
                }
            }
        }

        /// Applies queued events in order. `wait`: import inline whatever is missing (a submit or
        /// query needs the table current); otherwise stop at the first event still waiting for a
        /// chunk and ask the worker for it.
        fn drain(&mut self, wait: bool) {
            while let Some(ev) = self.queue.front() {
                if !wait {
                    if let Ev::Map(_, len, src, _) = ev {
                        let need = self.needs(*src, *len);
                        if !need.is_empty() {
                            self.want = need;
                            return;
                        }
                    }
                }
                let ev = self.queue.pop_front().unwrap();
                self.apply(ev);
                self.applied += 1;
            }
            self.want.clear();
            // Whatever was imported ahead and not taken is no longer needed.
            self.discarded += self.k.discard_ready() as u64;
        }
    }

    /// The table and the kernel behind one lock (the VM lock: a leaf below guestmem's table
    /// lock, never held across a fence wait or a chunk import the worker can do).
    ///
    /// A guest map that needs a chunk not yet imported does not import in the guest's call (an
    /// import pins 32 MiB: 3.5-5 ms on the EVO, a 173 ms burst in DeS's boot): the event is
    /// queued and the import worker imports outside the lock, then applies the queue in order.
    /// Anything that needs the GPU view current (a submit's BO list, queries) applies the queue
    /// first, importing inline what is still missing, so "mapped before the next submit" holds.
    /// `DS_NATIVE_VM_DEFER=0` imports in the guest's call instead.
    pub struct VmManager {
        inner: Arc<(Mutex<Inner>, Condvar)>,
        worker: Option<std::thread::JoinHandle<()>>,
    }

    fn defer_on() -> bool {
        std::env::var("DS_NATIVE_VM_DEFER").ok().as_deref() != Some("0")
    }

    impl VmManager {
        /// Reserves the guest range in libdrm's VA allocator and starts empty.
        pub fn new(dev: Arc<Device>, files: Arc<dyn SectionFiles>, guest: (u64, u64)) -> Result<VmManager, String> {
            let mut k = DrmKernel::new(dev, files)?;
            k.reserve(guest.0, guest.1 - guest.0)?;
            let importer = k.importer();
            let inner = Arc::new((
                Mutex::new(Inner { t: Table::new(chunk_bytes()), k, queue: VecDeque::new(), want: Vec::new(), stop: false, deferred: 0, deferred_max: 0, queued: 0, applied: 0, discarded: 0 }),
                Condvar::new(),
            ));
            let worker = if defer_on() {
                let i2 = inner.clone();
                Some(std::thread::Builder::new().name("native-vm-import".into()).spawn(move || worker(i2, importer)).map_err(|e| e.to_string())?)
            } else {
                None
            };
            Ok(VmManager { inner, worker })
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
            self.inner.0.lock().unwrap()
        }

        /// The table current: every event queued before the call applied. With the worker the
        /// caller waits for it (the VM lock is free meanwhile: guest calls never wait for an
        /// import); without it, it imports inline.
        fn current(&self) -> std::sync::MutexGuard<'_, Inner> {
            let mut g = self.lock();
            if g.queue.is_empty() {
                return g;
            }
            if self.worker.is_none() {
                g.drain(true);
                return g;
            }
            let target = g.queued;
            while g.applied < target {
                self.inner.1.notify_all();
                g = self.inner.1.wait(g).unwrap();
            }
            g
        }

        /// A guest mapping was committed (seq order, exactly once). Never waits for GPU work or
        /// (with deferral) a chunk import. Returns the bytes the GPU cannot reach (private
        /// memory or a failed import/map); 0 for a deferred map (failures then show in stats).
        /// `submitted` is sampled under the VM lock: every submit that built its BO list before
        /// this event has published its ticket by then (`with_bo_list`), and every later one sees
        /// the event.
        pub fn mapped(&self, va: u64, len: u64, src: Option<(Section, u64)>, submitted: impl FnOnce() -> TicketSet) -> u64 {
            let mut g = self.lock();
            let submitted = &submitted();
            if self.worker.is_some() && (!g.queue.is_empty() || !g.needs(src, len).is_empty()) {
                g.push(Ev::Map(va, len, src, *submitted));
                g.deferred += 1;
                g.deferred_max = g.deferred_max.max(g.queue.len());
                if g.want.is_empty() {
                    let need = g.needs(src, len);
                    g.want = need;
                }
                self.inner.1.notify_one();
                return 0;
            }
            let Inner { t, k, .. } = &mut *g;
            t.mapped(k, va, len, src, submitted)
        }

        /// A guest mapping is going: it stays on the GPU until `submitted` completes.
        /// `submitted` is sampled under the VM lock, as for `mapped`.
        pub fn unmapping(&self, va: u64, len: u64, submitted: impl FnOnce() -> TicketSet) {
            let mut g = self.lock();
            let submitted = &submitted();
            if !g.queue.is_empty() {
                g.push(Ev::Unmap(va, len, *submitted));
            } else {
                g.t.unmapping(va, len, submitted);
            }
        }

        /// Retires tombstones and chunks `completed` allows (the retire thread). Behind queued
        /// events it is queued too (the worker runs it in order) and returns 0.
        pub fn retire(&self, completed: &TicketSet) -> usize {
            let mut g = self.lock();
            if !g.queue.is_empty() {
                g.push(Ev::Retire(*completed));
                return 0;
            }
            let Inner { t, k, .. } = &mut *g;
            t.retire(k, completed)
        }

        /// Runs `f` with the BO list handle under the VM lock, so no chunk can be released and
        /// no mapping change slip between building the list and the submit that uses it. `f`
        /// must publish the submit's ticket (where `mapped`/`unmapping`'s samplers read it)
        /// before it returns, and must not wait for the GPU.
        pub fn with_bo_list<R>(&self, f: impl FnOnce(u32) -> R) -> Result<R, String> {
            let mut g = self.current();
            let h = g.k.bo_list()?;
            Ok(f(h))
        }

        pub fn gpu_live(&self, va: u64, len: u64) -> bool {
            self.current().t.gpu_live(va, len)
        }

        pub fn unbacked_in(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
            self.current().t.unbacked_in(va, len)
        }

        pub fn pending(&self) -> Option<TicketSet> {
            self.current().t.pending()
        }

        /// Waits until the import worker has applied every queued event (tests, reports).
        pub fn settle(&self) {
            drop(self.current());
        }

        pub fn status(&self, out: &mut String) {
            let g = self.lock();
            let s: Stats = g.t.stats();
            let (n, bytes) = g.t.imported();
            out.push_str(&format!(
                "vm: {n} chunks ({} MiB pinned), maps {} replaces {} clears {} imports {} releases {} failures {} map-over-live {}, deferred maps {} (queue now {}, max {}; queued events not yet on the GPU), chunks imported ahead and discarded {}, stale after a failed CLEAR {} bytes",
                bytes >> 20, s.maps, s.replaces, s.clears, s.imports, s.releases, s.failures, s.map_over_live, g.deferred, g.queue.len(), g.deferred_max, g.discarded, g.t.stale_bytes()
            ));
        }
    }

    impl Drop for VmManager {
        fn drop(&mut self) {
            self.lock().stop = true;
            self.inner.1.notify_all();
            if let Some(w) = self.worker.take() {
                let _ = w.join();
            }
        }
    }

    /// Imports what the queue's head needs without the VM lock, then applies the queue in order.
    fn worker(inner: Arc<(Mutex<Inner>, Condvar)>, importer: Importer) {
        let (m, cv) = &*inner;
        loop {
            let (want, chunk) = {
                let mut g = m.lock().unwrap();
                loop {
                    if !g.queue.is_empty() {
                        g.drain(false);
                        cv.notify_all();
                    }
                    if !g.want.is_empty() {
                        break;
                    }
                    if g.stop {
                        return;
                    }
                    g = cv.wait(g).unwrap();
                }
                (std::mem::take(&mut g.want), g.t.chunk_size())
            };
            let done: Vec<_> = want.into_iter().map(|c| (c, importer.prepare(c, c.index * chunk, chunk))).collect();
            let mut g = m.lock().unwrap();
            for (c, r) in done {
                match r {
                    // Kept only for a queued map that still needs it and the table lacks.
                    Ok(p) if g.queue_needs(c) && !g.t.missing(c.sec, c.index * chunk, 1).is_empty() => g.k.adopt(c, p),
                    Ok(p) => {
                        g.k.discard(p);
                        g.discarded += 1;
                    }
                    // The table's import of it then fails at once (it counts the failure and
                    // makes the range unbacked) and the queue moves on.
                    Err(_) => g.k.import_failed(c),
                }
            }
            g.drain(false);
            cv.notify_all();
        }
    }
}
