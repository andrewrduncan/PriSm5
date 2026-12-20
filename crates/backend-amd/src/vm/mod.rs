//! The VM manager (DESIGN.md §3): guest memory at its own addresses in the GPU VM that RADV and
//! our contexts share. `table` holds the rules; `kernel` carries them out on the shared device.

pub mod table;
#[cfg(target_os = "linux")]
pub mod kernel;

#[cfg(target_os = "linux")]
pub use manager::VmManager;

#[cfg(target_os = "linux")]
mod manager {
    use super::kernel::{DrmKernel, SectionFiles};
    use super::table::{Section, Stats, Table};
    use crate::device::Device;
    use crate::sync::TicketSet;
    use std::sync::{Arc, Mutex};

    /// Section offset space per imported BO (`DS_NATIVE_CHUNK_MB`, default 32: under udmabuf's
    /// default 64 MiB size limit).
    pub fn chunk_bytes() -> u64 {
        let mb = std::env::var("DS_NATIVE_CHUNK_MB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| (1..=1024).contains(&m)).unwrap_or(32);
        mb << 20
    }

    /// The table and the kernel behind one lock (the VM lock: a leaf below guestmem's table
    /// lock, never held across a fence wait).
    pub struct VmManager {
        inner: Mutex<(Table, DrmKernel)>,
    }

    impl VmManager {
        /// Reserves the guest range in libdrm's VA allocator and starts empty.
        pub fn new(dev: Arc<Device>, files: Arc<dyn SectionFiles>, guest: (u64, u64)) -> Result<VmManager, String> {
            let mut k = DrmKernel::new(dev, files)?;
            k.reserve(guest.0, guest.1 - guest.0)?;
            Ok(VmManager { inner: Mutex::new((Table::new(chunk_bytes()), k)) })
        }

        /// A guest mapping was committed (seq order, exactly once). Never waits for GPU work.
        /// Returns the bytes the GPU cannot reach (private memory or a failed import/map).
        pub fn mapped(&self, va: u64, len: u64, src: Option<(Section, u64)>, submitted: &TicketSet) -> u64 {
            let mut g = self.inner.lock().unwrap();
            let (t, k) = &mut *g;
            t.mapped(k, va, len, src, submitted)
        }

        /// A guest mapping is going: it stays on the GPU until `submitted` completes.
        pub fn unmapping(&self, va: u64, len: u64, submitted: &TicketSet) {
            self.inner.lock().unwrap().0.unmapping(va, len, submitted);
        }

        /// Retires tombstones and chunks `completed` allows (the retire thread).
        pub fn retire(&self, completed: &TicketSet) -> usize {
            let mut g = self.inner.lock().unwrap();
            let (t, k) = &mut *g;
            t.retire(k, completed)
        }

        /// Runs `f` with the BO list handle under the VM lock, so no chunk can be released and
        /// no mapping change slip between building the list and the submit that uses it.
        pub fn with_bo_list<R>(&self, f: impl FnOnce(u32) -> R) -> Result<R, String> {
            let mut g = self.inner.lock().unwrap();
            let h = g.1.bo_list()?;
            Ok(f(h))
        }

        pub fn gpu_live(&self, va: u64, len: u64) -> bool {
            self.inner.lock().unwrap().0.gpu_live(va, len)
        }

        pub fn unbacked_in(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
            self.inner.lock().unwrap().0.unbacked_in(va, len)
        }

        pub fn pending(&self) -> Option<TicketSet> {
            self.inner.lock().unwrap().0.pending()
        }

        pub fn status(&self, out: &mut String) {
            let g = self.inner.lock().unwrap();
            let s: Stats = g.0.stats();
            let (n, bytes) = g.0.imported();
            out.push_str(&format!(
                "vm: {n} chunks ({} MiB pinned), maps {} replaces {} clears {} imports {} releases {} failures {} map-over-live {}",
                bytes >> 20, s.maps, s.replaces, s.clears, s.imports, s.releases, s.failures, s.map_over_live
            ));
        }
    }
}
