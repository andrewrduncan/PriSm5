//! Shader-construction hooks into the existing renderer.
pub use crate::gpu::tune::precompile;
pub use crate::gpu::precompile::{created_graphics, created};
pub use crate::gpu::{submit, GFX};

/// Page entries given to `sparse_buffer_binds` in Windows, and the entries the driver got.
static BIND_ENTRIES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub fn bind_entries() -> [u64; 2] {
    [0, 1].map(|i| BIND_ENTRIES[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// Entries that follow each other in the list and in the buffer become one: binds to the same
/// memory where that runs on too, and unbinds. Only in the order given, never sorted, and never a
/// bind with an unbind: the last entry for a page stays the last (`unix/sparse.rs` has the story
/// of a version that sorted).
#[cfg(any(windows, all(test, gpu_vulkan)))]
fn merge_neighbours(input: &[ash::vk::SparseMemoryBind]) -> Vec<ash::vk::SparseMemoryBind> {
    let mut out: Vec<ash::vk::SparseMemoryBind> = Vec::with_capacity(input.len());
    for &b in input {
        if let Some(a) = out.last_mut() {
            let unbind = a.memory == ash::vk::DeviceMemory::null();
            if a.memory == b.memory
                && a.flags == b.flags
                && a.resource_offset.checked_add(a.size) == Some(b.resource_offset)
                && (unbind || a.memory_offset.checked_add(a.size) == Some(b.memory_offset))
                && let Some(size) = a.size.checked_add(b.size)
            {
                a.size = size;
                continue;
            }
        }
        out.push(b);
    }
    out
}

/// The driver's price goes by the entry, not by the bytes: 1,024 pages bound one by one took it
/// 60 ms, as one range 0.45 ms, and it unbinds alike (RX 9070 XT, AMD's Windows driver,
/// 2026-12-23), the card standing still meanwhile. `DS_MERGE_BINDS=0`: an entry a page.
#[cfg(windows)]
pub fn sparse_buffer_binds(input: &[ash::vk::SparseMemoryBind]) -> std::borrow::Cow<'_, [ash::vk::SparseMemoryBind]> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("DS_MERGE_BINDS").ok().as_deref() != Some("0"));
    let out = if on { std::borrow::Cow::Owned(merge_neighbours(input)) } else { std::borrow::Cow::Borrowed(input) };
    BIND_ENTRIES[0].fetch_add(input.len() as u64, Relaxed);
    BIND_ENTRIES[1].fetch_add(out.len() as u64, Relaxed);
    out
}
#[cfg(all(unix, gpu_vulkan))]
pub use super::sparse::binds as sparse_buffer_binds;

#[cfg(all(test, gpu_vulkan))]
mod tests {
    use super::merge_neighbours;
    use ash::vk::{self, Handle};

    const PAGE: u64 = 65536;
    fn bind(page: u64, mem: u64, mem_page: u64) -> vk::SparseMemoryBind {
        vk::SparseMemoryBind::default().resource_offset(page * PAGE).size(PAGE).memory(vk::DeviceMemory::from_raw(mem)).memory_offset(mem_page * PAGE)
    }
    /// What each page holds after the list: (memory, page of it), none when unbound.
    fn result(v: &[vk::SparseMemoryBind]) -> std::collections::BTreeMap<u64, Option<(u64, u64)>> {
        let mut m = std::collections::BTreeMap::new();
        for b in v {
            for i in 0..b.size / PAGE {
                let mem = b.memory.as_raw();
                m.insert(b.resource_offset / PAGE + i, (mem != 0).then_some((mem, b.memory_offset / PAGE + i)));
            }
        }
        m
    }

    #[test]
    fn neighbouring_pages_go_to_the_driver_as_one_entry() {
        let binds: Vec<_> = (0..64).map(|p| bind(p, 7, 100 + p)).collect();
        let out = merge_neighbours(&binds);
        assert_eq!((out.len(), out[0].size), (1, 64 * PAGE));
        assert_eq!(result(&out), result(&binds));
        let unbinds: Vec<_> = (0..64).map(|p| bind(p, 0, 0)).collect();
        let out = merge_neighbours(&unbinds);
        assert_eq!((out.len(), out[0].size), (1, 64 * PAGE));
        assert_eq!(result(&out), result(&unbinds));
        assert!(merge_neighbours(&[]).is_empty());
    }

    #[test]
    fn a_gap_another_block_or_memory_running_backwards_stays_apart() {
        for v in [
            vec![bind(0, 7, 0), bind(2, 7, 1)],
            vec![bind(0, 7, 0), bind(1, 8, 1)],
            vec![bind(0, 7, 5), bind(1, 7, 4)],
            vec![bind(1, 7, 1), bind(0, 7, 0)],
            vec![bind(0, 0, 0), bind(1, 7, 0)],
            vec![bind(0, 7, 0), bind(1, 0, 0)],
        ] {
            let out = merge_neighbours(&v);
            assert_eq!(out.len(), 2);
            assert_eq!(result(&out), result(&v));
        }
    }

    /// A page unbound and bound again in one list ends bound, whatever stands around it.
    #[test]
    fn the_last_entry_for_a_page_stays_the_last() {
        let v = [bind(1, 7, 1), bind(0, 0, 0), bind(1, 0, 0), bind(0, 7, 0), bind(1, 7, 1), bind(1, 0, 0), bind(2, 0, 0)];
        let out = merge_neighbours(&v);
        assert!(out.len() < v.len());
        assert_eq!(result(&out), result(&v));
    }
}
