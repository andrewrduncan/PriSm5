//! Diagnostic checkpoints (`DS_GPU_CHECKPOINTS=1`): which commands were running when the device
//! was lost. With VK_NV_device_diagnostic_checkpoints the driver keeps them; elsewhere, with
//! VK_AMD_buffer_marker, each checkpoint writes its number to a buffer twice: when the command
//! processor reaches it, and when all commands before it have ended.

use ash::vk;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// Checkpoints kept: more than the batches in flight record.
const SLOTS: usize = 1 << 16;

pub enum Markers {
    Nv(ash::nv::device_diagnostic_checkpoints::Device),
    Amd(ash::amd::buffer_marker::Device, std::sync::OnceLock<Option<Ring>>),
}

/// The buffer the numbers go to (two per slot) and what each slot's checkpoint stands for.
pub struct Ring {
    buf: vk::Buffer,
    at: usize,
    next: AtomicU32,
    names: Mutex<Vec<Name>>,
}

/// A checkpoint: its number, what it stands for and the command buffer it was recorded in.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Name {
    n: u32,
    what: u64,
    cb: u64,
}

impl Ring {
    fn new() -> Option<Ring> {
        let (buf, _, p) = super::ctx().host_buffer(8 * SLOTS as u64, vk::BufferUsageFlags::TRANSFER_DST).map_err(|e| crate::warn!("DS_GPU_CHECKPOINTS=1: no buffer for the markers ({e})")).ok()?;
        unsafe { std::ptr::write_bytes(p, 0, 8 * SLOTS) };
        Some(Ring { buf, at: p as usize, next: AtomicU32::new(1), names: Mutex::new(vec![Name::default(); SLOTS]) })
    }
}

/// The checkpoints the GPU had reached whose commands had not all ended: the next one in their
/// command buffer did not see them end. (Each recording begins and ends with one, `mark::EDGE`;
/// one that another recording of the buffer follows was its last.) `seen` gives a number's two
/// words: reached, all before it ended.
fn running(mut names: Vec<Name>, seen: impl Fn(u32) -> (bool, bool)) -> Vec<Name> {
    const BEGIN: u64 = super::mark::EDGE << 56;
    names.retain(|n| n.n != 0);
    names.sort_unstable_by_key(|n| std::cmp::Reverse(n.n));
    let mut next = std::collections::HashMap::new();
    let mut out: Vec<Name> = names.into_iter().filter(|n| next.insert(n.cb, *n).is_some_and(|later| later.what != BEGIN && seen(n.n).0 && !seen(later.n).1)).collect();
    out.reverse();
    out
}

impl Markers {
    /// Records checkpoint `m` in `cb`.
    ///
    /// # Safety
    /// `cb` is being recorded.
    pub unsafe fn record(&self, cb: vk::CommandBuffer, m: u64) {
        match self {
            Markers::Nv(d) => unsafe { d.cmd_set_checkpoint(cb, ::platform::guestspace::host(m as u64) as *const std::ffi::c_void) },
            Markers::Amd(d, ring) => {
                let Some(r) = ring.get_or_init(Ring::new) else { return };
                let n = r.next.fetch_add(1, Ordering::Relaxed);
                let slot = n as usize % SLOTS;
                r.names.lock()[slot] = Name { n, what: m, cb: vk::Handle::as_raw(cb) };
                for (k, stage) in [vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::BOTTOM_OF_PIPE].into_iter().enumerate() {
                    unsafe { (d.fp().cmd_write_buffer_marker_amd)(cb, stage, r.buf, (8 * slot + 4 * k) as u64, n) };
                }
            }
        }
    }

    /// The checkpoints of the commands that were running, after a device loss.
    pub fn read(&self, queue: vk::Queue) -> Vec<(String, u64)> {
        match self {
            Markers::Nv(d) => unsafe {
                let mut v = vec![vk::CheckpointDataNV::default(); d.get_queue_checkpoint_data_len(queue)];
                d.get_queue_checkpoint_data(queue, &mut v);
                v.iter().map(|d| (format!("{:?}", d.stage), d.p_checkpoint_marker as u64)).collect()
            },
            Markers::Amd(_, ring) => {
                let Some(Some(r)) = ring.get() else { return Vec::new() };
                let word = |i: usize| unsafe { (::platform::guestspace::host(((r.at + 4 * i)) as u64) as *const u32).read_volatile() };
                let names = r.names.lock().clone();
                running(names, |n| (word(2 * (n as usize % SLOTS)) == n, word(2 * (n as usize % SLOTS) + 1) == n)).into_iter().take(48).map(|x| (format!("#{} running", x.n), x.what)).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Name;

    #[test]
    fn running_commands_are_those_reached_and_not_ended() {
        let name = |n, cb, what| Name { n, what, cb };
        let begin = crate::gpu::vk::mark::EDGE << 56;
        let names = vec![name(5, 1, 50), Name::default(), name(1, 1, 10), name(3, 2, 30), name(2, 1, 20), name(4, 1, begin), name(6, 1, 60)];
        // 1 to 5 were reached and those before 2 ended: 4 and 5 were running, 6 not begun. 2 is the
        // last of its recording, 3 the only one of its buffer.
        let seen = |n: u32| (n <= 5, n <= 2);
        assert_eq!(super::running(names, seen).iter().map(|n| n.n).collect::<Vec<_>>(), [4, 5]);
    }
}
