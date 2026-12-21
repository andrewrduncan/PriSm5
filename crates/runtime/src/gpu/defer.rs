//! Deferred command recording, as the core sees it.
//!
//! On Vulkan, a batch's commands can be recorded into lists on the command processors' threads and
//! replayed into the driver on the submission thread (`vk::defer`, `tune record_defer`). The Metal
//! backend records straight into its command buffers, so there the recorder is never wanted and
//! every entry point is the "not claimed" path: nothing kept, externals run now.

#[cfg(gpu_vulkan)]
pub use super::vk::defer::{abandon, claim, end_fused, external, flush, release, seam_mark, set_part, status, wanted, Cut, Lists, Seams, SEAM_LEAD, SEAM_TAIL, SEAM_WB, SKIP_BEGIN, SKIP_END};

/// The command buffer a list's raw handle names (`Lists::pre_raw`).
#[cfg(gpu_vulkan)]
pub fn cmd_from_raw(raw: u64) -> crate::gpu::hal::CmdBuffer {
    <ash::vk::CommandBuffer as ash::vk::Handle>::from_raw(raw)
}
