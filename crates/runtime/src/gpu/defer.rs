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

#[cfg(gpu_metal)]
pub use metal::*;

#[cfg(gpu_metal)]
mod metal {
    use crate::gpu::hal;

    pub const SEAM_WB: usize = 0;
    pub const SEAM_LEAD: usize = 1;
    pub const SEAM_TAIL: usize = 2;
    pub const SKIP_BEGIN: u8 = 1;
    pub const SKIP_END: u8 = 2;

    pub type ExternalFn = Box<dyn FnOnce(hal::CmdBuffer) + Send>;

    pub fn wanted(_bit: u64) -> bool {
        false
    }
    pub fn claim(_cbs: [hal::CmdBuffer; 2]) {}
    pub fn release() -> Lists {
        Lists
    }
    pub fn abandon() {}
    pub fn flush() {}
    pub fn status() -> String {
        String::new()
    }
    pub fn set_part(_run: u64, _pure: bool) {}
    pub fn seam_mark(_cb: hal::CmdBuffer, _kind: usize, _begin: bool) {}
    pub fn cmd_from_raw(_raw: u64) -> hal::CmdBuffer {
        unreachable!("no deferred lists without the Vulkan backend")
    }
    pub fn end_fused(cb: hal::CmdBuffer) {
        hal::end(cb).ok();
    }
    /// Runs `f` on `cb` now (nothing is deferred).
    pub fn external(cb: hal::CmdBuffer, f: ExternalFn) {
        f(cb)
    }

    #[derive(Clone, Copy, Default)]
    pub struct Seams {
        pub has: [bool; 3],
        pub pure_run: u64,
        pub run: u64,
    }

    #[derive(Clone, Copy)]
    pub struct Cut {
        pub kind: usize,
        pub light: bool,
    }

    /// No lists: `wanted` is always false, so a batch never has any.
    pub struct Lists;

    impl Lists {
        pub fn replay(self) {}
        pub fn trim_pre_copies(&mut self, _srcs: &[hal::Buffer], _dst: hal::Buffer, _out: &[(u64, u64)]) -> bool {
            false
        }
        pub fn replay_cut(self, _cuts: &[Cut]) {}
        pub fn has_main(&self) -> bool {
            false
        }
        pub fn pre_raw(&self) -> u64 {
            0
        }
        pub fn pre_seams(&self) -> [bool; 3] {
            [false; 3]
        }
        pub fn seams(&self) -> Seams {
            Seams::default()
        }
        pub fn play_part(&mut self, _which: usize, _into: Option<hal::CmdBuffer>, _skip: u8, _cuts: &[Cut]) {}
    }
}
