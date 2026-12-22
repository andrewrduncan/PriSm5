//! The native AMD/Linux backend (ARCH-SPEC §2 and M8; design in
//! native-engine-session/DESIGN.md).
//!
//! Guest memory is mapped into RADV's own GPU VM at the guest's addresses (`vm`), guest RDNA code
//! is re-encoded for the host through the pinned ACO bridge, and host PM4 runs on our own amdgpu
//! contexts with timeline syncobjs as tickets (`sync`). Vulkan is used only for present and, after
//! M7a, as the per-program fallback.
//!
//! The GPU-free parts (the VM table, the ticket vocabulary) build and test on every host; the
//! parts that talk to the kernel are Linux-only.

#[cfg(target_os = "linux")]
pub mod device;
#[cfg(target_os = "linux")]
pub mod drm;
#[cfg(target_os = "linux")]
pub mod engine;
#[cfg(target_os = "linux")]
pub mod native_images;
pub mod pm4;
pub mod program;
#[cfg(target_os = "linux")]
pub mod queue;
#[cfg(target_os = "linux")]
pub mod submit;
pub mod draw_runs;
pub mod sync;
pub mod vm;
#[cfg(target_os = "linux")]
pub mod watchdog;
