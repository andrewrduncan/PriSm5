//! The Metal backend: `gpu_backend::Backend` on Apple GPUs (docs/design/backend-metal.md).
//!
//! - `engine`: the trait, queues by guest queue id, tickets, mappings, status.
//! - `queue`: a thread per guest queue running its work lists in order.
//! - `cp`: the command processor's own operations (labels, writes, copies, GDS, waits).
//! - `metal` (macOS): the device and command queues the GPU's work goes to.
//!
//! The pre-restructuring code (written against the Vulkan-shaped `gpu::hal`) is in `legacy/`,
//! not built: a parts bin for present, MetalFX and formats.

pub mod cp;
pub mod engine;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod queue;

pub use engine::{MetalBackend, MetalHost};

#[cfg(target_os = "macos")]
mod tiling;
#[cfg(target_os = "macos")]
mod swizzle_tables;
