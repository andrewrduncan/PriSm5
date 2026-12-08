//! The backend-neutral GPU interface (docs/gpu-backends.md).
//!
//! The emulation core (command processors, `exec`, `images`, `fe2`, `resident` ...) describes its
//! GPU work with the types here; a backend turns them into its API. The backend is chosen at
//! compile time (`backend`): Vulkan on Linux and Windows. macOS uses the Vulkan backend (on
//! MoltenVK) until the Metal backend lands.
//!
//! The migration is incremental: an area of the core moves onto `hal` one step at a time, and the
//! Vulkan backend emits exactly what that area recorded before. Until every area has moved, parts
//! of the interface have no users yet.
#![allow(dead_code)]

mod bind;
mod format;
mod state;
mod sync;
pub use bind::DescKind;
pub use format::Format;
pub use state::*;
pub use sync::*;

pub mod vulkan;
pub use vulkan as backend;

#[cfg(target_os = "macos")]
pub mod metal;

pub use backend::{BufferRange, Cmd, ImageBinding, image_binding, sampler_binding};
