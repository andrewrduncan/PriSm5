//! The Metal backend of `gpu::hal` (macOS; docs/gpu-backends.md). Being built: the shader path
//! first (`shader`), then devices, resources, command recording and presentation.

pub mod backend;
pub mod capture;
pub mod device;
pub mod format;
pub mod present;
pub mod shader;
pub mod store;
pub mod state;
