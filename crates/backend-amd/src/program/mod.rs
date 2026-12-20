//! Programs (DESIGN.md §4): guest code re-encoded for the host through the ACO bridge.

#[cfg(target_os = "linux")]
pub mod aco;
#[cfg(target_os = "linux")]
pub mod graphics;
pub mod store;
