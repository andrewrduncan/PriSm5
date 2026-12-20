//! PriSm5's small shared utilities (ARCH-SPEC.md §9 A4), usable by every crate: the log with its
//! macros (`info!`, `warn!`, `error!`) and what differs between host architectures. Timeline marks
//! and tune switches are to follow.

pub mod hostarch;
pub mod log;
