//! PriSm5's small shared utilities (ARCH-SPEC.md §9 A4), usable by every crate: the log with its
//! macros (`info!`, `warn!`, `error!`), host architecture operations and the in-memory hash utility.
//! Timeline marks and tune switches are to follow.

pub mod fx;
pub mod hostarch;
pub mod log;
