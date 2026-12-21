//! PriSm5's small shared utilities (ARCH-SPEC.md §9 A4), usable by every crate: logging (`info!`,
//! `warn!`, `error!`), the CPU's cycle counter, the run's directory and the fast hasher.

pub mod cycles;
pub mod fx;
#[macro_use]
pub mod log;
pub mod run;
