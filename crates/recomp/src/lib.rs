//! Ahead-of-time translation of a title's x86-64 code to the host's instruction set (arm64), so
//! that on a host without an x86 translator (macOS after Rosetta) the title's code runs native.
//!
//! This first part is the analysis: a module's image as it is loaded, its functions (from its
//! `.eh_frame`), every instruction decoded, and an inventory of what a translation has to cover
//! (indirect branches, instruction sets, atomics, segment use).

pub mod a64;
pub mod cache;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod difftest;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod exec;
pub mod state;
pub mod image;
pub mod lift;
pub mod glue;
pub mod f80;
pub mod interp;
pub mod mmx;
pub mod inventory;
pub mod translate;
pub mod patches;
pub mod progress;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod rt;
pub mod reloc;
#[cfg(target_os = "macos")]
pub mod dirty;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod fntest;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod native;

#[path = "../../runtime/src/ehframe.rs"]
pub mod ehframe;
