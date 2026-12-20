//! The macOS host layer, owned by the Mac side (MAC-HANDOFF §6.4, §7). It starts as copies of
//! `runtime/src/platform/macos/*` (that copy goes away in a later move) plus the macOS-only
//! tuning that lived in the shared runtime under `cfg(target_os = "macos")` on the `recomp`
//! branch; the runtime reaches it through the platform calls requested in
//! docs/design/mac-requests.md. Empty on other hosts.

#[cfg(target_os = "macos")]
pub mod tls;
#[cfg(target_os = "macos")]
pub mod write_watch;
#[cfg(target_os = "macos")]
pub mod thread;
