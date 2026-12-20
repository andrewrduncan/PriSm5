//! Guest write watching on macOS: not available. Linux tracks written pages with userfaultfd's
//! asynchronous write protection (`platform::write_watch`), which raises no faults; macOS has no
//! counterpart, and fault-based tracking could not run under Rosetta 2, which ends the process on
//! a protection fault in an AVX store. (The native arm64 build could fault-track; not tried.)
//! The renderer falls back to its own tracking.

pub fn detail() -> [u64; 7] { [0; 7] }
pub fn play_telemetry() -> bool { false }
pub fn enabled() -> bool { false }
/// Nothing to set up; the caller logs `status()`.
pub fn initialize() {}
pub fn take(_base: u64, _size: u64, _out: &mut Vec<u64>) -> Option<()> { None }
pub fn remapped(_base: u64, _size: u64) {}
pub fn host_write(_base: u64, _size: u64, _begin: bool) {}
pub fn counters() -> [u64; 7] { [0; 7] }
pub fn status() -> String { "macOS write watch: none (no userfaultfd)".into() }
pub fn check() -> Result<(), String> { Err("no write watch on macOS".into()) }
