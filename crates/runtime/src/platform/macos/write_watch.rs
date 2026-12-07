//! Guest write watching on macOS: not available. Linux tracks written pages with userfaultfd's
//! asynchronous write protection (`platform/unix/write_watch.rs`), which raises no faults;
//! macOS has no counterpart, and fault-based tracking cannot run under Rosetta 2, which ends
//! the process on a protection fault in an AVX store. The renderer falls back to its own
//! tracking (`gpu::resident`).

pub fn detail() -> [u64; 7] { [0; 7] }
pub fn play_telemetry() -> bool { false }
pub fn enabled() -> bool { false }
pub fn initialize() {
    crate::info!("macOS write watch: none (no userfaultfd)");
}
pub fn take(_base: u64, _size: u64, _out: &mut Vec<u64>) -> Option<()> { None }
pub fn remapped(_base: u64, _size: u64) {}
pub fn host_write(_base: u64, _size: u64, _begin: bool) {}
pub fn counters() -> [u64; 7] { [0; 7] }
pub fn status() -> String { "macOS write watch: none".into() }
pub fn check() -> Result<(), String> { Err("no write watch on macOS".into()) }
