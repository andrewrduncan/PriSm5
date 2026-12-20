//! Host services used by the native guest loader. Windows implementations retain the original
//! APIs; Linux keeps the host FS base intact and gives patched guest TLS its own GS area.
#[cfg(unix)]
#[path = "unix/sys.rs"]
pub mod sys;
#[cfg(windows)]
#[path = "windows/tls.rs"]
pub mod tls;
#[cfg(target_os = "linux")]
#[path = "linux/tls.rs"]
pub mod tls;
#[cfg(target_os = "macos")]
#[path = "macos/tls.rs"]
pub mod tls;
#[cfg(windows)]
#[path = "windows/cache.rs"]
mod cache;
#[cfg(unix)]
#[path = "unix/cache.rs"]
mod cache;
pub use cache::flush_instruction_cache;

#[cfg(unix)]
#[path = "unix/vm.rs"]
pub mod vm;
pub mod guestvm;
#[cfg(unix)]
#[path = "unix/signals.rs"]
pub mod signals;
#[cfg(unix)]
#[path = "unix/files.rs"]
pub mod files;
#[cfg(windows)]
#[path = "windows/loader_hooks.rs"]
pub mod loader_hooks;
#[cfg(unix)]
#[path = "unix/loader_hooks.rs"]
pub mod loader_hooks;
#[cfg(windows)]
#[path = "windows/stack.rs"]
pub mod stack;
#[cfg(unix)]
#[path = "unix/stack.rs"]
pub mod stack;
#[cfg(windows)]
#[path = "windows/time.rs"]
pub mod time;
#[cfg(unix)]
#[path = "unix/time.rs"]
pub mod time;
#[cfg(windows)]
#[path = "windows/files.rs"]
pub mod files;
#[cfg(windows)]
#[path = "windows/file_hooks.rs"]
pub mod file_hooks;
#[cfg(unix)]
#[path = "unix/file_hooks.rs"]
pub mod file_hooks;
#[cfg(unix)]
#[path = "unix/frontend.rs"]
pub mod frontend;
pub mod graphics;

#[cfg(windows)]
pub mod os { pub use windows_sys::*; pub use std::os::windows::ffi::OsStrExt; }
#[cfg(unix)]
#[path = "unix/os.rs"]
pub mod os;

#[cfg(windows)]
pub mod controller {
    pub use windows_sys::Win32::UI::Input::XboxController::*;
    pub fn prompt_style() -> u8 { 2 }
    pub fn poll_disconnected() -> bool { false }
    pub fn initial_sample_active() -> bool { false }
}
#[cfg(unix)]
#[path = "unix/controller.rs"]
pub mod controller;

#[cfg(windows)]
#[path = "windows/thread_times.rs"]
pub mod thread_times;
#[cfg(unix)]
#[path = "unix/thread_times.rs"]
pub mod thread_times;

#[cfg(all(test, unix))]
#[path = "unix/mem_tests.rs"]
mod mem_tests;

#[cfg(unix)]
#[path = "unix/text.rs"]
pub mod text;

#[cfg(unix)]
#[path = "unix/fpu.rs"]
pub mod fpu;

#[cfg(target_os = "linux")]
#[path = "linux/cpusample.rs"]
pub mod cpusample;
#[cfg(target_os = "linux")]
#[path = "linux/write_watch.rs"]
pub mod write_watch;
#[cfg(target_os = "macos")]
#[path = "macos/write_watch.rs"]
pub mod write_watch;

#[cfg(unix)]
#[path = "unix/present_timing.rs"]
pub mod present_timing;

#[cfg(unix)]
#[path = "unix/prepare.rs"]
pub mod prepare;

#[cfg(unix)]
#[path = "unix/stalls.rs"]
pub mod stalls;

#[cfg(unix)]
#[path = "unix/sparse.rs"]
pub mod sparse;

#[cfg(unix)]
#[path = "unix/steady.rs"]
pub mod steady;

#[cfg(unix)]
#[path = "unix/hang.rs"]
pub mod hang;

#[cfg(windows)]
#[path = "windows/memory_diagnostics.rs"]
pub mod memory_diagnostics;
#[cfg(unix)]
#[path = "unix/memory_diagnostics.rs"]
pub mod memory_diagnostics;
