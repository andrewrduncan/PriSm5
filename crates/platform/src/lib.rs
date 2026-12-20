//! The host OS layer (ARCH-SPEC.md §2, §9 A3): `vm` (reserve, map, unmap, protect, query,
//! physical views), `guestmem` (the guest memory manager and its ordered mapping change stream),
//! write tracking, files (APR), threads, time, signals. Linux-native and Windows implementations.
//! Never depends on a backend.

#[cfg(unix)]
pub mod sys;
#[cfg(unix)]
pub mod reservation;

#[cfg(unix)]
pub mod os;
#[cfg(windows)]
pub mod os {
    pub use windows_sys::*;
}
pub mod vm;
pub mod guestmem;
pub mod address_wait;
pub mod sections;

#[cfg(unix)]
#[path = "files_unix.rs"]
pub mod files;
#[cfg(windows)]
#[path = "files_windows.rs"]
pub mod files;

#[cfg(unix)]
#[path = "cache_unix.rs"]
pub mod cache;
#[cfg(windows)]
#[path = "cache_windows.rs"]
pub mod cache;
#[cfg(unix)]
#[path = "time_unix.rs"]
pub mod time;
#[cfg(windows)]
#[path = "time_windows.rs"]
pub mod time;
#[cfg(unix)]
#[path = "stack_unix.rs"]
pub mod stack;
#[cfg(windows)]
#[path = "stack_windows.rs"]
pub mod stack;

pub mod readability;
pub mod memlock;

#[cfg(target_os = "linux")]
#[path = "write_watch_linux.rs"]
pub mod write_watch;

pub mod legacy_memory;

#[cfg(unix)]
#[path = "thread_unix.rs"]
pub mod thread;
#[cfg(windows)]
#[path = "thread_windows.rs"]
pub mod thread;

#[cfg(unix)]
#[path = "fpu_unix.rs"]
pub mod fpu;

#[cfg(unix)]
#[path = "thread_times_unix.rs"]
pub mod thread_times;
#[cfg(windows)]
#[path = "thread_times_windows.rs"]
pub mod thread_times;
