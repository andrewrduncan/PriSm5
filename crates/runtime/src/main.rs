//! prism5: runs the PS5 Demon's Souls executable (PPSA01341 01.007.000) natively
//! on Windows x86-64 with high-level emulation of the PS5 system libraries.

// No console window: players start it from the launcher or Explorer (redirected output still
// reaches development tools).
#![cfg_attr(windows, windows_subsystem = "windows")]

#[macro_use]
mod hostarch;
mod platform;
mod boot;
include!("diagnostics.rs");
#[macro_use]
mod log;
mod runs;
mod ehframe;
mod control;
mod cursor;
mod achievements;
mod audio;
mod moviesync;
mod audio_decode;
mod video_decode;
mod cpucheck;
#[cfg_attr(unix, path = "platform/unix/exception.rs")]
mod exception;
mod text_hooks;
mod gpu;
#[cfg_attr(unix, path = "platform/unix/guestprof.rs")]
mod guestprof;
mod heap;
mod heapsites;
#[cfg_attr(unix, path = "platform/unix/hosted.rs")]
mod hosted;
mod hostcensus;
mod placement;
#[cfg_attr(unix, path = "platform/unix/hostload.rs")]
mod hostload;
mod hle;
mod input;
pub mod touchsticks;
mod loader;
#[cfg(windows)]
mod pspad;
#[cfg(unix)]
#[path = "platform/unix/pspad.rs"]
mod pspad;
mod mem;
mod vm_observer;
#[cfg(target_os = "linux")]
mod native_vm;
mod memlock;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod moduleplace;
mod sections;
mod spatial;
mod patch;
mod pcsettings;
#[cfg(windows)]
mod perfhud;
#[cfg(unix)]
#[path = "platform/unix/perfhud.rs"]
mod perfhud;
mod jobidle;
#[cfg(any(target_os = "linux", windows))]
mod searchers;
mod bench;
mod camhook;
mod gamestep;
mod framecap;
mod game;
mod session;
mod dispmode;
mod display;
#[cfg_attr(unix, path = "platform/unix/displayclock.rs")]
mod displayclock;
mod jitter;
mod engine;
mod thread;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod native;
mod startprogress;
mod titlefix;
mod vgdiag;
mod cullread;
mod cpudraw;
mod titlemem;
mod gtasize;
#[cfg(not(target_arch = "x86_64"))]
mod nbasize;
#[cfg(not(target_arch = "x86_64"))]
mod uerange;
mod overdue;
mod gtaslots;
mod gtawatch;
mod textbox;
mod hdr;
mod shaderprog;
mod touchview;
mod userpause;
mod overlay;
mod panel;
mod uistate;
#[cfg_attr(unix, path = "platform/unix/vrr.rs")]
mod vrr;
mod tls;
// The shared self-play also contains the Windows launcher's tour/preparation entry points.
#[cfg_attr(unix, allow(dead_code))]
mod prepplay;
mod quit;

#[cfg(windows)]
include!("windows_main.rs");
#[cfg(unix)]
include!("linux_main.rs");
#[cfg(not(any(windows, unix)))]
compile_error!("PriSm5 supports Windows and Linux x86-64");
