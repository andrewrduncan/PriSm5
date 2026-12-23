//! prism5: runs the PS5 Demon's Souls executable (PPSA01341 01.007.000) natively
//! on Windows x86-64 with high-level emulation of the PS5 system libraries.

// No console window: players start it from the launcher or Explorer (redirected output still
// reaches development tools).
#![cfg_attr(windows, windows_subsystem = "windows")]

/// A diagnosis switch's value, read from the environment once and remembered: for checks on
/// paths every packet, draw, upload or library call passes (reading the environment takes its
/// lock and walks every variable). `gpu::env_reads_tests` refuses new unremembered reads.
macro_rules! env_once {
    ($name:literal) => {{
        static VALUE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        VALUE.get_or_init(|| std::env::var($name).ok()).as_deref()
    }};
}

#[macro_use]
mod hostarch;
mod platform;
mod boot;
include!("diagnostics.rs");
/// The commit this program was built from (build.rs), in one piece with its label: launchers read
/// it out of the file and refuse a program that is not the commit its name says.
pub(crate) const BUILT_FROM: &str = concat!("prism5-commit:", env!("PRISM5_COMMIT"), ";");

#[cfg(test)]
mod built_from_tests {
    /// One label and one closing mark, a commit or "unknown" between: what the launchers look for.
    #[test]
    fn the_commit_is_one_marked_word() {
        let c = super::BUILT_FROM.strip_prefix("prism5-commit:").and_then(|c| c.strip_suffix(';')).expect("marked");
        assert!(!c.is_empty() && c.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'), "{c}");
    }
}
// (Logging is prism-util's; its macros stay `info!` and `crate::info!` here.)
#[macro_use]
extern crate prism_util;
#[allow(unused_imports)]
use prism_util::{debug, error, info, log, trace, warn};
mod runs;
mod ehframe;
mod control;
mod achievements;
mod audio;
mod moviesync;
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
mod loader;
#[cfg(windows)]
mod pspad;
#[cfg(unix)]
#[path = "platform/unix/pspad.rs"]
mod pspad;
mod mem;
mod vm_observer;
mod pagetrack;
mod remapgate;
mod memlock;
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
mod bench;
mod camhook;
mod gamestep;
mod framecap;
mod game;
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
mod gtaslots;
mod gtawatch;
mod textbox;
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
