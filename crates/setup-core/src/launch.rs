//! The game's start: the program beside this one and its command line on each system.
//!
//! - Every system: `prism5 --app <game folder, .zar or .pkg>` (the runtime's `windows_main` and
//!   `linux_main`; without `--app` the Windows game would take the old launcher's chosen game from
//!   game.txt). Windows: `--safe-mode` for one start in safe mode; Linux and macOS have none yet.
//!   The open-files limit is raised to the hard limit for it first (Linux: the game opens many
//!   files at once).
//!
//! - macOS: the game (x86-64, under Rosetta 2) is started with `ROSETTA_ADVERTISE_AVX=1`, which
//!   makes Rosetta report the AVX and AVX2 it translates: without it the game's CPU check
//!   (`cpucheck`) finds them missing and the game ends at once ("This processor lacks
//!   instructions the game's code uses").
//!
//! In the macOS app bundle the game is in `Contents/MacOS` beside PriSm5 OS; elsewhere in the
//! package's folder (`dsconfig::paths::game_exe_in`).

use dsconfig::paths::Paths;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Whether this system's game has a safe mode (`--safe-mode`).
pub const HAS_SAFE_MODE: bool = cfg!(windows);

/// The game's program beside PriSm5 OS.
pub fn game_program(paths: &Paths) -> PathBuf {
    dsconfig::paths::game_exe_in(&paths.exe_dir)
}

/// The command that starts the game from `app` (the checked application folder or archive).
pub fn command(paths: &Paths, app: &Path, safe_mode: bool) -> Command {
    let mut cmd = Command::new(game_program(paths));
    cmd.current_dir(&paths.exe_dir);
    cmd.arg("--app").arg(app);
    if cfg!(windows) && safe_mode {
        cmd.arg("--safe-mode");
    }
    if cfg!(target_os = "macos") {
        cmd.env("ROSETTA_ADVERTISE_AVX", "1");
    }
    // (Windows' installed layout: the cache folder this program resolved, `cachemove`.)
    crate::cachemove::hand_over(&mut cmd, paths);
    cmd
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(target_os = "macos")]
    fn macos_start_asks_rosetta_for_avx() {
        let tmp = std::env::temp_dir();
        let p = dsconfig::paths::Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: tmp.clone(), user: tmp.clone(), cache: tmp.clone(), root: None };
        let c = super::command(&p, std::path::Path::new("/games/x-app0"), false);
        assert!(c.get_envs().any(|(k, v)| k == "ROSETTA_ADVERTISE_AVX" && v == Some(std::ffi::OsStr::new("1"))));
        assert_eq!(c.get_args().collect::<Vec<_>>(), ["--app", "/games/x-app0"]);
    }
}

/// Raises this process's open-files limit to its hard limit, which the game then inherits (no-op
/// off Linux).
pub fn raise_open_files() {
    #[cfg(all(unix, not(target_os = "macos")))]
    unsafe {
        let mut r = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) == 0 && r.rlim_cur < r.rlim_max {
            r.rlim_cur = r.rlim_max;
            libc::setrlimit(libc::RLIMIT_NOFILE, &r);
        }
    }
}
