//! The game's start: the program beside this one and its command line on each system.
//!
//! - Windows: `regaliant.exe` reads the chosen game from game.txt (`Paths::set_game`);
//!   `--safe-mode` for one start in safe mode.
//! - Linux and macOS: `regaliant --app <game folder or .zar>` (the runtime's `linux_main`); it has
//!   no safe mode yet. The open-files limit is raised to the hard limit for it first (Linux: the
//!   game opens many files at once).
//!
//! In the macOS app bundle the game is in `Contents/MacOS` beside the setup app; elsewhere in the
//! package's folder (`dsconfig::paths::game_exe_in`).

use dsconfig::paths::Paths;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Whether this system's game has a safe mode (`--safe-mode`).
pub const HAS_SAFE_MODE: bool = cfg!(windows);

/// The game's program for this setup app or launcher.
pub fn game_program(paths: &Paths) -> PathBuf {
    dsconfig::paths::game_exe_in(&paths.exe_dir)
}

/// The command that starts the game from `app` (the checked application folder or archive).
pub fn command(paths: &Paths, app: &Path, safe_mode: bool) -> Command {
    let mut cmd = Command::new(game_program(paths));
    cmd.current_dir(&paths.exe_dir);
    if cfg!(windows) {
        let _ = app;
        if safe_mode {
            cmd.arg("--safe-mode");
        }
    } else {
        cmd.arg("--app").arg(app);
    }
    cmd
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
