//! This run's output directory.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static RUN_DIR: OnceLock<PathBuf> = OnceLock::new();

/// This run's output directory (logs, captures); none before the program's start has set it.
pub fn run_dir() -> Option<&'static Path> {
    RUN_DIR.get().map(|p| p.as_path())
}

/// Sets the run's directory, once, at the program's start.
pub fn set_run_dir(dir: PathBuf) {
    RUN_DIR.set(dir).ok();
}
