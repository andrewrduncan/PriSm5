//! The game's start, as PriSm5's home screen shows it (`crates/os`, its Playing screen): when
//! `PRISM5_PROGRESS` names a file, a thread rewrites it four times a second with where the start
//! has got to, until the game's first frame, when it says `ready` and stops.
//!
//! The file is one line: `<fraction>\t<text>`, the fraction from 0 to 1, or -1 for a step whose
//! length isn't known; or `ready`. (Written beside and renamed over, so a reader never sees half.)

use std::sync::atomic::{AtomicU8, Ordering};

/// Where the start is.
static STAGE: AtomicU8 = AtomicU8::new(LOADING);

pub const LOADING: u8 = 0;
/// A module's translation, kept from an earlier start, being read.
pub const LOADING_CODE: u8 = 1;
/// A module being translated (`recomp::progress` counts it).
pub const TRANSLATING: u8 = 2;
/// The code is ready; the game is starting up to its first frame.
pub const STARTING: u8 = 3;

pub fn set(stage: u8) {
    STAGE.store(stage, Ordering::Relaxed);
}

/// Starts the writer, if the home screen asked for one.
pub fn start() {
    let Some(path) = std::env::var_os("PRISM5_PROGRESS").map(std::path::PathBuf::from) else { return };
    let tmp = path.with_extension("tmp");
    let write = move |line: &str| {
        if std::fs::write(&tmp, line).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    };
    let _ = std::thread::Builder::new().name("start-progress".into()).spawn(move || loop {
        if crate::gpu::capture::flips() > 0 {
            write("ready\n");
            return;
        }
        let line = match STAGE.load(Ordering::Relaxed) {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            TRANSLATING => {
                let (done, total, attempt) = recomp::progress::get();
                if total == 0 {
                    "-1\tTranslating the game's code\n".to_string()
                } else {
                    let f = done as f64 / total as f64;
                    let again = if attempt > 0 { ", once more for its far jumps" } else { "" };
                    format!("{f:.4}\tTranslating the game's code for this computer (first start only{again})\n")
                }
            }
            LOADING_CODE => "-1\tLoading the game's translated code\n".to_string(),
            STARTING => "-1\tStarting the game\n".to_string(),
            _ => "-1\tLoading the game\n".to_string(),
        };
        write(&line);
        std::thread::sleep(std::time::Duration::from_millis(250));
    });
}
