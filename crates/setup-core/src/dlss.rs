//! NVIDIA's DLSS files. nvngx_dlss.dll (DLSS) and nvngx_dlssg.dll (its frame generation) are
//! NVIDIA's software under NVIDIA's license and never part of PriSm5's package: the player's own
//! copies (README). While one is missing, PriSm5 offers to fetch it from NVIDIA's own DLSS SDK on
//! GitHub (the v310.9.16 release's files, the same as Streamline SDK 2.14.16's copies) once the
//! player accepts NVIDIA's license. Each download must be exactly that file (its size and
//! SHA-256), and the game checks NVIDIA's signature before it loads it, as for any copy. Windows
//! only (DLSS is a Windows library; the download goes through WinHTTP).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// DLSS's file's name in the upscalers folder.
pub const FILE: &str = "nvngx_dlss.dll";
/// Frame generation's.
pub const FG_FILE: &str = "nvngx_dlssg.dll";
/// Whether frame generation's file is offered: not while the game leaves frame generation out
/// (the game's `framegen::enabled`).
pub const FG_OFFERED: bool = false;
/// NVIDIA's license for them (shown before the download).
pub const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

/// One of NVIDIA's files: its name, its place in NVIDIA's DLSS SDK (the v310.9.16 release), its
/// size and SHA-256.
#[derive(Debug, PartialEq, Eq)]
pub struct NvFile {
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const FILES: [NvFile; 2] = [
    NvFile {
        name: FILE,
        url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll",
        size: 58_956_912,
        sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
    },
    NvFile {
        name: FG_FILE,
        url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssg.dll",
        size: 7_506_544,
        sha256: "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7",
    },
];

/// Whether this system is offered the download (Windows).
pub fn offered() -> bool {
    cfg!(windows)
}

/// NVIDIA's files not in the upscalers folder `dir` (of those offered).
pub fn missing(dir: &Path) -> Vec<&'static NvFile> {
    FILES.iter().filter(|f| (FG_OFFERED || f.name != FG_FILE) && !dir.join(f.name).is_file()).collect()
}

/// The bytes of `files` together.
pub fn total(files: &[&NvFile]) -> u64 {
    files.iter().map(|f| f.size).sum()
}

/// Bytes as whole megabytes (rounded).
pub fn mb(b: u64) -> u64 {
    (b + 500_000) / 1_000_000
}

/// The missing files' downloads into `dir` (each resumed where an earlier try stopped), checked,
/// then named; `done` counts the bytes of all of them.
pub fn fetch(dir: &Path, done: &AtomicU64) -> Result<(), String> {
    if !offered() {
        return Err("NVIDIA's DLSS files are for Windows".into());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("the upscalers folder: {e}"))?;
    let mut before = 0u64;
    for f in missing(dir) {
        let part: PathBuf = dir.join(format!("{}.part", f.name));
        let this = AtomicU64::new(0);
        let r = std::thread::scope(|s| {
            let watch = s.spawn(|| {
                // (The whole download's count: the files before this one and this one's.)
                loop {
                    done.store(before + this.load(Relaxed), Relaxed);
                    if this.load(Relaxed) >= f.size {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            });
            let r = crate::winhttp::download(f.url, &part, f.size, &this);
            this.store(f.size, Relaxed);
            let _ = watch.join();
            r
        });
        r?;
        let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let sha = dsconfig::sha::file_sha256(&part).map_err(|e| format!("reading the download: {e}"))?;
        if got != f.size || !sha.eq_ignore_ascii_case(f.sha256) {
            let _ = std::fs::remove_file(&part);
            return Err(format!("the download of {} is not NVIDIA's file as released", f.name));
        }
        let to = dir.join(f.name);
        if to.exists() {
            // (One appeared meanwhile, the player's own: it stays.)
            let _ = std::fs::remove_file(&part);
        } else {
            std::fs::rename(&part, &to).map_err(|e| format!("naming {}: {e}", f.name))?;
        }
        before += f.size;
        done.store(before, Relaxed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_counts_only_the_offered_files() {
        let d = std::env::temp_dir().join(format!("setup-core-dlss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let m = missing(&d);
        assert_eq!(m.len(), if FG_OFFERED { 2 } else { 1 });
        assert_eq!(m[0].name, FILE);
        assert_eq!(mb(total(&m)), 59);
        std::fs::write(d.join(FILE), b"x").unwrap();
        assert_eq!(missing(&d).len(), if FG_OFFERED { 1 } else { 0 });
        if !offered() {
            assert!(fetch(&d, &AtomicU64::new(0)).is_err());
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}
