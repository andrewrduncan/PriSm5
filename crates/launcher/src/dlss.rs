//! NVIDIA's DLSS files on the Display page. nvngx_dlss.dll (DLSS) and nvngx_dlssg.dll (its frame
//! generation) are NVIDIA's software under NVIDIA's license and never part of the port's package:
//! the player's own copies (README). While one is missing the page offers to fetch the missing
//! ones from NVIDIA's own DLSS SDK on GitHub (the v310.9.16 release's files, the same as
//! Streamline SDK 2.14.16's copies) once the player accepts NVIDIA's license. Each download must be
//! exactly that file (its size and SHA-256), and the game checks NVIDIA's signature before it
//! loads it, as for any copy. (Players' suggestion of 2026-11-26 evening: copying the file by hand
//! kept many from DLSS. Frame generation's file since 2026-12-01: a player who downloaded DLSS's
//! with 0.1.9 is offered the one missing.)

use crate::ui::{self, Builder};
use crate::App;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::WindowsAndMessaging::{IDOK, KillTimer, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION, MB_OK, MB_OKCANCEL, SetTimer};

/// DLSS's file's name in the upscalers folder.
pub const FILE: &str = "nvngx_dlss.dll";
/// Whether frame generation's file is offered: not while the game leaves frame generation out
/// (0.1.10, the user's word of 2026-12-02; the game's `framegen::enabled`).
const FG_OFFERED: bool = false;
/// Frame generation's.
pub const FG_FILE: &str = "nvngx_dlssg.dll";

/// One of NVIDIA's files: its name, its place in NVIDIA's DLSS SDK (the v310.9.16 release), its
/// size and SHA-256.
struct NvFile {
    name: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

const FILES: [NvFile; 2] = [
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

/// NVIDIA's license for them (shown before the download and on the page's button).
pub const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

pub const TIMER: usize = 21;
pub const ID_GET: i32 = 450;
pub const ID_LICENSE: i32 = 451;

pub struct Job {
    done: Arc<AtomicU64>,
    total: u64,
    /// "file" or "files": how many it fetches, for its texts.
    noun: &'static str,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

#[derive(Default)]
pub struct Row {
    status: usize,
    get: usize,
    job: Option<Job>,
}

fn h(v: usize) -> HWND {
    v as HWND
}

/// The row under the Display page's settings.
pub fn build(app: &mut App, page: usize) {
    let b: Builder = app.builder();
    unsafe {
        let r = (16, 428, 400, 22);
        app.dlss.status = app.put(page, b.label("", r, -1), r) as usize;
        let r = (424, 424, 180, 26);
        app.dlss.get = app.put(page, b.button("Download DLSS...", r, ID_GET), r) as usize;
        let r = (612, 424, 152, 26);
        app.put(page, b.button("NVIDIA's license", r, ID_LICENSE), r);
    }
    refresh(app);
}

/// NVIDIA's files not in the upscalers folder (of those offered).
fn missing(dir: &Path) -> Vec<&'static NvFile> {
    FILES.iter().filter(|f| (FG_OFFERED || f.name != FG_FILE) && !dir.join(f.name).is_file()).collect()
}

/// The row's text and button as things stand.
pub fn refresh(app: &App) {
    if app.dlss.status == 0 {
        return;
    }
    let miss = missing(&app.paths.upscalers());
    let text = if app.dlss.job.is_some() {
        if FG_OFFERED { "Downloading NVIDIA's DLSS files." } else { "Downloading NVIDIA's DLSS file." }
    } else if miss.is_empty() {
        if FG_OFFERED { "DLSS and frame generation: NVIDIA's files are in place." } else { "DLSS: NVIDIA's file is in the upscalers folder." }
    } else if miss.len() == 2 {
        "DLSS needs NVIDIA's files, nvngx_dlss.dll and nvngx_dlssg.dll."
    } else if miss[0].name == FG_FILE {
        "Frame generation needs NVIDIA's nvngx_dlssg.dll."
    } else {
        "DLSS needs NVIDIA's file, nvngx_dlss.dll."
    };
    unsafe {
        ui::set_text(h(app.dlss.status), text);
        ui::enable(h(app.dlss.get), !miss.is_empty() && app.dlss.job.is_none());
    }
}

pub fn command(app: &mut App, id: i32) {
    match id {
        ID_LICENSE => ui::open_url(LICENSE),
        ID_GET => start(app),
        _ => {}
    }
}

fn start(app: &mut App) {
    let dir = app.paths.upscalers();
    let miss = missing(&dir);
    if app.dlss.job.is_some() || miss.is_empty() {
        return;
    }
    let total: u64 = miss.iter().map(|f| f.size).sum();
    let names = miss.iter().map(|f| f.name).collect::<Vec<_>>().join(" and ");
    let one = miss.len() == 1;
    let noun = if one { "file" } else { "files" };
    let text = if one {
        format!(
            "Download NVIDIA's DLSS file ({names}, {} MB) from NVIDIA's DLSS SDK on GitHub?\n\nIt is NVIDIA's software. By downloading it you accept NVIDIA's license:\n{LICENSE}\n\nThe launcher checks the file and puts it in the upscalers folder.",
            (total + 500_000) / 1_000_000
        )
    } else {
        format!(
            "Download NVIDIA's DLSS files ({names}, {} MB) from NVIDIA's DLSS SDK on GitHub?\n\nThey are NVIDIA's software. By downloading them you accept NVIDIA's license:\n{LICENSE}\n\nThe launcher checks the files and puts them in the upscalers folder.",
            (total + 500_000) / 1_000_000
        )
    };
    if unsafe { ui::message(app.hwnd, &text, crate::TITLE, MB_ICONQUESTION | MB_OKCANCEL) } != IDOK {
        return;
    }
    let done = Arc::new(AtomicU64::new(0));
    let result = Arc::new(Mutex::new(None));
    let (d, r) = (done.clone(), result.clone());
    std::thread::spawn(move || {
        let out = fetch(&dir, &d);
        *r.lock().unwrap() = Some(out);
    });
    app.dlss.job = Some(Job { done, total, noun, result });
    crate::shaders::log(app, &format!("DLSS {noun}: the player accepted NVIDIA's license, the download of {names} started"));
    unsafe { SetTimer(app.hwnd, TIMER, 250, None) };
    refresh(app);
}

/// The missing files' downloads into `dir` (each resumed where an earlier try stopped), checked,
/// then named; `done` counts the bytes of all of them.
pub fn fetch(dir: &Path, done: &AtomicU64) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("the upscalers folder: {e}"))?;
    let mut before = 0u64;
    for f in missing(dir) {
        let part: PathBuf = dir.join(format!("{}.part", f.name));
        let this = AtomicU64::new(0);
        let r = std::thread::scope(|s| {
            let watch = s.spawn(|| {
                // (The whole download's count for the page: the files before this one and this one's.)
                while done.load(Relaxed) != u64::MAX {
                    done.store(before + this.load(Relaxed), Relaxed);
                    if this.load(Relaxed) >= f.size {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            });
            let r = crate::update::download(f.url, &part, f.size, &this);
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

pub fn tick(app: &mut App) {
    let Some(job) = &app.dlss.job else {
        unsafe { KillTimer(app.hwnd, TIMER) };
        return;
    };
    let r = job.result.lock().unwrap().take();
    let Some(r) = r else {
        app.set_status(&format!("Downloading NVIDIA's DLSS {}: {} of {} MB.", job.noun, job.done.load(Relaxed) / 1_000_000, (job.total + 500_000) / 1_000_000));
        return;
    };
    unsafe { KillTimer(app.hwnd, TIMER) };
    let noun = job.noun;
    app.dlss.job = None;
    let (is, were) = if noun == "file" { ("is", "was") } else { ("are", "were") };
    match r {
        Ok(()) => {
            crate::shaders::log(app, &format!("DLSS {noun}: downloaded and checked"));
            app.set_status(&format!("NVIDIA's DLSS {noun} {is} ready."));
            let text = match (app.running.is_some(), FG_OFFERED) {
                (true, true) => "DLSS is ready from the game's next start. Choose it in SETTINGS > PC, Anti-Aliasing, and Frame Generation under Graphics & Display.",
                (false, true) => "DLSS is ready. Choose it in the game's SETTINGS > PC tab, Anti-Aliasing, and Frame Generation under Graphics & Display.",
                (true, false) => "DLSS is ready from the game's next start. Then choose it in SETTINGS > PC, Anti-Aliasing.",
                (false, false) => "DLSS is ready. Choose it in the game's SETTINGS > PC tab, Anti-Aliasing.",
            };
            unsafe { ui::message(app.hwnd, text, crate::TITLE, MB_ICONINFORMATION | MB_OK) };
        }
        Err(e) => {
            crate::shaders::log(app, &format!("DLSS {noun}: not downloaded: {e}"));
            app.set_status(&format!("NVIDIA's DLSS {noun} {were} not downloaded."));
            let own = if FG_OFFERED { "nvngx_dlss.dll and nvngx_dlssg.dll" } else { "nvngx_dlss.dll" };
            let text = format!("NVIDIA's DLSS {noun} could not be downloaded: {e}.\n\nYou can copy your own {own} into the upscalers folder instead.");
            unsafe { ui::message(app.hwnd, &text, crate::TITLE, MB_ICONERROR | MB_OK) };
        }
    }
    refresh(app);
}
