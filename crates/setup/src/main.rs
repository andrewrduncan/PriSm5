//! prism5-setup: sets up and starts PriSm5, which runs PS5 games natively, on Windows, Linux
//! and macOS. One egui codebase for the three systems (docs/setup-app.md); its logic is
//! `setup_core`'s and `dsconfig`'s, shared with the game and the Windows launcher.
//!
//! - Game: the game folder, its `.zar` archive or a debug `.pkg` package, checked when chosen (the
//!   title and its profile when PriSm5 has one, the decrypted executable and libraries, the data
//!   folders), kept once it passes; Convert to .zar for a folder or package; what this computer
//!   brings.
//! - Install: the game made an app of this system, with its own icon (`setup_core::install`).
//! - Settings: the game's defaults for the next start (`setup_core::settings`).
//! - Saves: the saves, their backups, restore and import (`setup_core::saves`).
//! - Shaders: Prepare shaders (the game's own preparation in the background: progress, time
//!   left, Stop and resume, compiler threads, the level tour where the game's profile has one,
//!   "Prepare automatically after an update", the last run's result; `setup_core::shaders`).
//! - Play, Open logs.
//!
//! `prism5-setup --check <folder, .zar or .pkg>` checks a game without the window (exit 0 when it
//! passes); `--convert <folder or .pkg> [--out <file.zar>]` converts a game into a `.zar` (beside
//! it by default; checked byte for byte, the original kept; exit 0 done, 12 stopped by Ctrl+C,
//! 1 failed); `--shot <file.png>` writes the app's own window to a PNG once it has drawn, then
//! closes (layout checks; `--shot-after <seconds>` waits that long first, e.g. for a running
//! preparation's progress); `--page <name>` shows that page first; `--version`.
//! `prism5-setup --prepare [--threads N] [--tour]` prepares the chosen game's shaders without the
//! window, as the Shaders page does (its progress printed; its result kept for the page).

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod game_page;
mod install_page;
mod pages;
mod saves_page;
mod settings_page;
mod shaders_page;

use std::path::PathBuf;

pub const TITLE: &str = "PriSm5 setup";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> std::process::ExitCode {
    let mut args = std::env::args_os().skip(1);
    let mut shot: Option<PathBuf> = None;
    let mut shot_after = 0.0f64;
    let mut page = app::Page::Game;
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--version") => {
                println!("prism5-setup {VERSION}");
                return std::process::ExitCode::SUCCESS;
            }
            Some("--check") => {
                let Some(dir) = args.next() else {
                    eprintln!("--check needs a game folder, .zar archive or .pkg package");
                    return std::process::ExitCode::from(2);
                };
                let c = setup_core::game::check(std::path::Path::new(&dir));
                println!("{}", c.text);
                return if c.ok() { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
            }
            Some("--prepare") => return prepare(args.collect()),
            Some("--convert") => return convert(args.collect()),
            Some("--shot") => shot = args.next().map(PathBuf::from),
            Some("--shot-after") => match args.next().and_then(|s| s.to_str().and_then(|s| s.parse::<f64>().ok())).filter(|s| (0.0..=600.0).contains(s)) {
                Some(s) => shot_after = s,
                None => {
                    eprintln!("--shot-after needs seconds (0..600)");
                    return std::process::ExitCode::from(2);
                }
            },
            Some("--page") => match args.next().and_then(|p| p.to_str().and_then(app::Page::from_name)) {
                Some(p) => page = p,
                None => {
                    eprintln!("--page needs a page: game, install, settings, shaders or saves");
                    return std::process::ExitCode::from(2);
                }
            },
            _ => {
                eprintln!("usage: prism5-setup [--check <game folder, .zar or .pkg>] [--convert <game folder or .pkg> [--out <file.zar>]] [--prepare [--threads N] [--tour]] [--shot <file.png> [--shot-after <seconds>]] [--page <game|install|settings|shaders|saves>] [--version]");
                return std::process::ExitCode::from(2);
            }
        }
    }
    let mut viewport = eframe::egui::ViewportBuilder::default().with_title(TITLE).with_app_id("prism5-setup").with_inner_size([820.0, 560.0]).with_min_inner_size([640.0, 440.0]);
    // PriSm5's icon for the window, the taskbar and the dock (assets/prism5-icon.svg rendered).
    if let Some(icon) = setup_core::icon::decode(include_bytes!("../../../assets/prism5-icon.png")) {
        viewport = viewport.with_icon(eframe::egui::IconData { rgba: icon.px, width: icon.w, height: icon.h });
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    match eframe::run_native(TITLE, options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, shot.map(|f| (f, std::time::Duration::from_secs_f64(shot_after))), page))))) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("The setup app could not open its window: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// `--convert <game folder or .pkg> [--out <file.zar>] [--threads N]`: Convert to .zar without
/// the window (`dsconfig::convert`), beside the game unless `--out` says where; its progress
/// printed. The game is checked first and the result printed, as the Game page shows it. Exit 0 converted, 12 stopped (Ctrl+C; nothing kept), 1 failed, 2 usage.
fn convert(args: Vec<std::ffi::OsString>) -> std::process::ExitCode {
    use dsconfig::convert::{self as cv, Phase};
    let usage = || {
        eprintln!("usage: prism5-setup --convert <game folder or .pkg> [--out <file.zar>] [--threads N]");
        std::process::ExitCode::from(2)
    };
    let (mut game, mut out, mut threads) = (None::<PathBuf>, None::<PathBuf>, cv::default_threads());
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.to_str() {
            Some("--out") => match it.next() {
                Some(o) => out = Some(PathBuf::from(o)),
                None => return usage(),
            },
            Some("--threads") => match it.next().and_then(|n| n.to_str().and_then(|n| n.parse().ok())).filter(|n| (1..=64).contains(n)) {
                Some(n) => threads = n,
                None => return usage(),
            },
            Some(s) if s.starts_with("--") => return usage(),
            _ if game.is_none() => game = Some(PathBuf::from(a)),
            _ => return usage(),
        }
    }
    let Some(game) = game else { return usage() };
    // (Checked first and its result said, as the Game page shows it; a game that does not pass is
    // still converted as it is, since the conversion only copies its files.)
    let checked = setup_core::game::check(&game);
    println!("{}", checked.text);
    let src = match &checked.game {
        Ok(g) => g.source.clone(),
        Err(_) => {
            let opened = if dsconfig::zar::is_archive_path(&game) {
                dsconfig::zar::Source::open(&game).map_err(|e| e.to_string())
            } else {
                dsconfig::game::locate(&game).map(dsconfig::zar::Source::Dir).ok_or_else(|| "no game folder was found there".to_string())
            };
            match opened {
                Ok(s) => {
                    println!("(It is converted as it is.)");
                    s
                }
                Err(e) => {
                    eprintln!("Nothing to convert: {e}.");
                    return std::process::ExitCode::FAILURE;
                }
            }
        }
    };
    if !cv::convertible(&src) {
        eprintln!("This game is a .zar archive already.");
        return std::process::ExitCode::FAILURE;
    }
    let out = out.unwrap_or_else(|| cv::zar_beside(src.path()));
    println!("Converting {} ({}) into {} with {threads} threads.", src.display(), src.kind(), out.display());
    let stop = setup_core::shaders::stop_on_signals();
    let last = std::sync::Mutex::new((None::<Phase>, std::time::Instant::now()));
    let started = std::time::Instant::now();
    let r = cv::convert(&src, &out, threads, &|phase, done, total| {
        let mut l = last.lock().unwrap();
        // (A line when a phase starts, then one every two seconds, and the last.)
        if l.0 != Some(phase) || l.1.elapsed().as_secs() >= 2 || done == total {
            let pct = if total > 0 { 100.0 * done as f64 / total as f64 } else { 100.0 };
            println!("[{:.0} s] {}: {} of {}, {pct:.0}%", started.elapsed().as_secs_f64(), phase.text(), setup_core::gb(done), setup_core::gb(total));
            *l = (Some(phase), std::time::Instant::now());
        }
        !stop.load(std::sync::atomic::Ordering::Relaxed)
    });
    match r {
        Ok(w) => {
            println!("Done in {:.0} s: {} ({} files, {} read, {} written), checked byte for byte against the original. The original was kept.", started.elapsed().as_secs_f64(), out.display(), w.files, setup_core::gb(w.bytes_in), setup_core::gb(w.bytes_out));
            std::process::ExitCode::SUCCESS
        }
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
            eprintln!("Stopped; nothing of the archive was kept.");
            std::process::ExitCode::from(12)
        }
        Err(e) => {
            eprintln!("The conversion did not finish: {e}. Nothing of the archive was kept.");
            std::process::ExitCode::FAILURE
        }
    }
}

/// `--prepare [--threads N] [--tour]`: the Shaders page's preparation without the window, for the
/// chosen game (game.txt), with the page's choices unless given; exit 0 prepared, 12 stopped
/// (Ctrl+C pauses; run again to resume), 1 failed.
fn prepare(args: Vec<std::ffi::OsString>) -> std::process::ExitCode {
    use setup_core::shaders as sh;
    let paths = dsconfig::paths::Paths::current();
    let mut options = sh::Options::load(&paths);
    let mut it = args.iter().map(|a| a.to_string_lossy().into_owned());
    while let Some(a) = it.next() {
        match a.as_str() {
            "--threads" => match it.next().and_then(|n| n.parse().ok()).filter(|n| (1..=64).contains(n)) {
                Some(n) => options.threads = Some(n),
                None => {
                    eprintln!("--threads needs 1..64");
                    return std::process::ExitCode::from(2);
                }
            },
            "--tour" => options.tour = true,
            _ => {
                eprintln!("usage: prism5-setup --prepare [--threads N] [--tour]");
                return std::process::ExitCode::from(2);
            }
        }
    }
    let Some(dir) = paths.chosen_game() else {
        eprintln!("No game is chosen: choose one on the Game page first.");
        return std::process::ExitCode::FAILURE;
    };
    let checked = setup_core::game::check(&dir);
    let game = match checked.game {
        Ok(g) => g,
        Err(_) => {
            eprintln!("{}", checked.text);
            return std::process::ExitCode::FAILURE;
        }
    };
    if options.tour && !sh::tour_offered(&game) {
        eprintln!("This game has no level tour here; preparing without it.");
    }
    let request = sh::Request { app: game.app.clone(), title_id: game.id.clone(), threads: options.threads_for(setup_core::pc::threads()), tour: options.tour && sh::tour_offered(&game) };
    println!("Preparing shaders for {} with {} threads{}.", game.id, request.threads, if request.tour { " and the level tour" } else { "" });
    let stop_asked = sh::stop_on_signals();
    let mut job = match sh::Job::start(&paths, request, || {}) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("Could not start preparing: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let (mut eta, mut stage, mut last_line) = (sh::Eta::default(), String::new(), String::new());
    let mut tick = std::time::Instant::now();
    let (code, stderr) = loop {
        if let Some(end) = job.ended() {
            break end;
        }
        if stop_asked.load(std::sync::atomic::Ordering::Relaxed) && !job.stopping() {
            println!("Stopping: the programs being compiled finish; preparing again resumes.");
            job.stop(&paths);
        }
        // (A quarter-second wait for a stop, a line every two seconds.)
        std::thread::sleep(std::time::Duration::from_millis(250));
        if tick.elapsed().as_secs() < 2 {
            continue;
        }
        tick = std::time::Instant::now();
        let Some(p) = sh::read_progress(&paths, &job.request.title_id) else { continue };
        let (done, all) = p.measure.filter(|m| m.1 > 0).unwrap_or((p.done, p.all));
        if p.stage != stage {
            eta = sh::Eta::default();
            stage = p.stage.clone();
        }
        let t = job.started.elapsed().as_secs_f64();
        eta.push(t, done, all);
        let left = eta.left().map_or(String::new(), |s| format!(", about {} left", sh::duration_text(s)));
        let line = format!("{} (step {} of {}): {} of {}, {:.0}%{left}", sh::stage_text(&p.stage), p.step, p.steps, p.done, p.all, 100.0 * p.fraction());
        if line != last_line {
            println!("[{}] {line}", sh::duration_text(t));
            last_line = line;
        }
    };
    let run = job.finish(&paths, code, &stderr);
    let _ = run.save(&paths, &sh::build_stamp(&paths));
    println!("{}", run.text());
    match run.result {
        sh::Result_::Prepared => std::process::ExitCode::SUCCESS,
        sh::Result_::Stopped => std::process::ExitCode::from(12),
        sh::Result_::Failed(_) => std::process::ExitCode::FAILURE,
    }
}
