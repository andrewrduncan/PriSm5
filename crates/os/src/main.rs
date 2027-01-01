//! prism5-os: PriSm5 OS, PriSm5's one app. Point it at a folder of games (`.zar` archives, `.pkg`
//! packages or game folders) and it shows them as tiles with each game's own art (from the
//! player's copy), started with a controller. It also does what the setup app did: a game's
//! options install it as an app of this system, add it to Steam, prepare its shaders and look
//! after its saves; Settings has the display settings games start with (docs/prism5-os.md).
//!
//! - `prism5-os` opens fullscreen; `--windowed` in a window.
//! - `--games <folder>` looks there this time (Settings keeps the folder otherwise).
//! - `--list [folder]` prints the games it finds, with their pictures, and exits.
//! - `--shot <file.png>` writes the screen once the games are read, then closes (layout checks);
//!   `--shot-after <seconds>`, `--select <n>` (the game chosen), `--screen <home|options|confirm|
//!   settings|playing>`.
//!
//! - `--check`, `--convert`, `--prepare`, `--play <game>`: without the window (`cli`).
//! - Updates (`update`, `update_ui`): `--updated` is given by an update to the build it starts
//!   (it waits for the one before to end); `--update-check` checks at once, `--update-install`
//!   installs what it finds without asking (unattended tests).
//!
//! One runs at a time (`single`): a second start brings the running one to the front and ends.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod cli;
mod config;
mod console;
mod controller_ui;
mod folders_ui;
mod jobs;
mod launch;
mod library;
mod menu;
mod optimize;
mod pad;
mod pages;
mod single;
mod steam_ui;
mod update;
mod update_ui;
mod windows_ui;

use std::path::PathBuf;

pub const TITLE: &str = "PriSm5";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn usage() -> std::process::ExitCode {
    eprintln!(
        "usage: prism5-os [--windowed] [--games <folder>] [--list [folder]] [--shot <file.png> [--shot-after <s>] [--select <n>] [--screen <name>] [--size <w>x<h>]] [--version]\n       \
         prism5-os --check <game> | --convert <game> [--out <file.zar>] [--threads N] [--gdeflate] | --prepare <game> [--threads N] [--tour] | --play <game>\n       \
         (<game>: a game folder, .zar archive or .pkg package; screens: home, options, confirm, console, display, controller, folders, system, advanced, quit, computer, saves, install, shaders, playing, convert, updates, update, update-notes)"
    );
    std::process::ExitCode::from(2)
}

/// Windows: a program with a window has no console of its own; started in one (a terminal), what
/// it prints goes there.
fn use_console() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_OUTPUT_HANDLE};
        // (Output already sent into a file or a pipe stays there.)
        if GetStdHandle(STD_OUTPUT_HANDLE).is_null() {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() -> std::process::ExitCode {
    if std::env::args_os().len() > 1 {
        use_console();
    }
    let mut args = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned());
    let (mut windowed, mut games, mut shot) = (false, None::<PathBuf>, None::<app::Shot>);
    let mut size = None::<[f32; 2]>;
    let mut upd = update_ui::Start::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--version" => {
                println!("prism5-os {VERSION}: {}", update::Build::this().text());
                return std::process::ExitCode::SUCCESS;
            }
            "--check" => return cli::check(&mut args),
            "--convert" => return cli::convert(&mut args),
            "--prepare" => return cli::prepare(&mut args),
            "--play" => return cli::play(&mut args),
            "--windowed" => windowed = true,
            "--updated" => upd.updated = true,
            "--update-check" => upd.check = true,
            "--update-install" => upd.install = true,
            "--games" => match args.next() {
                // (Games run in another folder: a relative path is made whole.)
                Some(g) => games = Some(std::path::absolute(&g).unwrap_or_else(|_| g.into())),
                None => return usage(),
            },
            "--list" => {
                let dirs = match args.next() {
                    Some(d) => vec![PathBuf::from(d)],
                    None => config::Config::load(&dsconfig::paths::Paths::current()).games_dirs(),
                };
                if dirs.is_empty() {
                    eprintln!("No games folder: give one, or choose it in Settings.");
                    return std::process::ExitCode::FAILURE;
                }
                for p in dirs.iter().flat_map(|d| library::candidates(d)) {
                    let e = library::read(&p);
                    let pic = |i: &Option<setup_core::icon::Rgba>| i.as_ref().map_or("none".to_string(), |i| format!("{}x{}", i.w, i.h));
                    println!("{} | {} | {} {} | icon {} | background {}{}", e.file, e.title, e.id, e.version, pic(&e.icon), pic(&e.background), e.problem.map(|p| format!(" | {p}")).unwrap_or_default());
                }
                return std::process::ExitCode::SUCCESS;
            }
            "--shot" => match args.next() {
                Some(f) => shot = Some(app::Shot { file: f.into(), after: std::time::Duration::ZERO, select: 0, screen: app::Screen::Home }),
                None => return usage(),
            },
            "--shot-after" | "--select" | "--screen" | "--size" => {
                let (Some(v), Some(s)) = (args.next(), shot.as_mut()) else { return usage() };
                match a.as_str() {
                    "--shot-after" => s.after = std::time::Duration::from_secs_f64(v.parse().unwrap_or(0.0)),
                    "--select" => s.select = v.parse().unwrap_or(0),
                    "--size" => size = v.split_once('x').and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?])),
                    _ => match app::Screen::from_name(&v) {
                        Some(x) => s.screen = x,
                        None => return usage(),
                    },
                }
            }
            _ => return usage(),
        }
    }
    let mut vp = eframe::egui::ViewportBuilder::default().with_title(TITLE).with_app_id("prism5-os").with_min_inner_size([640.0, 360.0]);
    // The icon. In PriSm5.app (macOS) the bundle's: an empty icon tells eframe to leave it, where
    // without one eframe puts its own logo in the Dock and the app switcher. Elsewhere, and a
    // build run outside a bundle, PriSm5's.
    let in_bundle = cfg!(target_os = "macos")
        && std::env::current_exe().is_ok_and(|e| e.to_string_lossy().contains(".app/Contents/MacOS/"));
    if in_bundle {
        vp = vp.with_icon(std::sync::Arc::new(eframe::egui::IconData::default()));
    } else if let Ok(i) = eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/prism5-icon.png")) {
        vp = vp.with_icon(i);
    }
    vp = match (windowed || shot.is_some(), size) {
        (_, Some(s)) => vp.with_inner_size(s),
        (true, None) => vp.with_inner_size([1280.0, 720.0]),
        (false, None) => vp.with_fullscreen(true),
    };
    // One PriSm5 OS at a time (screen checks, `--shot`, run beside it).
    let paths = dsconfig::paths::Paths::current();
    let port_file = single::port_file(&paths.user);
    // Older versions used the movable shader cache folder for the port file.
    let old_port_file = single::port_file(&paths.cache);
    if shot.is_none() && old_port_file != port_file && single::ask(&old_port_file) {
        println!("PriSm5 is already running: it was brought to the front.");
        return std::process::ExitCode::SUCCESS;
    }
    let mut instance_lock = None;
    let listener = if shot.is_some() {
        None
    } else {
        let mut claim = single::claim(&port_file);
        // (Started by an update: the build before lets go of the lock as it ends.)
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while upd.updated && matches!(claim, Ok(single::Claim::Busy)) && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(200));
            claim = single::claim(&port_file);
        }
        match claim {
            Ok(single::Claim::Running) => {
                println!("PriSm5 is already running: it was brought to the front.");
                return std::process::ExitCode::SUCCESS;
            }
            Ok(single::Claim::First(l, lock)) => {
                instance_lock = Some(lock);
                Some(l)
            }
            Ok(single::Claim::Busy) => {
                eprintln!("PriSm5 is already running but has not answered yet.");
                return std::process::ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("PriSm5: {e}; a second start will not find this one.");
                None
            }
        }
    };
    let port = listener.as_ref().and_then(|l| l.local_addr().ok()).map(|a| a.port());
    let options = eframe::NativeOptions { viewport: vp, ..Default::default() };
    let result = eframe::run_native(TITLE, options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, games, shot, listener, upd)))));
    if let Some(p) = port {
        single::release(&port_file, p);
    }
    drop(instance_lock);
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("PriSm5 could not open its window: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
