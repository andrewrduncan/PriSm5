//! prism5-setup: sets up and starts PriSm5, which runs PS5 games natively, on Windows, Linux
//! and macOS. One egui codebase for the three systems (docs/setup-app.md); its logic is
//! `setup_core`'s and `dsconfig`'s, shared with the game and the Windows launcher.
//!
//! - Game: the game folder or its `.zar` archive, checked when chosen (the title and its profile
//!   when PriSm5 has one, the decrypted executable and libraries, the data folders), kept once it
//!   passes; what this computer brings.
//! - Install: the game made an app of this system, with its own icon (`setup_core::install`).
//! - Settings: the game's defaults for the next start (`setup_core::settings`).
//! - Saves: the saves, their backups, restore and import (`setup_core::saves`).
//! - Shaders: the shaders prepared ahead (being moved here from the Windows launcher).
//! - Play, Open logs.
//!
//! `prism5-setup --check <folder>` checks a game folder without the window (exit 0 when it
//! passes); `--shot <file.png>` writes the app's own window to a PNG once it has drawn, then
//! closes (layout checks); `--page <name>` shows that page first; `--version`.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod game_page;
mod install_page;
mod pages;
mod saves_page;
mod settings_page;

use std::path::PathBuf;

pub const TITLE: &str = "PriSm5 setup";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> std::process::ExitCode {
    let mut args = std::env::args_os().skip(1);
    let mut shot: Option<PathBuf> = None;
    let mut page = app::Page::Game;
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--version") => {
                println!("prism5-setup {VERSION}");
                return std::process::ExitCode::SUCCESS;
            }
            Some("--check") => {
                let Some(dir) = args.next() else {
                    eprintln!("--check needs a game folder or .zar archive");
                    return std::process::ExitCode::from(2);
                };
                let c = setup_core::game::check(std::path::Path::new(&dir));
                println!("{}", c.text);
                return if c.ok() { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
            }
            Some("--shot") => shot = args.next().map(PathBuf::from),
            Some("--page") => match args.next().and_then(|p| p.to_str().and_then(app::Page::from_name)) {
                Some(p) => page = p,
                None => {
                    eprintln!("--page needs a page: game, install, settings, shaders or saves");
                    return std::process::ExitCode::from(2);
                }
            },
            _ => {
                eprintln!("usage: prism5-setup [--check <game folder>] [--shot <file.png>] [--page <game|install|settings|shaders|saves>] [--version]");
                return std::process::ExitCode::from(2);
            }
        }
    }
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_title(TITLE).with_inner_size([820.0, 560.0]).with_min_inner_size([640.0, 440.0]),
        ..Default::default()
    };
    match eframe::run_native(TITLE, options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, shot, page))))) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("The setup app could not open its window: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
