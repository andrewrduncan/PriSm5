//! regaliant-setup: sets up and starts Regaliant, the Demon's Souls PC port, on Windows, Linux and
//! macOS. One egui codebase for the three systems (docs/setup-app.md); its logic is
//! `setup_core`'s and `dsconfig`'s, shared with the game and the Windows launcher.
//!
//! - Game: the game folder or its `.zar` archive, checked when chosen (title, version 01.007.000,
//!   the decrypted executable and libraries, the data folders), kept once it passes; what this
//!   computer brings.
//! - Settings, Shaders, Saves: the files the game reads (`dsconfig::paths`), the shaders prepared
//!   ahead, saves and their backups (being moved here from the Windows launcher).
//! - Play, Open logs.
//!
//! `regaliant-setup --check <folder>` checks a game folder without the window (exit 0 when it
//! passes); `--shot <file.png>` writes the app's own window to a PNG once it has drawn, then
//! closes (layout checks); `--version`.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod game_page;
mod pages;

use std::path::PathBuf;

pub const TITLE: &str = "Regaliant setup";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> std::process::ExitCode {
    let mut args = std::env::args_os().skip(1);
    let mut shot: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--version") => {
                println!("regaliant-setup {VERSION}");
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
            _ => {
                eprintln!("usage: regaliant-setup [--check <game folder>] [--shot <file.png>] [--version]");
                return std::process::ExitCode::from(2);
            }
        }
    }
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_title(TITLE).with_inner_size([820.0, 560.0]).with_min_inner_size([640.0, 440.0]),
        ..Default::default()
    };
    match eframe::run_native(TITLE, options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, shot))))) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("The setup app could not open its window: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
