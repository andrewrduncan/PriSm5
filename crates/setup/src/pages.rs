//! The Settings, Shaders and Saves pages. For now each shows where its files are, with a button
//! that opens the folder; their controls move here from the Windows launcher next
//! (docs/setup-app.md, "Order of work").

use crate::app::App;
use eframe::egui;
use std::path::Path;

fn folder_row(app: &mut App, ui: &mut egui::Ui, what: &str, dir: &Path) {
    ui.horizontal(|ui| {
        ui.label(format!("{what}:"));
        ui.monospace(setup_core::short(dir, 70));
        if ui.small_button("Open").clicked() {
            let _ = std::fs::create_dir_all(dir);
            if let Err(e) = setup_core::open::open(dir) {
                app.status = format!("Could not open {} ({e}).", dir.display());
            }
        }
    });
}

fn coming(ui: &mut egui::Ui, text: &str) {
    ui.add_space(10.0);
    ui.label(egui::RichText::new(text).weak());
}

pub fn settings(app: &mut App, ui: &mut egui::Ui) {
    ui.heading("Settings");
    ui.add_space(6.0);
    ui.label("The game's own settings are in its menus (SETTINGS > PC). Its settings files are here:");
    ui.add_space(6.0);
    let user = app.paths.user.clone();
    folder_row(app, ui, "Settings and key bindings", &user);
    coming(ui, "Display choices and a reset of the settings for this computer come here next.");
}

pub fn shaders(app: &mut App, ui: &mut egui::Ui) {
    ui.heading("Shaders");
    ui.add_space(6.0);
    ui.label("The game's shaders can be prepared ahead, so that it does not stutter the first time a place or effect shows.");
    ui.add_space(6.0);
    let dir = app.paths.shaders();
    folder_row(app, ui, "Prepared shaders", &dir);
    coming(ui, "Preparing them from here, with its progress, comes next.");
}

pub fn saves(app: &mut App, ui: &mut egui::Ui) {
    ui.heading("Saves");
    ui.add_space(6.0);
    let (saves, backups) = (app.paths.saves(), app.paths.save_backups());
    folder_row(app, ui, "Saves", &saves);
    folder_row(app, ui, "Backups", &backups);
    coming(ui, "Restoring a backup and importing saves come here next.");
}
