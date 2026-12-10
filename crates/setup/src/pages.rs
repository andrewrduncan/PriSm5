//! The Shaders page. For now it shows where its files are, with a button
//! that opens the folder; its controls move here from the Windows launcher next
//! (docs/setup-app.md, "Order of work").

use crate::app::App;
use eframe::egui;
use std::path::Path;

/// A page's title, with the same space under it on every page.
pub fn heading(ui: &mut egui::Ui, title: &str) {
    ui.heading(title);
    ui.add_space(6.0);
}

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

pub fn shaders(app: &mut App, ui: &mut egui::Ui) {
    heading(ui, "Shaders");
    ui.label("The game's shaders can be prepared ahead, so that it does not stutter the first time a place or effect shows.");
    ui.add_space(6.0);
    let dir = app.paths.shaders();
    folder_row(app, ui, "Prepared shaders", &dir);
    coming(ui, "Preparing them from here, with its progress, comes next.");
}
