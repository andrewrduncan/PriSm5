//! What the pages share: a page's title, and a folder's row with its Open button.

use crate::app::App;
use eframe::egui;
use std::path::Path;

/// A page's title, with the same space under it on every page.
pub fn heading(ui: &mut egui::Ui, title: &str) {
    ui.heading(title);
    ui.add_space(6.0);
}

pub fn folder_row(app: &mut App, ui: &mut egui::Ui, what: &str, dir: &Path) {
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
