//! The Saves page: the save folder in use and its saves, the backups the game makes (restore
//! one), the import of saves made elsewhere (a decrypted PS5 save, another program's save
//! folder) from a folder the player picks, and the folder the game's own Import PS5 Saves reads.
//! The logic is `setup_core::saves` and `dsconfig::saves`. Not while the game runs: it keeps its
//! saves open.

use crate::app::App;
use eframe::egui;
use setup_core::saves::{self as sv, Backup, Save};
use std::path::PathBuf;

#[derive(Default)]
pub struct SavesPage {
    folder: PathBuf,
    saves: Vec<Save>,
    backups: Vec<Backup>,
    /// The backup selected in the list.
    selected: Option<usize>,
    /// A restore asked for: its confirmation is shown.
    confirm: Option<Backup>,
    /// What the last import did (shown under its button), and whether it found nothing.
    import_result: Option<(String, bool)>,
}

impl SavesPage {
    pub fn new(paths: &dsconfig::paths::Paths) -> SavesPage {
        let mut p = SavesPage::default();
        p.reload(paths);
        p
    }

    /// Reads the folders again (on showing the page, after the game, an import or a restore).
    pub fn reload(&mut self, paths: &dsconfig::paths::Paths) {
        let sel = self.selected.and_then(|i| self.backups.get(i)).map(|b| b.dir.clone());
        self.folder = sv::save_folder(paths);
        self.saves = sv::list(&self.folder);
        self.backups = sv::backups(&self.folder);
        self.selected = sel.and_then(|d| self.backups.iter().position(|b| b.dir == d));
    }
}

fn open_row(app: &mut App, ui: &mut egui::Ui, what: &str, dir: &std::path::Path) {
    ui.horizontal(|ui| {
        ui.label(format!("{what}:"));
        ui.monospace(setup_core::short(dir, 64));
        if ui.small_button("Open").clicked() {
            let _ = std::fs::create_dir_all(dir);
            if let Err(e) = setup_core::open::open(dir) {
                app.status = format!("Could not open {} ({e}).", dir.display());
            }
        }
    });
}

/// A game's name for a title id: the checked game's, the profile's, else the id.
fn game_name(app: &App, title: &str) -> String {
    let checked = app.game.checked().and_then(|c| c.game.as_ref().ok()).filter(|g| g.id == title);
    checked.and_then(|g| g.profile.map(|p| p.name.to_string()).or_else(|| g.name.clone())).or_else(|| dsconfig::game::profile_for(title).map(|p| p.name.to_string())).unwrap_or_else(|| title.to_string())
}

pub fn show(app: &mut App, ui: &mut egui::Ui) {
    crate::pages::heading(ui, "Saves");
    let playing = app.playing();
    if playing {
        ui.label(egui::RichText::new("The game is running and keeps its saves open. Restore and import wait until it ends.").color(ui.visuals().warn_fg_color));
        ui.add_space(4.0);
    }
    let folder = app.saves.folder.clone();
    open_row(app, ui, "Save folder", &folder);
    ui.horizontal(|ui| {
        let r = ui.add_enabled(!playing, egui::Button::new("Change folder..."));
        let r = r.on_hover_text("Where the saves are kept, for every game: a folder that is backed up or synced, or another drive. Each game's saves and backups are copied there unless it already has saves of that game, which are kept; the old folder is left as it is.");
        if r.on_disabled_hover_text("Close the game first.").clicked() {
            if let Some(to) = rfd::FileDialog::new().set_title("Where to keep the saves").pick_folder() {
                choose_location(app, Some(&to));
            }
        }
        if app.paths.chosen_saves().is_some() {
            let r = ui.add_enabled(!playing, egui::Button::new("Use PriSm5's folder"));
            if r.on_disabled_hover_text("Close the game first.").clicked() {
                choose_location(app, None);
            }
        }
    });
    ui.add_space(6.0);

    // The saves.
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if app.saves.saves.is_empty() {
            ui.label(egui::RichText::new("No saves yet. The game makes them when you play, or import saves made elsewhere below.").weak());
        } else {
            egui::Grid::new("saves").num_columns(3).spacing([24.0, 4.0]).striped(true).show(ui, |ui| {
                for h in ["Game", "Save", "Last changed"] {
                    ui.label(egui::RichText::new(h).strong());
                }
                ui.end_row();
                for s in app.saves.saves.clone() {
                    ui.label(game_name(app, &s.title));
                    ui.label(sv::label(&s.name));
                    ui.label(s.changed.as_deref().map(dsconfig::stamp_text).unwrap_or_default());
                    ui.end_row();
                }
            });
        }
    });

    // The backups.
    ui.add_space(12.0);
    ui.label(egui::RichText::new("Backups").strong());
    ui.label("Made before a session first changes a save, and before an import or a restore. The newest are kept.");
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if app.saves.backups.is_empty() {
            ui.label(egui::RichText::new("No backups yet.").weak());
        } else {
            egui::ScrollArea::vertical().id_salt("backups").max_height(170.0).show(ui, |ui| {
                egui::Grid::new("backups").num_columns(4).spacing([24.0, 4.0]).striped(true).show(ui, |ui| {
                    for h in ["Game", "Save", "Made", "Why"] {
                        ui.label(egui::RichText::new(h).strong());
                    }
                    ui.end_row();
                    for (i, b) in app.saves.backups.clone().iter().enumerate() {
                        let sel = app.saves.selected == Some(i);
                        if ui.selectable_label(sel, game_name(app, &b.title)).clicked() {
                            app.saves.selected = Some(i);
                        }
                        if ui.selectable_label(sel, sv::label(&b.save)).clicked() {
                            app.saves.selected = Some(i);
                        }
                        if ui.selectable_label(sel, dsconfig::stamp_text(&b.name)).clicked() {
                            app.saves.selected = Some(i);
                        }
                        if ui.selectable_label(sel, sv::why(&b.name)).clicked() {
                            app.saves.selected = Some(i);
                        }
                        ui.end_row();
                    }
                });
            });
        }
    });
    ui.horizontal(|ui| {
        let chosen = app.saves.selected.and_then(|i| app.saves.backups.get(i)).cloned();
        let r = ui.add_enabled(chosen.is_some() && !playing, egui::Button::new("Restore..."));
        let r = if playing { r.on_disabled_hover_text("Close the game first.") } else { r.on_disabled_hover_text("Choose a backup in the list.") };
        if r.clicked() {
            app.saves.confirm = chosen;
        }
        let root = sv::backups_root(&app.saves.folder);
        if ui.button("Open backups folder").clicked() {
            let _ = std::fs::create_dir_all(&root);
            if let Err(e) = setup_core::open::open(&root) {
                app.status = format!("Could not open {} ({e}).", root.display());
            }
        }
    });

    // Import.
    ui.add_space(12.0);
    ui.label(egui::RichText::new("Import saves").strong());
    ui.label("Saves made elsewhere, such as a decrypted PS5 save or another program's save folder. The saves they replace are kept as backups first; the folder you choose is left as it is.");
    let title = app.game.checked().and_then(|c| c.id()).map(str::to_string);
    ui.horizontal(|ui| {
        let r = ui.add_enabled(!playing && title.is_some(), egui::Button::new("Import saves..."));
        let r = if playing { r.on_disabled_hover_text("Close the game first.") } else { r.on_disabled_hover_text("Choose the game on the Game page first: saves are imported for it.") };
        if r.clicked() {
            if let Some(t) = &title {
                import(app, t);
            }
        }
        let dir = sv::import_dir(&app.paths);
        if ui.button("Open PS5 Saves folder").on_hover_text("Saves put in this folder are imported by the game at its next start when its Import PS5 Saves setting asks for it.").clicked() {
            let _ = std::fs::create_dir_all(&dir);
            if let Err(e) = setup_core::open::open(&dir) {
                app.status = format!("Could not open {} ({e}).", dir.display());
            }
        }
    });
    if let Some(t) = &title {
        ui.label(egui::RichText::new(format!("Saves are imported for {} ({t}), the game chosen on the Game page.", game_name(app, t))).small().weak());
    }
    if let Some((text, failed)) = &app.saves.import_result {
        let color = if *failed { ui.visuals().warn_fg_color } else { egui::Color32::from_rgb(120, 200, 120) };
        ui.label(egui::RichText::new(text).color(color));
    }

    if app.saves.confirm.is_some() {
        confirm_restore(app, ui);
    }
}

fn choose_location(app: &mut App, to: Option<&std::path::Path>) {
    let names = |ids: &[String]| ids.iter().map(|t| game_name(app, t)).collect::<Vec<_>>().join(", ");
    app.status = match sv::choose_location(&app.paths, to) {
        Ok(m) => {
            let mut t = format!("Saves are kept in {} now.", m.saves.display());
            if !m.copied.is_empty() {
                t.push_str(&format!(" Copied there with their backups: {}.", names(&m.copied)));
            }
            if !m.kept.is_empty() {
                t.push_str(&format!(" It already had saves of {}: those are used, and nothing was copied over them.", names(&m.kept)));
            }
            t
        }
        Err(e) => format!("The save folder is unchanged: {e}."),
    };
    app.saves.reload(&app.paths);
}

fn import(app: &mut App, title: &str) {
    let Some(from) = rfd::FileDialog::new().set_title("Choose the folder that holds the saves").pick_folder() else { return };
    let r = dsconfig::saves::import(&from, &app.saves.folder, title, &dsconfig::utc_stamp());
    let names: Vec<String> = r.imported.iter().map(|(n, _, _)| sv::label(n)).collect();
    let text = if names.is_empty() {
        format!("No saves were found in {}. Choose the folder that holds them (SAVEDATA... folders).", setup_core::short(&from, 70))
    } else {
        let mut t = format!("Imported: {}.", names.join(", "));
        if !r.kept.is_empty() {
            t.push_str(" The saves they replaced are kept as backups.");
        }
        if !r.notes.is_empty() {
            t.push_str(&format!(" Some could not be imported: {}", r.notes.join("; ")));
        }
        t
    };
    app.status = if names.is_empty() { "No saves imported.".into() } else { "Saves imported.".into() };
    app.saves.import_result = Some((text, names.is_empty() || !r.notes.is_empty()));
    app.saves.reload(&app.paths);
}

fn confirm_restore(app: &mut App, ui: &mut egui::Ui) {
    let Some(b) = app.saves.confirm.clone() else { return };
    let save = sv::label(&b.save);
    let when = dsconfig::stamp_text(&b.name);
    let r = egui::Modal::new(egui::Id::unique("restore")).show(ui.ctx(), |ui| {
        ui.set_width(380.0);
        ui.heading("Restore this backup?");
        ui.add_space(6.0);
        ui.label(format!("The {save} save of {} goes back to {when}. The save as it is now is kept as a backup first.", game_name(app, &b.title)));
        ui.add_space(10.0);
        let mut answer = None;
        ui.horizontal(|ui| {
            if ui.button("Restore").clicked() {
                answer = Some(true);
            }
            if ui.button("Cancel").clicked() {
                answer = Some(false);
            }
        });
        answer
    });
    let answer = if r.should_close() { Some(false) } else { r.inner };
    let Some(yes) = answer else { return };
    app.saves.confirm = None;
    if !yes {
        return;
    }
    app.status = match sv::restore(&b, &dsconfig::utc_stamp()) {
        Ok(()) => format!("The {save} save from {when} is restored."),
        Err(e) => format!("The save could not be restored: {e}. The backups are unchanged."),
    };
    app.saves.reload(&app.paths);
}
