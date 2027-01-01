//! Settings' games folders and add-ons folders: games and add-ons can be large, so each may be
//! spread over several drives. Each page lists its folders (one not there now, a drive not
//! plugged in, says so and is passed over until it is back: no error), adds one, and removes one
//! from the list after asking (nothing in it is touched). Add-ons are looked for by default in an
//! `Add-ons` folder in each games folder (`Config::addons_dirs`).
//!
//! A game only reads these folders, so the saves folder may be in none of them.

use crate::app::{App, Screen};
use crate::menu::{Page, Row};
use eframe::egui;
use std::path::PathBuf;

/// Which list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    Games,
    Addons,
}

impl Which {
    fn screen(self) -> Screen {
        match self {
            Which::Games => Screen::GamesFolders,
            Which::Addons => Screen::AddonsFolders,
        }
    }
}

/// A folder's state, as its row says it.
fn there(d: &std::path::Path) -> &'static str {
    if d.is_dir() { "" } else { "Not connected" }
}

/// A list's value on the Settings page: the folder, or how many (and how many are not there).
pub(crate) fn summary(dirs: &[PathBuf], none: &str) -> String {
    let missing = dirs.iter().filter(|d| !d.is_dir()).count();
    match dirs {
        [] => none.to_string(),
        [one] if missing == 0 => setup_core::short(one, 56),
        [one] => format!("{}  ·  not connected", setup_core::short(one, 44)),
        _ if missing == 0 => format!("{} folders", dirs.len()),
        _ => format!("{} folders, {missing} not connected", dirs.len()),
    }
}

impl App {
    /// Settings' two rows.
    pub(crate) fn folders_rows(&self) -> Vec<Row> {
        let addons = if self.cfg.addons.is_empty() { "Add-ons in each games folder".to_string() } else { summary(&self.cfg.addons, "") };
        vec![
            Row::action("games-folders", "Games folders").value(summary(&self.cfg.games_dirs(), "Not chosen")),
            Row::action("addons-folders", "Add-ons folders").value(addons),
        ]
    }

    pub(crate) fn folders_page(&self) -> Page {
        match self.screen {
            Screen::GamesFolders => {
                let mut rows: Vec<Row> = self.cfg.games.iter().enumerate().map(|(i, d)| Row::action("folder", setup_core::short(d, 56)).value(there(d)).arg(i)).collect();
                if let Some(once) = &self.cfg.games_once {
                    rows.insert(0, Row::info("This time (--games)", setup_core::short(once, 56)));
                }
                rows.push(Row::action("folder-add", "Add a folder"));
                rows.push(Row::action("back", "Back"));
                let note = "PriSm5 lists the games in each of these folders: .zar archives, .pkg packages and game folders. A folder that is not there now, such as a drive not plugged in, is passed over until it is back. Choose a folder to remove it from the list.";
                Page { title: "Games folders".into(), note: Some(note.into()), rows }
            }
            Screen::AddonsFolders => {
                let mut rows = Vec::new();
                if self.cfg.addons.is_empty() {
                    for d in self.cfg.addons_dirs() {
                        rows.push(Row::info(setup_core::short(&d, 56), if d.is_dir() { "Default" } else { "Default, not there" }));
                    }
                } else {
                    rows.extend(self.cfg.addons.iter().enumerate().map(|(i, d)| Row::action("folder", setup_core::short(d, 56)).value(there(d)).arg(i)));
                }
                rows.push(Row::action("folder-add", "Add a folder"));
                if !self.cfg.addons.is_empty() {
                    rows.push(Row::action("addons-default", "Use the default").value("Add-ons in each games folder"));
                }
                rows.push(Row::action("back", "Back"));
                let note = "Add-on packages (DLC) for your games: .pkg packages, .zar archives or unpacked folders, with any names. Each game's options list the ones found for it. By default PriSm5 looks in an Add-ons folder in each games folder; a folder that is not there is passed over until it is back.";
                Page { title: "Add-ons folders".into(), note: Some(note.into()), rows }
            }
            _ => {
                let (which, d) = self.folder_remove.clone().unwrap_or((Which::Games, PathBuf::new()));
                let what = if which == Which::Games { "games" } else { "add-ons" };
                Page {
                    title: "Remove this folder from the list?".into(),
                    note: Some(format!("{}. Nothing in it is moved or deleted; PriSm5 no longer lists its {what}. Add it again at any time.", d.display())),
                    rows: vec![Row::action("back", "Cancel"), Row::action("folder-remove-yes", "Remove")],
                }
            }
        }
    }

    fn folder_list(&mut self, which: Which) -> &mut Vec<PathBuf> {
        match which {
            Which::Games => &mut self.cfg.games,
            Which::Addons => &mut self.cfg.addons,
        }
    }

    fn which(&self) -> Which {
        if self.screen == Screen::AddonsFolders { Which::Addons } else { Which::Games }
    }

    /// A row of these pages (or the Settings rows that open them); false: not one of theirs.
    pub(crate) fn folders_activate(&mut self, row: &Row, ctx: &egui::Context) -> bool {
        match row.id {
            "games-folders" => self.go(Screen::GamesFolders),
            "addons-folders" => self.go(Screen::AddonsFolders),
            "folder" => {
                let which = self.which();
                let Some(d) = self.folder_list(which).get(row.arg).cloned() else { return true };
                self.folder_remove = Some((which, d));
                self.go(Screen::FolderRemove);
            }
            "folder-remove-yes" => {
                if let Some((which, d)) = self.folder_remove.take() {
                    self.folder_list(which).retain(|x| *x != d);
                    if which == Which::Games {
                        self.cfg.games_once = None;
                    }
                    self.save_cfg();
                    self.rescan(ctx);
                    self.go(which.screen());
                }
            }
            "folder-add" => {
                let which = self.which();
                let (title, at) = match which {
                    Which::Games => ("Choose a folder with your games", self.cfg.games.last().cloned()),
                    Which::Addons => ("Choose a folder with add-on packages (DLC)", self.cfg.addons.last().cloned().or_else(|| self.cfg.games.first().cloned())),
                };
                let Some(d) = self.pick_folder(title, at.as_ref()) else { return true };
                if let Err(why) = self.can_add(which, &d) {
                    self.toast(why);
                    return true;
                }
                if which == Which::Games {
                    self.cfg.games_once = None;
                }
                self.folder_list(which).push(d);
                self.save_cfg();
                self.rescan(ctx);
            }
            "addons-default" => {
                self.cfg.addons.clear();
                self.save_cfg();
                self.rescan(ctx);
                self.toast("Add-ons are looked for in an Add-ons folder in each games folder.");
            }
            _ => return false,
        }
        true
    }

    /// Whether `d` may join the list: not there already, and not holding the saves folder (games
    /// only read it).
    fn can_add(&mut self, which: Which, d: &std::path::Path) -> Result<(), String> {
        if self.folder_list(which).iter().any(|x| x == d) {
            return Err("That folder is in the list already.".into());
        }
        if self.cfg.saves.clone().or_else(|| self.paths.chosen_saves()).is_some_and(|s| crate::config::saves_in_games(&s, d)) {
            return Err("The saves folder is inside that folder, which games cannot write to. Choose another saves folder first.".into());
        }
        Ok(())
    }

    /// Back from these pages; None: not one of them.
    pub(crate) fn folders_back(&self) -> Option<Screen> {
        match self.screen {
            Screen::GamesFolders | Screen::AddonsFolders => Some(Screen::Settings),
            Screen::FolderRemove => Some(self.folder_remove.as_ref().map_or(Screen::Settings, |(w, _)| w.screen())),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn summaries() {
        use std::path::PathBuf;
        let here = std::env::temp_dir();
        let gone = PathBuf::from("/no-such-drive/games");
        assert_eq!(super::summary(&[], "Not chosen"), "Not chosen");
        assert_eq!(super::summary(std::slice::from_ref(&here), ""), setup_core::short(&here, 56));
        assert!(super::summary(std::slice::from_ref(&gone), "").ends_with("not connected"));
        assert_eq!(super::summary(&[here.clone(), gone], ""), "2 folders, 1 not connected");
    }
}
