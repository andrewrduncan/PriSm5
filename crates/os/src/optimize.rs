//! A game's Optimize: its folder or `.pkg` package, and those of its add-ons (`dsconfig::addons`),
//! each converted into a `.zar` beside it (`dsconfig::convert`: one file PriSm5 reads in place,
//! checked byte for byte against the original once written).
//!
//! The page asks three things: **Main game**, **Include add-ons** (those still a package or a
//! folder) and **Remove originals**. Each one is converted in turn, with its progress (Circle
//! stops the one under way and the rest; nothing of it is kept). With Remove originals each
//! original is checked against its `.zar` once more and deleted as soon as that `.zar` is made;
//! without it, the originals stay beside their archives. The end says what was done, and what
//! could not be converted (the others go on).
//!
//! A converted game keeps its saves and its place among the recent ones (its file name without
//! `.zar` or `.pkg`). An add-on's `.zar` stays in its add-ons folder: the game finds it by its
//! contents, whatever its name.

use crate::app::{progress_card, App, Screen};
use crate::menu::{Page, Row};
use dsconfig::convert::Phase;
use eframe::egui::{self, Rect};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What the Optimize page has chosen; None: not changed (the game and the add-ons are chosen
/// when there is something to convert, also once the add-ons are read after the page opened).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Choice {
    pub(crate) game: Option<bool>,
    pub(crate) addons: Option<bool>,
    pub(crate) remove: bool,
}

/// One thing to convert.
#[derive(Clone, Debug)]
pub(crate) struct Job {
    pub(crate) title: String,
    /// The game's file name in the games folder (its place among the recent ones); None for an
    /// add-on.
    file: Option<String>,
    /// What the list names: the package, or the folder (a game's, or an add-on's top folder).
    entry: PathBuf,
    /// What is converted (and deleted): the package, a game's application folder, an add-on's
    /// content folder.
    source: PathBuf,
    out: PathBuf,
}

/// The conversions under way (and the deletions, when the originals are to be removed).
pub(crate) struct Conversion {
    todo: VecDeque<Job>,
    current: Option<Job>,
    /// Converted, the originals kept.
    converted: Vec<Job>,
    /// Originals to delete, in turn.
    to_delete: VecDeque<Job>,
    remove: bool,
    total: usize,
    made: usize,
    deleted: usize,
    failed: Vec<String>,
    progress: Arc<Mutex<(Phase, u64, u64)>>,
    pub(crate) stop: Arc<AtomicBool>,
    result: Arc<Mutex<Option<std::io::Result<()>>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    deleting: bool,
}

impl Conversion {
    /// Stops what is under way and waits for it (its partial `.zar` removed).
    pub(crate) fn stop_and_wait(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

}

/// The folder that holds only the add-on whose content is the folder `content`: the one the walk
/// named it by when an unpacking program put the content inside it (`addons::content_root`), never
/// one of the add-ons folders `dirs` and never a folder with other add-ons in it (two in one
/// folder would want the same `.zar`).
fn addon_top(content: &Path, dirs: &[PathBuf]) -> PathBuf {
    let mut top = content.to_path_buf();
    while let Some(up) = top.parent() {
        if dirs.iter().any(|d| d == up) || dsconfig::addons::content_root(up) != content {
            break;
        }
        top = up.to_path_buf();
    }
    top
}

impl App {
    /// The chosen game's add-ons that can be converted: packages and folders, read, not `.zar`.
    pub(crate) fn convertible_addons(&self) -> Vec<Job> {
        let (Some(g), Some(found)) = (self.games.get(self.sel), &self.addons_found) else { return Vec::new() };
        if g.e.id.is_empty() {
            return Vec::new();
        }
        let dirs = self.cfg.addons_dirs();
        found
            .of(&g.e.id)
            .filter(|a| a.title_id.is_some() && a.problem.is_none())
            .filter(|a| a.path.is_dir() || a.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pkg")))
            .map(|a| {
                let entry = if a.path.is_dir() { addon_top(&a.path, &dirs) } else { a.path.clone() };
                Job { title: a.name.clone().unwrap_or_else(|| a.label.clone()), file: None, out: dsconfig::convert::zar_beside(&entry), source: a.path.clone(), entry }
            })
            .collect()
    }

    /// Whether the chosen game itself can be converted.
    pub(crate) fn game_convertible(&self) -> bool {
        self.games.get(self.sel).is_some_and(|g| g.e.convertible() && g.e.problem.is_none())
    }

    /// Opens the Optimize page with what can be done chosen (originals kept).
    pub(crate) fn open_optimize(&mut self) {
        self.opt = Choice::default();
        self.go(Screen::ConvertAsk);
    }

    /// Whether the game, and its add-ons, are to be converted (chosen, and there to convert).
    fn chosen(&self) -> (bool, bool) {
        let game = self.game_convertible() && self.opt.game.unwrap_or(true);
        let addons = !self.convertible_addons().is_empty() && self.opt.addons.unwrap_or(true);
        (game, addons)
    }

    /// Optimize's toggles; false: not one of them.
    pub(crate) fn optimize_toggle(&mut self, id: &str, on: bool) -> bool {
        match id {
            "opt-game" => self.opt.game = Some(on),
            "opt-addons" => self.opt.addons = Some(on),
            "opt-remove" => self.opt.remove = on,
            _ => return false,
        }
        true
    }

    /// The Optimize page, and the questions at its end.
    pub(crate) fn convert_page(&self) -> Page {
        match self.screen {
            Screen::ConvertAsk => {
                let addons = self.convertible_addons();
                let game = self.games.get(self.sel);
                let (with_game, with_addons) = self.chosen();
                let mut rows = Vec::new();
                let game_label = match game {
                    Some(g) if self.game_convertible() => format!("Main game ({})", if g.e.path.is_dir() { "its folder" } else { "its .pkg package" }),
                    Some(g) if g.e.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zar")) => "Main game (a .zar already)".to_string(),
                    _ => "Main game (cannot be converted)".to_string(),
                };
                rows.push(Row::toggle("opt-game", game_label, with_game).enabled(self.game_convertible()));
                let addons_label = match (addons.len(), &self.addons_found) {
                    (_, None) => "Include add-ons (looking…)".to_string(),
                    (0, _) => "Include add-ons (none to convert)".to_string(),
                    (1, _) => "Include add-ons (1)".to_string(),
                    (n, _) => format!("Include add-ons ({n})"),
                };
                rows.push(Row::toggle("opt-addons", addons_label, with_addons).enabled(!addons.is_empty()));
                rows.push(Row::toggle("opt-remove", "Remove originals", self.opt.remove));
                let any = with_game || with_addons;
                rows.push(Row::action("convert-go", "Optimize").enabled(any));
                rows.push(Row::action("back", "Cancel"));
                let free = game.and_then(|g| setup_core::install::free_space(&g.e.path)).map(|f| format!(" Free on the game's drive: {}.", setup_core::gb(f))).unwrap_or_default();
                let remove = if self.opt.remove {
                    " Remove originals: an original is deleted only after its .zar is made and confirmed identical to it, then checked once more. If a conversion fails or is stopped, its original is kept. Deletion cannot be undone."
                } else {
                    " The originals are kept beside the archives. With Remove originals on, each is deleted only once its .zar is made and confirmed identical to it."
                };
                let note = format!(
                    "Converts the game and its add-ons into .zar archives beside them: one file each that PriSm5 reads in place, faster than a package. Each is checked byte for byte against its original. A package's archive can be larger than the package itself.{remove}{free}"
                );
                Page { title: format!("Optimize {}", self.sel_title()), note: Some(note), rows }
            }
            _ => Page { title: String::new(), note: None, rows: Vec::new() },
        }
    }

    /// Starts what the Optimize page chose.
    pub(crate) fn start_convert(&mut self, ctx: &egui::Context) {
        let Some(g) = self.games.get(self.sel) else { return };
        let mut todo = VecDeque::new();
        let (with_game, with_addons) = self.chosen();
        if with_game {
            if self.prepare.as_ref().is_some_and(|p| p.game == g.e.path) {
                self.toast("This game's shaders are being prepared from this copy. Stop that first (the game's options, Prepare shaders).");
                return;
            }
            let source = crate::library::source(&g.e.path).map(|s| s.path().to_path_buf()).unwrap_or_else(|_| g.e.path.clone());
            todo.push_back(Job { title: g.e.title.clone(), file: Some(g.e.file.clone()), entry: g.e.path.clone(), source, out: dsconfig::convert::zar_beside(&g.e.path) });
        }
        if with_addons {
            todo.extend(self.convertible_addons());
        }
        if todo.is_empty() {
            return;
        }
        let total = todo.len();
        self.conversion = Some(Conversion {
            todo,
            current: None,
            converted: Vec::new(),
            to_delete: VecDeque::new(),
            remove: self.opt.remove,
            total,
            made: 0,
            deleted: 0,
            failed: Vec::new(),
            progress: Arc::new(Mutex::new((Phase::Writing, 0, 0))),
            stop: Arc::new(AtomicBool::new(false)),
            result: Arc::new(Mutex::new(None)),
            thread: None,
            deleting: false,
        });
        self.screen = Screen::Converting;
        self.next_conversion(ctx);
    }

    /// Starts the next step: a deletion waiting, else the next conversion; none: the end.
    fn next_conversion(&mut self, ctx: &egui::Context) {
        let Some(c) = self.conversion.as_mut() else { return };
        let (progress, stop, result, wake) = (c.progress.clone(), c.stop.clone(), c.result.clone(), ctx.clone());
        if let Some(job) = c.to_delete.pop_front() {
            *progress.lock().unwrap() = (Phase::Verifying, 0, 0);
            c.deleting = true;
            let (src, out, entry) = (job.source.clone(), job.out.clone(), job.entry.clone());
            c.current = Some(job);
            c.thread = Some(std::thread::spawn(move || {
                let r = dsconfig::convert::delete_verified_original(&src, &out, &|done, total| {
                    *progress.lock().unwrap() = (Phase::Verifying, done, total);
                    wake.request_repaint_after(Duration::from_millis(100));
                    !stop.load(Ordering::Relaxed)
                })
                .map(|()| {
                    // (The folder the list named, once nothing else is left in it.)
                    if entry != src && entry.is_dir() && dir_empty(&entry) {
                        let _ = std::fs::remove_dir_all(&entry);
                    }
                });
                *result.lock().unwrap() = Some(r);
                wake.request_repaint();
            }));
            return;
        }
        let Some(job) = c.todo.pop_front() else {
            self.conversion_done(ctx);
            return;
        };
        *progress.lock().unwrap() = (Phase::Writing, 0, 0);
        c.deleting = false;
        let (src, out) = (job.source.clone(), job.out.clone());
        c.current = Some(job);
        c.thread = Some(std::thread::spawn(move || {
            let r = dsconfig::zar::Source::open(&src).and_then(|s| {
                dsconfig::convert::convert(&s, &out, dsconfig::convert::default_threads(), &|phase, done, total| {
                    *progress.lock().unwrap() = (phase, done, total);
                    wake.request_repaint_after(Duration::from_millis(100));
                    !stop.load(Ordering::Relaxed)
                })
                .map(|_| ())
            });
            *result.lock().unwrap() = Some(r);
            wake.request_repaint();
        }));
    }

    /// A step's end: the next one started, or all stopped (Circle).
    pub(crate) fn poll_conversion(&mut self, ctx: &egui::Context) {
        let Some(c) = self.conversion.as_mut() else { return };
        let Some(r) = c.result.lock().unwrap().take() else { return };
        if let Some(t) = c.thread.take() {
            let _ = t.join();
        }
        let Some(job) = c.current.take() else { return };
        let stopped = r.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::Interrupted) && c.stop.load(Ordering::Relaxed);
        match (c.deleting, r) {
            (_, Err(_)) if stopped => {
                let (made, deleted) = (c.made, c.deleted);
                c.todo.clear();
                c.to_delete.clear();
                c.stop.store(false, Ordering::Relaxed);
                let kept = if c.converted.is_empty() { String::new() } else { " The .zar archives made so far are kept, with their originals.".into() };
                self.toast(format!("Stopped at {}: its original is untouched and its partial .zar removed. {made} made, {deleted} originals deleted.{kept}", job.title));
                self.conversion = None;
                self.screen = Screen::Home;
                self.rescan(ctx);
                return;
            }
            (true, Ok(())) => c.deleted += 1,
            (true, Err(e)) => c.failed.push(format!("the original of {} was kept ({e})", job.title)),
            (false, Err(e)) => c.failed.push(format!("{} could not be converted ({e}); its partial .zar was removed and its original kept", job.title)),
            (false, Ok(())) => {
                c.made += 1;
                if let Some(old) = &job.file {
                    let new = file_name(&job.out);
                    self.cfg.renamed(old, &new);
                    self.save_cfg();
                    self.want = Some(new);
                }
                let c = self.conversion.as_mut().unwrap();
                if c.remove {
                    c.to_delete.push_back(job);
                } else {
                    c.converted.push(job);
                }
            }
        }
        self.next_conversion(ctx);
    }

    /// All done: what was done is said.
    fn conversion_done(&mut self, ctx: &egui::Context) {
        self.rescan(ctx);
        let Some(c) = self.conversion.as_ref() else { return };
        let mut t = format!("Optimized: {} of {} converted", c.made, c.total);
        if c.deleted > 0 {
            t.push_str(&format!(", {} originals deleted", c.deleted));
        }
        t.push('.');
        t.push_str(&failed_text(&c.failed));
        self.conversion = None;
        self.screen = Screen::Home;
        self.toast(t);
    }

    /// The progress: what is done now (n of all), a bar, the bytes done, Stop.
    pub(crate) fn draw_converting(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let Some(c) = &self.conversion else { return };
        let Some(job) = &c.current else { return };
        let (phase, done, total) = *c.progress.lock().unwrap();
        let stopping = c.stop.load(Ordering::Relaxed);
        let what = if stopping { "Stopping…".to_string() } else { format!("{} ({})…", phase.text(), file_name(&job.out)) };
        let step = c.made + c.failed.len() + usize::from(!c.deleting);
        let of = if c.total > 1 && !c.deleting { format!(" ({} of {})", step.min(c.total), c.total) } else { String::new() };
        let title = if c.deleting { format!("Checking {} before deletion", job.title) } else { format!("Converting {}{of}", job.title) };
        if progress_card(ui, p, r, s, &title, &what, done, total, "Stop", stopping) {
            c.stop.store(true, Ordering::Relaxed);
        }
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn failed_text(failed: &[String]) -> String {
    if failed.is_empty() { String::new() } else { format!(" Not done: {}.", failed.join("; ")) }
}

fn dir_empty(d: &Path) -> bool {
    std::fs::read_dir(d).is_ok_and(|mut r| r.all(|e| e.is_ok_and(|e| e.file_name().to_string_lossy().starts_with('.'))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The folder around an add-on's content; two add-ons in one folder each keep their own.
    #[test]
    fn an_addons_top_folder() {
        let base = std::env::temp_dir().join(format!("prism5-os-addon-top-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dirs = [base.join("Add-ons")];
        for d in ["EP0102-X_00-Y/unpacked", "Costume", "Both/A", "Both/B"] {
            std::fs::create_dir_all(dirs[0].join(d).join("sce_sys")).unwrap();
        }
        let top = |p: &str| addon_top(&dirs[0].join(p), &dirs);
        assert_eq!(top("EP0102-X_00-Y/unpacked"), dirs[0].join("EP0102-X_00-Y"));
        assert_eq!(top("Costume"), dirs[0].join("Costume"));
        assert_eq!((top("Both/A"), top("Both/B")), (dirs[0].join("Both/A"), dirs[0].join("Both/B")));
        std::fs::remove_dir_all(&base).unwrap();
    }
}
