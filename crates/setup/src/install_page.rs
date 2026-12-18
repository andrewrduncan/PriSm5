//! The Install page: the checked game made an app of this system (`setup_core::install`), at
//! the place recommended for the system or one the player chooses, as a compact `.zar` or a
//! folder copy, with the room it needs and the free space there, its progress and Cancel. Once
//! installed, the Game page and this page show the installed copy with Play, Show in the file
//! manager and Uninstall.

use crate::app::App;
use eframe::egui;
use setup_core::install::{self as inst, Format, Installed, Places, Step};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

type Progress = (Step, u64, u64);

struct Job {
    progress: Arc<Mutex<Progress>>,
    cancel: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<Installed, String>>>>,
}

pub struct InstallPage {
    pub places: Places,
    /// The folder installs go in (as typed or picked).
    location: String,
    format: Format,
    /// The game's size, measured on a thread (the source it is of).
    measured: Option<(PathBuf, u64)>,
    measuring: Option<(PathBuf, Arc<Mutex<Option<std::io::Result<u64>>>>)>,
    runtime: Result<Vec<PathBuf>, String>,
    runtime_bytes: u64,
    job: Option<Job>,
    /// The last install's outcome (ok, text).
    outcome: Option<(bool, String)>,
    /// The installs recorded, with their sizes.
    pub installs: Vec<(Installed, u64)>,
    confirm_uninstall: Option<Installed>,
}

impl InstallPage {
    pub fn new(paths: &dsconfig::paths::Paths) -> InstallPage {
        let places = Places::here(paths);
        let runtime = inst::runtime_files(paths);
        let runtime_bytes = runtime.as_ref().map_or(0, |r| inst::bytes_of(r));
        let mut p = InstallPage {
            location: places.recommended.display().to_string(),
            places,
            format: Format::Compact,
            measured: None,
            measuring: None,
            runtime,
            runtime_bytes,
            job: None,
            outcome: None,
            installs: Vec::new(),
            confirm_uninstall: None,
        };
        p.reload();
        p
    }

    /// Reads the installs again.
    pub fn reload(&mut self) {
        self.installs = inst::installed(&self.places).into_iter().map(|i| {
            let s = i.size();
            (i, s)
        }).collect();
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// The game's size is being measured.
    pub fn measuring(&self) -> bool {
        self.measuring.is_some()
    }

    /// The install of title `id`.
    pub fn of(&self, id: &str) -> Option<&(Installed, u64)> {
        self.installs.iter().find(|(i, _)| i.id == id)
    }

    /// Measures the game's size when it is not known yet (a thread: a folder's tree is walked).
    fn measure(&mut self, g: &dsconfig::game::Game, ctx: &egui::Context) {
        let src = g.source.path().to_path_buf();
        if self.measured.as_ref().is_some_and(|m| m.0 == src) {
            return;
        }
        if let Some((s, slot)) = &self.measuring {
            if *s == src {
                let r = slot.lock().unwrap().take();
                if let Some(r) = r {
                    self.measured = Some((src, r.unwrap_or(0)));
                    self.measuring = None;
                }
                return;
            }
        }
        let slot = Arc::new(Mutex::new(None));
        let (s2, g2, ctx) = (slot.clone(), g.clone(), ctx.clone());
        std::thread::spawn(move || {
            *s2.lock().unwrap() = Some(inst::source_bytes(&g2));
            ctx.request_repaint();
        });
        self.measuring = Some((src, slot));
    }

    /// A finished install: its outcome taken. Returns a status line.
    pub fn poll(&mut self) -> Option<String> {
        let r = self.job.as_ref()?.result.lock().unwrap().take()?;
        self.job = None;
        self.reload();
        Some(match r {
            Ok(i) => {
                self.outcome = Some((true, format!("{} is installed in {}.", i.name, i.target.display())));
                format!("{} is installed.", i.name)
            }
            Err(e) => {
                self.outcome = Some((false, e.clone()));
                if e.contains("cancelled") { "The install was cancelled; nothing of it was kept.".into() } else { "The install did not finish; nothing of it was kept.".into() }
            }
        })
    }
}

fn os_word() -> &'static str {
    if cfg!(target_os = "macos") { "Mac" } else { "computer" }
}

fn file_manager() -> &'static str {
    if cfg!(target_os = "macos") {
        "Show in Finder"
    } else if cfg!(windows) {
        "Show in Explorer"
    } else {
        "Show in Files"
    }
}

/// An installed copy: where, its size, Play, Show in the file manager, Uninstall.
pub fn installed_box(app: &mut App, ui: &mut egui::Ui, i: &Installed, size: u64) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(egui::RichText::new(format!("{} is installed", i.name)).strong());
        ui.horizontal(|ui| {
            ui.label("In:");
            ui.monospace(setup_core::short(&i.target, 70));
        });
        ui.label(format!("{}, {}.", setup_core::gb(size), match i.format {
            Format::Compact => "compact (.zar archive)",
            Format::Folder => "a folder copy",
        }));
        if let Some(m) = i.menu.iter().find(|m| m.extension().is_some_and(|x| x == "desktop" || x == "lnk")) {
            ui.label(egui::RichText::new(format!("Menu entry: {}", setup_core::short(m, 70))).small().weak());
        }
        ui.horizontal(|ui| {
            let (playing, owned) = (app.playing(), app.game.owned());
            let why = if owned { "The game is running." } else { crate::app::NOT_OWNED };
            if ui.add_enabled(!playing && owned, egui::Button::new("Play")).on_disabled_hover_text(why).clicked() {
                app.play_command(i.command(), &i.name);
            }
            if ui.button(file_manager()).clicked() {
                if let Err(e) = setup_core::open::reveal(&i.target) {
                    app.status = format!("Could not show {} ({e}).", i.target.display());
                }
            }
            if ui.add_enabled(!playing && !app.install.busy(), egui::Button::new("Uninstall...")).on_disabled_hover_text("Close the game first.").clicked() {
                app.install.confirm_uninstall = Some(i.clone());
            }
        });
    });
    if app.install.confirm_uninstall.is_some() {
        confirm_uninstall(app, ui);
    }
}

fn confirm_uninstall(app: &mut App, ui: &mut egui::Ui) {
    let Some(i) = app.install.confirm_uninstall.clone() else { return };
    let r = egui::Modal::new(egui::Id::unique("uninstall")).show(ui.ctx(), |ui| {
        ui.set_width(400.0);
        ui.heading(format!("Uninstall {}?", i.name));
        ui.add_space(6.0);
        ui.label(format!("This removes {} and its menu entry. Your saves and settings stay, and so do your own game files.", i.target.display()));
        ui.add_space(10.0);
        let mut answer = None;
        ui.horizontal(|ui| {
            if ui.button("Uninstall").clicked() {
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
    app.install.confirm_uninstall = None;
    if !yes {
        return;
    }
    app.status = match inst::uninstall(&i, &app.install.places) {
        Ok(()) => format!("{} is uninstalled.", i.name),
        Err(e) => format!("Could not uninstall: {e}"),
    };
    app.install.outcome = None;
    app.install.reload();
}

pub fn show(app: &mut App, ui: &mut egui::Ui) {
    crate::pages::heading(ui, "Install");
    let Some(g) = app.game.checked().and_then(|c| c.game.as_ref().ok()).cloned() else {
        ui.label(format!("Install makes a game an app of this {}, with its own icon in the system's menu. Choose the game on the Game page first.", os_word()));
        return;
    };
    let name = inst::game_name(&g);
    ui.label(format!("Install makes {name} an app of this {} that starts from its own icon. Your game files are only read; the install is a copy of them.", os_word()));
    ui.label(egui::RichText::new("Settings and saves stay in PriSm5's own folders, shared with Play.").small().weak());
    ui.add_space(8.0);

    if let Some((i, size)) = app.install.of(&g.id).cloned() {
        installed_box(app, ui, &i, size);
        ui.add_space(6.0);
        ui.label(egui::RichText::new("To install it somewhere else, uninstall it first.").weak());
        outcome(app, ui);
        return;
    }

    let ctx = ui.ctx().clone();
    app.install.measure(&g, &ctx);
    let busy = app.install.busy();
    let owned = app.game.owned();
    let page = &mut app.install;

    ui.add_enabled_ui(!busy, |ui| {
        egui::Grid::new("install").num_columns(2).spacing([16.0, 10.0]).min_col_width(110.0).show(ui, |ui| {
            ui.label("Location");
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 230.0).clamp(200.0, 640.0);
                    ui.add(egui::TextEdit::singleline(&mut page.location).desired_width(w));
                    if ui.button("Choose...").clicked() {
                        let mut d = rfd::FileDialog::new().set_title("Where to install the game");
                        let cur = PathBuf::from(page.location.trim());
                        if cur.is_dir() {
                            d = d.set_directory(cur);
                        }
                        if let Some(p) = d.pick_folder() {
                            page.location = p.display().to_string();
                        }
                    }
                    let rec = page.places.recommended.display().to_string();
                    if ui.add_enabled(page.location.trim() != rec, egui::Button::new("Recommended")).clicked() {
                        page.location = rec;
                    }
                });
                let note = if cfg!(target_os = "macos") {
                    "Recommended: Applications in your home folder. Another folder or an external disk works too."
                } else if cfg!(windows) {
                    "Recommended: your user's Programs folder. Another folder or drive works too."
                } else {
                    "Recommended: PriSm5's games folder in your home. Another folder or disk works too."
                };
                ui.label(egui::RichText::new(note).small().weak());
            });
            ui.end_row();

            ui.label("Format");
            ui.vertical(|ui| {
                ui.radio_value(&mut page.format, Format::Compact, Format::Compact.label());
                let archive = g.source.is_archive();
                ui.add_enabled_ui(!archive, |ui| {
                    let why = if g.source.is_pkg() { "This game is a .pkg package: it is installed as a .zar archive made from its files." } else { "This game is a .zar archive: it is installed as it is." };
                    ui.radio_value(&mut page.format, Format::Folder, Format::Folder.label()).on_disabled_hover_text(why);
                });
                if archive {
                    page.format = Format::Compact;
                }
            });
            ui.end_row();
        });
    });

    // The plan: where, the room needed, the free space.
    let parent = PathBuf::from(page.location.trim().trim_matches('"'));
    let plan = page.measured.as_ref().filter(|m| m.0 == g.source.path()).map(|m| inst::plan(&g, &parent, page.format, m.1, page.runtime_bytes));
    ui.add_space(8.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let mut problem = None;
        if !parent.is_absolute() {
            problem = Some("Choose a full folder path for the install.".to_string());
        } else if let Err(e) = &page.runtime {
            problem = Some(e.clone());
        }
        match &plan {
            None => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Measuring the game...");
                });
            }
            Some(p) => {
                ui.horizontal(|ui| {
                    ui.label("Installs as:");
                    ui.monospace(setup_core::short(&p.target, 64));
                });
                let free = p.free.map_or("unknown".to_string(), setup_core::gb);
                let about = if p.format == Format::Compact && (!p.source_is_archive || p.source_is_pkg) { "about " } else { "" };
                ui.label(format!("Needs {about}{} (the game is {}). Free there: {free}.", setup_core::gb(p.needed), setup_core::gb(p.source_bytes)));
                if problem.is_none() {
                    problem = p.problem();
                }
            }
        }
        if let Some(pr) = &problem {
            ui.label(egui::RichText::new(pr).color(ui.visuals().error_fg_color));
        }
        if cfg!(target_os = "macos") {
            ui.label(egui::RichText::new("It shows in Launchpad and in Applications. Dragging it to the Trash removes it; saves stay.").small().weak());
        } else if cfg!(windows) {
            ui.label(egui::RichText::new("It gets a Start menu entry under PriSm5.").small().weak());
        } else {
            ui.label(egui::RichText::new("It shows in your desktop's app menu. On a Steam Deck or Bazzite, add it to Steam with Games > Add a Non-Steam Game.").small().weak());
        }
        ui.add_space(6.0);

        if let Some(job) = &page.job {
            let (step, done, total) = *job.progress.lock().unwrap();
            let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
            ui.label(format!("{}...", step.text()));
            let text = if total > 1 { format!("{} of {}", setup_core::gb(done), setup_core::gb(total)) } else { String::new() };
            ui.add(egui::ProgressBar::new(frac.min(1.0)).text(text));
            let cancelling = job.cancel.load(Ordering::Relaxed);
            if ui.add_enabled(!cancelling, egui::Button::new(if cancelling { "Cancelling..." } else { "Cancel" })).clicked() {
                job.cancel.store(true, Ordering::Relaxed);
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        } else if let Some(p) = plan {
            if !owned {
                ui.label(egui::RichText::new(crate::app::NOT_OWNED).color(ui.visuals().warn_fg_color));
            }
            let ok = problem.is_none() && owned;
            if ui.add_enabled(ok, egui::Button::new(egui::RichText::new("Install").strong()).min_size(egui::vec2(96.0, 28.0))).clicked() {
                start(page, p, &ctx);
            }
        }
    });
    outcome(app, ui);
}

fn outcome(app: &App, ui: &mut egui::Ui) {
    if let Some((ok, text)) = &app.install.outcome {
        ui.add_space(6.0);
        let color = if *ok { egui::Color32::from_rgb(120, 200, 120) } else { ui.visuals().warn_fg_color };
        ui.label(egui::RichText::new(text).color(color));
    }
}

fn start(page: &mut InstallPage, plan: inst::Plan, ctx: &egui::Context) {
    let Ok(runtime) = page.runtime.clone() else { return };
    let job = Job { progress: Arc::new(Mutex::new((Step::Program, 0, 0))), cancel: Arc::new(AtomicBool::new(false)), result: Arc::new(Mutex::new(None)) };
    let (progress, cancel, result, places, ctx) = (job.progress.clone(), job.cancel.clone(), job.result.clone(), page.places.clone(), ctx.clone());
    page.outcome = None;
    std::thread::spawn(move || {
        let r = inst::install(
            &plan,
            &runtime,
            &places,
            &|s, d, t| {
                *progress.lock().unwrap() = (s, d, t);
                !cancel.load(Ordering::Relaxed)
            },
            &|data| setup_core::game::check(data).game.map(|_| ()).map_err(|e| e.to_string()),
        );
        *result.lock().unwrap() = Some(r);
        ctx.request_repaint();
    });
    page.job = Some(job);
}
