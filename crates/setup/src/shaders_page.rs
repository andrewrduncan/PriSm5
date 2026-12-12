//! The Shaders page: Prepare shaders (the game's own preparation in the background, with its
//! progress, time left, Stop and a later resume), its compiler threads, the level tour as an extra
//! where the game's profile has one, "Prepare automatically after an update", and the last run's
//! result. The logic is `setup_core::shaders`'; nothing here knows any game.

use crate::app::App;
use eframe::egui;
use setup_core::shaders::{self as sh, Eta, Job, LastRun, Options, Progress, Request, Result_};
use std::time::{Duration, Instant};

/// How long a stop may take before the preparation is ended outright (the runtime gives compiles
/// in flight up to a minute, then its children five seconds).
const STOP_GRACE: Duration = Duration::from_secs(90);

pub struct ShadersPage {
    pub options: Options,
    job: Option<Job>,
    progress: Option<Progress>,
    read_at: Option<Instant>,
    eta: Eta,
    /// The stage the estimate is for (a new stage starts it over).
    eta_stage: String,
    last: Option<LastRun>,
    /// Whether "after an update" was looked at once the game passed its check.
    update_checked: bool,
}

impl ShadersPage {
    pub fn new(paths: &dsconfig::paths::Paths) -> ShadersPage {
        ShadersPage { options: Options::load(paths), job: None, progress: None, read_at: None, eta: Eta::default(), eta_stage: String::new(), last: LastRun::load(paths), update_checked: false }
    }

    pub fn running(&self) -> bool {
        self.job.is_some()
    }
}

impl App {
    /// Starts preparing for the checked game; false (with the status line saying why) when it
    /// could not start.
    pub fn prepare_shaders(&mut self, why: &str) -> bool {
        if self.shaders.job.is_some() || self.playing() {
            return false;
        }
        let Some(game) = self.game.checked().and_then(|c| c.game.as_ref().ok()).cloned() else { return false };
        if !setup_core::launch::game_program(&self.paths).is_file() {
            self.status = format!("{} was not found next to the setup app.", dsconfig::paths::GAME_EXE);
            return false;
        }
        let request = Request { app: game.app.clone(), title_id: game.id.clone(), threads: self.shaders.options.threads_for(self.pc.threads), tour: self.shaders.options.tour && sh::tour_offered(&game) };
        let ctx = self.game.ctx.clone();
        match Job::start(&self.paths, request, move || ctx.request_repaint()) {
            Ok(job) => {
                self.shaders.job = Some(job);
                self.shaders.progress = None;
                self.shaders.read_at = None;
                self.shaders.eta = Eta::default();
                self.status = format!("Preparing shaders{why}.");
                true
            }
            Err(e) => {
                self.status = format!("Could not start preparing shaders: {e}");
                false
            }
        }
    }

    /// The window closes: a running preparation is asked to stop (a pause; it resumes later).
    pub fn stop_shaders_on_exit(&mut self) {
        if let Some(job) = &mut self.shaders.job {
            job.stop(&self.paths);
        }
    }

    /// Each frame: the running preparation's progress and end; once the game passed its check,
    /// the automatic preparation after an update.
    pub fn poll_shaders(&mut self, ctx: &egui::Context) {
        if !self.shaders.update_checked && self.game.ok() && !self.game.busy() {
            self.shaders.update_checked = true;
            if sh::update_wants_preparing(&self.paths, &self.shaders.options) {
                self.prepare_shaders(" (PriSm5 was updated)");
            }
        }
        let Some(job) = &self.shaders.job else { return };
        if let Some((code, stderr)) = job.ended() {
            let run = job.finish(&self.paths, code, &stderr);
            let _ = run.save(&self.paths, &sh::build_stamp(&self.paths));
            self.status = match &run.result {
                Result_::Prepared => "The shaders are prepared.".to_string(),
                Result_::Stopped => "Preparing stopped; Prepare shaders goes on from there.".to_string(),
                Result_::Failed(e) => format!("Preparing shaders failed: {e}"),
            };
            self.shaders.last = Some(run);
            self.shaders.job = None;
            self.shaders.progress = None;
            return;
        }
        job.enforce_stop(STOP_GRACE);
        if self.shaders.read_at.is_none_or(|t| t.elapsed() >= Duration::from_millis(500)) {
            self.shaders.read_at = Some(Instant::now());
            let p = sh::read_progress(&self.paths, &job.request.title_id);
            if let Some(p) = &p {
                let (done, all) = p.measure.filter(|m| m.1 > 0).unwrap_or((p.done, p.all));
                if p.stage != self.shaders.eta_stage {
                    self.shaders.eta = Eta::default();
                    self.shaders.eta_stage = p.stage.clone();
                }
                self.shaders.eta.push(job.started.elapsed().as_secs_f64(), done, all);
            }
            self.shaders.progress = p;
        }
        ctx.request_repaint_after(Duration::from_millis(500));
    }
}

fn game_name(g: &dsconfig::game::Game) -> String {
    g.profile.map(|p| p.name.to_string()).or_else(|| g.name.clone()).unwrap_or_else(|| g.id.clone())
}

pub fn show(app: &mut App, ui: &mut egui::Ui) {
    crate::pages::heading(ui, "Shaders");
    ui.label("The game's shaders can be prepared ahead, so that it does not stutter the first time a place or effect shows.");
    ui.add_space(6.0);
    let dir = app.paths.shaders();
    crate::pages::folder_row(app, ui, "Prepared shaders", &dir);
    ui.add_space(10.0);

    let Some(game) = app.game.checked().and_then(|c| c.game.as_ref().ok()).cloned() else {
        ui.label(egui::RichText::new("Choose a game that passes its check on the Game page first.").weak());
        return;
    };
    let running = app.shaders.running();
    ui.label(format!(
        "Prepares every shader PriSm5's translation store knows for {}: those in the game's files and those earlier sessions learned. What is already prepared is skipped, so a stopped preparation goes on where it was.",
        game_name(&game)
    ));
    ui.add_space(8.0);

    let mut changed = false;
    ui.add_enabled_ui(!running, |ui| {
        ui.horizontal(|ui| {
            let cpus = app.pc.threads.max(1);
            let mut n = app.shaders.options.threads_for(cpus);
            ui.label("Compiler threads:");
            if ui.add(egui::DragValue::new(&mut n).range(1..=sh::max_threads(cpus))).changed() {
                app.shaders.options.threads = Some(n);
                changed = true;
            }
            let default = sh::default_threads(cpus);
            ui.label(egui::RichText::new(format!("(default {default}: this computer's {cpus} threads less two)")).weak());
            if app.shaders.options.threads.is_some_and(|t| t != default) && ui.small_button("Default").clicked() {
                app.shaders.options.threads = None;
                changed = true;
            }
        });
        if sh::tour_offered(&game) {
            changed |= ui
                .checkbox(&mut app.shaders.options.tour, "Extra: the level tour")
                .on_hover_text("Also plays a new game and walks through the game's levels, hidden and silent, compiling what they draw. It takes an hour or more, keeps its own save (never yours), and goes on where it was when stopped.")
                .changed();
        }
    });
    changed |= ui.checkbox(&mut app.shaders.options.after_update, "Prepare automatically after an update").on_hover_text("When PriSm5's program has changed since the shaders were last prepared, preparing starts by itself when this app opens.").changed();
    if changed {
        if let Err(e) = app.shaders.options.save(&app.paths) {
            app.status = format!("Could not keep the choice ({e}).");
        }
    }
    ui.add_space(8.0);

    ui.horizontal(|ui| {
        if let Some(job) = &mut app.shaders.job {
            let stopping = job.stopping();
            if ui.add_enabled(!stopping, egui::Button::new(if stopping { "Stopping..." } else { "Stop" }).min_size(egui::vec2(120.0, 28.0))).on_hover_text("Stops where it is; Prepare shaders goes on from there later.").clicked() {
                job.stop(&app.paths);
                app.status = "Stopping the preparation (the compiles in flight finish first).".into();
            }
        } else {
            let resume = app.shaders.last.as_ref().is_some_and(|l| l.result == Result_::Stopped);
            let label = if resume { "Resume preparing" } else { "Prepare shaders" };
            let playing = app.playing();
            let b = ui.add_enabled(!playing, egui::Button::new(egui::RichText::new(label).strong()).min_size(egui::vec2(140.0, 28.0))).on_disabled_hover_text("The game is running; prepare once it has ended.");
            if b.clicked() {
                app.prepare_shaders("");
            }
        }
    });

    if let Some(job) = &app.shaders.job {
        ui.add_space(6.0);
        let elapsed = sh::duration_text(job.started.elapsed().as_secs_f64());
        match &app.shaders.progress {
            Some(p) => {
                let step = if p.steps > 1 { format!(" (step {} of {})", p.step, p.steps) } else { String::new() };
                ui.label(format!("{}{step}", sh::stage_text(&p.stage)));
                let unit = if p.stage == "compile" { "programs" } else { "steps" };
                let counts = if p.all > 0 { format!("{} of {} {unit}", p.done, p.all) } else { "...".into() };
                ui.add(egui::ProgressBar::new(p.fraction()).text(counts).desired_width(420.0));
                let left = app.shaders.eta.left().map_or("estimating the time left".to_string(), |s| format!("about {} left in this step", sh::duration_text(s)));
                ui.label(egui::RichText::new(format!("{elapsed} so far, {left}.")).weak());
            }
            None => {
                ui.label("Starting...");
                ui.add(egui::ProgressBar::new(0.0).desired_width(420.0).animate(true));
            }
        }
    }

    if let Some(last) = &app.shaders.last {
        ui.add_space(10.0);
        let color = match last.result {
            Result_::Prepared => egui::Color32::from_rgb(120, 200, 120),
            Result_::Stopped => egui::Color32::from_rgb(220, 180, 90),
            Result_::Failed(_) => egui::Color32::from_rgb(230, 110, 100),
        };
        ui.label(egui::RichText::new(last.text()).color(color));
    }
}
