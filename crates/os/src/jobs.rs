//! What PriSm5 OS does in the background besides a game: a game's full check (`setup_core::game`,
//! it reads the executable), an install as an app of this system (`setup_core::install`) and the
//! preparation of a game's shaders (`setup_core::shaders`, the game's own preparation as a child
//! process). Each runs on a thread or process of its own and is polled by the window.

use setup_core::game::Checked;
use setup_core::install::{self as inst, Format, Installed, Places, Step};
use setup_core::shaders::{self as sh, Eta, Job, Progress, Request};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Slot<T> = Arc<Mutex<Option<T>>>;

/// The games' full checks, by path, made once each (on a thread) when first asked for.
#[derive(Default)]
pub struct Checks {
    map: HashMap<PathBuf, Slot<Checked>>,
}

impl Checks {
    /// The check of `path`: None while it runs (started now when it was not asked for before).
    pub fn get(&mut self, path: &Path, wake: impl Fn() + Send + 'static) -> Option<Checked> {
        if let Some(slot) = self.map.get(path) {
            return slot.lock().unwrap().clone();
        }
        let slot: Slot<Checked> = Arc::new(Mutex::new(None));
        let (s2, p2) = (slot.clone(), path.to_path_buf());
        std::thread::spawn(move || {
            *s2.lock().unwrap() = Some(setup_core::game::check(&p2));
            wake();
        });
        self.map.insert(path.to_path_buf(), slot);
        None
    }

    /// Forgets every check (the games folder was read again: files may have changed).
    pub fn clear(&mut self) {
        self.map.clear();
    }
}

/// The install being set up on the Install page: where, how, and the game's size (measured on a
/// thread: a folder's tree is walked).
pub struct Draft {
    /// The game's path in the games folder (the draft is for that game).
    pub game: PathBuf,
    pub parent: PathBuf,
    pub format: Format,
    /// Also add the installed app to Steam once it is installed.
    pub steam: bool,
    pub measured: Option<u64>,
    measuring: Option<Slot<u64>>,
}

impl Draft {
    pub fn new(game: &Path, places: &Places, format: Format, steam: bool) -> Draft {
        Draft { game: game.to_path_buf(), parent: places.recommended.clone(), format, steam, measured: None, measuring: None }
    }

    /// The game's size once measured (the measuring started on the first call).
    pub fn measure(&mut self, g: &dsconfig::game::Game, wake: impl Fn() + Send + 'static) -> Option<u64> {
        if self.measured.is_some() {
            return self.measured;
        }
        match &self.measuring {
            Some(slot) => {
                let r = slot.lock().unwrap().take();
                if let Some(b) = r {
                    self.measured = Some(b);
                    self.measuring = None;
                }
            }
            None => {
                let slot: Slot<u64> = Arc::new(Mutex::new(None));
                let (s2, g2) = (slot.clone(), g.clone());
                std::thread::spawn(move || {
                    *s2.lock().unwrap() = Some(inst::source_bytes(&g2).unwrap_or(0));
                    wake();
                });
                self.measuring = Some(slot);
            }
        }
        self.measured
    }
}

/// An install under way.
pub struct Install {
    pub title: String,
    pub progress: Arc<Mutex<(Step, u64, u64)>>,
    pub cancel: Arc<AtomicBool>,
    result: Slot<Result<Installed, String>>,
    /// Add it to Steam when it is done.
    pub steam: bool,
    /// The game's path in the games folder.
    pub game: PathBuf,
}

impl Install {
    pub fn start(title: String, game: PathBuf, plan: inst::Plan, runtime: Vec<PathBuf>, places: Places, steam: bool, wake: impl Fn() + Send + Sync + 'static) -> Install {
        let progress = Arc::new(Mutex::new((Step::Program, 0, 0)));
        let cancel = Arc::new(AtomicBool::new(false));
        let result: Slot<Result<Installed, String>> = Arc::new(Mutex::new(None));
        let (p2, c2, r2) = (progress.clone(), cancel.clone(), result.clone());
        let wake = Arc::new(wake);
        let w2 = wake.clone();
        std::thread::spawn(move || {
            let r = inst::install(
                &plan,
                &runtime,
                &places,
                &|s, d, t| {
                    *p2.lock().unwrap() = (s, d, t);
                    w2();
                    !c2.load(Ordering::Relaxed)
                },
                &|data| setup_core::game::check(data).game.map(|_| ()).map_err(|e| e.to_string()),
            );
            *r2.lock().unwrap() = Some(r);
            wake();
        });
        Install { title, progress, cancel, result, steam, game }
    }

    /// The outcome once it ended.
    pub fn take(&self) -> Option<Result<Installed, String>> {
        self.result.lock().unwrap().take()
    }
}

/// How long a stop may take before the preparation is ended outright (the runtime gives compiles
/// in flight up to a minute, then its children five seconds).
const STOP_GRACE: Duration = Duration::from_secs(90);

/// A game's shaders being prepared (the game's own preparation, a child process).
pub struct Prepare {
    pub job: Job,
    /// The game's title and its path in the games folder.
    pub title: String,
    pub game: PathBuf,
    pub progress: Option<Progress>,
    read_at: Option<Instant>,
    pub eta: Eta,
    eta_stage: String,
}

impl Prepare {
    pub fn start(paths: &dsconfig::paths::Paths, title: String, game_path: PathBuf, g: &dsconfig::game::Game, options: &sh::Options, wake: impl Fn() + Send + 'static) -> std::io::Result<Prepare> {
        let request = Request { app: g.app.clone(), title_id: g.id.clone(), threads: options.threads_for(setup_core::pc::threads()), tour: options.tour && sh::tour_offered(g) };
        let job = Job::start(paths, request, wake)?;
        Ok(Prepare { job, title, game: game_path, progress: None, read_at: None, eta: Eta::default(), eta_stage: String::new() })
    }

    /// Reads its progress (twice a second); its exit code and error output once it ended.
    pub fn poll(&mut self, paths: &dsconfig::paths::Paths) -> Option<(i32, String)> {
        if let Some(end) = self.job.ended() {
            return Some(end);
        }
        self.job.enforce_stop(STOP_GRACE);
        if self.read_at.is_none_or(|t| t.elapsed() >= Duration::from_millis(500)) {
            self.read_at = Some(Instant::now());
            let p = sh::read_progress(paths, &self.job.request.title_id);
            if let Some(p) = &p {
                let (done, all) = p.measure.filter(|m| m.1 > 0).unwrap_or((p.done, p.all));
                if p.stage != self.eta_stage {
                    self.eta = Eta::default();
                    self.eta_stage = p.stage.clone();
                }
                self.eta.push(self.job.started.elapsed().as_secs_f64(), done, all);
            }
            self.progress = p;
        }
        None
    }

    /// How far it is (0..1) and what it is doing, in a line.
    pub fn status(&self) -> (f32, String) {
        match &self.progress {
            Some(p) => {
                let step = if p.steps > 1 { format!(" (step {} of {})", p.step, p.steps) } else { String::new() };
                let unit = if p.stage == "compile" { "programs" } else { "steps" };
                let counts = if p.all > 0 { format!(": {} of {} {unit}", p.done, p.all) } else { String::new() };
                let left = self.eta.left().map_or(String::new(), |s| format!(", about {} left", sh::duration_text(s)));
                (p.fraction(), format!("{}{step}{counts}{left}", sh::stage_text(&p.stage)))
            }
            None => (0.0, "Starting…".into()),
        }
    }
}
