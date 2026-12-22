//! Shader preparation from the setup app: the game's program run in the background to compile
//! the game's shaders ahead, its progress, a stop and a later resume, and the last run's result.
//!
//! What runs, per system (the game's own preparation; nothing here knows any game):
//!
//! - **Linux and macOS:** `prism5 --app <game> --prepare-shaders <threads> --prepare-seconds <s>
//!   --prepare-root <cache>/prepare/<title id>`, with `--prepare-tour` when the player asks for
//!   the level tour and the game's profile has one (`Profile::prepare_tour`). The runtime compiles
//!   everything the game's translation store knows (`--precompile-all` in a child; on macOS into
//!   the Metal store's binary archives, on Linux the Vulkan pipeline store) and, with the tour, plays
//!   the isolated new game and the level tour. It writes `<root>/status.txt` (the stage, its number
//!   and progress file) and pauses on SIGTERM (Stop). Pressing Prepare again resumes: completed
//!   tour stages are kept, and what the store holds is skipped in moments.
//! - **Windows:** `prism5.exe --app <game> --precompile-all <threads> --progress
//!   <shaders>/setup-prepare.progress`, stopped through `<progress>.stop`, resumed the same way.
//!   The level tour (the Windows game's `--prepare-play`) is not run from here yet.
//!
//! The result is the runtime's `prepared.txt` in the shaders folder (programs, of which skipped
//! because the store held them, and failed). The setup app's own choices and the last run are kept
//! in `setup.txt` in the settings folder (`key = value` lines).

use dsconfig::paths::Paths;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The runtime's exit when a preparation paused (stopped or out of time): `prepplay::EXIT_STOPPED`.
pub const EXIT_PAUSED: i32 = 12;
/// Windows `--precompile-all`'s exit when stopped through its stop file.
pub const EXIT_PRECOMPILE_STOPPED: i32 = 4;
/// Windows: a game session runs with this data folder (the runtime's `EXIT_RUNNING`).
pub const EXIT_GAME_RUNNING: i32 = 9;

/// What the runtime's other exits mean (`EXIT_DEVICE_LOST`, `EXIT_NO_GPU`, `prepplay::EXIT_*`).
fn exit_meaning(code: i32) -> Option<&'static str> {
    Some(match code {
        5 => "the graphics device was lost; Prepare shaders goes on from there",
        11 => "no usable graphics card was found",
        14 => "a shader compile did not return (the graphics driver); Prepare shaders goes on from there",
        15 => "the drive of the shaders folder is full",
        16 => "the shaders folder refuses writes",
        18 => "the game has not run on this graphics card and driver yet, so its shaders cannot be prepared for it; play it once first",
        19 => "the graphics driver gives the game other memory addresses at each start, so prepared shaders would not be used",
        _ => return None,
    })
}
/// One invocation's bound (`--prepare-seconds`); Prepare again resumes after it.
pub const SECONDS: u64 = 14400;

/// The setup app's own settings and records (`setup.txt` in the settings folder).
pub fn setup_file(paths: &Paths) -> PathBuf {
    paths.user.join("setup.txt")
}

/// `key = value` lines (others ignored).
pub fn read_kv(path: &Path) -> Vec<(String, String)> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
        .collect()
}

/// Sets keys in a `key = value` file; its other lines are kept. Written beside, then renamed.
pub fn write_kv(path: &Path, set: &[(&str, String)]) -> std::io::Result<()> {
    let old = std::fs::read_to_string(path).unwrap_or_default();
    let mut out = String::new();
    let mut done = vec![false; set.len()];
    for line in old.lines() {
        let key = line.split_once('=').map(|(k, _)| k.trim());
        match key.and_then(|k| set.iter().position(|(s, _)| *s == k)) {
            Some(i) => {
                if !done[i] {
                    out.push_str(&format!("{} = {}\n", set[i].0, set[i].1));
                    done[i] = true;
                }
            }
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    for (i, (k, v)) in set.iter().enumerate() {
        if !done[i] {
            out.push_str(&format!("{k} = {v}\n"));
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("txt.new");
    std::fs::write(&tmp, out)?;
    std::fs::rename(tmp, path)
}

fn get<'a>(kv: &'a [(String, String)], key: &str) -> Option<&'a str> {
    kv.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// The compiler threads by default: the computer's threads less two (for the system and the
/// app), at least one.
pub fn default_threads(cpus: usize) -> usize {
    cpus.saturating_sub(2).clamp(1, 64)
}

/// The most threads offered (the runtime takes 1..64).
pub fn max_threads(cpus: usize) -> usize {
    cpus.clamp(1, 64)
}

/// The player's choices for preparing (`setup.txt`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Compiler threads; None: `default_threads`.
    pub threads: Option<usize>,
    /// The level tour too, where the game has one (`tour_offered`).
    pub tour: bool,
    /// Prepare automatically after an update (off by default).
    pub after_update: bool,
    /// Prepare before a game starts from PriSm5 OS when its store has what no preparation made
    /// yet (`play_wants_preparing`). Off by default until a preparation is shown to make what the
    /// game then looks up (VULKAN 2026-12-22).
    pub before_play: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { threads: None, tour: false, after_update: false, before_play: false }
    }
}

impl Options {
    pub fn load(paths: &Paths) -> Options {
        let kv = read_kv(&setup_file(paths));
        Options {
            threads: get(&kv, "prepare_threads").and_then(|v| v.parse().ok()).filter(|&n: &usize| (1..=64).contains(&n)),
            tour: get(&kv, "prepare_tour") == Some("1"),
            after_update: get(&kv, "prepare_after_update") == Some("1"),
            before_play: get(&kv, "prepare_before_play") == Some("1"),
        }
    }

    pub fn save(&self, paths: &Paths) -> std::io::Result<()> {
        let b = |v: bool| if v { "1" } else { "0" }.to_string();
        write_kv(
            &setup_file(paths),
            &[
                ("prepare_threads", self.threads.map_or(String::new(), |n| n.to_string())),
                ("prepare_tour", b(self.tour)),
                ("prepare_after_update", b(self.after_update)),
                ("prepare_before_play", b(self.before_play)),
            ],
        )
    }

    /// The threads to use on a computer with `cpus` threads.
    pub fn threads_for(&self, cpus: usize) -> usize {
        self.threads.unwrap_or_else(|| default_threads(cpus)).clamp(1, max_threads(cpus))
    }
}

/// Whether the level tour can be offered for `game`: its profile has one (and this system runs
/// the tour from here: Linux and macOS).
pub fn tour_offered(game: &dsconfig::game::Game) -> bool {
    cfg!(unix) && game.profile.is_some_and(|p| p.prepare_tour)
}

/// The preparation's own folder for a game (state, checkpoints, logs, status): Linux and macOS.
pub fn root(paths: &Paths, title_id: &str) -> PathBuf {
    let id: String = title_id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    paths.cache.join("prepare").join(if id.is_empty() { "game".to_string() } else { id })
}

/// Windows: the compile step's progress file.
pub fn windows_progress(paths: &Paths) -> PathBuf {
    paths.shaders().join("setup-prepare.progress")
}

/// What one run is asked to do.
#[derive(Clone, Debug)]
pub struct Request {
    pub program: PathBuf,
    pub home: Option<PathBuf>,
    pub readonly_root: Option<PathBuf>,
    pub app: PathBuf,
    pub title_id: String,
    pub threads: usize,
    pub tour: bool,
    /// Only what the game's own sessions recorded (`DS_PREPARE_RECORDED=1`: no guessed variants
    /// of the game's shader bundles), as before a start from PriSm5 OS (`play_wants_preparing`).
    pub recorded_only: bool,
}

/// The command that prepares (see the module's notes).
pub fn command(paths: &Paths, r: &Request) -> std::process::Command {
    let mut cmd = crate::launch::command_for(paths, &r.program, &r.app, false);
    if let Some(home) = &r.home {
        cmd.env("DSPORT_HOME", home);
    }
    if let Some(root) = &r.readonly_root {
        cmd.env("DS_READONLY_ROOTS", root);
    }
    if r.recorded_only {
        cmd.env("DS_PREPARE_RECORDED", "1");
    }
    if cfg!(windows) {
        cmd.arg("--precompile-all").arg(r.threads.to_string()).arg("--progress").arg(windows_progress(paths));
    } else {
        cmd.arg("--prepare-shaders").arg(r.threads.to_string()).arg("--prepare-seconds").arg(SECONDS.to_string()).arg("--prepare-root").arg(root(paths, &r.title_id));
        if r.tour {
            cmd.arg("--prepare-tour");
        }
        // (No window, no sound: the runtime's children are offscreen and silent themselves.)
        cmd.arg("--offscreen");
    }
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped());
    cmd
}

/// SIGINT and SIGTERM taken as Stop by a preparation without the window (`prism5-os
/// --prepare`): the flag it returns is set, and the caller stops its job, which then pauses as
/// the window's Stop does (without it, a SIGTERM ended this process and left the runtime
/// preparing unattended). Windows: Ctrl+C reaches the runtime in the same console itself.
pub fn stop_on_signals() -> &'static std::sync::atomic::AtomicBool {
    static ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    #[cfg(unix)]
    {
        extern "C" fn asked(_: libc::c_int) {
            ASKED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        unsafe {
            let handler: extern "C" fn(libc::c_int) = asked;
            libc::signal(libc::SIGINT, handler as libc::sighandler_t);
            libc::signal(libc::SIGTERM, handler as libc::sighandler_t);
        }
    }
    &ASKED
}

/// `status.txt` of a Linux or macOS preparation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    /// `starting`, a stage (`compile`, `newgame`, `tour-1`, `check-write`, ...), `done`, `paused`, `failed`.
    pub stage: String,
    pub step: usize,
    pub steps: usize,
    pub progress: Option<PathBuf>,
    pub error: Option<String>,
}

pub fn parse_status(text: &str) -> Status {
    let mut s = Status::default();
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim();
        match k.trim() {
            "stage" => s.stage = v.to_string(),
            "step" => s.step = v.parse().unwrap_or(0),
            "steps" => s.steps = v.parse().unwrap_or(0),
            "progress" => s.progress = Some(PathBuf::from(v)),
            "error" => s.error = Some(v.to_string()),
            _ => {}
        }
    }
    s
}

/// A progress file's counts: its first line `<done> <all>`, and the compile stage's second line
/// `<code words done> <code words>`.
pub fn parse_counts(text: &str) -> Option<((u64, u64), Option<(u64, u64)>)> {
    let pair = |l: &str| {
        let mut it = l.split_whitespace().map(|w| w.parse::<u64>().ok());
        match (it.next().flatten(), it.next().flatten(), it.next()) {
            (Some(a), Some(b), None) => Some((a, b)),
            _ => None,
        }
    };
    let mut lines = text.lines();
    let first = pair(lines.next()?)?;
    Some((first, lines.next().and_then(pair)))
}

/// Progress as the page shows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Progress {
    /// The stage (`Status::stage`; on Windows `compile`).
    pub stage: String,
    pub step: usize,
    pub steps: usize,
    /// Items done and listed in this stage.
    pub done: u64,
    pub all: u64,
    /// The bar's measure (compile: code words, which track the time better than programs).
    pub measure: Option<(u64, u64)>,
    /// Why the prepared shaders are made again (the runtime's `<progress>.why`: another driver,
    /// another translator), for the card (R2 2026-12-22: an update's preparation is no surprise).
    pub why: Option<String>,
}

impl Progress {
    /// The stage's share done (0..1).
    pub fn fraction(&self) -> f32 {
        let (d, a) = self.measure.filter(|m| m.1 > 0).unwrap_or((self.done, self.all));
        if a == 0 { 0.0 } else { (d as f64 / a as f64).clamp(0.0, 1.0) as f32 }
    }
}

/// The running preparation's progress, read from its files.
pub fn read_progress(paths: &Paths, title_id: &str) -> Option<Progress> {
    if cfg!(windows) {
        let ((done, all), measure) = parse_counts(&std::fs::read_to_string(windows_progress(paths)).ok()?)?;
        return Some(Progress { stage: "compile".into(), step: 1, steps: 1, done, all, measure, why: None });
    }
    let status = parse_status(&std::fs::read_to_string(root(paths, title_id).join("status.txt")).ok()?);
    let counts = status.progress.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| parse_counts(&t));
    let ((done, all), measure) = counts.unwrap_or(((0, 0), None));
    // (The self-play's second line is its bar in steps: only the compile stage's is code words.)
    let measure = if status.stage == "compile" { measure } else { None };
    let why = status.progress.as_ref().and_then(|p| std::fs::read_to_string(p.with_extension("why")).ok()).map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
    Some(Progress { stage: status.stage, step: status.step, steps: status.steps, done, all, measure, why })
}

/// What a stage is called on the page.
pub fn stage_text(stage: &str) -> String {
    match stage {
        "starting" | "" => "Starting".into(),
        "compile" => "Compiling the shaders the store knows".into(),
        "newgame" => "Level tour: a new game".into(),
        s if s.starts_with("check-") => "Checking the shader store".into(),
        s => match s.strip_prefix("tour-") {
            Some(i) => format!("Level tour: levels, part {i}"),
            None => s.into(),
        },
    }
}

/// The time left, from the progress of the last minute (the store's already-made items go fast
/// at a resume's start, so the whole run's average would promise too little).
#[derive(Default)]
pub struct Eta {
    samples: VecDeque<(f64, u64)>,
    total: u64,
}

impl Eta {
    const WINDOW: f64 = 60.0;

    /// Progress `done` of `total` at `t` seconds; a new stage or total starts over.
    pub fn push(&mut self, t: f64, done: u64, total: u64) {
        if total != self.total || self.samples.back().is_some_and(|&(_, d)| done < d) {
            self.samples.clear();
            self.total = total;
        }
        self.samples.push_back((t, done));
        while self.samples.len() > 2 && self.samples.front().is_some_and(|&(t0, _)| t - t0 > Self::WINDOW) {
            self.samples.pop_front();
        }
    }

    /// Seconds left, once there are at least 5 seconds of progress to go by.
    pub fn left(&self) -> Option<f64> {
        let (&(t0, d0), &(t1, d1)) = (self.samples.front()?, self.samples.back()?);
        if t1 - t0 < 5.0 || d1 <= d0 {
            return None;
        }
        Some((self.total.saturating_sub(d1)) as f64 * (t1 - t0) / (d1 - d0) as f64)
    }
}

/// "3 h 05 min", "12 min 04 s", "42 s".
pub fn duration_text(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{} h {:02} min", s / 3600, s % 3600 / 60)
    } else if s >= 60 {
        format!("{} min {:02} s", s / 60, s % 60)
    } else {
        format!("{s} s")
    }
}

/// "just now", "5 minutes ago", "3 hours ago", "2 days ago".
pub fn ago_text(secs: u64) -> String {
    match secs {
        0..60 => "just now".into(),
        60..7200 => format!("{} minutes ago", secs / 60),
        7200..172800 => format!("{} hours ago", secs / 3600),
        _ => format!("{} days ago", secs / 86400),
    }
}

/// The runtime's record of the prepared shaders (`prepared.txt` in the shaders folder).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    /// Programs listed ("1234", or "100 of 1234" when not all were done).
    pub programs: String,
    pub skipped: Option<u64>,
    pub failed: Option<u64>,
    pub seconds: Option<u64>,
}

impl Prepared {
    /// Made in this run: the programs less those the store held and those that failed.
    pub fn made(&self) -> Option<u64> {
        let all: u64 = self.programs.split_whitespace().last()?.parse().ok()?;
        Some(all.saturating_sub(self.skipped.unwrap_or(0)).saturating_sub(self.failed.unwrap_or(0)))
    }
}

pub fn parse_prepared(text: &str) -> Prepared {
    let kv: Vec<(String, String)> = text.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))).collect();
    Prepared {
        programs: get(&kv, "programs").unwrap_or("").to_string(),
        skipped: get(&kv, "skipped").and_then(|v| v.parse().ok()),
        failed: get(&kv, "failed").and_then(|v| v.parse().ok()),
        seconds: get(&kv, "seconds").and_then(|v| v.parse().ok()),
    }
}

pub fn prepared_file(paths: &Paths) -> PathBuf {
    paths.shaders().join("prepared.txt")
}

/// `prepared.txt` when it was written at or after `since` (this run's, not an earlier one's).
pub fn read_prepared_since(paths: &Paths, since: SystemTime) -> Option<Prepared> {
    let f = prepared_file(paths);
    let modified = std::fs::metadata(&f).and_then(|m| m.modified()).ok()?;
    if modified + Duration::from_secs(2) < since {
        return None;
    }
    Some(parse_prepared(&std::fs::read_to_string(f).ok()?))
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Result_ {
    Prepared,
    Stopped,
    Failed(String),
}

/// The last run, kept in `setup.txt` (`last_*` keys).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastRun {
    /// Its end (seconds since 1970).
    pub ended: u64,
    pub seconds: u64,
    pub result: Result_,
    pub made: Option<u64>,
    pub skipped: Option<u64>,
    pub failed: Option<u64>,
}

impl LastRun {
    pub fn load(paths: &Paths) -> Option<LastRun> {
        let kv = read_kv(&setup_file(paths));
        let n = |k: &str| get(&kv, k).and_then(|v| v.parse::<u64>().ok());
        let result = match get(&kv, "last_run_result")? {
            "prepared" => Result_::Prepared,
            "stopped" => Result_::Stopped,
            _ => Result_::Failed(get(&kv, "last_run_error").unwrap_or("").to_string()),
        };
        Some(LastRun { ended: n("last_run_ended")?, seconds: n("last_run_seconds").unwrap_or(0), result, made: n("last_run_made"), skipped: n("last_run_skipped"), failed: n("last_run_failed") })
    }

    /// What the page says about it: when, how long, how it ended, and the counts.
    pub fn text(&self) -> String {
        let r = self;
        let when = ago_text(now_secs().saturating_sub(r.ended));
        let took = duration_text(r.seconds as f64);
        let what = match &r.result {
            Result_::Prepared => "prepared".to_string(),
            Result_::Stopped => "stopped (Prepare shaders goes on from there)".to_string(),
            Result_::Failed(e) => format!("failed: {e}"),
        };
        let mut t = format!("Last run {when}, {took}: {what}.");
        let mut counts = Vec::new();
        if let Some(n) = r.made {
            counts.push(format!("{n} prepared"));
        }
        if let Some(n) = r.skipped {
            counts.push(format!("{n} skipped (prepared before)"));
        }
        if let Some(n) = r.failed {
            counts.push(format!("{n} failed"));
        }
        if !counts.is_empty() {
            t.push_str(&format!("\nShader programs: {}.", counts.join(", ")));
        }
        t
    }

    /// Kept; a prepared run also records the game program it prepared for (`build_stamp`).
    pub fn save(&self, paths: &Paths, build: &str) -> std::io::Result<()> {
        let o = |v: Option<u64>| v.map_or(String::new(), |v| v.to_string());
        let (result, error) = match &self.result {
            Result_::Prepared => ("prepared", String::new()),
            Result_::Stopped => ("stopped", String::new()),
            Result_::Failed(e) => ("failed", e.replace('\n', " ")),
        };
        let mut set = vec![
            ("last_run_ended", self.ended.to_string()),
            ("last_run_seconds", self.seconds.to_string()),
            ("last_run_result", result.to_string()),
            ("last_run_error", error),
            ("last_run_made", o(self.made)),
            ("last_run_skipped", o(self.skipped)),
            ("last_run_failed", o(self.failed)),
        ];
        if self.result == Result_::Prepared {
            set.push(("prepared_build", build.to_string()));
        }
        write_kv(&setup_file(paths), &set)
    }
}

/// The specific game program prepared for, including its path, size and modification time.
pub fn build_stamp(program: &Path) -> String {
    match std::fs::metadata(program) {
        Ok(m) => {
            use std::hash::{DefaultHasher, Hash, Hasher};
            let mut path = DefaultHasher::new();
            program.hash(&mut path);
            format!("{:016x}-{}-{}", path.finish(), m.len(), m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos()))
        }
        Err(_) => String::new(),
    }
}

/// Compiler threads for a preparation before a start, capped by free memory as well as cores
/// (R2 2026-12-22): four GiB left free and one GiB a thread, at least one. Memory unknown (not
/// Linux): `threads`.
pub fn memory_threads(threads: usize) -> usize {
    let kib = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
        t.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<usize>().ok()
    });
    match kib {
        Some(kib) => threads.min((kib.saturating_sub(4 << 20) >> 20).max(1)).max(1),
        None => threads.max(1),
    }
}

/// The game program the shaders in a shaders folder were last prepared for (`build_stamp`), kept
/// beside them: a store is the game's, while `setup.txt`'s record is the last run of any game.
pub const PREPARED_BUILD_FILE: &str = "prepared-build.txt";

/// A completed preparation for `program` (its shaders folder in `game_paths`).
pub fn note_prepared_build(game_paths: &Paths, program: &Path) -> std::io::Result<()> {
    std::fs::write(game_paths.shaders().join(PREPARED_BUILD_FILE), format!("{}\n", build_stamp(program)))
}

/// Before a game starts (PriSm5 OS, ARCH and VULKAN 2026-12-22): whether its shaders want
/// preparing first. Only file dates are read, so a start with nothing to prepare costs nothing.
/// Yes when the game's sessions learned shaders since its last completed preparation (the store,
/// `shader-specs.txt` and its code, is newer than `prepared.txt`), or a start recorded other fixed
/// addresses since (`fixed-addresses-*`: they are in every key), or there was none, or that
/// preparation was for another build of the game program (another translator makes other keys).
/// No without a store: a first start has nothing to build.
/// Starts in a row with other fixed addresses after which a Play prepares nothing (the runtime's
/// `fixedva::UNSTABLE_CHANGES`, kept in its record's `changes` line).
const ADDRESSES_UNSTABLE_CHANGES: u32 = 2;

pub fn play_wants_preparing(game_paths: &Paths, program: &Path) -> bool {
    let dir = game_paths.shaders();
    let modified = |p: PathBuf| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let Some(learned) = [dir.join("shader-specs.txt"), dir.join("shader-specs.code")].into_iter().filter_map(modified).max() else {
        return false;
    };
    let records: Vec<(SystemTime, PathBuf)> = std::fs::read_dir(&dir).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("fixed-addresses-")).filter_map(|e| Some((modified(e.path())?, e.path()))).collect();
    // (A driver that gives other addresses each start, the runtime's `fixedva::UNSTABLE_CHANGES`,
    // R3 2026-12-22: what is prepared names nothing its next start looks up. Its record, rewritten
    // each start, starts no preparation; and when every device's record is such, nothing does.
    // One record a device (cache uuid): another device's stable one still prepares, and the
    // runtime's own check refuses on the unstable one, STEWARD 2026-12-22.)
    let unstable = |p: &Path| std::fs::read_to_string(p).ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("changes ")?.parse::<u32>().ok())).is_some_and(|n| n >= ADDRESSES_UNSTABLE_CHANGES);
    let resolved: Vec<&PathBuf> = records.iter().map(|(_, p)| p).filter(|p| p.extension().is_some_and(|e| e == "resolved")).collect();
    let moving: Vec<&PathBuf> = resolved.iter().copied().filter(|p| unstable(p)).collect();
    if !resolved.is_empty() && moving.len() == resolved.len() {
        return false;
    }
    // (A device's kept tokens move with its record: neither of a moving one counts.)
    let moves = |p: &Path| moving.iter().any(|m| m.with_extension("") == p.with_extension("") || **m == p);
    let addresses = records.iter().filter(|(_, p)| !moves(p)).map(|(t, _)| *t).max();
    let learned = learned.max(addresses.unwrap_or(learned));
    let Some(prepared) = modified(prepared_file(game_paths)) else { return true };
    if learned > prepared {
        return true;
    }
    let stamp = build_stamp(program);
    let kept = std::fs::read_to_string(dir.join(PREPARED_BUILD_FILE)).unwrap_or_default();
    !stamp.is_empty() && kept.trim() != stamp
}

/// Whether to prepare by itself now: the option is on, an earlier preparation completed, and the
/// game's program changed since (an update).
pub fn update_wants_preparing(paths: &Paths, options: &Options, program: &Path) -> bool {
    if !options.after_update {
        return false;
    }
    let kv = read_kv(&setup_file(paths));
    let stamp = build_stamp(program);
    matches!(get(&kv, "prepared_build"), Some(b) if !b.is_empty() && !stamp.is_empty() && b != stamp)
}

/// The end of a run from its exit code: prepared, stopped (asked to, or out of time: Prepare
/// again resumes), or failed with why.
pub fn result_of(code: i32, stop_asked: bool, status_error: Option<String>, stderr: &str) -> Result_ {
    if code == 0 {
        return Result_::Prepared;
    }
    if code == EXIT_PAUSED || (stop_asked && (code == EXIT_PRECOMPILE_STOPPED || code < 0)) {
        return Result_::Stopped;
    }
    if cfg!(windows) && code == EXIT_GAME_RUNNING {
        return Result_::Failed("the game is running; preparing waits until it ends".into());
    }
    let why = status_error.or_else(|| exit_meaning(code).map(str::to_string)).or_else(|| stderr.lines().rev().map(str::trim).find(|l| !l.is_empty()).map(|l| l.trim_start_matches("Linux bootstrap: ").to_string()));
    Result_::Failed(why.unwrap_or_else(|| format!("it ended with code {code}; Open logs shows its log")))
}

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// A preparation running in the background.
pub struct Job {
    pub request: Request,
    pub started: Instant,
    pub started_at: SystemTime,
    stop_asked: Option<Instant>,
    pid: u32,
    kill: Arc<AtomicBool>,
    /// Its exit code (-1: ended by a signal) and the end of its error output, once it ended.
    end: Arc<Mutex<Option<(i32, String)>>>,
}

impl Job {
    /// Starts `cmd` (`command`); `wake` is called when it ends (the window's repaint).
    pub fn start(paths: &Paths, request: Request, wake: impl Fn() + Send + 'static) -> std::io::Result<Job> {
        crate::launch::raise_open_files();
        if let Some(home) = &request.home {
            std::fs::create_dir_all(home)?;
        }
        let mut cmd = command(paths, &request);
        // (A stop file left by an earlier run would stop this one at once: Windows.)
        if cfg!(windows) {
            let _ = std::fs::remove_file(windows_progress(paths).with_extension("stop"));
            let _ = std::fs::remove_file(windows_progress(paths));
        } else {
            let _ = std::fs::remove_file(root(paths, &request.title_id).join("status.txt"));
        }
        let mut child = cmd.spawn()?;
        let pid = child.id();
        let kill = Arc::new(AtomicBool::new(false));
        let end = Arc::new(Mutex::new(None));
        let (k2, e2) = (kill.clone(), end.clone());
        let stderr = child.stderr.take();
        let tail = Arc::new(Mutex::new(String::new()));
        let t2 = tail.clone();
        if let Some(mut err) = stderr {
            std::thread::spawn(move || {
                use std::io::Read;
                let mut buf = [0u8; 4096];
                while let Ok(n) = err.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut t = t2.lock().unwrap();
                    t.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if t.len() > 8192 {
                        let cut = t.len() - 4096;
                        let cut = (cut..t.len()).find(|&i| t.is_char_boundary(i)).unwrap_or(t.len());
                        t.drain(..cut);
                    }
                }
            });
        }
        std::thread::spawn(move || {
            let code = loop {
                match child.try_wait() {
                    Ok(Some(s)) => break s.code().unwrap_or(-1),
                    Ok(None) => {}
                    Err(_) => break -1,
                }
                if k2.load(Ordering::Relaxed) {
                    let _ = child.kill();
                }
                std::thread::sleep(Duration::from_millis(200));
            };
            // (The error output's reader ends with the process; a moment for its last lines.)
            std::thread::sleep(Duration::from_millis(100));
            *e2.lock().unwrap() = Some((code, tail.lock().unwrap().clone()));
            wake();
        });
        Ok(Job { request, started: Instant::now(), started_at: SystemTime::now(), stop_asked: None, pid, kill, end })
    }

    /// Asks the preparation to stop where it is (it is resumed by preparing again). Linux and
    /// macOS: SIGTERM, which the runtime takes as a pause; Windows: the compile step's stop file.
    pub fn stop(&mut self, paths: &Paths) {
        if self.stop_asked.is_some() {
            return;
        }
        self.stop_asked = Some(Instant::now());
        #[cfg(unix)]
        unsafe {
            libc::kill(self.pid as i32, libc::SIGTERM);
        }
        #[cfg(windows)]
        {
            let _ = self.pid;
            let _ = std::fs::write(windows_progress(paths).with_extension("stop"), b"stop\n");
        }
        #[cfg(unix)]
        let _ = paths;
    }

    pub fn stopping(&self) -> bool {
        self.stop_asked.is_some()
    }

    /// Ends it at once when a stop was not obeyed within `after` (the runtime gives compiles in
    /// flight up to a minute).
    pub fn enforce_stop(&self, after: Duration) {
        if self.stop_asked.is_some_and(|t| t.elapsed() >= after) {
            self.kill.store(true, Ordering::Relaxed);
        }
    }

    /// Its exit code and error output's end, once it ended.
    pub fn ended(&self) -> Option<(i32, String)> {
        self.end.lock().unwrap().clone()
    }

    /// The run's record once it ended.
    pub fn finish(&self, paths: &Paths, code: i32, stderr: &str) -> LastRun {
        let status_error = if cfg!(windows) { None } else { std::fs::read_to_string(root(paths, &self.request.title_id).join("status.txt")).ok().map(|t| parse_status(&t)).and_then(|s| s.error) };
        let result = result_of(code, self.stop_asked.is_some(), status_error, stderr);
        let p = read_prepared_since(paths, self.started_at);
        LastRun {
            ended: now_secs(),
            seconds: self.started.elapsed().as_secs(),
            result,
            made: p.as_ref().and_then(Prepared::made),
            skipped: p.as_ref().and_then(|p| p.skipped),
            failed: p.as_ref().and_then(|p| p.failed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_paths(name: &str) -> Paths {
        let dir = std::env::temp_dir().join(format!("prism5-setup-shaders-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: dir.clone(), user: dir.join("user"), cache: dir.join("cache"), root: None }
    }

    #[test]
    fn threads_default_to_cpus_less_two() {
        assert_eq!(default_threads(16), 14);
        assert_eq!(default_threads(2), 1);
        assert_eq!(default_threads(1), 1);
        assert_eq!(default_threads(200), 64);
        let o = Options { threads: Some(40), ..Default::default() };
        assert_eq!(o.threads_for(8), 8);
        assert_eq!(Options::default().threads_for(12), 10);
    }

    #[test]
    fn options_and_last_run_keep_other_lines() {
        let p = temp_paths("options");
        std::fs::create_dir_all(&p.user).unwrap();
        std::fs::write(setup_file(&p), "# kept\nsomething = else\n").unwrap();
        assert_eq!(Options::load(&p), Options::default());
        let o = Options { threads: Some(6), tour: true, after_update: true, before_play: false };
        o.save(&p).unwrap();
        assert_eq!(Options::load(&p), o);
        let r = LastRun { ended: 1000, seconds: 75, result: Result_::Failed("a\nb".into()), made: Some(3), skipped: None, failed: Some(1) };
        r.save(&p, "stamp").unwrap();
        let back = LastRun::load(&p).unwrap();
        assert_eq!(back.result, Result_::Failed("a b".into()));
        assert_eq!((back.made, back.skipped, back.failed, back.seconds), (Some(3), None, Some(1), 75));
        let t = std::fs::read_to_string(setup_file(&p)).unwrap();
        assert!(t.starts_with("# kept\nsomething = else\n") && !t.contains("prepared_build"), "{t}");
        assert_eq!(Options::load(&p), o);
        let _ = std::fs::remove_dir_all(&p.exe_dir);
    }

    #[test]
    fn auto_prepare_only_after_a_change_since_a_completed_run() {
        let p = temp_paths("update");
        std::fs::create_dir_all(&p.user).unwrap();
        let prog = crate::launch::game_program(&p);
        std::fs::write(&prog, b"v1").unwrap();
        let on = Options { after_update: true, ..Default::default() };
        assert!(!update_wants_preparing(&p, &on, &prog), "never prepared: nothing to redo");
        LastRun { ended: 1, seconds: 1, result: Result_::Prepared, made: None, skipped: None, failed: None }.save(&p, &build_stamp(&prog)).unwrap();
        assert!(!update_wants_preparing(&p, &on, &prog));
        let alternate = p.exe_dir.join("alternate-runtime");
        std::fs::copy(&prog, &alternate).unwrap();
        assert!(update_wants_preparing(&p, &on, &alternate));
        std::fs::write(&prog, b"version 2").unwrap();
        assert!(update_wants_preparing(&p, &on, &prog));
        assert!(!update_wants_preparing(&p, &Options::default(), &prog), "off by default");
        let _ = std::fs::remove_dir_all(&p.exe_dir);
    }

    #[test]
    fn status_and_progress_files() {
        let s = parse_status("stage = compile\nstep = 2\nsteps = 6\nprogress = /x/compile.progress\n");
        assert_eq!((s.stage.as_str(), s.step, s.steps), ("compile", 2, 6));
        assert_eq!(s.progress, Some(PathBuf::from("/x/compile.progress")));
        assert_eq!(parse_status("stage = failed\nerror = no gpu\n").error.as_deref(), Some("no gpu"));
        assert_eq!(parse_counts("10 200\n5000 90000\n"), Some(((10, 200), Some((5000, 90000)))));
        assert_eq!(parse_counts("3 8\n3 8\n0 0\n4711\n"), Some(((3, 8), Some((3, 8)))));
        assert_eq!(parse_counts(""), None);
        let pr = Progress { done: 10, all: 200, measure: Some((45000, 90000)), ..Default::default() };
        assert_eq!(pr.fraction(), 0.5);
        assert_eq!(stage_text("tour-2"), "Level tour: levels, part 2");
    }

    #[test]
    fn progress_is_read_from_the_status_files_stage() {
        if cfg!(windows) {
            return;
        }
        let p = temp_paths("progress");
        let r = root(&p, "PPSA00000");
        std::fs::create_dir_all(&r).unwrap();
        std::fs::write(r.join("compile.progress"), "7 70\n100 1000\n").unwrap();
        std::fs::write(r.join("status.txt"), format!("stage = compile\nstep = 1\nsteps = 1\nprogress = {}\n", r.join("compile.progress").display())).unwrap();
        let pr = read_progress(&p, "PPSA00000").unwrap();
        assert_eq!((pr.done, pr.all, pr.measure), (7, 70, Some((100, 1000))));
        assert_eq!(root(&p, "../PPSA00000"), r, "a title id is a name, never a path");
        let _ = std::fs::remove_dir_all(&p.exe_dir);
    }

    #[test]
    fn prepared_counts() {
        let p = parse_prepared("# x\ndate = 20261212\nprograms = 1000\nskipped = 900\nfailed = 2\nseconds = 61\n");
        assert_eq!((p.made(), p.skipped, p.failed, p.seconds), (Some(98), Some(900), Some(2), Some(61)));
        assert_eq!(parse_prepared("programs = 5 of 10\n").made(), Some(10));
    }

    #[test]
    fn eta_uses_recent_progress() {
        let mut e = Eta::default();
        e.push(0.0, 0, 1000);
        assert_eq!(e.left(), None);
        e.push(10.0, 100, 1000);
        assert_eq!(e.left(), Some(90.0));
        // (Past the window, the early fast items drop out.)
        e.push(100.0, 190, 1000);
        e.push(200.0, 290, 1000);
        assert_eq!(e.left().map(|s| s.round()), Some(710.0));
        // (A new stage starts over.)
        e.push(201.0, 0, 50);
        assert_eq!(e.left(), None);
        assert_eq!(duration_text(3725.0), "1 h 02 min");
        assert_eq!(duration_text(61.0), "1 min 01 s");
        assert_eq!(ago_text(7300), "2 hours ago");
    }

    #[test]
    fn last_run_reads_well() {
        let r = LastRun { ended: now_secs() - 7300, seconds: 754, result: Result_::Prepared, made: Some(98), skipped: Some(900), failed: Some(2) };
        assert_eq!(r.text(), "Last run 2 hours ago, 12 min 34 s: prepared.\nShader programs: 98 prepared, 900 skipped (prepared before), 2 failed.");
        let r = LastRun { ended: now_secs(), seconds: 5, result: Result_::Failed("no GPU".into()), made: None, skipped: None, failed: None };
        assert_eq!(r.text(), "Last run just now, 5 s: failed: no GPU.");
    }

    #[test]
    fn results_of_exit_codes() {
        assert_eq!(result_of(0, false, None, ""), Result_::Prepared);
        assert_eq!(result_of(EXIT_PAUSED, true, None, ""), Result_::Stopped);
        assert_eq!(result_of(EXIT_PAUSED, false, None, ""), Result_::Stopped);
        assert_eq!(result_of(1, false, Some("no gpu".into()), "x"), Result_::Failed("no gpu".into()));
        assert_eq!(result_of(1, false, None, "Linux bootstrap: bad\n\n"), Result_::Failed("bad".into()));
        assert_eq!(result_of(15, false, None, ""), Result_::Failed("the drive of the shaders folder is full".into()));
    }

    #[test]
    #[cfg(unix)]
    fn unix_command_line() {
        let p = temp_paths("cmd");
        let r = Request { program: p.exe_dir.join("custom/prism5"), home: Some(p.user.clone()), readonly_root: Some("/games".into()), app: "/games/x-app0".into(), title_id: "PPSA00000".into(), threads: 6, tour: true, recorded_only: false };
        let c = command(&p, &r);
        assert_eq!(c.get_program(), r.program.as_os_str());
        assert_eq!(c.get_current_dir(), r.program.parent());
        assert!(c.get_envs().any(|(k, v)| k == "DSPORT_HOME" && v == Some(p.user.as_os_str())));
        assert!(c.get_envs().any(|(k, v)| k == "DS_READONLY_ROOTS" && v == Some(std::ffi::OsStr::new("/games"))));
        let args: Vec<String> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        let want: Vec<String> = ["--app", "/games/x-app0", "--prepare-shaders", "6", "--prepare-seconds", &SECONDS.to_string(), "--prepare-root", &root(&p, "PPSA00000").display().to_string(), "--prepare-tour", "--offscreen"].iter().map(|s| s.to_string()).collect();
        assert_eq!(args, want);
        let _ = std::fs::remove_dir_all(&p.exe_dir);
    }

    #[test]
    fn a_start_prepares_only_what_sessions_learned_since_or_for_another_build() {
        let paths = temp_paths("play-prep");
        let dir = paths.cache.clone();
        let sh = paths.shaders();
        std::fs::create_dir_all(&sh).unwrap();
        let program = dir.join("prism5");
        std::fs::write(&program, b"one build").unwrap();
        // No store: nothing to build, no screen.
        assert!(!play_wants_preparing(&paths, &program));
        // A store no preparation made.
        std::fs::write(sh.join("shader-specs.txt"), b"learned\n").unwrap();
        assert!(play_wants_preparing(&paths, &program));
        // Prepared after it, for this build: nothing.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(prepared_file(&paths), b"programs = 1\n").unwrap();
        note_prepared_build(&paths, &program).unwrap();
        assert!(!play_wants_preparing(&paths, &program));
        // A session learned more since.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("shader-specs.code"), b"code").unwrap();
        assert!(play_wants_preparing(&paths, &program));
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(prepared_file(&paths), b"programs = 1\n").unwrap();
        assert!(!play_wants_preparing(&paths, &program));
        // A start recorded other fixed addresses.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("fixed-addresses-0011.resolved"), b"zero 1\nchanges 1\n").unwrap();
        assert!(play_wants_preparing(&paths, &program));
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(prepared_file(&paths), b"programs = 1\n").unwrap();
        assert!(!play_wants_preparing(&paths, &program));
        // Other addresses at two starts in a row: no preparation, whatever was learned.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("fixed-addresses-0011.resolved"), b"zero 2\nchanges 2\n").unwrap();
        std::fs::write(sh.join("shader-specs.code"), b"more code").unwrap();
        assert!(!play_wants_preparing(&paths, &program));
        // Then the same addresses again: prepared.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("fixed-addresses-0011.resolved"), b"zero 2\nchanges 0\n").unwrap();
        assert!(play_wants_preparing(&paths, &program));
        std::fs::write(prepared_file(&paths), b"programs = 1\n").unwrap();
        // Two devices (STEWARD): the older record stable, the newer one moving. The moving one's
        // new dates start nothing; what was learned since still prepares (for the stable one).
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("fixed-addresses-0022"), b"1 2\n3 4\n5 6\n").unwrap();
        std::fs::write(sh.join("fixed-addresses-0022.resolved"), b"zero 3\nchanges 2\n").unwrap();
        assert!(!play_wants_preparing(&paths, &program));
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("shader-specs.code"), b"even more code").unwrap();
        assert!(play_wants_preparing(&paths, &program));
        std::fs::write(prepared_file(&paths), b"programs = 1\n").unwrap();
        // Both moving: nothing, whatever was learned.
        std::fs::write(sh.join("fixed-addresses-0011.resolved"), b"zero 4\nchanges 3\n").unwrap();
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(sh.join("shader-specs.code"), b"yet more code").unwrap();
        assert!(!play_wants_preparing(&paths, &program));
        std::fs::remove_file(sh.join("fixed-addresses-0022.resolved")).unwrap();
        std::fs::remove_file(sh.join("fixed-addresses-0011.resolved")).unwrap();
        std::fs::write(prepared_file(&paths), b"programs = 1\n").unwrap();
        // Another build of the program.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&program, b"another build").unwrap();
        assert!(play_wants_preparing(&paths, &program));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
