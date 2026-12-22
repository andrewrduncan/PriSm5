//! Updates in the window (the logic is `update`'s):
//!
//! - A packaged build checks its channel's manifest a few seconds after the window opens and
//!   every six hours while it is open (Settings, Updates: Check automatically, on by default);
//!   Check now checks at once, a build from source too. The checks run on a thread of their own.
//! - A build to install shows as a notice on the home screen (Down, or a click, opens it): Install
//!   and restart, What's new, Later. Later hides that build; a newer one is shown again. Nothing
//!   is installed unless the player chooses Install.
//! - Install downloads, checks and unpacks the package on a thread (a game may be played
//!   meanwhile); the swap waits until no game runs and nothing else is under way (a conversion,
//!   an install, shaders being prepared, the cache folder's move), then PriSm5 starts the new
//!   build and ends.
//! - What it does goes into `<cache>/os-logs/updates.log`.

use crate::app::{App, Screen, ACCENT, DIM, WHITE};
use crate::menu::{Page, Row};
use crate::update::{self as up, Build, Channel, Offer, Staged, Target};
use eframe::egui::{self, pos2, vec2, Color32, FontId, Rect, Sense};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Slot<T> = Arc<Mutex<Option<T>>>;

/// The first check after the window opens, and the time between checks.
const FIRST_CHECK: Duration = Duration::from_secs(4);
const EVERY: Duration = Duration::from_secs(6 * 3600);

/// How this start treats updates (`main`'s flags).
#[derive(Clone, Copy, Default)]
pub struct Start {
    /// `--updated`: started by an update (the one before ended).
    pub updated: bool,
    /// `--update-check`: check at once (with `--shot`: the notice in the picture).
    pub check: bool,
    /// `--update-install`: install what the check finds without asking (unattended tests).
    pub install: bool,
}

struct Check {
    channel: Channel,
    manual: bool,
    result: Slot<Result<Option<up::Manifest>, String>>,
}

struct Job {
    offer: Offer,
    target: Target,
    done: Arc<AtomicU64>,
    /// What it is doing: "download", then "unpack".
    phase: Arc<Mutex<&'static str>>,
    stop: Arc<AtomicBool>,
    result: Slot<Result<Staged, String>>,
}

pub struct UpdState {
    pub own: Build,
    start: Start,
    /// The next check by itself.
    next: Option<Instant>,
    check: Option<Check>,
    /// The last check's outcome, said.
    pub status: String,
    pub offer: Option<Offer>,
    job: Option<Job>,
    /// Downloaded and unpacked: swapped in once nothing is under way.
    ready: Option<(Offer, Target, Staged)>,
    /// Why the last install did not happen.
    pub problem: Option<String>,
    /// Where to download it by hand when PriSm5 cannot write its own folder.
    pub download_page: Option<String>,
    /// The page What's new goes back to.
    pub notes_from: Screen,
    /// This copy's single-instance port file and port (given up before the new build starts).
    pub single: Option<(PathBuf, u16)>,
}

impl UpdState {
    pub fn new() -> UpdState {
        UpdState { own: Build::this(), start: Start::default(), next: None, check: None, status: String::new(), offer: None, job: None, ready: None, problem: None, download_page: None, notes_from: Screen::Updates, single: None }
    }
}

/// "Developer build 812".
fn label(o: &Offer) -> String {
    format!("{} build {}", o.channel.name(), o.package.build)
}

fn with_ago(o: &Offer) -> String {
    let ago = up::ago(&o.date);
    if ago.is_empty() { label(o) } else { format!("{} from {ago}", label(o)) }
}

/// This start's arguments that the new build is started with (`--windowed`, `--games`), without
/// the one-shot ones.
fn kept_args() -> Vec<String> {
    let mut out = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--windowed" => out.push(a),
            "--games" => {
                if let Some(g) = args.next() {
                    out.push(a);
                    out.push(g);
                }
            }
            _ => {}
        }
    }
    out
}

impl App {
    /// At the start: what an update left behind removed, the first check planned.
    pub(crate) fn update_startup(&mut self, start: Start, shot: bool, single: Option<(PathBuf, u16)>) {
        let u = &mut self.upd;
        u.start = start;
        u.single = single;
        let own = u.own.text();
        if let Ok(t) = up::target() {
            for line in up::clean_up(&t) {
                up::log(&self.paths, &line);
            }
        }
        if start.updated {
            up::log(&self.paths, &format!("started after the update: {own}"));
            self.toast(format!("PriSm5 was updated: {own}."));
        }
        let auto = self.cfg.update_auto && self.upd.own.packaged() && up::PLATFORM.is_some() && !shot;
        if start.check || start.install {
            self.upd.next = Some(Instant::now());
        } else if auto {
            self.upd.next = Some(Instant::now() + FIRST_CHECK);
        }
    }

    fn update_log(&self, line: &str) {
        up::log(&self.paths, line);
    }

    /// Something a restart would cut short: a game, a conversion, an install, shaders being
    /// prepared, the cache folder's move.
    fn update_busy(&self) -> Option<&'static str> {
        if self.running.is_some() || self.screen == Screen::Playing {
            Some("the game ends")
        } else if self.conversion.is_some() {
            Some("the conversion is done")
        } else if self.install.is_some() {
            Some("the game's install is done")
        } else if self.prepare.is_some() {
            Some("the shaders are prepared")
        } else if self.cache_moving() {
            Some("the shader cache folder has moved")
        } else {
            None
        }
    }

    pub(crate) fn begin_update_check(&mut self, manual: bool, ctx: &egui::Context) {
        if self.upd.check.is_some() {
            return;
        }
        let channel = self.cfg.update_channel;
        let result: Slot<_> = Arc::new(Mutex::new(None));
        let (r2, c2) = (result.clone(), ctx.clone());
        std::thread::spawn(move || {
            *r2.lock().unwrap() = Some(up::fetch(channel));
            c2.request_repaint();
        });
        self.update_log(&format!("checking the {} channel ({})", channel.key(), channel.manifest_url()));
        self.upd.check = Some(Check { channel, manual, result });
    }

    /// The checks, the install's progress and the swap, each frame.
    pub(crate) fn poll_update(&mut self, ctx: &egui::Context) {
        if self.upd.next.is_some_and(|t| Instant::now() >= t) && self.upd.check.is_none() && self.upd.job.is_none() && self.upd.ready.is_none() {
            self.upd.next = None;
            self.begin_update_check(false, ctx);
        }
        self.poll_update_check(ctx);
        self.poll_update_job();
        if self.upd.ready.is_some() && self.update_busy().is_none() {
            self.apply_update(ctx);
        }
        if self.upd.check.is_some() || self.upd.job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }

    fn poll_update_check(&mut self, ctx: &egui::Context) {
        let Some(r) = self.upd.check.as_ref().and_then(|c| c.result.lock().unwrap().take()) else { return };
        let c = self.upd.check.take().unwrap();
        if self.cfg.update_auto && self.upd.own.packaged() {
            self.upd.next = Some(Instant::now() + EVERY);
        }
        // (The channel changed while it ran: checked again for the new one.)
        if c.channel != self.cfg.update_channel {
            self.begin_update_check(c.manual, ctx);
            return;
        }
        let when = clock_now();
        match r {
            Ok(None) => {
                self.upd.offer = None;
                self.upd.status = format!("Nothing new on the {} channel right now (checked {when}).", c.channel.name());
                self.update_log(&format!("{}: no manifest published (404)", c.channel.key()));
            }
            Ok(Some(m)) => match up::decide(&self.upd.own, c.channel, &m, up::PLATFORM) {
                up::Verdict::Offer(o) => {
                    self.update_log(&format!("{}: build {} ({}, {}) is available", c.channel.key(), o.package.build, o.package.version, o.package.commit));
                    self.upd.status = format!("{} is available (checked {when}).", with_ago(&o));
                    // (A newer build than the one Later was said to is shown again.)
                    let later = self.cfg.update_later;
                    if later.is_some_and(|b| b != o.package.build) {
                        self.cfg.update_later = None;
                        self.save_cfg();
                    }
                    self.upd.offer = Some(o);
                    if self.upd.start.install {
                        self.upd.start.install = false;
                        self.install_update(ctx);
                    }
                }
                up::Verdict::UpToDate => {
                    self.upd.offer = None;
                    self.upd.status = format!("Up to date (checked {when}).");
                    self.update_log(&format!("{}: up to date (manifest build {})", c.channel.key(), m.build));
                }
                up::Verdict::NoPackage => {
                    self.upd.offer = None;
                    self.upd.status = format!("The {} channel has no build for this system yet (checked {when}).", c.channel.name());
                    self.update_log(&format!("{}: no package for {}", c.channel.key(), up::PLATFORM.unwrap_or("this system")));
                }
            },
            Err(e) => {
                self.upd.status = format!("Could not check for updates: {e}.");
                self.update_log(&format!("{}: the check failed: {e}", c.channel.key()));
                if c.manual {
                    let t = self.upd.status.clone();
                    self.toast(t);
                }
            }
        }
    }

    /// Install and restart: the package downloaded, checked and unpacked on a thread.
    pub(crate) fn install_update(&mut self, ctx: &egui::Context) {
        let Some(o) = self.upd.offer.clone() else { return };
        if self.upd.job.is_some() || self.upd.ready.is_some() {
            return;
        }
        self.upd.problem = None;
        self.upd.download_page = None;
        let refuse = |app: &mut App, why: String, page: bool| {
            app.update_log(&format!("install refused: {why}"));
            app.upd.problem = Some(why.clone());
            if page && !o.notes_url.is_empty() {
                app.upd.download_page = Some(o.notes_url.clone());
            }
            app.toast(why);
        };
        if !self.upd.own.packaged() {
            return refuse(self, "This PriSm5 was built from source, so it does not update itself: build it again, or download the package from the release page.".into(), true);
        }
        let target = match up::target() {
            Ok(t) => t,
            Err(e) => return refuse(self, e, true),
        };
        let folder = target.folder();
        if !up::writable(&folder) {
            return refuse(self, format!("PriSm5 cannot write in {}, where it is installed. Download the update from the release page and install it by hand.", folder.display()), true);
        }
        let dir = self.paths.cache.join("updates");
        let (done, phase, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new("download")), Arc::new(AtomicBool::new(false)));
        let result: Slot<_> = Arc::new(Mutex::new(None));
        let (d2, p2, s2, r2, t2, pkg, c2) = (done.clone(), phase.clone(), stop.clone(), result.clone(), target.clone(), o.package.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = up::download(&pkg, &dir, &d2, &s2).and_then(|file| {
                *p2.lock().unwrap() = "unpack";
                c2.request_repaint();
                up::stage(&t2, &file)
            });
            *r2.lock().unwrap() = Some(r);
            c2.request_repaint();
        });
        self.update_log(&format!("installing build {} into {}: {} ({} bytes)", o.package.build, folder.display(), o.package.url, o.package.size));
        self.upd.job = Some(Job { offer: o, target, done, phase, stop, result });
    }

    fn poll_update_job(&mut self) {
        let Some(r) = self.upd.job.as_ref().and_then(|j| j.result.lock().unwrap().take()) else { return };
        let j = self.upd.job.take().unwrap();
        match r {
            Ok(staged) => {
                self.update_log(&format!("build {} downloaded, checked (SHA-256) and unpacked: {staged:?}", j.offer.package.build));
                self.upd.ready = Some((j.offer, j.target, staged));
            }
            Err(e) => {
                self.update_log(&format!("the install of build {} failed: {e}", j.offer.package.build));
                let why = format!("The update was not installed: {e}. PriSm5 is unchanged.");
                self.upd.problem = Some(why.clone());
                self.toast(why);
            }
        }
    }

    /// The staged build swapped in, started, and this one closed.
    fn apply_update(&mut self, ctx: &egui::Context) {
        let Some((o, target, staged)) = self.upd.ready.take() else { return };
        if let Err(e) = up::apply(&staged) {
            self.update_log(&format!("the swap failed and was rolled back: {e}"));
            let why = format!("The update was not installed: {e}.");
            self.upd.problem = Some(why.clone());
            self.toast(why);
            return;
        }
        self.update_log(&format!("build {} is in place; starting it", o.package.build));
        // (The new build waits for this one's lock; no later start is sent here meanwhile.)
        if let Some((file, port)) = self.upd.single.take() {
            crate::single::release(&file, port);
        }
        match up::relaunch(&target, &kept_args()) {
            Ok(()) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Err(e) => {
                self.update_log(&format!("the new build could not be started: {e}"));
                self.toast(format!("PriSm5 was updated to {}. Start it again to use it ({e}).", label(&o)));
            }
        }
    }

    /// The update on its way, or the one offered and not put off: shown on the home screen.
    pub(crate) fn update_notice(&self) -> Option<(String, String)> {
        let u = &self.upd;
        if let Some(j) = &u.job {
            let phase = *j.phase.lock().unwrap();
            let t = if phase == "unpack" {
                "Unpacking the update…".to_string()
            } else {
                format!("Downloading the update: {:.0}%", 100.0 * j.done.load(Ordering::Relaxed) as f64 / j.offer.package.size.max(1) as f64)
            };
            return Some((t, format!("{}. PriSm5 restarts once it is ready.", label(&j.offer))));
        }
        if let Some((o, _, _)) = &u.ready {
            let when = self.update_busy().unwrap_or("now");
            return Some((format!("{} is ready", label(o)), format!("PriSm5 restarts to install it when {when}.")));
        }
        let o = u.offer.as_ref()?;
        if self.cfg.update_later == Some(o.package.build) {
            return None;
        }
        Some((format!("Update available: {}", with_ago(o)), "Down: Install and restart · What's new · Later".into()))
    }

    /// The notice at the home screen's bottom left; a click opens it.
    pub(crate) fn draw_update_notice(&mut self, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, s: f32) {
        let Some((title, line)) = self.update_notice() else { return };
        let t = p.layout_no_wrap(title, FontId::proportional(24.0 * s), WHITE);
        let l = p.layout_no_wrap(line, FontId::proportional(19.0 * s), DIM);
        let w = t.size().x.max(l.size().x) + 56.0 * s;
        let h = t.size().y + l.size().y + 36.0 * s;
        let box_ = Rect::from_min_size(pos2(r.left() + 90.0 * s, r.bottom() - 100.0 * s - h), vec2(w, h));
        p.rect_filled(box_, 14.0 * s, Color32::from_rgba_unmultiplied(22, 26, 34, 235));
        p.rect_filled(Rect::from_min_size(box_.min, vec2(6.0 * s, h)), 3.0 * s, ACCENT);
        let th = t.size().y;
        p.galley(box_.min + vec2(28.0, 14.0) * s, t, WHITE);
        p.galley(box_.min + vec2(28.0 * s, 22.0 * s + th), l, DIM);
        if self.upd.offer.is_some() && self.upd.job.is_none() && self.upd.ready.is_none() && ui.interact(box_, egui::Id::unique("update-notice"), Sense::click()).clicked() {
            self.go(Screen::UpdateNotice);
        }
    }

    /// Down on the home screen: the notice opened, when there is one to choose from.
    pub(crate) fn open_update_notice(&mut self) {
        if self.update_notice().is_some() && self.upd.job.is_none() && self.upd.ready.is_none() {
            self.go(Screen::UpdateNotice);
        }
    }

    /// Settings' Updates row: the channel and what there is.
    pub(crate) fn updates_row(&self) -> Row {
        let what = if self.upd.job.is_some() || self.upd.ready.is_some() {
            "Installing".to_string()
        } else if let Some(o) = &self.upd.offer {
            format!("Build {} available", o.package.build)
        } else {
            self.cfg.update_channel.name().to_string()
        };
        Row::action("updates", "Updates").value(what)
    }

    pub(crate) fn update_page(&self) -> Page {
        match self.screen {
            Screen::UpdateNotice => self.update_notice_page(),
            Screen::UpdateNotes => self.update_notes_page(),
            _ => self.updates_page(),
        }
    }

    fn updates_page(&self) -> Page {
        let u = &self.upd;
        let mut rows = vec![Row::info("This PriSm5", u.own.text())];
        let ch = self.cfg.update_channel;
        rows.push(Row::choice("update-channel", "Channel", vec!["Developer (recommended)".into(), "Stable".into()], (ch == Channel::Stable) as usize).enabled(u.job.is_none() && u.ready.is_none()));
        rows.push(Row::toggle("update-auto", "Check automatically", self.cfg.update_auto && u.own.packaged()).enabled(u.own.packaged()));
        rows.push(Row::action("update-check", "Check now").value(if u.check.is_some() { "Checking…" } else { "" }).enabled(u.check.is_none()));
        if let Some(j) = &u.job {
            let frac = j.done.load(Ordering::Relaxed) as f32 / j.offer.package.size.max(1) as f32;
            let phase = *j.phase.lock().unwrap();
            let what = if phase == "unpack" { "Unpacking…".to_string() } else { format!("{} of {}", crate::library::size_text(j.done.load(Ordering::Relaxed)), crate::library::size_text(j.offer.package.size)) };
            rows.push(Row::progress(format!("Installing {}", label(&j.offer)), if phase == "unpack" { 1.0 } else { frac }, what));
            rows.push(Row::action("update-stop", "Stop").enabled(phase != "unpack" && !j.stop.load(Ordering::Relaxed)));
        } else if let Some((o, _, _)) = &u.ready {
            rows.push(Row::info(format!("{} is ready: PriSm5 restarts to install it when {}.", label(o), self.update_busy().unwrap_or("nothing is under way")), ""));
        } else if let Some(o) = &u.offer {
            rows.push(Row::action("update-install", format!("Install {} and restart", label(o))).enabled(u.own.packaged()));
            rows.push(Row::action("update-notes", "What's new"));
        }
        if let Some(url) = &u.download_page {
            rows.push(Row::action("update-page", "Open the download page").value(short_url(url)));
        }
        rows.push(Row::action("back", "Back"));
        let mut note = String::from("Developer builds come from every change to PriSm5 and are the ones to use for now; Stable builds are the releases. PriSm5 asks before it installs anything, never while a game runs. Your games, saves and settings stay as they are.");
        if !u.status.is_empty() {
            note.push_str(&format!("\n\n{}", u.status));
        }
        if let Some(o) = u.offer.as_ref().filter(|o| o.switch) {
            note.push_str(&format!("\n\n{}", switch_text(&u.own, o)));
        }
        if let Some(p) = &u.problem {
            note.push_str(&format!("\n\n{p}"));
        }
        Page { title: "Updates".into(), note: Some(note), rows }
    }

    fn update_notice_page(&self) -> Page {
        let Some(o) = self.upd.offer.clone() else {
            return Page { title: "Updates".into(), note: Some("No update is offered now.".into()), rows: vec![Row::action("back", "Back")] };
        };
        let mut note = format!("{} ({}) is available. PriSm5 downloads it, checks it and restarts to install it; your games, saves and settings stay as they are. You are using {}.", with_ago(&o), o.package.version, self.upd.own.text());
        if o.switch {
            note.push_str(&format!("\n\n{}", switch_text(&self.upd.own, &o)));
        }
        let mut rows = vec![Row::action("update-install", "Install and restart").enabled(self.upd.own.packaged())];
        if !self.upd.own.packaged() {
            note.push_str("\n\nThis PriSm5 was built from source, so it does not update itself.");
            rows.push(Row::action("update-page", "Open the release page").enabled(!o.notes_url.is_empty()));
        }
        rows.push(Row::action("update-notes", "What's new"));
        rows.push(Row::action("update-later", "Later"));
        Page { title: "Update available".into(), note: Some(note), rows }
    }

    fn update_notes_page(&self) -> Page {
        let Some(o) = &self.upd.offer else { return Page { title: "What's new".into(), note: None, rows: vec![Row::action("back", "Back")] } };
        let mut rows: Vec<Row> = o.notes.lines().map(str::trim).filter(|l| !l.is_empty()).take(60).map(|l| Row::info(l, "")).collect();
        if rows.is_empty() {
            rows.push(Row::info("No notes came with this build.", ""));
        }
        if !o.notes_url.is_empty() {
            rows.push(Row::action("update-page", "Open the release page").value(short_url(&o.notes_url)));
        }
        rows.push(Row::action("back", "Back"));
        Page { title: format!("What's new in {}", label(o)), note: None, rows }
    }

    /// Cross on an updates row; false when the row is not one of them.
    pub(crate) fn update_activate(&mut self, id: &str, ctx: &egui::Context) -> bool {
        match id {
            "updates" => self.go(Screen::Updates),
            "update-check" => {
                self.upd.status = "Checking…".into();
                self.begin_update_check(true, ctx);
            }
            "update-install" => {
                self.install_update(ctx);
                if self.screen == Screen::UpdateNotice {
                    self.go(if self.upd.job.is_some() { Screen::Home } else { Screen::Updates });
                }
            }
            "update-stop" => {
                if let Some(j) = &self.upd.job {
                    j.stop.store(true, Ordering::Relaxed);
                }
            }
            "update-notes" => {
                self.upd.notes_from = self.screen;
                self.go(Screen::UpdateNotes);
            }
            "update-later" => {
                if let Some(o) = &self.upd.offer {
                    self.cfg.update_later = Some(o.package.build);
                    self.update_log(&format!("later: build {} is not offered again", o.package.build));
                    self.save_cfg();
                }
                self.go(Screen::Home);
            }
            "update-page" => {
                let url = self.upd.download_page.clone().or_else(|| self.upd.offer.as_ref().map(|o| o.notes_url.clone())).filter(|u| u.starts_with("https://"));
                if let Some(u) = url
                    && let Err(e) = setup_core::open::open(&u)
                {
                    self.toast(format!("Could not open {u} ({e})."));
                }
            }
            _ => return false,
        }
        true
    }

    /// The channel chosen: kept, and checked at once.
    pub(crate) fn update_choose_channel(&mut self, at: usize, ctx: &egui::Context) {
        let ch = if at == 1 { Channel::Stable } else { Channel::Dev };
        if ch == self.cfg.update_channel {
            return;
        }
        self.cfg.update_channel = ch;
        self.cfg.update_later = None;
        self.save_cfg();
        self.upd.offer = None;
        self.upd.status = "Checking…".into();
        self.update_log(&format!("channel: {}", ch.key()));
        self.begin_update_check(true, ctx);
    }

    pub(crate) fn update_toggle_auto(&mut self, on: bool) {
        self.cfg.update_auto = on;
        self.save_cfg();
        self.upd.next = (on && self.upd.own.packaged()).then(|| Instant::now() + FIRST_CHECK);
    }

    /// What the window does on its way out: a download stopped (a staged update is kept for
    /// the next install: the download is reused).
    pub(crate) fn update_exit(&mut self) {
        if let Some(j) = &self.upd.job {
            j.stop.store(true, Ordering::Relaxed);
        }
    }
}

/// What installing a build of the other channel means.
fn switch_text(own: &Build, o: &Offer) -> String {
    let mine = own.channel.map_or("another channel".to_string(), |c| format!("the {} channel", c.name()));
    let older = if o.older { " It is an older build than this one: switching channels can go back." } else { "" };
    format!("This PriSm5 came from {mine}; this build is the {} channel's.{older}", o.channel.name())
}

fn short_url(u: &str) -> String {
    let s = u.trim_start_matches("https://");
    if s.chars().count() > 48 { format!("{}…", s.chars().take(47).collect::<String>()) } else { s.to_string() }
}

/// The local time, "21:07".
fn clock_now() -> String {
    crate::app::clock()
}
